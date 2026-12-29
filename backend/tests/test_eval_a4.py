"""仅本机模拟。覆盖诊断的访问边界、回退前草稿、失败与预算。"""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from backend import eval_a4
from backend.app.config import KNOWLEDGE_SOURCE, Settings
from backend.app.knowledge.build import build
from backend.app.knowledge.store import load_current
from backend.app.models import ModelClient, ModelError, ModelResult, _invalid_generation
from backend.app.rag.retrieval import Hit, SearchResult
from backend.app.schemas import ReasonedPlan, SearchPlan


@pytest.fixture
def settings(monkeypatch):
    # 不创建真实客户端，也不读本地配置。
    monkeypatch.setattr(ModelClient, "__init__", lambda self, settings: None)
    monkeypatch.setattr(ModelClient, "close", AsyncMock())
    return Settings(
        dashscope_api_key="dummy-test-key",
        llm_model=eval_a4.MODEL,
        llm_base_url="https://example.invalid",
    )


def test_only_fixed_controls_and_no_live_by_default(monkeypatch, tmp_path):
    monkeypatch.setattr(eval_a4, "load_settings", lambda: pytest.fail("不应读取配置"))
    assert eval_a4.main([]) == 0
    assert tuple(c.id for c in eval_a4.load_cases()) == eval_a4.IDS
    for ids in (["H01"], ["C01", "C01"], []):
        with pytest.raises(ValueError):
            eval_a4.load_cases(ids)
    with pytest.raises(SystemExit):
        eval_a4.main(["--live", "--embedding-tokens", "1800"])
    changed = tmp_path / "changed.jsonl"
    changed.write_bytes(eval_a4.CONTROLS.read_bytes() + b"\n")
    monkeypatch.setattr(eval_a4, "CONTROLS", changed)
    assert eval_a4.main([]) == 1


@pytest.mark.anyio
async def test_pipeline_records_draft_before_fallback_without_upstream_private_fields(
    monkeypatch, settings, tmp_path, mock_embedder
):
    await build(KNOWLEDGE_SOURCE, tmp_path, mock_embedder)
    kb = load_current(tmp_path)
    key = next(
        c.chunk_id for c in kb.chunks if c.section_id.startswith("PL-01") and 17 in c.source_lines
    )
    result = SearchResult((Hit(key, kb.expand(key)),), ModelResult(None, 3, 4), {})
    monkeypatch.setattr("backend.app.rag.pipeline.retrieve", AsyncMock(return_value=result))
    lines = {
        (s.doc_id, number): raw
        for s in kb.sections
        for number, raw in zip(s.source_lines, s.lines, strict=True)
    }
    claim = {"text": "甲班已有59名学生。", "refs": ["E1"]}
    draft = SearchPlan(choices=[{"target": 1, "kind": "direct", "claims": [claim], "gap": "none"}])
    monkeypatch.setattr(
        ModelClient, "generate_json", AsyncMock(return_value=ModelResult(draft, 12, 130, 23))
    )
    case = eval_a4.load_cases(["C01"])[0]
    client = eval_a4.DiagnosticClient(settings, 200, 2)
    row = await eval_a4.diagnose(case, "A3", kb, client, lines)
    (call,) = row["calls"]
    assert call["payload"]["targets"] == {"1": case.question}
    assert call["draft"]["choices"][0]["claims"] == [claim]
    assert call["input_tokens"] == 130 and call["output_tokens"] == 23
    assert row["diagnostics"]["fallbacks"][0]["reason"] == "number_changed"
    assert "59" not in row["reply"]["copy_text"]
    assert any(s["name"] == "validation" for s in row["stages"])
    assert case.rubric not in eval_a4._serialize(row, settings)


@pytest.mark.anyio
async def test_failed_second_call_is_sanitized_and_never_retried(monkeypatch, settings):
    draft = SearchPlan(choices=[{"target": 1, "kind": "unknown", "claims": [], "gap": "rule"}])
    calls = AsyncMock(side_effect=[ModelResult(draft, 2, 20, 10), ModelError("sensitive-upstream")])
    monkeypatch.setattr(ModelClient, "generate_json", calls)

    async def answer(question, kb, client, trace, stats, *, variant):
        payload = json.dumps(
            {"targets": {"1": "联系 a@b.co，账号 A0001"}, "evidence": [], "other": "hidden field"}
        )
        trace.stage("dependencies", 1, items=[{"refs": ["E4"]}], headers="hidden metadata")
        stats.input_tokens, stats.output_tokens = 20, 10
        for _ in range(2):
            await client.generate_json("业务要求", payload, SearchPlan)

    monkeypatch.setattr(eval_a4, "answer", answer)
    client = eval_a4.DiagnosticClient(settings, 500, 2)
    row = await eval_a4.diagnose(eval_a4.load_cases()[0], "A3", None, client, {})
    raw = eval_a4._serialize(row, settings)
    assert not any(s in raw for s in ("a@b.co", "A0001", "hidden", "sensitive-upstream"))
    assert "E4" in raw and "[邮箱]" in raw and row["reply"]["status"] == "error"
    assert len(row["calls"]) == calls.await_count == 2
    assert row["calls"][0]["draft"] and "draft" not in row["calls"][1]
    assert row["diagnostics"]["input_tokens"] is None
    with pytest.raises(ModelError, match="request_limit"):
        await client.embed(["后续请求"])


@pytest.mark.anyio
async def test_live_bounds_and_secret_rejection(monkeypatch, settings):
    embed = AsyncMock(return_value=ModelResult(None, 1, 5))
    monkeypatch.setattr(ModelClient, "embed", embed)
    client = eval_a4.DiagnosticClient(settings, 136, 4)
    await client.embed(["模拟"])
    assert client.used == 5
    with pytest.raises(ModelError, match="budget_exhausted"):
        await client.embed(["模拟"])
    embed.assert_awaited_once()
    unsafe = eval_a4._serialize({"id": "C01", "variant": "A3", "draft": "dummy-test-key"}, settings)
    assert "unsafe_record" in unsafe and "dummy-test-key" not in unsafe


def test_cli_writes_safe_failure_once_and_never_overwrites(monkeypatch, settings, tmp_path, capsys):
    args = ["--live", "--variant", "A3", "--embedding-tokens", "500", "--max-calls", "4"]
    monkeypatch.setattr(eval_a4, "RUNTIME", tmp_path)
    monkeypatch.setattr(eval_a4, "load_settings", lambda: settings)
    kb = SimpleNamespace(
        manifest=SimpleNamespace(kb_version=eval_a4.VERSION),
        sections=[
            SimpleNamespace(
                simulated=True, model_fields_set={"simulated"}, source_lines=(), lines=()
            )
        ],
    )
    monkeypatch.setattr(eval_a4, "load_current", lambda *a, **kw: kb)
    fake = AsyncMock(side_effect=RuntimeError("sensitive details"))
    monkeypatch.setattr(eval_a4, "answer", fake)
    assert eval_a4.main([*args, "--output", "../bad.jsonl"]) == 1
    assert eval_a4.main(args) == 1
    assert eval_a4.main(args) == 1
    fake.assert_awaited_once()
    content = (tmp_path / "a4.jsonl").read_text()
    assert json.loads(content)["reply"]["reason_code"] == "evaluation_error"
    assert "sensitive details" not in content + capsys.readouterr().out


@pytest.mark.anyio
async def test_reasoned_draft_is_redacted_before_export_and_schema_errors_omit_input(
    monkeypatch, settings
):
    data = {
        "choices": [
            {
                "target": 2,
                "kind": "direct",
                "claims": [{"text": "可以。", "refs": ["E1"]}],
                "gap": "none",
                "depends_on": [1],
                "conditions": ["账号 A1088", "老师联系 a@b.com"],
                "calculation": {
                    "ref": "E1",
                    "rule": "上限 60 名",
                    "current": "59名",
                    "increase": "1名",
                },
            }
        ]
    }
    plan = ReasonedPlan.model_validate(data, strict=True)
    data["choices"][0]["calculation"]["sensitive-name"] = "sensitive-value"
    with pytest.raises(ValidationError) as err:
        ReasonedPlan.model_validate(data, strict=True)
    failed = _invalid_generation(err.value)
    calls = AsyncMock(side_effect=[ModelResult(plan, 3, 5, 7), failed])
    monkeypatch.setattr(ModelClient, "generate_json", calls)

    async def answer(question, kb, client, trace, stats, *, variant):
        for _ in range(2):
            payload = json.dumps({"targets": {"2": "模拟"}, "evidence": []})
            await client.generate_json("业务要求", payload, ReasonedPlan)

    monkeypatch.setattr(eval_a4, "answer", answer)
    client = eval_a4.DiagnosticClient(settings, 500, 2)
    row = await eval_a4.diagnose(eval_a4.load_cases()[0], "A4", None, client, {})
    raw = eval_a4._serialize(row, settings)
    assert not any(t in raw for t in ("A1088", "a@b.com", "sensitive"))
    draft = row["calls"][0]["draft"]["choices"][0]
    assert draft["calculation"]["current"] == "59名" and draft["depends_on"] == [1]
    assert draft["conditions"] == ["账号 [编号]", "老师联系 [邮箱]"]
    assert row["calls"][1]["schema_issue"] == "choices.calculation.extra_forbidden"
    assert row["reply"] == {"status": "error", "reason_code": "invalid_generation"}
