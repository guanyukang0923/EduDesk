"""通过真实的 ASGI 生命周期、临时索引及 SQLite 验证问答 HTTP 契约。"""

import asyncio
import json
import sqlite3
from contextlib import closing
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from backend.app.knowledge.build import build
from backend.app.main import create_app
from backend.app.models import ModelError, ModelResult
from backend.app.schemas import Choice, Plan

URL = "/api/v1/ask"
QUESTION = "教师如何在电脑上查看课节回放？"
ORIGINAL = "回放生成后，有播放权限的教师可在电脑客户端打开已结束的课节，点击「查看回放」。"
PRIVATE = "测试工单隐私标记"


def selection(kind="direct", refs=("E1",), gap="none"):
    choice = Choice(target=1, kind=kind, refs=list(refs), gap=gap)
    return ModelResult(Plan(choices=[choice]), elapsed_ms=17, input_tokens=92, output_tokens=19)


@pytest.fixture
def service(tmp_path, monkeypatch, mock_embedder):
    for name, value in {
        "DASHSCOPE_API_KEY": "fake-key-for-tests",
        "LLM_MODEL": "test-selector",
        "LLM_BASE_URL": "https://offline.invalid/v1",
        "EMBEDDING_MODEL": "test-vector",
        "EMBEDDING_DIMENSIONS": "256",
    }.items():
        monkeypatch.setenv(name, value)
    articles = tmp_path / "articles"
    articles.mkdir()
    (articles / "guide.md").write_text(
        f"""---
doc_id: GUIDE
version: v1
product: 云课台
edition: 机构版
effective_from: "2020-01-01"
simulated: true
---
# 教师指南
## GUIDE-01 查看回放
{ORIGINAL}
""",
        encoding="utf-8",
    )
    root = tmp_path / "snapshot"
    mock_embedder.settings.embedding_dimensions = 256
    asyncio.run(build(tmp_path, root, mock_embedder))
    mock_embedder.calls.clear()
    mock_embedder.generate_json = AsyncMock(return_value=selection())
    mock_embedder.close = AsyncMock()
    app = create_app(
        variant="A0",
        env_file=None,
        knowledge_root=root,
        trace_path=tmp_path / "traces.sqlite3",
        client_factory=lambda _: mock_embedder,
    )
    with TestClient(app) as client:
        assert client.get("/readyz").status_code == 200
        yield client, mock_embedder
    mock_embedder.close.assert_awaited_once()


def stages(client, reply):
    with closing(sqlite3.connect(client.app.state.trace_path)) as db:
        key = (reply["request_id"],)
        record = db.execute(
            "SELECT status, reason_code, kb_version FROM requests WHERE request_id=?", key
        ).fetchone()
        assert record == (reply["status"], reply["reason_code"], reply["kb_version"])
        rows = db.execute(
            "SELECT name, details_json FROM stages WHERE request_id=? ORDER BY seq", key
        )
        return {name: json.loads(payload) for name, payload in rows}


def test_answer_sources_copy_and_usage_by_request(service, caplog):
    client, model = service
    response = client.post(URL, json={"question": PRIVATE + QUESTION})
    assert response.status_code == 200
    reply = response.json()
    assert reply["status"] == "answered" and reply["copy_text"] == ORIGINAL
    (source,) = reply["sources"]
    assert reply["parts"][0]["refs"] == [source["id"]]
    assert (source["section_id"], source["line"], source["original"]) == ("GUIDE-01", 11, ORIGINAL)
    assert len(model.calls) == 1
    model.generate_json.assert_awaited_once()
    trace = stages(client, reply)
    stats = reply["diagnostics"]
    assert trace["retrieval"]["embedding_tokens"] == stats["embedding_tokens"] == 1
    assert trace["generation"]["input_tokens"] == stats["input_tokens"] == 92
    assert trace["generation"]["output_tokens"] == stats["output_tokens"] == 19
    assert trace["retrieval"]["rrf"][0]["chunk_id"] == "GUIDE-01"
    assert ORIGINAL not in str(trace)
    for value in (PRIVATE, "fake-key-for-tests"):
        assert value not in response.text + caplog.text + str(trace)


@pytest.mark.parametrize(
    "kind,gap,status,phrase",
    [("clarify", "device", "clarify", "设备"), ("unknown", "rule", "unknown", "不知道")],
)
def test_clarification_and_unknown_have_no_citations(service, kind, gap, status, phrase):
    client, model = service
    model.generate_json.return_value = selection(kind, (), gap)
    response = client.post(
        URL, json={"question": "怎么查看回放？" if kind == "clarify" else "回放能存多久？"}
    )
    assert response.status_code == 200
    reply = response.json()
    assert reply["status"] == status and phrase in reply["copy_text"]
    assert reply["sources"] == [] and reply["parts"][0]["refs"] == []


def test_account_bypass_and_mixed_request(service):
    client, model = service
    account = "帮我查李老师现在有下载权限吗？"
    first = client.post(URL, json={"question": account}).json()
    assert first["status"] == "unknown" and first["reason_code"] == "account_required"
    assert "不知道" in first["copy_text"] and not first["sources"]
    assert not model.calls
    model.generate_json.assert_not_awaited()
    mixed = client.post(URL, json={"question": QUESTION + account}).json()
    assert mixed["request_id"] != first["request_id"] and mixed["status"] == "partial"
    assert [p["status"] for p in mixed["parts"]] == ["answered", "unknown"]
    assert ORIGINAL in mixed["copy_text"] and "不知道" in mixed["copy_text"]
    assert "李老师" not in str(model.calls) + str(model.generate_json.await_args)
    assert stages(client, mixed)["routing"]["account_targets"] == [2]


@pytest.mark.parametrize(
    "error,http,reason",
    [
        (None, 502, "invalid_response"),
        (ModelError("timeout"), 504, "timeout"),
        (TimeoutError(), 504, "timeout"),
        (ModelError("free_quota_exhausted"), 503, "unavailable"),
        (ModelError(PRIVATE), 503, "unavailable"),
        (RuntimeError(PRIVATE), 503, "unavailable"),
    ],
)
def test_upstream_errors_and_out_of_range_citation(service, caplog, error, http, reason):
    client, model = service
    model.generate_json.side_effect = error
    model.generate_json.return_value = selection(refs=("E9999",))
    response = client.post(URL, json={"question": QUESTION})
    reply = response.json()
    assert (response.status_code, reply["status"], reply["reason_code"]) == (http, "error", reason)
    assert not reply["sources"] and not reply["copy_text"] and not reply["parts"]
    trace = stages(client, reply)
    assert trace["error"]["generation_calls"] == 1
    assert PRIVATE not in str(trace) + caplog.text + response.text
    assert client.app.state.limits.active == 0


def test_input_and_rate_limit_rejected_before_model(service):
    client, model = service
    client.app.state.limits.per_minute = 1
    for payload in (
        {"question": "  "},
        {"question": PRIVATE * 200},
        {"question": QUESTION, "id": PRIVATE},
    ):
        response = client.post(URL, json=payload)
        assert response.status_code == 422 and PRIVATE not in response.text
    assert client.post(URL, json={"question": QUESTION}).status_code == 200
    blocked = client.post(URL, json={"question": QUESTION})
    assert blocked.status_code == 429 and blocked.json()["reason_code"] == "rate_limited"
    assert len(model.calls) == 1
    model.generate_json.assert_awaited_once()


def test_missing_snapshot_returns_retryable_error(service):
    client, model = service
    client.app.state.snapshot = None
    reply = client.post(URL, json={"question": QUESTION})
    assert reply.status_code == 503 and reply.json()["status"] == "error"
    assert not reply.json()["copy_text"] and not model.calls


def test_trace_failure_does_not_replace_verified_answer(service, tmp_path, caplog):
    client, _ = service
    occupied = tmp_path / "not-a-directory"
    occupied.write_text(PRIVATE)
    client.app.state.trace_path = occupied / "audit.sqlite3"
    response = client.post(URL, json={"question": QUESTION})
    assert response.json()["copy_text"] == ORIGINAL
    assert response.json()["request_id"] in caplog.text
    assert PRIVATE not in caplog.text


@pytest.mark.parametrize("argv", [[], ["--li"]])
def test_live_check_requires_explicit_opt_in(argv, monkeypatch):
    from backend import check_qa

    monkeypatch.setattr("sys.argv", ["backend.check_qa", *argv])
    monkeypatch.setattr(check_qa, "create_app", lambda: pytest.fail("不应读取配置或发送请求"))
    with pytest.raises(SystemExit) as exc:
        check_qa.main()
    assert exc.value.code == 2


def test_a1_uses_the_same_generation_for_routing_and_claims_without_logging_drafts(service, caplog):
    from backend.app.schemas import Draft, DraftClaim, DraftPlan

    client, model = service
    client.app.state.variant = "A1"
    proposal = DraftClaim(text=PRIVATE + "，我已为您开通。", refs=["E1"])
    plan = DraftPlan(choices=[Draft(target=1, kind="direct", claims=[proposal], gap="none")])
    model.generate_json.return_value = ModelResult(plan, 3, 45, 24)
    response = client.post(URL, json={"question": "手机号13900000000。怎么查看课节回放？"})
    data = response.json()
    assert data["status"] == "answered" and data["copy_text"] == ORIGINAL
    assert data["diagnostics"]["fallback_count"] == 1
    assert data["diagnostics"]["variant"] == "A1"
    assert data["parts"][0]["claims"][0]["mode"] == "original"
    assert model.generate_json.await_count == len(model.calls) == 1
    assert model.generate_json.await_args.args[2] is DraftPlan
    trace = stages(client, data)
    assert trace["validation"]["items"][0]["fallback"] == "protected"
    assert PRIVATE not in (str(trace) + response.text + caplog.text)
    assert "13900000000" not in str(model.calls) + str(model.generate_json.await_args) + str(trace)


def test_a1_playback_instructions_do_not_prove_processing_status(service):
    from backend.app.schemas import Draft, DraftPlan

    client, model = service
    client.app.state.variant = "A1"
    plan = DraftPlan(
        choices=[
            Draft(target=1, kind="account", claims=[], guide_refs=["E1"], gap="none"),
        ]
    )
    model.generate_json.return_value = ModelResult(plan, 6, 52, 21)
    data = client.post(URL, json={"question": "我的回放现在生成了吗？"}).json()
    assert data["status"] == "unknown" and "不知道" in data["copy_text"]
    assert not data["parts"][0]["claims"] and not data["sources"]
    assert ORIGINAL not in data["copy_text"]


def test_compare_cli_fails_closed_without_opt_in(monkeypatch):
    from backend import compare_qa

    monkeypatch.setattr("sys.argv", ["backend.compare_qa", "--li", "test.jsonl"])
    monkeypatch.setattr(compare_qa, "compare", lambda *args: pytest.fail("不应运行联调"))
    with pytest.raises(SystemExit) as exc:
        compare_qa.main()
    assert exc.value.code == 2


def test_a1_fallback_diagnostics_only_include_metadata(service):
    from backend.app.schemas import Draft, DraftClaim, DraftPlan

    client, model = service
    client.app.state.variant = "A1"
    proposal = DraftClaim(text="伪造的私人回复", refs=["E1"])
    plan = DraftPlan(
        choices=[Draft(target=1, kind="steps", claims=[proposal], gap="none", topic=PRIVATE)]
    )
    model.generate_json.return_value = ModelResult(plan, 3, 45, 24)
    response = client.post(URL, json={"question": QUESTION})
    data = response.json()
    assert response.status_code == 200
    details = data["diagnostics"]["fallbacks"]
    assert details == [{"target": 1, "ref": "E1", "reason": "sentence_mismatch", "protected": True}]
    trace = stages(client, data)
    assert trace["validation"]["items"][0]["issues"] == details
    for secret in (PRIVATE, proposal.text):
        assert secret not in response.text + str(trace)


def test_a1_topic_never_becomes_an_assertion_or_trace_content(service):
    from backend.app.schemas import Draft, DraftPlan

    client, model = service
    client.app.state.variant = "A1"
    plan = DraftPlan(
        choices=[Draft(target=1, kind="unknown", claims=[], gap="rule", topic=PRIVATE)]
    )
    model.generate_json.return_value = ModelResult(plan, 3, 45, 24)
    response = client.post(URL, json={"question": "能处理这件事吗？"})
    data = response.json()
    assert data["status"] == "unknown" and "不知道" in data["copy_text"]
    assert PRIVATE not in response.text + str(stages(client, data))
    assert not data["sources"]


@pytest.mark.parametrize(
    "error,status",
    [(TimeoutError(), 504), (ModelError("timeout"), 504), (ModelError("budget_exhausted"), 503)],
)
def test_a2_failed_supplement_clears_copy_and_records_usage(service, monkeypatch, error, status):
    from backend.app.schemas import SearchDraft, SearchPlan

    client, model = service
    client.app.state.variant = "A2"
    # 线索来自模拟手册，故障发生在第二轮，不得回显原文或误记为知识不足。
    pick = SearchDraft(
        target=1,
        kind="unknown",
        claims=[],
        gap="rule",
        lookup={"anchors": ["E1"], "terms": ["回放", "客户端"]},
    )
    model.generate_json.return_value = ModelResult(SearchPlan(choices=[pick]), 45, 101, 17)
    monkeypatch.setattr("backend.app.rag.followup.supplement", AsyncMock(side_effect=error))
    response = client.post(URL, json={"question": "回放还有其他入口吗？"})
    data = response.json()
    assert response.status_code == status and data["status"] == "error"
    assert not data["copy_text"] and not data["sources"]
    assert data["diagnostics"]["supplement_stop"] == "error"
    assert data["diagnostics"]["generation_calls"] == 1
    assert ORIGINAL not in str(stages(client, data))


def test_a4_http_keeps_conditions_and_draft_out_of_service_storage(service, caplog):
    from backend.app.schemas import ReasonedDraft, ReasonedPlan

    client, model = service
    client.app.state.variant = "A4"
    # 即使模型声称已经获得权限，也只能在当前手册中找到有条件的操作路径。
    choice = ReasonedDraft(
        target=1,
        kind="direct",
        subject=PRIVATE,
        conditions=[PRIVATE],
        gap="none",
        claims=[{"text": "已为您开通。", "refs": ["E1"]}],
    )
    model.generate_json.return_value = ModelResult(ReasonedPlan(choices=[choice]), 4, 30, 20)
    response = client.post(URL, json={"question": PRIVATE + "，" + QUESTION})
    reply = response.json()
    assert response.status_code == 200 and reply["diagnostics"]["variant"] == "A4"
    assert reply["copy_text"] == ORIGINAL
    trace = stages(client, reply)
    assert trace["dependencies"]["items"][0]["reason"] == "conditional_only"
    for value in (PRIVATE, choice.claims[0].text):
        assert value not in response.text + str(trace) + caplog.text


@pytest.mark.parametrize(
    ("question", "kind", "gap"),
    [
        ("回放能保存多久？", "direct", "none"),
        ("帮我查一下我的账号实际有没有播放权限？", "account", "none"),
        ("有没提供没提过的能力？", "unknown", "rule"),
    ],
)
def test_a4_http_no_unsubstantiated_answer(service, question, kind, gap):
    from backend.app.schemas import ReasonedDraft, ReasonedPlan

    client, model = service
    client.app.state.variant = "A4"
    claims = [{"text": "可保留十天。", "refs": ["E1"]}] if kind == "direct" else []
    choice = ReasonedDraft(target=1, kind=kind, gap=gap, claims=claims)
    model.generate_json.return_value = ModelResult(ReasonedPlan(choices=[choice]), 4, 30, 20)
    response = client.post(URL, json={"question": question})
    data = response.json()
    assert response.status_code == 200 and data["status"] == "unknown"
    assert not data["sources"] and "十天" not in data["copy_text"]
