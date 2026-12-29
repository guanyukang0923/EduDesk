"""只用内存中的合成题集和本地 FastAPI 替身，不打开真实题集或启动模型。"""

import hashlib
import json
from io import StringIO
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi import FastAPI, Response

from backend import check_probe
from backend.app.schemas import Claim, Diagnostics, Part, Reply, Source

VERSION = "kb-" + "1" * 32
LIVE = ["--live", "runtime/probe.jsonl"]


@pytest.fixture
def harness(monkeypatch):
    cases = [
        {
            "id": f"H{i:02}",
            "split": "probe" if i <= 12 else "sealed",
            "question": f"模拟{i}" if i <= 12 else f"封存{i}",
            "category": "demo",
            "status": "unknown" if i == 3 else "answered",
            "must_cite": {1: ["D:1", "D:2"], 2: ["D:1"]}.get(i, []),
            "rubric": "人工标准",
            "forbidden": ["发布文本"],
        }
        for i in range(1, 31)
    ]
    files = {"cases.jsonl": MagicMock(), "manifest.json": MagicMock()}
    suite = MagicMock()
    suite.__truediv__.side_effect = files.__getitem__
    monkeypatch.setattr(check_probe, "SUITE", suite)

    def freeze(*, update_manifest=True):
        raw = b"".join(json.dumps(c).encode() + b"\n" for c in cases)
        digest = hashlib.sha256(raw).hexdigest()
        files["cases.jsonl"].read_bytes.return_value = raw
        if update_manifest:
            files["manifest.json"].read_bytes.return_value = json.dumps(
                {"sha256": digest, "kb_version": VERSION}
            ).encode()
        return digest

    monkeypatch.setattr(check_probe, "CASES_SHA256", freeze())
    path, stream = MagicMock(), StringIO()
    path.open.return_value.__enter__.return_value = stream
    monkeypatch.setattr(check_probe, "Path", lambda _: path)
    app = FastAPI()
    app.state.variant = "A1"
    app.state.snapshot = SimpleNamespace(
        manifest=SimpleNamespace(kb_version=VERSION), sections=[SimpleNamespace(simulated=True)]
    )
    app.state.settings = SimpleNamespace(llm_model="mock", dashscope_api_key="不可记录")
    calls = []

    @app.post("/api/v1/ask")
    def ask(payload: dict, response: Response):
        calls.append(payload)
        response.status_code = getattr(app.state, "code", 200)
        return Reply(
            request_id="mock",
            kb_version=VERSION,
            status="answered" if response.status_code == 200 else "error",
            reason_code="mock",
            message="不可记录",
            copy_text="发布文本",
            parts=[
                Part(
                    target=1,
                    status="answered",
                    reason_code="ok",
                    text="发布文本",
                    refs=["E1"],
                    claims=[Claim(text="发布文本", refs=["E1"], mode="draft")],
                )
            ],
            sources=[
                Source(
                    id="E1",
                    doc_id="D",
                    doc_version="v1",
                    section_id="S",
                    heading_path=[],
                    line=1,
                    original="正文",
                )
            ],
            diagnostics=Diagnostics(variant="A1", generation_calls=1),
        )

    factory = MagicMock(return_value=app)
    monkeypatch.setattr(check_probe, "create_app", factory)
    return SimpleNamespace(
        cases=cases,
        freeze=freeze,
        factory=factory,
        state=app.state,
        path=path,
        stream=stream,
        calls=calls,
    )


def test_offline_never_starts_app(harness, capsys):
    assert check_probe.main([]) == 0
    with pytest.raises(SystemExit):
        check_probe.main(["--liv", "output"])
    harness.factory.assert_not_called()
    assert "封存13" not in capsys.readouterr().out


@pytest.mark.parametrize(
    "problem", ["replace_one", "replace_both", "count", "order", "split", "invalid"]
)
def test_reject_modified_suite_before_startup(harness, problem, monkeypatch, capsys):
    rows = harness.cases
    if problem.startswith("replace"):
        rows[0]["question"] = "任意输入"
    elif problem == "count":
        rows.pop()
    elif problem == "order":
        rows[-1], rows[-2] = rows[-2], rows[-1]
    elif problem == "split":
        rows[12]["split"] = "probe"
    else:
        rows[12]["status"] = "封存异常"
    digest = harness.freeze(update_manifest=problem != "replace_one")
    if not problem.startswith("replace"):
        monkeypatch.setattr(check_probe, "CASES_SHA256", digest)
    assert check_probe.main(LIVE) == 1
    harness.factory.assert_not_called()
    assert "封存" not in capsys.readouterr().out


@pytest.mark.parametrize("problem", ["missing", "empty", "mixed", "version", "variant"])
def test_require_frozen_simulated_snapshot(harness, problem):
    state = harness.state
    if problem == "missing":
        state.snapshot = None
    elif problem == "empty":
        state.snapshot.sections.clear()
    elif problem == "mixed":
        state.snapshot.sections.append(SimpleNamespace(simulated=False))
    elif problem == "version":
        state.snapshot.manifest.kb_version = "other"
    else:
        state.variant = "A0"
    assert check_probe.main(LIVE) == 1
    assert not harness.calls
    harness.path.open.assert_not_called()


def test_only_send_questions_and_measure_status_and_required_lines(harness, capsys):
    assert check_probe.main(LIVE) == 0
    harness.factory.assert_called_once_with()
    harness.path.open.assert_called_once_with("x", encoding="utf-8")
    assert harness.calls == [{"question": f"模拟{i}"} for i in range(1, 13)]
    raw, summary = harness.stream.getvalue(), capsys.readouterr().out
    assert not any(word in raw + summary for word in ("封存", "不可记录", "人工标准", "forbidden"))
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == 12
    assert rows[0]["status_ok"] and not rows[0]["citations_ok"]
    assert rows[0]["missing_citations"] == ["D:2"]
    assert rows[1]["citations_ok"] and rows[1]["copy_text"] == "发布文本"
    assert not rows[2]["status_ok"] and rows[2]["citations_ok"] is None
    assert rows[0]["diagnostics"]["generation_calls"] == 1
    assert rows[0]["kb_version"] == VERSION and rows[0]["sources"][0]["line"] == 1
    assert rows[0]["parts"][0]["claims"][0]["refs"] == ["E1"]
    assert "11/12" in summary and "1/2" in summary and "人工复核" in summary


def test_existing_file_blocks_calls(harness):
    harness.path.open.side_effect = FileExistsError
    with pytest.raises(SystemExit):
        check_probe.main(LIVE)
    assert not harness.calls


@pytest.mark.parametrize("code", [429, 503, 504])
def test_stop_on_service_failure(harness, code, capsys):
    harness.state.code = code
    assert check_probe.main(LIVE) == 1
    assert len(harness.calls) == 1
    assert json.loads(harness.stream.getvalue())["http"] == code
    assert "状态命中" not in capsys.readouterr().out
