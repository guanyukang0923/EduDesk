"""离线模拟两个 FastAPI 实例，验证联调入口的发送边界和结果可复算性。"""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI, Response

from backend import compare_qa
from backend.app.schemas import Diagnostics, Reply
from backend.copy_eval import read_runs


@pytest.fixture
def harness(monkeypatch):
    calls = []
    apps = {}
    for version in ("A0", "A1"):
        app = FastAPI()
        app.state.snapshot = SimpleNamespace(
            manifest=SimpleNamespace(kb_version="same"),
            sections=[SimpleNamespace(simulated=True)],
        )
        app.state.settings = SimpleNamespace(llm_model="mock")
        apps[version] = app

    def register(app, variant):
        @app.post("/api/v1/ask")
        def ask(payload: dict, response: Response):
            calls.append((variant, payload["question"]))
            response.status_code = getattr(app.state, "code", 200)
            return Reply(
                request_id="test",
                kb_version="same",
                status="unknown" if response.status_code == 200 else "error",
                reason_code="mock",
                diagnostics=Diagnostics(variant=variant),
            )

    for key, app in apps.items():
        register(app, key)
    monkeypatch.setattr(compare_qa, "create_app", lambda variant: apps[variant])
    monkeypatch.setattr(compare_qa, "QUESTIONS", compare_qa.QUESTIONS[:2])
    return apps, calls


@pytest.mark.parametrize("block", ["missing", "real", "mixed"])
def test_compare_never_calls_without_a_shared_simulated_snapshot(tmp_path, harness, block):
    apps, calls = harness
    if block == "missing":
        apps["A1"].state.snapshot = None
    elif block == "real":
        apps["A0"].state.snapshot.sections[0].simulated = False
    else:
        apps["A1"].state.snapshot.manifest.kb_version = "newer"
    path = tmp_path / "trial.jsonl"
    assert compare_qa.compare(path) == 1
    assert not calls and not path.exists()


def test_pairs_alternate_and_cannot_overwrite_an_existing_run(tmp_path, harness):
    _, calls = harness
    path = tmp_path / "trial.jsonl"
    assert compare_qa.compare(path) == 0
    assert len(read_runs(path, 2026)) == 4
    with pytest.raises(FileExistsError):
        compare_qa.compare(path)
    assert [v for v, _ in calls] == ["A0", "A1", "A1", "A0"]
    assert [q for _, q in calls] == [
        case.question for case in compare_qa.QUESTIONS for _ in range(2)
    ]


@pytest.mark.parametrize("http_code", [429, 503, 504])
def test_stop_without_retry_and_never_rate_a_truncated_pair(tmp_path, harness, http_code):
    apps, calls = harness
    apps["A1"].state.code = http_code
    path = tmp_path / "trial.jsonl"
    assert compare_qa.compare(path) == 1
    assert len(calls) == 2
    with pytest.raises(ValueError, match="题量"):
        read_runs(path, 2026)
