"""公开演示的访问边界。使用独立 SQLite 目录与模拟问答，禁用配置文件。"""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient

from backend.app import api, main
from backend.app.models import ModelError
from backend.app.quota import DemoQuota
from backend.app.schemas import Reply

URL = "/api/v1/ask"
PRIVATE = "测试私密标记"


@pytest.fixture
def demo(tmp_path, monkeypatch):
    monkeypatch.setenv("EDUDESK_PUBLIC", "1")
    monkeypatch.setenv("EDUDESK_RUNTIME_DIR", str(tmp_path / "runtime"))
    monkeypatch.delenv("EDUDESK_MAX_ASKS", raising=False)
    settings = SimpleNamespace(llm_model="test", embedding_model="test", embedding_dimensions=3)
    manifest = SimpleNamespace(
        pipeline=main.PIPELINE, vector_revision=main.VECTOR_REVISION, kb_version="v1"
    )
    monkeypatch.setattr(main, "load_settings", lambda _: settings)
    monkeypatch.setattr(main, "load_current", lambda *a, **kw: SimpleNamespace(manifest=manifest))

    async def fake_answer(question, snapshot, client, trace, stats, **kwargs):
        return Reply(
            request_id=trace.request_id,
            kb_version=trace.kb_version,
            status="unknown",
            reason_code="no_match",
            diagnostics=stats,
        )

    monkeypatch.setattr(api, "answer", AsyncMock(side_effect=fake_answer))

    def start():
        return TestClient(main.create_app(env_file=None, client_factory=lambda _: AsyncMock()))

    return start


def test_public_boundaries_and_restart(demo, tmp_path, monkeypatch, caplog):
    monkeypatch.setenv("EDUDESK_MAX_ASKS", "1")
    with demo() as client:
        for path in ("/docs", "/redoc", "/openapi.json", "/docs/oauth2-redirect"):
            assert client.get(path).status_code == 404
        assert client.get("/readyz").json() == {"status": "ready", "question_limit": 300}
        for question in (PRIVATE + "字" * 300, PRIVATE * 500, "   "):
            response = client.post(URL, json={"question": question})
            assert response.status_code == 422 and "300" in response.text
            assert PRIVATE not in response.text + caplog.text
        api.answer.assert_not_awaited()
        assert client.post(URL, json={"question": "问" * 300}).status_code == 200
        assert (tmp_path / "runtime" / "traces.sqlite3").is_file()
        assert (tmp_path / "runtime" / "demo-quota.sqlite3").is_file()
    with demo() as client:
        response = client.post(URL, json={"question": PRIVATE})
        assert response.status_code == 429 and response.json()["reason_code"] == "demo_limit"
        assert PRIVATE not in response.text + caplog.text
        assert client.app.state.limits.active == 0
        api.answer.assert_awaited_once()


def test_public_rate_limits_and_default_quota(demo):
    with demo() as client:
        assert client.app.state.quota.limit == 100
        limits = client.app.state.limits
        assert limits.acquire() and limits.acquire() and not limits.acquire()
        limits.active = 0
        for _ in range(8):
            assert client.post(URL, json={"question": PRIVATE}).status_code == 200
        response = client.post(URL, json={"question": PRIVATE})
        assert response.status_code == 429 and response.json()["reason_code"] == "rate_limited"
        assert api.answer.await_count == 8


def test_reservation_is_atomic_across_connections(tmp_path):
    path = tmp_path / "quota.sqlite3"
    with ThreadPoolExecutor(max_workers=6) as workers:
        assert sum(workers.map(lambda _: DemoQuota(path, 4).reserve(), range(20))) == 4


def test_upstream_error_still_consumes_quota(demo, monkeypatch, caplog):
    monkeypatch.setenv("EDUDESK_MAX_ASKS", "1")
    api.answer.side_effect = ModelError(PRIVATE)
    with demo() as client:
        response = client.post(URL, json={"question": PRIVATE})
        assert response.status_code == 503 and PRIVATE not in response.text + caplog.text
        assert client.post(URL, json={"question": PRIVATE}).status_code == 429
        api.answer.assert_awaited_once()


def test_storage_failure_never_bypasses_quota(demo, tmp_path, caplog):
    (tmp_path / "runtime").write_text(PRIVATE)
    with demo() as client:
        assert client.get("/readyz").status_code == 503
        response = client.post(URL, json={"question": PRIVATE})
        assert response.status_code == 503 and PRIVATE not in response.text + caplog.text
        assert client.app.state.limits.active == 0
        api.answer.assert_not_awaited()


@pytest.mark.parametrize("limit", ["0", "-1", str(2**63), PRIVATE])
def test_disabled_or_invalid_quota(demo, monkeypatch, caplog, limit):
    monkeypatch.setenv("EDUDESK_MAX_ASKS", limit)
    with demo() as client:
        response = client.post(URL, json={"question": PRIVATE})
        assert response.status_code == 429 and PRIVATE not in response.text + caplog.text
        api.answer.assert_not_awaited()


def test_local_mode_unaffected(demo, tmp_path, monkeypatch):
    monkeypatch.delenv("EDUDESK_PUBLIC")
    monkeypatch.setenv("EDUDESK_MAX_ASKS", "0")
    with demo() as client:
        assert client.get("/docs").status_code == 200
        assert client.post(URL, json={"question": "问" * 1000}).status_code == 200
        assert not (tmp_path / "runtime" / "demo-quota.sqlite3").exists()
