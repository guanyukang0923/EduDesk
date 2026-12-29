"""配置与服务探针只用临时配置，不依赖本机密钥或模型服务。"""

import logging
import os
from pathlib import Path

import httpx2 as httpx
import pytest
from fastapi.testclient import TestClient

from backend.app.config import ConfigurationError, load_settings
from backend.app.knowledge.build import build
from backend.app.main import create_app

REQUIRED = {
    "DASHSCOPE_API_KEY": "test-only-secret",
    "LLM_MODEL": "test-model",
    "LLM_BASE_URL": "https://dashscope.aliyuncs.com/compatible-mode/v1",
}


@pytest.fixture(autouse=True)
def isolate_service(monkeypatch: pytest.MonkeyPatch) -> None:
    names = set(REQUIRED) | {"EMBEDDING_MODEL", "EMBEDDING_DIMENSIONS"}
    for name in tuple(os.environ):
        if name.upper() in names:
            monkeypatch.delenv(name)

    def forbid_http(*args, **kwargs):
        pytest.fail("配置和服务探针不应发起外部 HTTP 请求")

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", forbid_http)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", forbid_http)


def write_env(directory: Path, values: dict[str, str]) -> Path:
    path = directory / ".env"
    path.write_text("".join(f"{k}={v}\n" for k, v in values.items()), encoding="utf-8")
    return path


def test_environment_overrides_file_and_preserves_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    env_file = write_env(tmp_path, REQUIRED)
    monkeypatch.setenv("LLM_MODEL", "process-model")
    settings = load_settings(env_file=env_file)

    assert settings.llm_model == "process-model"
    secret = REQUIRED["DASHSCOPE_API_KEY"]
    assert settings.dashscope_api_key.get_secret_value() == secret
    assert secret not in repr(settings)
    assert settings.embedding_model == "qwen3.7-text-embedding"
    assert settings.embedding_dimensions == 1024


def test_ready_requires_a_knowledge_package(tmp_path: Path) -> None:
    with TestClient(
        create_app(env_file=write_env(tmp_path, REQUIRED), knowledge_root=tmp_path)
    ) as client:
        assert client.get("/healthz").status_code == 200
        assert client.get("/readyz").status_code == 503


@pytest.mark.anyio
async def test_ready_with_matching_package_and_no_network(tmp_path: Path, mock_embedder) -> None:
    mock_embedder.settings.embedding_model = "qwen3.7-text-embedding"
    mock_embedder.settings.embedding_dimensions = 1024
    await build(Path(__file__).resolve().parents[2] / "knowledge", tmp_path, mock_embedder)
    env_file = write_env(tmp_path, REQUIRED)
    with TestClient(create_app(env_file=env_file, knowledge_root=tmp_path)) as client:
        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}
        response = client.get("/readyz")
        assert response.status_code == 200
        assert response.json() == {"status": "ready"}
    wrong_file = write_env(tmp_path, {**REQUIRED, "EMBEDDING_DIMENSIONS": "512"})
    with TestClient(create_app(env_file=wrong_file, knowledge_root=tmp_path)) as client:
        assert client.get("/readyz").status_code == 503


@pytest.mark.parametrize("missing", list(REQUIRED))
def test_missing_setting_blocks_readiness_but_not_liveness(
    missing: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in REQUIRED.items():
        if name != missing:
            monkeypatch.setenv(name, value)

    with TestClient(create_app(env_file=None)) as client:
        health = client.get("/healthz")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}
        ready = client.get("/readyz")
        assert ready.status_code == 503
        assert ready.json() == {"status": "not_ready"}


def test_invalid_config_does_not_leak_values(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG)
    values = {**REQUIRED, "LLM_BASE_URL": "invalid-private-endpoint"}
    env_file = write_env(tmp_path, values)
    with pytest.raises(ConfigurationError) as error:
        load_settings(env_file=env_file)
    assert "llm_base_url" in str(error.value).lower()

    with TestClient(create_app(env_file=env_file)) as client:
        response = client.get("/readyz")
        assert response.status_code == 503
        assert response.json() == {"status": "not_ready"}

    for value in values.values():
        assert value not in str(error.value)
        assert value not in caplog.text


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("DASHSCOPE_API_KEY", " "),
        ("LLM_MODEL", "  "),
        ("LLM_BASE_URL", "http://example.invalid/v1"),
        ("LLM_BASE_URL", "https://user:secret@example.invalid/v1"),
        ("EMBEDDING_MODEL", ""),
        ("EMBEDDING_DIMENSIONS", "1023"),
    ],
)
def test_invalid_values_are_rejected(tmp_path: Path, key: str, value: str) -> None:
    with pytest.raises(ConfigurationError) as exc:
        load_settings(write_env(tmp_path, {**REQUIRED, key: value}))
    assert key.lower() in str(exc.value).lower()
