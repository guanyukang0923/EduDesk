"""在 SDK 的 HTTP 边界模拟服务端，测试不需要真实密钥或网络。"""

import json
import logging
import sys
from contextlib import asynccontextmanager
from pathlib import Path

import httpx2
import numpy as np
import pytest

from backend.app.config import Settings
from backend.app.models import ModelClient, ModelError
from backend.check_models import PASSAGES, ProbeAnswer, check_chat, check_embedding, main

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend():
    return "asyncio"


def test_cli_requires_explicit_live_target(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["backend.check_models"])
    monkeypatch.setattr("backend.check_models.load_settings", lambda: pytest.fail("未授权调用"))
    with pytest.raises(SystemExit) as exit_info:
        main()
    assert exit_info.value.code == 2


def test_probe_passages_are_exact_lines_from_their_sections():
    articles = Path(__file__).resolve().parents[2] / "knowledge" / "articles"
    for section_id, filename in {"TR-01": "transfer.md", "RP-01": "replay.md"}.items():
        document = (articles / filename).read_text(encoding="utf-8")
        section = document.split("## " + section_id + " ", 1)[1].split("\n## ", 1)[0]
        assert PASSAGES[section_id] in section.splitlines()[1:]


@asynccontextmanager
async def mock_client(handler):
    settings = Settings(
        dashscope_api_key="fake-test-credential",
        llm_model="test-chat",
        llm_base_url="https://example.invalid/v1",
        embedding_model="test-vector",
        embedding_dimensions=2,
    )
    client = ModelClient(settings, transport=httpx2.MockTransport(handler))
    try:
        yield client
    finally:
        await client.close()


def vectors(*pairs):
    return httpx2.Response(
        200,
        json={
            "data": [{"index": idx, "embedding": row} for idx, row in pairs],
            "usage": {"prompt_tokens": 17, "total_tokens": 17},
        },
    )


def completion(content, *, finish="stop", usage=None):
    return httpx2.Response(
        200,
        json={
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish,
                    "message": {"role": "assistant", "content": content},
                }
            ],
            "usage": usage,
        },
    )


async def test_embedding_accepts_total_tokens_only():
    async with mock_client(
        lambda _: httpx2.Response(
            200, json={"data": [{"index": 0, "embedding": [0, 1]}], "usage": {"total_tokens": 41}}
        )
    ) as client:
        assert (await client.embed(["片段"])).input_tokens == 41


async def test_embedding_validates_request_and_restores_order():
    seen = []

    def respond(request):
        seen.append((request.url.path, json.loads(request.content)))
        return vectors((1, [0, 6]), (0, [3, 4]))

    async with mock_client(respond) as client:
        result = await client.embed(["片段", "问题"])
    assert seen == [
        (
            "/v1/embeddings",
            {
                "model": "test-vector",
                "dimensions": 2,
                "encoding_format": "float",
                "input": ["片段", "问题"],
            },
        )
    ]
    np.testing.assert_allclose(result.data, [[0.6, 0.8], [0, 1]])
    assert result.data.dtype == np.float32
    assert result.input_tokens == 17 and result.output_tokens is None


@pytest.mark.parametrize(
    "rows",
    [
        [(0, [1, 1])],  # 缺少第二行
        [(0, [1, 1]), (0, [2, 1])],
        [(0, [1, 1]), (2, [2, 1])],
        [(0, [1]), (1, [2])],
        [(0, [0, 0]), (1, [1, 1])],
        [(0, [1, "NaN"]), (1, [1, 1])],
    ],
)
async def test_invalid_embeddings_never_enter_the_index(rows):
    async with mock_client(lambda request: vectors(*rows)) as client:
        with pytest.raises(ModelError):
            await client.embed(["第一段", "第二段"])


async def test_chat_request_and_unknown_usage():
    seen = []
    body = {"status": "unknown", "answer": "不知道", "sources": []}

    def respond(request):
        seen.append((request.url.path, json.loads(request.content)))
        return completion(
            json.dumps(body), usage={"prompt_tokens": "private-response", "completion_tokens": -1}
        )

    async with mock_client(respond) as client:
        result = await client.generate_json("依据原文", "保存多久？", ProbeAnswer, max_tokens=160)
    [(path, payload)] = seen
    assert path == "/v1/chat/completions"
    assert payload["response_format"] == {"type": "json_object"}
    assert payload["enable_thinking"] is False
    assert payload["max_tokens"] == 160
    assert result.data.model_dump() == body
    assert result.input_tokens is result.output_tokens is None
    assert "private-response" not in repr(result)


@pytest.mark.parametrize(
    "response",
    [
        completion("not json"),
        completion('{"status":"answered","answer":"x","sources":[]}', finish="length"),
        completion('{"status":"unknown"}'),
        completion('{"status":"unknown","answer":"x","sources":[42]}'),
        completion(""),
        httpx2.Response(200, json={"choices": {}}),
    ],
)
async def test_malformed_or_truncated_generation_is_not_a_refusal(response):
    async with mock_client(lambda request: response) as client:
        with pytest.raises(ModelError):
            await client.generate_json("资料", "问题", ProbeAnswer)


@pytest.mark.parametrize(
    ("status", "code", "expected"),
    [
        (400, "AccessDenied", "access_denied"),
        (401, "InvalidApiKey", "upstream_http_401"),
        (403, "AllocationQuota.FreeTierOnly", "free_quota_exhausted"),
        (429, "RateLimit", "upstream_http_429"),
        (503, "Unavailable", "upstream_http_503"),
        (None, None, "timeout"),
    ],
)
async def test_failure_sanitized_no_implicit_retries(status, code, expected, caplog):
    caplog.set_level(logging.DEBUG)
    calls = 0

    def respond(request):
        nonlocal calls
        calls += 1
        if status is None:
            raise httpx2.ReadTimeout("private-response", request=request)
        return httpx2.Response(
            status, json={"error": {"code": code, "message": "private-response"}}
        )

    async with mock_client(respond) as client:
        with pytest.raises(ModelError) as error:
            await client.embed(["private-query"])
    assert calls == 1
    assert str(error.value) == expected
    for term in ("private-response", "private-query", "fake-test-credential"):
        assert term not in caplog.text


async def test_probes_require_correct_sources_and_ranking():
    def wrong(request):
        if request.url.path.endswith("/embeddings"):
            return vectors((0, [1, 0]), (1, [0, 1]), (2, [1, 0]))
        return completion('{"status":"answered","answer":"更多 下载到本地","sources":["TR-01"]}')

    async with mock_client(wrong) as client:
        with pytest.raises(ModelError, match="unexpected_ranking"):
            await check_embedding(client)
        with pytest.raises(ModelError, match="unexpected_answered_result"):
            await check_chat(client)


@pytest.mark.parametrize(
    "bad_refusal",
    [
        {"status": "unknown", "answer": "不知道", "sources": ["RP-01"]},
        {"status": "unknown", "answer": "可以保存 30 天", "sources": []},
    ],
)
async def test_chat_probe_rejects_misleading_refusals(bad_refusal):
    replies = iter(
        [
            {"status": "answered", "answer": "更多 → 下载到本地", "sources": ["RP-01"]},
            bad_refusal,
        ]
    )
    async with mock_client(lambda request: completion(json.dumps(next(replies)))) as client:
        with pytest.raises(ModelError, match="unexpected_unknown_result"):
            await check_chat(client)
