"""百炼 API 边界。使用显式配置，业务层只接收校验过的数据和用量。"""

from collections.abc import Awaitable
from dataclasses import dataclass, field
from time import perf_counter

import httpx2
import numpy as np
from numpy.typing import NDArray
from openai import APIConnectionError, APIError, APIStatusError, APITimeoutError, AsyncOpenAI
from pydantic import BaseModel, ValidationError

from .config import Settings


class ModelError(Exception):
    """对外只提供稳定的错误分类，不转发上游响应或密钥。"""

    schema_issue: str | None = None


def _invalid_generation(error: ValidationError) -> ModelError:
    # Pydantic 的 loc 可能含模型输出的任意字段名。只记录固定字段以及错误种类。
    issue = error.errors(include_input=False, include_context=False, include_url=False)[0]
    known = {
        "choices",
        "kind",
        "target",
        "gap",
        "text",
        "refs",
        "claims",
        "topic",
        "guide_refs",
        "lookup",
        "anchors",
        "terms",
        "calculation",
        "rule",
        "ref",
        "subject",
        "current",
        "increase",
        "conditions",
        "depends_on",
    }
    path = [key for key in issue["loc"] if key in known]
    result = ModelError("invalid_generation")
    result.schema_issue = ".".join(path + [issue["type"]])
    return result


@dataclass(frozen=True)
class ModelResult[T]:
    data: T = field(repr=False)
    elapsed_ms: int
    input_tokens: int | None
    output_tokens: int | None = None


async def _request[T](call: Awaitable[T]) -> T:
    try:
        return await call
    except APITimeoutError:
        raise ModelError("timeout") from None
    except APIConnectionError:
        raise ModelError("connection_error") from None
    except APIStatusError as exc:
        if exc.code in ("AccessDenied", "access_denied"):
            raise ModelError("access_denied") from None
        if exc.code == "AllocationQuota.FreeTierOnly":
            raise ModelError("free_quota_exhausted") from None
        raise ModelError(f"upstream_http_{exc.status_code}") from None
    except (APIError, ValueError, TypeError, AttributeError, LookupError):
        raise ModelError("invalid_response") from None


def _tokens(response: object, name: str) -> int | None:
    """只记录上游返回的有效计数。缺失或异常值既不当作零，也不原样写日志。"""
    value = getattr(getattr(response, "usage", None), name, None)
    return value if type(value) is int and value >= 0 else None


class ModelClient:
    def __init__(self, settings: Settings, *, transport: httpx2.AsyncBaseTransport | None = None):
        self.settings = settings
        self._sdk = AsyncOpenAI(
            api_key=settings.dashscope_api_key.get_secret_value(),
            base_url=settings.llm_base_url,
            max_retries=0,
            timeout=20.0,
            http_client=httpx2.AsyncClient(transport=transport, follow_redirects=False),
        )

    async def close(self) -> None:
        await self._sdk.close()

    async def embed(self, texts: list[str]) -> ModelResult[NDArray[np.float32]]:
        """按输入顺序返回行归一化矩阵，适用于知识片段和查询。"""
        if not texts or any(not text.strip() for text in texts):
            raise ValueError("需要非空文本")
        dimensions = self.settings.embedding_dimensions
        start = perf_counter()
        response = await _request(
            self._sdk.embeddings.create(
                input=texts,
                model=self.settings.embedding_model,
                dimensions=dimensions,
                encoding_format="float",
            )
        )
        elapsed = round((perf_counter() - start) * 1000)
        try:
            rows = sorted(response.data, key=lambda row: row.index)
            if [row.index for row in rows] != list(range(len(texts))):
                raise ModelError("embedding_index_mismatch")
            matrix = np.asarray([row.embedding for row in rows], dtype=np.float64)
        except (AttributeError, TypeError, ValueError, OverflowError):
            raise ModelError("invalid_embedding") from None
        if matrix.shape != (len(texts), dimensions):
            raise ModelError("embedding_shape_mismatch")
        if not np.isfinite(matrix).all():
            raise ModelError("invalid_embedding")
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or (norms == 0).any():
            raise ModelError("invalid_embedding")
        vectors = (matrix / norms).astype(np.float32)
        # 向量请求不生成文本，部分兼容端点只报告 total_tokens。
        tokens = _tokens(response, "total_tokens")
        if tokens is None:
            tokens = _tokens(response, "prompt_tokens")
        return ModelResult(vectors, elapsed, tokens)

    async def generate_json[T: BaseModel](
        self, instruction: str, question: str, schema: type[T], *, max_tokens: int = 512
    ) -> ModelResult[T]:
        start = perf_counter()
        response = await _request(
            self._sdk.chat.completions.create(
                model=self.settings.llm_model,
                messages=[
                    {"role": "system", "content": instruction + "\n只返回 JSON 对象。"},
                    {"role": "user", "content": question},
                ],
                response_format={"type": "json_object"},
                extra_body={"enable_thinking": False},
                temperature=0,
                max_tokens=max_tokens,
            )
        )
        elapsed = round((perf_counter() - start) * 1000)
        try:
            if not isinstance(response.choices, list) or not response.choices:
                raise ModelError("invalid_generation")
            choice = response.choices[0]
            if choice.finish_reason != "stop" or not choice.message.content:
                raise ModelError("incomplete_generation")
            data = schema.model_validate_json(choice.message.content, strict=True)
        except ValidationError as error:
            raise _invalid_generation(error) from None
        except (AttributeError, TypeError):
            raise ModelError("invalid_generation") from None
        return ModelResult(
            data,
            elapsed,
            _tokens(response, "prompt_tokens"),
            _tokens(response, "completion_tokens"),
        )
