"""问答 HTTP 边界。失败时不把上游原始消息、模型草稿或旧话术交给前端。"""

import asyncio
import logging
import re
import sqlite3
from collections import deque
from time import monotonic, perf_counter

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from .models import ModelError
from .rag.pipeline import PROMPTS, answer, elapsed
from .schemas import Ask, Diagnostics, Reply
from .traces import Trace

router = APIRouter()
logger = logging.getLogger(__name__)
PUBLIC_QUESTION_LIMIT = 300


class Limits:
    """单进程演示用，限制全局并发与滚动一分钟内的请求总数。"""

    def __init__(self, concurrency: int = 4, per_minute: int = 30):
        self.concurrency = concurrency
        self.per_minute = per_minute
        self.starts = deque()
        self.active = 0

    def acquire(self) -> bool:
        now = monotonic()
        while self.starts and self.starts[0] <= now - 60:
            self.starts.popleft()
        if self.active >= self.concurrency or len(self.starts) >= self.per_minute:
            return False
        self.starts.append(now)
        self.active += 1
        return True


async def invalid_request(request: Request, exc: Exception) -> JSONResponse:
    # 禁用默认的校验错误输入回显。
    limit = PUBLIC_QUESTION_LIMIT if request.app.state.quota else 1000
    return JSONResponse(status_code=422, content={"detail": f"请提交 1 到 {limit} 个字符的问题。"})


def _error(reason: str) -> tuple[int, str, str]:
    if reason == "too_many_targets":
        return 422, reason, "问题较多，请分次提问。"
    if reason == "rate_limited":
        return 429, reason, "提问较频繁，请稍后再试。"
    if reason == "demo_limit":
        return 429, reason, "本次演示可用提问次数已用完，请联系演示负责人。"
    if reason == "budget_exhausted":
        return 503, reason, "本次查询超出处理上限，请将问题拆开后重试。"
    if reason == "timeout":
        return 504, reason, "查询超时，请重试。"
    if reason.startswith(("invalid_", "incomplete_", "embedding_")):
        return 502, "invalid_response", "本次回答未能通过校验，请重试。"
    return 503, "unavailable", "问答服务暂时不可用，请稍后再试。"


@router.post("/api/v1/ask", response_model=Reply)
async def ask(body: Ask, request: Request, response: Response) -> Reply:
    start = perf_counter()
    state = request.app.state
    if state.quota and len(body.question) > PUBLIC_QUESTION_LIMIT:
        raise HTTPException(422, f"请提交 1 到 {PUBLIC_QUESTION_LIMIT} 个字符的问题。")
    snapshot = state.snapshot
    settings = state.settings
    trace = Trace(
        snapshot.manifest.kb_version if snapshot else None,
        settings.llm_model if settings else "",
        settings.embedding_model if settings else "",
        PROMPTS[state.variant],
    )
    stats = Diagnostics(variant=state.variant)
    failure = None
    try:
        if not snapshot or not state.client:
            raise ModelError("not_ready")
        if not state.limits.acquire():
            raise ModelError("rate_limited")
        try:
            # 存储异常由下方异常边界统一转为 503，不能跳过计数调用模型。
            if state.quota and not await asyncio.to_thread(state.quota.reserve):
                raise ModelError("demo_limit")
            async with asyncio.timeout(30):
                reply = await answer(
                    body.question, snapshot, state.client, trace, stats, variant=state.variant
                )
        finally:
            state.limits.active -= 1
    except TimeoutError:
        failure = "timeout"
    except ModelError as error:
        category = str(error)
        if error.schema_issue:
            trace.stage("schema", 0, issue=error.schema_issue)
        failure = (
            category
            if re.fullmatch(
                r"(?:timeout|budget_exhausted|connection_error|access_denied|free_quota_exhausted|not_ready|rate_limited|demo_limit|"
                r"upstream_http_\d{3}|too_many_targets|invalid_(?:reference|generation|target|review|response|embedding)|"
                r"incomplete_(?:generation|targets)|embedding_(?:index|shape)_mismatch)",
                category,
            )
            else "model_error"
        )
    except Exception as error:
        # 例如快照失配或本地验证器异常。只记录异常类型，绝不暴露原始输入。
        logger.error("请求 %s 执行失败 %s", trace.request_id, type(error).__name__)
        failure = "internal_error"

    if failure is not None:
        if stats.retrieval_rounds == 2:
            stats.supplement_stop = "error"
        response.status_code, code, message = _error(failure)
        trace.stage(
            "error",
            elapsed(start),
            category=failure,
            embedding_calls=stats.embedding_calls,
            generation_calls=stats.generation_calls,
        )
        reply = Reply(
            request_id=trace.request_id,
            kb_version=trace.kb_version,
            status="error",
            reason_code=code,
            message=message,
            diagnostics=stats,
        )

    reply.diagnostics.elapsed_ms = elapsed(start)
    # 避免公开端点被重复请求刷满诊断库。
    if state.quota and failure in {"rate_limited", "demo_limit", "not_ready"}:
        return reply
    try:
        await asyncio.to_thread(
            trace.save,
            state.trace_path,
            reply.status,
            reply.reason_code,
            reply.diagnostics.elapsed_ms,
        )
    except (sqlite3.Error, OSError):
        logger.warning("请求 %s 的诊断写入失败", trace.request_id)
    return reply
