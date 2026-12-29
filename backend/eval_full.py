"""在本地运行冻结的 30 题。仅 --live 允许模型调用，业务链路只接收问句。"""

import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter

from .app.config import KNOWLEDGE_ROOT, ConfigurationError, load_settings
from .app.knowledge.store import Snapshot, load_current
from .app.models import ModelClient, ModelError
from .app.rag.generation import PROMPTS
from .app.rag.pipeline import answer, elapsed
from .app.rag.review import PROMPT_VERSION, review, selective_targets
from .app.schemas import Diagnostics, Reply, Variant
from .app.traces import Trace
from .check_probe import CASES_SHA256, load_suite
from .pilot_a3 import VERSION, check_sources

MODEL = "qwen4-35b-a3b"
EMBEDDING = "qwen3.7-text-embedding"
OUTPUT = {"status", "reason_code", "copy_text", "parts", "sources"}
# 模型契约错误按该次失败计分，不重抽。服务中断和用量异常不得伪装成拒答。
INVALID = {
    "invalid_generation",
    "incomplete_generation",
    "invalid_target",
    "incomplete_targets",
    "invalid_reference",
    "invalid_review",
}


class EvaluationClient(ModelClient):
    """固定短模拟数据，预留 UTF-8 字节和消息开销，串行以实际用量结算。"""

    used = 0
    limit = 18_000  # 低于项目估价的两万 Token 上限

    async def embed(self, texts: list[str]):
        reserve = sum(len(t.encode()) + 128 for t in texts)
        if self.used + reserve > self.limit:
            raise ModelError("budget_exhausted")
        self.used += reserve
        result = await super().embed(texts)
        if result.input_tokens is None or result.input_tokens > reserve:
            raise ModelError("unknown_usage")
        self.used += result.input_tokens - reserve
        return result


def _error(stats: Diagnostics, code: str) -> Reply:
    return Reply(
        request_id="error", kb_version=VERSION, status="error", reason_code=code, diagnostics=stats
    )


async def generate(client: ModelClient, kb: Snapshot, question: str, variant: Variant) -> Reply:
    stats = Diagnostics(variant=variant)
    trace = Trace(VERSION, MODEL, EMBEDDING, PROMPTS[variant])
    start = perf_counter()
    try:
        async with asyncio.timeout(30):
            response = await answer(question, kb, client, trace, stats, variant=variant)
    except ModelError as exc:
        if str(exc) not in INVALID:
            raise
        if str(exc) in {"invalid_generation", "incomplete_generation"}:
            # 校验在用量返回前失败，不能把首轮已知用量当成两轮的总用量。
            stats.input_tokens = stats.output_tokens = None
        response = _error(stats, str(exc))
    response.diagnostics.elapsed_ms = elapsed(start)
    return response


async def audit(client: ModelClient, question: str, candidate: Reply, targets: set[int]) -> dict:
    if not targets:
        return dict(targets=[], rejected=[], ms=0, input_tokens=0, output_tokens=0)
    start = perf_counter()
    try:
        async with asyncio.timeout(15):
            result = await review(client, question, candidate, targets=targets)
        checked = result.data
        incoming, outgoing = result.input_tokens, result.output_tokens
    except ModelError as exc:
        if str(exc) not in INVALID:
            raise
        checked = _error(candidate.diagnostics, str(exc))
        incoming, outgoing = None, None
    recorded = {
        "targets": sorted(targets),
        "rejected": [p.target for p in checked.parts if p.reason_code == "review_rejected"],
        "ms": elapsed(start),
        "input_tokens": incoming,
        "output_tokens": outgoing,
    }
    if recorded["rejected"] or checked.status == "error":
        recorded["changed"] = checked.model_dump(include=OUTPUT)
    elif checked != candidate:
        raise ValueError("未否决时不应改动")
    return recorded


async def paired_reviews(client: ModelClient, question: str, candidate: Reply) -> dict:
    selected = selective_targets(candidate)
    all_targets = {p.target for p in candidate.parts if p.claims}
    limited = await audit(client, question, candidate, selected)
    # 目标相同则输入逐字相同，两种部署策略记各自成本，实际只发一次。
    exhaustive = (
        limited
        if selected == all_targets
        else await audit(client, question, candidate, all_targets)
    )
    return {"selective": limited, "full": exhaustive}


async def run(path: Path):
    version, cases = load_suite()
    settings = load_settings()
    kb = load_current(
        KNOWLEDGE_ROOT, model=settings.embedding_model, dimensions=settings.embedding_dimensions
    )
    if (
        version != VERSION
        or kb.manifest.kb_version != version
        or not kb.sections
        or not all(s.simulated for s in kb.sections)
        or settings.llm_model != MODEL
        or settings.embedding_model != EMBEDDING
    ):
        raise ValueError("需要固定的模型、题集和模拟知识包")
    lines = {
        (s.doc_id, n): raw
        for s in kb.sections
        for n, raw in zip(s.source_lines, s.lines, strict=True)
    }
    with path.open("x", encoding="utf-8") as stream:
        client = EvaluationClient(settings)
        try:
            for i, case in enumerate(cases, 1):
                row = {
                    "id": case.id,
                    "cases_sha256": CASES_SHA256,
                    "kb_version": version,
                    "model": MODEL,
                    "embedding_model": EMBEDDING,
                    "review_version": PROMPT_VERSION,
                }
                for variant in ("A2", "A3") if i % 2 else ("A3", "A2"):
                    response = await generate(client, kb, case.question, variant)
                    check_sources(response, lines)
                    if variant == "A3":
                        candidate = response
                    row[variant] = response.model_dump(include=OUTPUT | {"diagnostics"})
                checks = await paired_reviews(client, case.question, candidate)
                for item in checks.values():
                    if "changed" in item:
                        check_sources(
                            Reply.model_validate({**candidate.model_dump(), **item["changed"]}),
                            lines,
                        )
                row.update(checks)
                print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
                print(
                    case.id,
                    row["A2"]["status"],
                    row["A3"]["status"],
                    "selective/full",
                    *(len(a["targets"]) for a in checks.values()),
                    "embedding",
                    client.used,
                    flush=True,
                )
        finally:
            await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--live", type=Path, required=True, metavar="OUTPUT")
    try:
        asyncio.run(run(parser.parse_args().live))
    except (ModelError, ConfigurationError, ValueError, OSError) as exc:
        # SDK 及配置异常可能带有上游响应，不打印原始异常。
        parser.exit(1, f"本次评测中断（{type(exc).__name__}），不能按完整结果计分。\n")
