"""本地模拟诊断。默认只校验题集，--live 需指定整批向量 Token 和模型请求上限。"""

import argparse
import asyncio
import hashlib
import json
import re
from time import perf_counter

from .app.config import KNOWLEDGE_ROOT, Settings, load_settings
from .app.knowledge.store import Snapshot, load_current
from .app.models import ModelError
from .app.rag.generation import PROMPTS
from .app.rag.pipeline import answer, elapsed
from .app.rag.questions import redact
from .app.schemas import Diagnostics, Variant
from .app.traces import Trace
from .check_probe import CASES_SHA256, Case, load_suite
from .eval_full import EMBEDDING, INVALID, MODEL, OUTPUT, EvaluationClient
from .export_space import ROOT, SECRET
from .pilot_a3 import VERSION, check_sources

CONTROLS = ROOT / "evals/phase-6/a4/cases.jsonl"
CONTROL_SHA256 = "a4647ef5c312bcf20a2af43184eb2b4344c7de37e35ba0bb9e574cc892eddd8a"
IDS = ("H08", "H14", "H17", "C01", "C02", "C03", "C04")
RUNTIME = ROOT / "runtime"
STAGES = {
    "routing",
    "retrieval",
    "evidence",
    "generation",
    "diagnosis",
    "dependencies",
    "supplement",
    "followup_view",
    "validation",
    "result",
}


def load_cases(ids: list[str] | tuple[str, ...] = IDS) -> list[Case]:
    version, frozen = load_suite()
    raw = CONTROLS.read_bytes()
    if version != VERSION or hashlib.sha256(raw).hexdigest() != CONTROL_SHA256:
        raise ValueError("固定模拟题或版本不匹配")
    cases = [c for c in frozen if c.id in IDS]
    cases.extend(Case.model_validate_json(line, strict=True) for line in raw.splitlines())
    if (
        not ids
        or tuple(c.id for c in cases) != IDS
        or len(ids) != len(set(ids))
        or not set(ids) <= set(IDS)
    ):
        raise ValueError("需要固定的非重复题号")
    return [c for c in cases if c.id in ids]


class DiagnosticClient(EvaluationClient):
    """只在本地评测进程实例化。逐轮记录模型边界的业务数据，不访问 SDK 原始响应。"""

    def __init__(self, settings: Settings, embedding_tokens: int, max_calls: int):
        if not 0 < embedding_tokens <= self.limit or not 0 < max_calls <= len(IDS) * 8:
            raise ValueError("预算或调用次数越界")
        super().__init__(settings)
        self.limit = embedding_tokens
        self.max_calls = max_calls
        self.attempts = 0
        self.calls: list[dict] = []

    def _begin(self, kind: str, **fields) -> dict:
        if self.attempts >= self.max_calls:
            raise ModelError("request_limit")
        self.attempts += 1
        call = {"kind": kind, "seq": self.attempts, **fields}
        self.calls.append(call)
        return call

    async def embed(self, texts: list[str]):
        call = self._begin("embedding", queries=texts)
        result = await super().embed(texts)
        call.update(input_tokens=result.input_tokens, elapsed_ms=result.elapsed_ms)
        return result

    async def generate_json(self, instruction, question, schema, *, max_tokens=512):
        data = json.loads(question)
        call = self._begin(
            "generation",
            instruction=instruction,
            payload={k: data[k] for k in ("targets", "evidence")},
            max_tokens=max_tokens,
        )
        try:
            result = await super().generate_json(
                instruction, question, schema, max_tokens=max_tokens
            )
        except ModelError as exc:
            # models._invalid_generation 仅保留白名单字段路径及 Pydantic 错误类型。
            if str(exc) == "invalid_generation" and exc.schema_issue:
                call["schema_issue"] = exc.schema_issue
            raise
        # 只存契约验证通过的草稿，在管线的数字、引用、依赖检查及原文回退之前固定内容。
        call.update(
            draft=result.data.model_dump(mode="json", exclude_unset=True),
            input_tokens=result.input_tokens,
            output_tokens=result.output_tokens,
            elapsed_ms=result.elapsed_ms,
        )
        return result


def _redacted(value):
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {k: _redacted(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_redacted(item) for item in value]
    return value


# 未知错误只写固定代号，避免异常文本中带出用户输入、凭据或上游响应。
_ERRORS = INVALID | {
    "request_limit",
    "timeout",
    "budget_exhausted",
    "unknown_usage",
    "access_denied",
    "connection_error",
    "invalid_response",
    "free_quota_exhausted",
}


async def diagnose(
    case: Case, variant: Variant, kb: Snapshot, client: DiagnosticClient, lines: dict
) -> dict:
    stats = Diagnostics(variant=variant)
    trace = Trace(VERSION, MODEL, EMBEDDING, PROMPTS[variant])
    start = perf_counter()
    client.calls.clear()
    try:
        async with asyncio.timeout(30):
            response = await answer(case.question, kb, client, trace, stats, variant=variant)
        check_sources(response, lines)
        reply = response.model_dump(include=OUTPUT)
    except Exception as exc:
        code = "timeout" if isinstance(exc, TimeoutError) else "evaluation_error"
        if isinstance(exc, ModelError) and str(exc) in _ERRORS:
            code = str(exc)
        reply = {"status": "error", "reason_code": code}
        # 第二轮调用失败时，第一轮已知用量只能留在分次明细中。
        if client.calls and "input_tokens" not in client.calls[-1]:
            if client.calls[-1]["kind"] == "generation":
                stats.input_tokens = stats.output_tokens = None
            else:
                stats.embedding_tokens = None
    stats.elapsed_ms = elapsed(start)
    stages = [
        {"name": name, "elapsed_ms": ms, "details": json.loads(raw)}
        for name, ms, raw in trace._stages
        if name in STAGES
    ]
    return _redacted(
        {
            "id": case.id,
            "cases_sha256": CONTROL_SHA256 if case.id.startswith("C") else CASES_SHA256,
            "question": case.question,
            "variant": variant,
            "kb_version": VERSION,
            "model": MODEL,
            "embedding_model": EMBEDDING,
            "prompt_version": trace.prompt_version,
            "calls": client.calls,
            "stages": stages,
            "reply": reply,
            "diagnostics": stats.model_dump(),
            "budget": {
                "embedding_reserved_or_used": client.used,
                "embedding_limit": client.limit,
                "attempts": client.attempts,
                "max_calls": client.max_calls,
            },
        }
    )


def _serialize(row: dict, settings: Settings) -> str:
    raw = json.dumps(row, ensure_ascii=False, allow_nan=False)
    # 整条拒写比逐个字段猜测凭据所在位置更安全。
    if SECRET.search(raw.encode()) or settings.dashscope_api_key.get_secret_value() in raw:
        return json.dumps(
            {
                "id": row["id"],
                "variant": row["variant"],
                "reply": {"status": "error", "reason_code": "unsafe_record"},
            }
        )
    return raw


async def run(cases: list[Case], args: argparse.Namespace) -> int:
    if RUNTIME.is_symlink() or not re.fullmatch(r"[A-Za-z0-9_-]+\.jsonl", args.output):
        raise ValueError("请使用 runtime 下新的 JSONL 文件名")
    settings = load_settings()
    kb = load_current(
        KNOWLEDGE_ROOT, model=settings.embedding_model, dimensions=settings.embedding_dimensions
    )
    if (
        kb.manifest.kb_version != VERSION
        or not kb.sections
        or not all(s.simulated and "simulated" in s.model_fields_set for s in kb.sections)
        or settings.llm_model != MODEL
        or settings.embedding_model != EMBEDDING
    ):
        raise ValueError("需要固定模型和模拟知识包")
    lines = {
        (s.doc_id, n): raw
        for s in kb.sections
        for n, raw in zip(s.source_lines, s.lines, strict=True)
    }
    RUNTIME.mkdir(exist_ok=True)
    variants = ("A3", "A4") if args.variant == "both" else (args.variant,)
    with (RUNTIME / args.output).open("x", encoding="utf-8") as stream:
        client = DiagnosticClient(settings, args.embedding_tokens, args.max_calls)
        try:
            for case in cases:
                for variant in variants:
                    row = await diagnose(case, variant, kb, client, lines)
                    raw = _serialize(row, settings)
                    print(raw, file=stream, flush=True)
                    result = json.loads(raw)["reply"]
                    print(case.id, variant, result["status"], "embedding", client.used, flush=True)
                    if result["status"] == "error":
                        return 1
        finally:
            await client.close()
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--live", action="store_true", help="仅调用本地配置的真实接口，可能计费")
    parser.add_argument("--variant", choices=("A4", "A3", "both"), default="A4")
    parser.add_argument("--cases", nargs="+", choices=IDS, default=IDS)
    parser.add_argument("--embedding-tokens", type=int, help="整批向量输入 Token 预算，含补查")
    parser.add_argument("--max-calls", type=int, help="整批向量和生成的合计请求上限，含补查")
    parser.add_argument("--output", default="a4.jsonl", help="仅文件名，保存到 runtime，禁止覆盖")
    args = parser.parse_args(argv)
    if args.live and not (
        0 < (args.embedding_tokens or 0) <= EvaluationClient.limit
        and 0 < (args.max_calls or 0) <= len(IDS) * 8
    ):
        parser.error("--live 须设置 --embedding-tokens (1–18000) 和 --max-calls (1–56)")
    try:
        cases = load_cases(args.cases)
        if not args.live:
            print(f"本地模拟题校验通过，共 {len(cases)} 题。未加载凭据或发起请求。")
            return 0
        return asyncio.run(run(cases, args))
    except Exception:
        print("模拟诊断中止，请检查题集、模型、知识包和输出文件。")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
