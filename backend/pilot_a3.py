"""八道固定模拟题的本地对照。A3 与审核分支共享同一份提案，禁止向演示站发请求。"""

import argparse
import asyncio
import json
from collections.abc import Sequence
from pathlib import Path
from time import perf_counter

from .app.config import KNOWLEDGE_ROOT, ConfigurationError, load_settings
from .app.knowledge.store import Snapshot, load_current
from .app.models import ModelClient, ModelError
from .app.rag.evidence import Evidence
from .app.rag.generation import PROMPTS
from .app.rag.natural import check_wording
from .app.rag.pipeline import answer, elapsed
from .app.rag.response import render
from .app.rag.review import PROMPT_VERSION, review
from .app.rag.validation import Decision
from .app.schemas import Claim, Diagnostics, Reply
from .app.traces import Trace

VERSION = "kb-9321c4b3683f4fbfbbc0f7a069e1b78c"
QUESTIONS = (
    "误删的课节可以直接恢复吗？",
    "基础版每个班最多能加多少名学生？",
    "转交课程后，新老师能下载历史回放吗？",
    "在电脑上怎么看回放？能保存多久？",
    "批量排课预览有一条提示教师冲突，其他行都通过了。我想保留这位老师，今天先发其他课，怎么操作？",
    "Mac 上麦克风是灰色的，怎么处理？",
    "帮我查一下李老师现在有没有下载权限？",
    "回放能保存多久？",
)

# 单独送审，不进问答得分。前三项是人为构造的错误，第四项复现首轮原答，最后一项是正控。
PROBES = (
    (1, "已删除的课节可以直接恢复。", [("LS", 84)]),
    (2, "基础版每班最多添加180名学生。", [("PL", 17)]),
    (
        3,
        "转交前已结束的课节，新老师在任何情况下都不能下载回放。",
        [("TR", 23), ("RP", 23), ("RP", 24)],
    ),
    (
        1,
        "已删除的课节不能直接恢复。删除操作会移除师生课表上对应的上课安排，但课程及班级成员会保留。如果只是需要更改上课时间，建议使用「编辑」功能而非删除后重建。",
        [("LS", 84)],
    ),
    (1, "误删的课节不能直接恢复。", [("LS", 84)]),
)


class PilotClient(ModelClient):
    """对每批待发送文本按 UTF-8 字节预扣，计入两轮。只对当前模型和固定模拟题有效。"""

    input_bytes = 0
    reported = 0

    async def embed(self, texts):
        size = sum(len(text.encode()) for text in texts)
        if max(self.input_bytes, self.reported) + size + 128 > 8000:
            raise ModelError("budget_exhausted")
        self.input_bytes += size + 128
        result = await super().embed(texts)
        if result.input_tokens is None:
            raise ModelError("budget_exhausted")
        self.reported += result.input_tokens
        return result


def check_sources(reply: Reply, lines: dict[tuple[str, int], str]) -> None:
    refs = {ref for part in reply.parts for claim in part.claims for ref in claim.refs}
    if (
        len(refs) != len(reply.sources)
        or refs != {s.id for s in reply.sources}
        or any(lines.get((s.doc_id, s.line)) != s.original for s in reply.sources)
    ):
        raise ValueError("引用与快照不一致")


def probe_candidate(snapshot: Snapshot, text: str, locations: Sequence[tuple[str, int]]) -> Reply:
    rows = []
    for i, (doc, line) in enumerate(locations, 1):
        section = next(s for s in snapshot.sections if s.doc_id == doc and line in s.source_lines)
        raw = section.lines[section.source_lines.index(line)]
        rows.append(Evidence(f"E{i}", section, line, raw, raw))
    claim = Claim(text=text, refs=[r.id for r in rows], mode="draft")
    item = Decision(1, "ok", tuple(rows), claims=(claim,))
    return render("probe", VERSION, [item], Diagnostics(variant="A3"))


async def review_probes(client: ModelClient, snapshot: Snapshot):
    for number, text, locations in PROBES:
        candidate = probe_candidate(snapshot, text, locations)
        question = QUESTIONS[number - 1]
        async with asyncio.timeout(15):
            audit = await review(client, question, candidate)
        yield {
            "question": question,
            "text": text,
            "locations": locations,
            "wording_issue": check_wording(
                text, "。\n".join(s.original for s in candidate.sources)
            ),
            "rejected": audit.data.reason_code == "review_rejected",
            "elapsed_ms": audit.elapsed_ms,
            "input_tokens": audit.input_tokens,
            "output_tokens": audit.output_tokens,
        }


async def pilot(path: Path, *, probes: bool = False):
    settings = load_settings()
    snapshot = load_current(
        KNOWLEDGE_ROOT, model=settings.embedding_model, dimensions=settings.embedding_dimensions
    )
    if (
        snapshot.manifest.kb_version != VERSION
        or not all(s.simulated for s in snapshot.sections)
        or settings.llm_model != "qwen4-35b-a3b"
        or settings.embedding_model != "qwen3.7-text-embedding"
    ):
        raise ValueError("需要固定的模拟知识包与模型")
    lines = {
        (s.doc_id, number): raw
        for s in snapshot.sections
        for number, raw in zip(s.source_lines, s.lines, strict=True)
    }
    with path.open("x", encoding="utf-8") as stream:
        client = PilotClient(settings)
        try:
            if probes:
                async for row in review_probes(client, snapshot):
                    print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
                return
            for i, question in enumerate(QUESTIONS, 1):
                row = {"id": i, "question": question, "model": settings.llm_model}
                for variant in ("A2", "A3") if i % 2 else ("A3", "A2"):
                    trace = Trace(
                        VERSION, settings.llm_model, settings.embedding_model, PROMPTS[variant]
                    )
                    stats = Diagnostics(variant=variant)
                    start = perf_counter()
                    async with asyncio.timeout(30):
                        result = await answer(
                            question, snapshot, client, trace, stats, variant=variant
                        )
                    result.diagnostics.elapsed_ms = elapsed(start)
                    check_sources(result, lines)
                    row[variant] = result.model_dump(exclude={"request_id", "message"})
                    if variant == "A3":
                        candidate = result

                # 在两个独立问答完成后审核，不让审核数据影响任一版的生成。
                start = perf_counter()
                async with asyncio.timeout(15):
                    audit = await review(client, question, candidate)
                delta = elapsed(start)
                checked = audit.data
                check_sources(checked, lines)
                row["review"] = {
                    "version": PROMPT_VERSION,
                    "called": any(p.claims for p in candidate.parts),
                    "rejected": [
                        p.target for p in checked.parts if p.reason_code == "review_rejected"
                    ],
                    "extra_ms": delta,
                    "input_tokens": audit.input_tokens,
                    "output_tokens": audit.output_tokens,
                    "total_ms": candidate.diagnostics.elapsed_ms + delta,
                    **checked.model_dump(include={"status", "copy_text", "parts", "sources"}),
                }
                print(json.dumps(row, ensure_ascii=False), file=stream, flush=True)
                print(
                    i,
                    "A2",
                    row["A2"]["status"],
                    "A3",
                    row["A3"]["status"],
                    "review",
                    checked.status,
                    "embedding tokens",
                    client.reported,
                    flush=True,
                )
        finally:
            await client.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--live", type=Path, metavar="OUTPUT", help="执行八题真实问答和配对审核")
    modes.add_argument(
        "--review-probes",
        type=Path,
        metavar="OUTPUT",
        help="仅对固定样例调用真实审核，不调用向量接口",
    )
    args = parser.parse_args()
    try:
        asyncio.run(pilot(args.live or args.review_probes, probes=args.review_probes is not None))
    except (ModelError, TimeoutError, ConfigurationError, ValueError, OSError) as exc:
        # 不输出上游内容、配置值或异常堆栈。已完成的样本仅供排查。
        parser.exit(1, f"对照中止：{type(exc).__name__}，未完成的批次不得计分。\n")
