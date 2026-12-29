"""离线审核 A3 已组装的候选回复。单独计量，不修改候选与线上流程。"""

import json
from pathlib import Path

from pydantic import Field

from ..models import ModelClient, ModelError, ModelResult
from ..schemas import Contract, Reply
from .questions import redact, split_targets
from .response import reject_targets

PROMPT_VERSION = "review_v1"
_INSTRUCTION = (Path(__file__).parents[1] / "prompts" / f"{PROMPT_VERSION}.md").read_text("utf-8")


class Verdict(Contract):
    target: int = Field(ge=1, strict=True)
    supported: bool = Field(strict=True)


class Verdicts(Contract):
    verdicts: list[Verdict] = Field(min_length=1, max_length=32)


def selective_targets(candidate: Reply) -> set[int]:
    """仅由候选中的改写标记触发，命中后整项子问一起核验。"""
    return {p.target for p in candidate.parts if any(c.mode == "draft" for c in p.claims)}


def _payload(question: str, candidate: Reply, selected: set[int]) -> str:
    questions = split_targets(question)
    targets = []
    all_refs = set()
    refs = set()
    full = True
    for part in candidate.parts:
        if not part.claims:
            continue
        if part.target not in questions:
            raise ModelError("invalid_review")
        part_refs = {ref for claim in part.claims for ref in claim.refs}
        all_refs.update(part_refs)
        if part.target not in selected:
            full = False
            continue
        refs.update(part_refs)
        targets.append(
            {
                "target": part.target,
                "question": redact(questions[part.target]),
                "text": part.text,
                "claims": [{"text": c.text, "refs": c.refs} for c in part.claims],
            }
        )
    if {s.id for s in candidate.sources} != all_refs or len(all_refs) != len(candidate.sources):
        raise ModelError("invalid_review")
    sources = {
        s.id: {"path": s.heading_path, "original": s.original}
        for s in candidate.sources
        if s.id in refs
    }
    # 子集按原编号保留所选答复。目标集相同时与全量请求逐字一致，可复用一次审核。
    reply = candidate.copy_text if full else "\n".join(t["text"] for t in targets)
    return json.dumps(
        {
            "question": redact(question),
            "reply": reply,
            "targets": targets,
            "sources": sources,
        },
        ensure_ascii=False,
    )


async def review(
    client: ModelClient, question: str, candidate: Reply, *, targets: set[int] | None = None
) -> ModelResult[Reply]:
    """默认审核全部含结论的子问。指定子集时，仅可否决该集合内的子问。"""
    available = {p.target for p in candidate.parts if p.claims}
    if len({p.target for p in candidate.parts}) != len(candidate.parts):
        raise ModelError("invalid_review")
    if targets is not None and (
        not isinstance(targets, set)
        or any(type(i) is not int for i in targets)
        or not targets <= available
    ):
        raise ModelError("invalid_review")
    expected = available if targets is None else targets.copy()
    if not expected:
        return ModelResult(candidate, 0, 0, 0)
    result = await client.generate_json(
        _INSTRUCTION, _payload(question, candidate, expected), Verdicts, max_tokens=768
    )
    verdicts = result.data.verdicts
    if len(verdicts) != len(expected) or {v.target for v in verdicts} != expected:
        raise ModelError("invalid_review")
    rejected = {v.target for v in verdicts if not v.supported}
    return ModelResult(
        reject_targets(candidate, rejected),
        result.elapsed_ms,
        result.input_tokens,
        result.output_tokens,
    )
