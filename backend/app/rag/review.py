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


def _payload(question: str, candidate: Reply) -> str:
    questions = split_targets(question)
    targets = []
    refs = set()
    for part in candidate.parts:
        if not part.claims:
            continue
        if part.target not in questions:
            raise ModelError("invalid_review")
        targets.append(
            {
                "target": part.target,
                "question": redact(questions[part.target]),
                "text": part.text,
                "claims": [{"text": c.text, "refs": c.refs} for c in part.claims],
            }
        )
        refs.update(ref for claim in part.claims for ref in claim.refs)
    sources = {s.id: {"path": s.heading_path, "original": s.original} for s in candidate.sources}
    if sources.keys() != refs or len(sources) != len(candidate.sources):
        raise ModelError("invalid_review")
    return json.dumps(
        {
            "question": redact(question),
            "reply": candidate.copy_text,
            "targets": targets,
            "sources": sources,
        },
        ensure_ascii=False,
    )


async def review(client: ModelClient, question: str, candidate: Reply) -> ModelResult[Reply]:
    """只审核含结论的子问，包括个案拒答附带的自查指引。缺项或越权判定均失败。"""
    expected = {p.target for p in candidate.parts if p.claims}
    if not expected:
        return ModelResult(candidate, 0, 0, 0)
    if len({p.target for p in candidate.parts}) != len(candidate.parts):
        raise ModelError("invalid_review")
    result = await client.generate_json(
        _INSTRUCTION, _payload(question, candidate), Verdicts, max_tokens=768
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
