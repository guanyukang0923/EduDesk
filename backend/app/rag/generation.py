"""两轮共用结构化输出、目标完整性、用量与脱敏边界。"""

import json
from pathlib import Path

from ..models import ModelClient, ModelError
from ..schemas import (
    Choice,
    Diagnostics,
    Draft,
    DraftPlan,
    Plan,
    ReasonedDraft,
    ReasonedPlan,
    SearchPlan,
)
from ..traces import Trace
from .budget import Budget, count_generation
from .evidence import Book
from .questions import split_context

PROMPTS = {
    "A0": "answer_v1",
    "A1": "answer_v2_4",
    "A2": "answer_v3",
    "A3": "answer_v4",
    "A4": "answer_v5_1",
}
_DIRECTORY = Path(__file__).parents[1] / "prompts"
INSTRUCTIONS = {
    key: (_DIRECTORY / f"{version}.md").read_text("utf-8") for key, version in PROMPTS.items()
}
# A2 保留逐句匹配。A3 独立定义写作约束，两版使用相同的检索提议协议。
_LAST = (_DIRECTORY / "answer_followup.md").read_text("utf-8")
FOLLOWUP = INSTRUCTIONS["A1"] + _LAST
NATURAL_FOLLOWUP = INSTRUCTIONS["A3"] + _LAST
REASONED_FOLLOWUP = INSTRUCTIONS["A4"] + _LAST
INSTRUCTIONS["A2"] = INSTRUCTIONS["A1"] + INSTRUCTIONS["A2"]
for _key in ("A3", "A4"):
    INSTRUCTIONS[_key] += (_DIRECTORY / "lookup_v4.md").read_text("utf-8")


async def select(
    client: ModelClient,
    targets: dict[int, str],
    book: Book,
    stats: Diagnostics,
    trace: Trace,
    *,
    followup: Budget | None = None,
) -> dict[int, Choice | Draft]:
    data = {"targets": targets, "evidence": book.prompt_rows()}
    if stats.variant == "A4":
        data["targets"] = {key: split_context(value) for key, value in targets.items()}
    payload = json.dumps(data, ensure_ascii=False)
    instruction = INSTRUCTIONS[stats.variant]
    schema = {"A0": Plan, "A1": DraftPlan, "A2": SearchPlan, "A3": SearchPlan, "A4": ReasonedPlan}[
        stats.variant
    ]
    version = PROMPTS[stats.variant]
    limit = 1536 if stats.variant == "A0" else 2048
    if followup is not None:
        version, instruction, schema = {
            "A2": ("answer_followup", FOLLOWUP, DraftPlan),
            "A3": ("answer_v4_followup", NATURAL_FOLLOWUP, DraftPlan),
            "A4": ("answer_v5_1_followup", REASONED_FOLLOWUP, ReasonedPlan),
        }[stats.variant]
        limit = followup.final_output
        followup.check_generation(stats, payload, instruction)
    stats.generation_calls += 1
    result = await client.generate_json(instruction, payload, schema, max_tokens=limit)
    count_generation(stats, result)
    choices = result.data.choices
    trace.stage(
        "generation",
        result.elapsed_ms,
        round=stats.generation_calls,
        prompt_version=version,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        choices=[(c.selection() if isinstance(c, Draft) else c).model_dump() for c in choices],
    )
    selected = {c.target: c for c in choices}
    if len(selected) != len(choices) or not selected.keys() <= targets.keys():
        raise ModelError("invalid_target")
    for item in choices:
        refs = (*item.selection().refs, *item.guide_refs) if isinstance(item, Draft) else item.refs
        if any(k not in book.rows for k in refs):
            raise ModelError("invalid_reference")
        if isinstance(item, ReasonedDraft):
            if followup and item.lookup:
                raise ModelError("invalid_generation")
            if item.calculation and item.calculation.ref not in item.selection().refs:
                raise ModelError("invalid_reference")
    if targets.keys() != selected.keys():
        raise ModelError("incomplete_targets")
    return selected
