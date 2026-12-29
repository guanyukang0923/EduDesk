"""两轮共用结构化输出、目标完整性、用量与脱敏边界。"""

import json
from pathlib import Path

from ..models import ModelClient, ModelError
from ..schemas import Choice, Diagnostics, Draft, DraftPlan, Plan, SearchPlan
from ..traces import Trace
from .budget import Budget, count_generation
from .evidence import Book

PROMPTS = {"A0": "answer_v1", "A1": "answer_v2_4", "A2": "answer_v3"}
_DIRECTORY = Path(__file__).parents[1] / "prompts"
INSTRUCTIONS = {
    key: (_DIRECTORY / f"{version}.md").read_text("utf-8") for key, version in PROMPTS.items()
}
# 共用 A1 的逐句接地约束。第二轮使用不含 lookup 字段的草稿协议。
INSTRUCTIONS["A2"] = INSTRUCTIONS["A1"] + INSTRUCTIONS["A2"]
FOLLOWUP = INSTRUCTIONS["A1"] + (_DIRECTORY / "answer_followup.md").read_text("utf-8")


async def select(
    client: ModelClient,
    targets: dict[int, str],
    book: Book,
    stats: Diagnostics,
    trace: Trace,
    *,
    followup: Budget | None = None,
) -> dict[int, Choice | Draft]:
    payload = json.dumps({"targets": targets, "evidence": book.prompt_rows()}, ensure_ascii=False)
    instruction = INSTRUCTIONS[stats.variant]
    schema = {"A0": Plan, "A1": DraftPlan, "A2": SearchPlan}[stats.variant]
    limit = 1536 if stats.variant == "A0" else 2048
    if followup is not None:
        instruction, schema, limit = FOLLOWUP, DraftPlan, followup.final_output
        followup.check_generation(stats, payload, instruction)
    stats.generation_calls += 1
    result = await client.generate_json(instruction, payload, schema, max_tokens=limit)
    count_generation(stats, result)
    choices = result.data.choices
    trace.stage(
        "generation",
        result.elapsed_ms,
        round=stats.generation_calls,
        prompt_version="answer_followup" if followup else PROMPTS[stats.variant],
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
    if targets.keys() != selected.keys():
        raise ModelError("incomplete_targets")
    return selected
