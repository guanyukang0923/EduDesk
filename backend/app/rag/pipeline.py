"""方案 A。每次独占快照和调用计数，最多一次查询向量化和一次结构化选择。"""

import json
from copy import deepcopy
from pathlib import Path
from time import perf_counter

from ..knowledge.store import Snapshot
from ..models import ModelClient, ModelError
from ..schemas import Diagnostics, Draft, DraftPlan, Plan, Reply, Variant
from ..traces import Trace
from .drafting import assess
from .evidence import Book, make_book
from .questions import account_query, redact, scoped_question, split_questions, split_targets
from .response import render
from .retrieval import retrieve
from .validation import Decision, SemanticReviewer, validate

PROMPTS = {"A0": "answer_v1", "A1": "answer_v2_4"}
INSTRUCTIONS = {
    key: (Path(__file__).parents[1] / "prompts" / f"{version}.md").read_text("utf-8")
    for key, version in PROMPTS.items()
}


def elapsed(start: float) -> int:
    return round((perf_counter() - start) * 1000)


async def _select(
    client: ModelClient, targets: dict[int, str], book: Book, stats: Diagnostics, trace: Trace
) -> Plan | DraftPlan:
    payload = json.dumps({"targets": targets, "evidence": book.prompt_rows()}, ensure_ascii=False)
    stats.generation_calls += 1
    schema = DraftPlan if stats.variant == "A1" else Plan
    result = await client.generate_json(
        INSTRUCTIONS[stats.variant],
        payload,
        schema,
        max_tokens=2048 if stats.variant == "A1" else 1536,
    )
    stats.input_tokens = result.input_tokens
    stats.output_tokens = result.output_tokens
    stats.generation_ms = result.elapsed_ms
    trace.stage(
        "generation",
        result.elapsed_ms,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
        # 只记录允许字段。草稿、客户文本和引用原文都不可落库。
        choices=[
            (c.selection() if isinstance(c, Draft) else c).model_dump() for c in result.data.choices
        ],
    )
    return result.data


async def answer(
    question: str,
    snapshot: Snapshot,
    client: ModelClient,
    trace: Trace,
    stats: Diagnostics,
    *,
    reviewer: SemanticReviewer | None = None,
    variant: Variant = "A0",
) -> Reply:
    stats.variant = variant
    targets = split_targets(question) if variant == "A1" else split_questions(question)
    search = {i: redact(q) for i, q in targets.items() if variant == "A1" or not account_query(q)}
    decisions = {i: Decision(i, "account_required") for i in targets if i not in search}
    trace.stage(
        "routing", 0, variant=variant, targets=len(targets), account_targets=list(decisions)
    )
    if search:
        start = perf_counter()
        stats.retrieval_rounds += 1
        stats.embedding_calls += 1
        result = await retrieve(snapshot, " ".join(search.values()), client)
        stats.embedding_ms = result.embedding.elapsed_ms
        stats.embedding_tokens = result.embedding.input_tokens
        trace.stage(
            "retrieval",
            elapsed(start),
            embedding_ms=stats.embedding_ms,
            embedding_tokens=stats.embedding_tokens,
            **result.diagnostics,
        )
        start = perf_counter()
        book = make_book(snapshot, result.hits)
        trace.stage(
            "evidence", elapsed(start), locations={k: r.location for k, r in book.rows.items()}
        )
        if book.rows:
            plan = await _select(client, search, book, stats, trace)
            start = perf_counter()
            for choice in plan.choices:
                if choice.target not in search or choice.target in decisions:
                    raise ModelError("invalid_target")
                scoped = scoped_question(targets if variant == "A1" else search, choice.target)
                if isinstance(choice, Draft):
                    decisions[choice.target] = assess(snapshot, book, scoped, choice)
                else:
                    decisions[choice.target] = validate(snapshot, book, scoped, choice)
            stats.fallback_count = sum(d.fallback is not None for d in decisions.values())
            stats.fallbacks = [issue for d in decisions.values() for issue in d.issues]
            if decisions.keys() != targets.keys():
                raise ModelError("incomplete_targets")
            trace.stage(
                "validation",
                elapsed(start),
                items=[
                    {
                        "target": d.target,
                        "reason": d.reason,
                        "policy": d.policy,
                        "fallback": d.fallback,
                        "issues": [issue.model_dump() for issue in d.issues],
                        "claims": [{"refs": c.refs, "mode": c.mode} for c in d.claims],
                        "gap": d.gap,
                        "refs": [r.id for r in d.rows],
                    }
                    for d in decisions.values()
                ],
            )
            if reviewer is not None:
                accepted = tuple(d for d in decisions.values() if d.rows and d.reason == "ok")
                if accepted:
                    start = perf_counter()
                    review = await reviewer.reject(
                        dict(search), deepcopy(accepted), tuple(book.rows.values())
                    )
                    rejected = review.data
                    if not rejected.issubset({d.target for d in accepted}):
                        raise ModelError("invalid_review")
                    for i in rejected:
                        decisions[i] = Decision(i, "review_rejected")
                    trace.stage(
                        "review",
                        elapsed(start),
                        rejected=sorted(rejected),
                        input_tokens=review.input_tokens,
                        output_tokens=review.output_tokens,
                        model_ms=review.elapsed_ms,
                    )
        else:
            decisions.update({i: Decision(i, "missing_evidence") for i in search})

    items = [decisions[i] for i in targets]
    trace.stage(
        "result",
        0,
        parts=[
            {"target": d.target, "reason": d.reason, "refs": [r.id for r in d.rows]} for d in items
        ],
    )
    return render(trace.request_id, snapshot.manifest.kb_version, items, stats)
