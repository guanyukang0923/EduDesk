"""A0 与 A1 保持单轮。A2 在同一快照内最多追加一次受控补查。"""

from copy import deepcopy
from datetime import datetime, timedelta, timezone
from time import perf_counter

from ..knowledge.store import Snapshot
from ..models import ModelClient, ModelError
from ..schemas import Diagnostics, Draft, Reply, Variant
from ..traces import Trace
from .budget import Budget, count_embedding
from .drafting import assess
from .evidence import make_book
from .followup import resolve
from .generation import PROMPTS as PROMPTS
from .generation import select
from .questions import account_query, redact, scoped_question, split_questions, split_targets
from .response import render
from .retrieval import retrieve
from .validation import Decision, SemanticReviewer, validate


def elapsed(start: float) -> int:
    return round((perf_counter() - start) * 1000)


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
    budget = Budget()
    as_of = datetime.now(timezone(timedelta(hours=8))).date()
    stats.variant = variant
    targets = (
        split_questions(question)
        if variant == "A0"
        else split_targets(question, merge_statements=variant == "A4")
    )
    search = {i: redact(q) for i, q in targets.items() if variant != "A0" or not account_query(q)}
    decisions = {i: Decision(i, "account_required") for i in targets if i not in search}
    trace.stage(
        "routing", 0, variant=variant, targets=len(targets), account_targets=list(decisions)
    )
    if search:
        start = perf_counter()
        stats.retrieval_rounds += 1
        stats.embedding_calls += 1
        result = await retrieve(snapshot, " ".join(search.values()), client, as_of=as_of)
        count_embedding(stats, result.embedding)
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
            choices = await select(client, search, book, stats, trace)
            scopes = {
                i: scoped_question(targets if variant != "A0" else search, i) for i in choices
            }
            start = perf_counter()
            if variant in {"A2", "A3", "A4"}:
                resolved, book = await resolve(
                    snapshot,
                    client,
                    book,
                    scopes,
                    choices,
                    pool=tuple(row["chunk_id"] for row in result.diagnostics.get("rrf", ())),
                    as_of=as_of,
                    budget=budget,
                    stats=stats,
                    trace=trace,
                )
                decisions.update(resolved)
                start = perf_counter()
            else:
                for i, choice in choices.items():
                    if isinstance(choice, Draft):
                        decisions[i] = assess(snapshot, book, scopes[i], choice)
                    else:
                        decisions[i] = validate(snapshot, book, scopes[i], choice)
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
                        **({"calculation": d.calculation} if d.calculation else {}),
                    }
                    for d in decisions.values()
                ],
            )
            if reviewer is not None and variant in {"A0", "A1"}:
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
        supplement_stop=stats.supplement_stop,
        parts=[
            {"target": d.target, "reason": d.reason, "refs": [r.id for r in d.rows]} for d in items
        ],
    )
    return render(trace.request_id, snapshot.manifest.kb_version, items, stats)
