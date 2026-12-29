"""一次请求共用一次补查。先诊断、再取证，第二轮没有递归入口。"""

import asyncio
from datetime import date
from time import perf_counter

from ..knowledge.store import Snapshot
from ..models import ModelClient, ModelError
from ..schemas import Choice, Diagnostics, Draft, ReasonedDraft, Variant
from ..traces import Trace
from .a4 import validate_proposal
from .budget import Budget, count_embedding
from .dependencies import check_dependencies
from .evidence import Book
from .gaps import GapRequest, RetrievalPlan, diagnose, plan_supplement
from .generation import select
from .questions import redact
from .relations import RoleLink
from .supplement import SupplementResult, supplement
from .validation import Decision


def _checked(
    snapshot: Snapshot,
    book: Book,
    scopes: dict[int, str],
    choices: dict[int, Choice | Draft],
    as_of: date,
    *,
    variant: Variant,
) -> tuple[dict[int, Decision], list[GapRequest]]:
    results, gaps = {}, []
    for i, choice in choices.items():
        if not isinstance(choice, Draft):
            raise ModelError("invalid_generation")
        item, gap = diagnose(
            snapshot,
            book,
            scopes[i],
            choice,
            multiple=len(scopes) > 1,
            as_of=as_of,
            natural=variant in {"A3", "A4"},
        )
        if variant == "A4":
            item = validate_proposal(scopes[i], book, choice, item)
        results[i] = item
        if gap:
            gaps.append(gap)
    return results, gaps


def _focus(book: Book, ids: set[str]) -> Book:
    """二次生成只读相关章节及其必要条件。保留原编号，不截断完整正文。"""
    for key in tuple(ids):
        ids.update(book.required.get(key, ()))
    sections = {book.rows[k].section.section_id for k in ids}
    rows = {k: row for k, row in book.rows.items() if row.section.section_id in sections}
    return Book(rows, book.required, book.kb_version)


def _views(
    extra: SupplementResult,
    gaps: list[GapRequest],
    plan: RetrievalPlan,
    choices: dict[int, Choice | Draft],
    needs_model: set[int],
) -> dict[int, tuple[Book, set[str]]]:
    views = {}
    for gap in gaps:
        i = gap.target
        if i not in needs_model:
            continue
        sections = {sid for sid, _ in plan.local_by_target.get(i, ())}
        sections.update(extra.matched.get(gap.query, ()))
        added = {k for k in extra.added if extra.book.rows[k].section.section_id in sections}
        if added:
            refs = set(gap.anchors) | set(choices[i].selection().refs)
            views[i] = (_focus(extra.book, added | refs), added)
    return views


async def _reselect(
    snapshot: Snapshot,
    client: ModelClient,
    merged: Book,
    scopes: dict[int, str],
    views: dict[int, tuple[Book, set[str]]],
    final: dict[int, Decision],
    links: dict[int, RoleLink],
    declared: dict[int, set[int]],
    *,
    as_of: date,
    budget: Budget,
    stats: Diagnostics,
    trace: Trace,
) -> None:
    ids = {key for view, _ in views.values() for key in view.rows}
    proposals = await select(
        client,
        {i: redact(scopes[i]) for i in sorted(views)},
        _focus(merged, ids),
        stats,
        trace,
        followup=budget,
    )
    for i, proposal in proposals.items():
        if not isinstance(proposal, Draft):
            raise ModelError("invalid_generation")
        view, added = views[i]
        refs = set(proposal.selection().refs)
        if not (refs | set(proposal.guide_refs)).issubset(view.rows):
            continue
        verified, _ = diagnose(
            snapshot,
            merged,
            scopes[i],
            proposal,
            multiple=False,
            as_of=as_of,
            natural=stats.variant in {"A3", "A4"},
        )
        if stats.variant == "A4":
            verified = validate_proposal(scopes[i], merged, proposal, verified)
        # 不能拿另一个子问的增量，或只拿首轮已判不足的旧证据，升级为可回答。
        if verified.reason == "ok" and (
            not refs.intersection(added)
            or any(row.id not in view.rows for row in verified.rows)
            or (i in links and not links[i].covered(verified.rows))
        ):
            continue
        final[i] = verified
        if isinstance(proposal, ReasonedDraft):
            # 末轮可以增加依赖，不能通过省略它们来绕开首轮已声明的前提。
            declared.setdefault(i, set()).update(proposal.depends_on)


async def resolve(
    snapshot: Snapshot,
    client: ModelClient,
    book: Book,
    scopes: dict[int, str],
    choices: dict[int, Choice | Draft],
    *,
    pool: tuple[str, ...],
    as_of: date,
    budget: Budget,
    stats: Diagnostics,
    trace: Trace,
) -> tuple[dict[int, Decision], Book]:
    before = perf_counter()
    declared = {
        i: set(proposal.depends_on)
        for i, proposal in choices.items()
        if isinstance(proposal, ReasonedDraft)
    }
    initial, gaps = _checked(snapshot, book, scopes, choices, as_of, variant=stats.variant)
    dependencies_met = True
    if stats.variant == "A4":
        dependencies_met = check_dependencies(
            snapshot, book, scopes, declared, initial, gaps, as_of=as_of, trace=trace
        )
    plan = plan_supplement(snapshot, book, gaps, pool=pool, scopes=scopes, as_of=as_of)
    trace.stage(
        "diagnosis",
        round((perf_counter() - before) * 1000),
        items=[
            {"target": i, "reason": d.reason, "policy": d.policy, "gap": d.gap}
            for i, d in initial.items()
        ],
        gaps=[
            {"target": g.target, "source": g.source, "missing": g.locations, "anchors": g.anchors}
            for g in gaps
        ],
        targets=plan.targets,
        strategies=plan.strategies,
        short_queries=len(plan.queries),
    )
    if not plan.targets:
        stats.supplement_stop = (
            "not_needed"
            if dependencies_met and all(d.reason == "ok" for d in initial.values())
            else "no_actionable_gap"
        )
        return initial, book

    needs_model = {i for i in plan.targets if not initial[i].policy}
    if needs_model and (stats.input_tokens is None or stats.output_tokens is None):
        raise ModelError("budget_exhausted")
    async with asyncio.timeout(budget.remaining(2 if needs_model else 0.1)):
        stats.retrieval_rounds += 1
        stats.embedding_calls += bool(plan.queries)
        start = perf_counter()
        extra = await supplement(
            snapshot,
            client,
            book,
            locations=plan.locations,
            queries=plan.queries,
            scope=" ".join(scopes[i] for i in plan.targets),
            as_of=as_of,
        )
        stats.added_evidence = len(extra.added)
        if extra.embedding:
            count_embedding(stats, extra.embedding)
        trace.stage(
            "supplement",
            round((perf_counter() - start) * 1000),
            embedding_ms=extra.embedding.elapsed_ms if extra.embedding else None,
            embedding_tokens=extra.embedding.input_tokens if extra.embedding else None,
            **extra.diagnostics,
        )
        if not extra.added:
            stats.supplement_stop = "no_new_evidence"
            return initial, book

        merged = extra.book
        # 重查所有原有判断，避免新增的冲突或限制被首轮已通过的答案跳过。
        final, _ = _checked(snapshot, merged, scopes, choices, as_of, variant=stats.variant)
        views = _views(extra, gaps, plan, choices, needs_model)
        if views:
            trace.stage(
                "followup_view", 0, focus={str(i): sorted(new) for i, (_, new) in views.items()}
            )
            await _reselect(
                snapshot,
                client,
                merged,
                scopes,
                views,
                final,
                {g.target: g.link for g in gaps if g.link},
                declared,
                as_of=as_of,
                budget=budget,
                stats=stats,
                trace=trace,
            )
        complete = True
        if stats.variant == "A4":
            complete = check_dependencies(
                snapshot, merged, scopes, declared, final, [], as_of=as_of, trace=trace, final=True
            )
        stats.supplement_stop = (
            "resolved"
            if complete and all(final[i].reason == "ok" for i in plan.targets)
            else "still_insufficient"
        )
        return final, merged
