"""A4 在子问局部校验后核对依赖。任何线索都不能绕过逐行取证。"""

import re
from dataclasses import replace
from datetime import date

from ..knowledge.store import Snapshot
from ..schemas import Claim, FallbackDetail
from ..traces import Trace
from .evidence import Book, Evidence
from .gaps import GapRequest, _policy_result
from .policies import linked_permission
from .retrieval import excluded_sections
from .validation import Decision

# 从带条件的操作原文中提取权限，不用用户问法猜测已获得权限。
_GATE = re.compile(r"(?:持有|具有|具备|获得|有)([\u4e00-\u9fff]{2,10})权限的")
_ASK_RIGHT = re.compile(r"能否|可否|能不能|有权(?!限)|凭|(?:可以|能).{0,16}吗|是否.{0,8}权限")


def _guide(item: Decision, row: Evidence) -> tuple[Evidence, ...]:
    # 入口、同任务步骤、前提及警告要一起保留。不能连带搬入其他任务的角色。
    return tuple(
        r
        for r in item.rows
        if (r.section.doc_id, r.section.parent_id) == (row.section.doc_id, row.section.parent_id)
    )


def _original(rows: tuple[Evidence, ...]) -> tuple[Claim, ...]:
    return tuple(Claim(text=r.text, refs=[r.id], mode="original") for r in rows)


def _conditional(item: Decision, row: Evidence) -> Decision:
    """无法证明资格时只保留完整条件，不传递模型生成的无条件承诺。"""
    issue = FallbackDetail(target=item.target, ref=row.id, reason="qualification", protected=True)
    rows = _guide(item, row)
    return replace(
        item,
        rows=rows,
        claims=_original(rows),
        fallback="qualification",
        issues=(*item.issues, issue),
    )


def check_dependencies(
    snapshot: Snapshot,
    book: Book,
    scopes: dict[int, str],
    declared: dict[int, set[int]],
    results: dict[int, Decision],
    gaps: list[GapRequest],
    *,
    as_of: date,
    trace: Trace,
    final: bool = False,
) -> bool:
    """只依赖前序子问。初查时合并所需坐标，末轮重查依赖且不再补查。"""
    pending = {gap.target: gap for gap in gaps}
    events = []
    for i in sorted(results):
        item = results[i]
        # 前问可能已给明动作的对象。只有明确指代前问身份时才消解规则层澄清。
        role_reference = bool(re.search(r"(?:该|这[个种]?|此|上述)身份", scopes[i]))
        unresolved_role = item.policy and item.reason == "clarify" and role_reference
        if not unresolved_role and item.reason not in {"ok", "missing_evidence"}:
            continue
        parents = set(declared.get(i, ()))
        gates = [(r, match[1]) for r in item.rows if (match := _GATE.search(r.text))]
        question = scopes[i]
        asking = _ASK_RIGHT.search(question)
        # 无声明也核对相邻角色与操作。相邻关系本身没有任何授权能力。
        previous = results.get(i - 1)
        if not parents and previous and previous.policy and (role_reference or gates):
            parents.add(i - 1)
        if not parents and not gates:
            continue

        invalid = any(p not in results or p >= i for p in parents)
        missing = invalid or any(results[p].reason != "ok" for p in parents)
        role = next(iter(parents)) if len(parents) == 1 and not invalid else None
        gate_row, action = gates[0] if len(gates) == 1 else (None, "")
        report = None
        if role and results[role].policy and (not item.policy or unresolved_role):
            origins = {r.location for r in results[role].rows}
            # 只以本版事实的回读坐标规划补查。末轮不能拿计划代替已验证的证据。
            if not final and role in pending:
                origins.update(pending[role].locations)
            excluded = excluded_sections(snapshot, question, as_of)
            available = {
                r.location for r in book.rows.values() if r.section.section_id not in excluded
            }
            report = linked_permission(
                snapshot,
                origins,
                question,
                scopes[role],
                available,
                gate=action,
                guide_doc=gate_row.section.doc_id if gate_row else "",
            )

        # 上游条件已补齐，仍不代表这项本身已有可发布证据。
        reason = "verified" if item.reason == "ok" and item.rows else item.reason
        if report and report.missing and not final:
            # 权限与身份共用一次补查，后端规则可独立完成，不要求额外的生成调用。
            pending[i] = GapRequest(i, "policy", locations=report.missing)
            results[i] = Decision(i, "missing_evidence", policy=True)
            reason = "missing_permission"
        elif missing:
            results[i] = Decision(i, "incomplete_chain", gap="condition")
            pending.pop(i, None)
            reason = "unproven_dependency"
        elif report and report.decision.reason == "ok":
            proof = _policy_result(i, report, book)
            if gate_row and not asking:
                # 角色、权限和入口各自绑定原文。不会把操作入口用作权限证据。
                guide = _guide(item, gate_row)
                proof = replace(
                    proof,
                    rows=(*proof.rows, *guide),
                    claims=(*proof.claims, *_original(guide)),
                )
            results[i] = proof
            pending.pop(i, None)
            reason = "permission_verified"
        elif report and report.decision.reason in {"conflict", "scope_mismatch"}:
            reason = report.decision.reason
            results[i] = Decision(i, reason)
            pending.pop(i, None)
        elif (
            gate_row
            and not parents
            and gate_row.text.startswith("适用人员：")
            and len(item.rows) > 1
            and all(r.section.section_id == gate_row.section.section_id for r in item.rows)
        ):
            # 同节列出的适用人员与操作规则可以成组展示。仅保留原文，
            # 不采信草稿中的授权判断，也不让资格清单单独证明操作。
            results[i] = _conditional(item, gate_row)
            reason = "conditional_only"
        elif (asking and (report or gates)) or len(gates) > 1:
            results[i] = Decision(i, "incomplete_chain", gap="condition")
            reason = "unproven_permission"
        elif gate_row:
            results[i] = _conditional(item, gate_row)
            reason = "conditional_only"

        events.append(
            {
                "target": i,
                "depends_on": sorted(parents),
                "reason": reason,
                "refs": [row.id for row in results[i].rows],
                "missing": report.missing if report else (),
            }
        )

    gaps[:] = list(pending.values())
    trace.stage("dependencies", 0, round=2 if final else 1, items=events)
    # 条件式操作指南有用，但不能把缺少的角色授权判为已补齐。
    return all(
        results[e["target"]].reason == "ok"
        and not (e["depends_on"] and e["reason"] == "conditional_only")
        for e in events
    )
