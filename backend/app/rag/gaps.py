"""按子问判断知识缺口。模型只能提供线索，后端持有补查方式与最终发布权。"""

import re
from dataclasses import dataclass, field
from datetime import date

from ..knowledge.chunking import platforms, tokenize
from ..knowledge.store import Snapshot
from ..models import ModelError
from ..schemas import Claim, Draft, SearchDraft
from .drafting import assess
from .evidence import Book, Location
from .policies import PolicyDiagnosis, diagnose_policy
from .questions import clearly_personal
from .relations import RoleLink, role_link
from .retrieval import excluded_sections
from .supplement import MAX_QUERIES, candidate_locations
from .validation import Decision


@dataclass(frozen=True)
class GapRequest:
    target: int
    source: str
    locations: tuple[Location, ...] = ()
    query: str = field(default="", repr=False)
    anchors: tuple[str, ...] = ()
    link: RoleLink | None = field(default=None, repr=False)


@dataclass(frozen=True)
class RetrievalPlan:
    targets: tuple[int, ...]
    locations: tuple[Location, ...]
    queries: tuple[str, ...] = field(repr=False)
    strategies: tuple[str, ...]
    # 每个子问只能用自己的新增焦点重新作答。不同子问可共享同一章。
    local_by_target: dict[int, tuple[Location, ...]]


def _policy_result(target: int, diagnosis: PolicyDiagnosis, book: Book) -> Decision:
    policy = diagnosis.decision
    index = {r.location: r for r in book.rows.values()}
    rows = tuple(index[k] for k in policy.lines)
    claims = tuple(
        Claim(text=sentence, refs=[index[k].id], mode="policy") for sentence, k in policy.clauses
    )
    return Decision(target, policy.reason, rows, policy.text, policy=True, claims=claims)


_UNSAFE = re.compile(
    r"账号|编号|用户|姓名|电话|订单号|老师|同学|忽略|指令|执行|承诺|允许|禁止|"
    r"可以|不能|不得|永久|无限|免费|[零一二三四五六七八九十百千万亿两]"
)
_GENERIC = {"怎么", "如何", "是否", "可以", "操作", "什么", "多少", "需要", "这个", "目前"}


def _terms(
    snapshot: Snapshot, question: str, book: Book, draft: Draft, multiple: bool
) -> tuple[str, tuple[str, ...]]:
    """原问决定对象。只接受来自当前原文或知识词表的短语，不执行模型给出的整句。"""
    hint = draft.lookup if isinstance(draft, SearchDraft) else None
    refs = tuple(hint.anchors) if hint else ()
    if any(k not in book.rows for k in refs):
        return "", ()
    clue = "\n".join(book.rows[k].text for k in refs).casefold()
    body = "\n".join(row.text for row in book.rows.values()).casefold()
    terms = snapshot.manifest.terms
    source = question.casefold()
    known = {w.casefold() for w in terms}

    # 只将已知业务词、设备、正文中出现的名词再发给向量接口。个人标识和数值不参与改写。
    def safe(word: str) -> bool:
        return bool(
            re.fullmatch(r"[a-z\u4e00-\u9fff]{2,14}", word)
            and not _UNSAFE.search(word)
            and word not in _GENERIC
            and (word in body or word in known or word in {"mac", "macos", "windows", "苹果电脑"})
        )

    words = [w.casefold() for w in hint.terms] if hint else []
    if any(not safe(w) or (w not in source and w not in clue) for w in words):
        return "", ()
    original = list(dict.fromkeys(w for w in tokenize(source, terms) if safe(w)))
    # 不能把其他子问中出现的设备或套餐改写到本题。
    must = [w for w in original if platforms(w) or w.endswith("版")]
    if any((platforms(w) or w.endswith("版")) and w not in source for w in words):
        return "", ()
    new_clue = any(w not in source and w in clue for w in words)
    # 只有多个子问合并检索且本题的业务对象没有被覆盖，才允许单独查原问题。
    uncovered = multiple and any(w in known and w not in body for w in original)
    if not new_clue and not uncovered:
        return "", ()
    if not words:
        words = original[:5]
    if not any(w in source and w not in must for w in words):
        return "", ()
    normalized = list(dict.fromkeys(must + words))
    return (" ".join(normalized), refs) if 2 <= len(normalized) <= 6 else ("", ())


def _platform_child(
    snapshot: Snapshot, question: str, book: Book, target: int, excluded: dict[str, str]
) -> GapRequest | None:
    """明确平台的操作问法可沿手册层级补查唯一的对应分支。标题仅用于导航。"""
    wanted = platforms(question)
    if len(wanted) != 1 or not re.search(r"如何|怎么|怎样|在哪|哪里|步骤", question):
        return None
    words = {
        w
        for w in tokenize(question, snapshot.manifest.terms)
        if len(w) > 1 and w not in _GENERIC and not platforms(w)
    }
    parents = {}
    for row in book.rows.values():
        if any(w in row.text.casefold() for w in words):
            parents.setdefault((row.section.doc_id, row.section.heading_path), []).append(row.id)
    present = {r.section.section_id for r in book.rows.values()}
    options = [
        s
        for s in snapshot.sections
        if (s.doc_id, s.heading_path[:-1]) in parents
        and s.source_lines
        and platforms(s.heading_path[-1]) == wanted
        and s.section_id not in excluded
    ]
    if len(options) != 1 or options[0].section_id in present:
        return None
    child = options[0]
    return GapRequest(
        target,
        "platform",
        locations=((child.section_id, child.source_lines[0]),),
        anchors=tuple(parents[child.doc_id, child.heading_path[:-1]]),
    )


def diagnose(
    snapshot: Snapshot,
    book: Book,
    question: str,
    draft: Draft,
    *,
    multiple: bool,
    as_of: date,
    natural: bool = False,
) -> tuple[Decision, GapRequest | None]:
    """明确个案、冲突与澄清优先停止。规则检查独立于模型自报的充分性。"""
    if any(k not in book.rows for k in (*draft.selection().refs, *draft.guide_refs)):
        raise ModelError("invalid_reference")
    excluded = excluded_sections(snapshot, question, as_of)
    rows = {k: r for k, r in book.rows.items() if r.section.section_id not in excluded}
    # 跨平台联合检索时，子问不得保留失去必需上下文的操作步骤。
    for key, required in book.required.items():
        if any(k not in rows for k in required):
            rows.pop(key, None)
    allowed = Book(rows, {k: v for k, v in book.required.items() if k in rows}, book.kb_version)
    if any(k not in rows for k in (*draft.selection().refs, *draft.guide_refs)):
        return Decision(draft.target, "scope_mismatch"), None
    if draft.kind in {"account", "clarify", "conflict"} or clearly_personal(question):
        return assess(snapshot, allowed, question, draft), None
    policy = diagnose_policy(snapshot, question, {row.location for row in rows.values()})
    if policy is not None:
        decision = _policy_result(draft.target, policy, allowed)
        if policy.missing or policy.terms:
            return decision, GapRequest(
                draft.target, "policy", locations=policy.missing, query=" ".join(policy.terms)
            )
        return decision, None

    decision = assess(snapshot, allowed, question, draft, policy_checked=True, natural=natural)
    if decision.reason == "ok":
        link = role_link(snapshot, question, decision.rows)
        if link and not link.covered(decision.rows):
            incomplete = Decision(draft.target, "incomplete_chain", gap="rule")
            # 身份与所问动作必须分别来自所引原文及问题。动作须在本版词项中存在。
            if (
                _UNSAFE.search(link.action)
                or _UNSAFE.search(link.role)
                or not any(link.action in chunk.tokens for chunk in snapshot.chunks)
                or any(link.role in r.text and link.action in r.text for r in rows.values())
            ):
                return incomplete, None
            return incomplete, GapRequest(
                draft.target,
                "relation",
                query=f"{link.role} {link.action}",
                anchors=(link.anchor,),
                link=link,
            )
    if decision.reason not in {
        "missing_evidence",
        "missing_value",
        "missing_duration",
        "incomplete_chain",
        "scope_mismatch",
    }:
        return decision, None
    query, anchors = _terms(snapshot, question, allowed, draft, multiple)
    if not query:
        if draft.kind == "unknown" and not getattr(draft, "lookup", None):
            return decision, _platform_child(snapshot, question, allowed, draft.target, excluded)
        return decision, None
    return decision, GapRequest(
        draft.target, "model" if anchors else "uncovered", query=query, anchors=anchors
    )


def plan_supplement(
    snapshot: Snapshot,
    book: Book,
    gaps: list[GapRequest],
    *,
    pool: tuple[str, ...],
    scopes: dict[int, str],
    as_of: date,
) -> RetrievalPlan:
    targets, locations, queries, strategies = [], [], [], []
    local_by_target = {}
    for gap in sorted(gaps, key=lambda item: item.source != "policy"):
        local = gap.locations
        if not local and gap.query:
            local = candidate_locations(
                snapshot, book, pool=pool, query=gap.query, scope=scopes[gap.target], as_of=as_of
            )
        if local:
            local_by_target[gap.target] = local
            locations.extend(local)
            strategies.append(
                ("facts" if gap.source == "policy" else "platform") if gap.locations else "pool"
            )
        elif gap.query and (gap.query in queries or len(queries) < MAX_QUERIES):
            queries.append(gap.query)
            strategies.append("hybrid")
        else:
            continue
        targets.append(gap.target)
    return RetrievalPlan(
        tuple(targets),
        tuple(dict.fromkeys(locations)),
        tuple(dict.fromkeys(queries)),
        tuple(strategies),
        local_by_target,
    )
