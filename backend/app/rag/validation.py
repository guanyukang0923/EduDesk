"""无网络的证据核验。先核对证据是否可用，可选标注仅对覆盖的规则做额外验证。"""

import re
from dataclasses import dataclass, field
from typing import Protocol

from ..knowledge.chunking import tokenize
from ..knowledge.store import Snapshot
from ..models import ModelError, ModelResult
from ..schemas import Choice, Claim, FallbackDetail, Gap
from .evidence import Book, Evidence
from .policies import check_policy


@dataclass(frozen=True)
class Decision:
    target: int
    reason: str
    rows: tuple[Evidence, ...] = ()
    template: str = ""
    gap: Gap = "none"
    policy: bool = False
    claims: tuple[Claim, ...] = ()
    fallback: str | None = None
    issues: tuple[FallbackDetail, ...] = ()
    notice: str = field(default="", repr=False)
    # 仅记录操作数是模型定位还是本地识别。问句、数值和原文不写入服务 Trace。
    calculation: str | None = None


class SemanticReviewer(Protocol):
    """可选实验。批量审核已通过的候选，只能否决，不能新增引用或改写话术。"""

    async def reject(
        self,
        questions: dict[int, str],
        proposals: tuple[Decision, ...],
        context: tuple[Evidence, ...],
    ) -> ModelResult[set[int]]: ...


_DURATION = re.compile(r"多久|多长时间|几[天周月年]|多少[天周月年]")
_PERIOD = re.compile(
    r"(?:\d|[一二三四五六七八九十百半])\s*个?\s*(?:自然|工作)?(?:秒|分|小时|时|天|日|周|月|年)|永久|长期|不限"
)
_NUMBER = re.compile(r"\d|[一二三四五六七八九十百千万两]+[名人个次节]|不限|无限")


def _incompatible(
    question: str, selected: tuple[Evidence, ...], book: Book, terms: tuple[str, ...]
) -> str | None:
    """仅做反证检查。匹配词或数字不能凭空产生一个允许回答的结论。"""
    tokens = {w for w in tokenize(question, terms) if len(w) > 1}
    qualifiers = {w for w in tokens if w.endswith("版")}
    duration = _DURATION.search(question)
    if duration or re.search(r"多少|几[名个人次节]", question):
        # 所问属性与数值必须在同一行。其他候选可以提供语境，不能借用它们的数字。
        value = _PERIOD if duration else _NUMBER
        rows = [r for r in selected if value.search(r.text)]
        if not rows:
            return "missing_duration" if duration else "missing_value"
        # 从本次候选中发现可区分的对象，无需维护一张全业务属性表。
        corpus = "\n".join(r.text for r in book.rows.values()).casefold()
        anchors = {
            w
            for w in tokens
            if w in corpus and w not in {"可以", "一个", "几个", "多少", "怎么", "每个"}
        }
        scope = re.search(
            r"每(?:一个|个)?([\u4e00-\u9fff]{1,6}?)(?=最|能|可|有|限|允许|多少|几)", question
        )
        if scope:
            anchors.add(scope[1])
        if not anchors or not any(
            all(w in row.text.casefold() or w == row.section.edition for w in anchors | qualifiers)
            for row in rows
        ):
            return "scope_mismatch"
    elif qualifiers and not all(
        any(w in row.text or w in row.section.edition for row in selected) for w in qualifiers
    ):
        return "scope_mismatch"
    # 对同节同一规则的数值冲突保守拒答，不按排名裁决。
    for row in selected:
        if not re.search(r"\d", row.text):
            continue
        shape = re.sub(r"\d+(?:\.\d+)?", "#", row.text)
        if any(
            other.section.parent_id == row.section.parent_id
            and other.text != row.text
            and re.sub(r"\d+(?:\.\d+)?", "#", other.text) == shape
            for other in book.rows.values()
        ):
            return "conflict"
    return None


def _with_context(choice: Choice, book: Book, *, cautions: bool) -> tuple[Evidence, ...]:
    ids = dict.fromkeys(choice.refs)
    for key in choice.refs:
        row = book.rows[key]
        # 有关步骤需要前置操作及风险提示。单独问规则时不强制复制整个任务的操作手册。
        for context_key in book.required.get(key, ()):
            context = book.rows[context_key]
            restriction = context.section.heading_path[-1].startswith(("限制", "例外", "适用范围"))
            # A1 单个操作环节也要保留同一任务明确标出的风险和注意事项。
            warning = cautions and context.section.heading_path[-1].startswith(("注意事项", "风险"))
            if choice.kind == "steps" or restriction or warning:
                ids[context_key] = None
        # 不允许从一个普通段落只摘半段，列表、表格仍以条目为单位。
        same = {
            r.line: r for r in book.rows.values() if r.section.section_id == row.section.section_id
        }
        for step in (-1, 1):
            cursor = row
            while not re.match(r"\s*(?:[-*+] |\d+[.] |\|)", cursor.raw):
                following = same.get(cursor.line + step)
                if not following or re.match(r"\s*(?:[-*+] |\d+[.] |\|)", following.raw):
                    break
                ids[following.id] = None
                cursor = following
    rows = [book.rows[k] for k in ids]
    # 保持不同任务的选择顺序。同任务内按文档顺序展示前提、操作、例外。
    tasks = list(dict.fromkeys((r.section.doc_id, r.section.parent_id) for r in rows))
    return tuple(
        sorted(rows, key=lambda r: (tasks.index((r.section.doc_id, r.section.parent_id)), r.line))
    )


def validate(
    snapshot: Snapshot,
    book: Book,
    question: str,
    choice: Choice,
    *,
    cautions: bool = False,
    policy_checked: bool = False,
) -> Decision:
    target = choice.target
    if any(k not in book.rows for k in choice.refs):
        raise ModelError("invalid_reference")
    if choice.kind in {"account", "clarify", "unknown", "conflict"}:
        reason = {"account": "account_required", "unknown": "missing_evidence"}.get(
            choice.kind, choice.kind
        )
        return Decision(target, reason, gap=choice.gap)

    policy = (
        None
        if policy_checked
        else check_policy(snapshot, question, {r.location for r in book.rows.values()})
    )
    if policy is not None:
        index = {r.location: r for r in book.rows.values()}
        rows = tuple(index[location] for location in policy.lines)
        claims = tuple(
            Claim(text=sentence, refs=[index[location].id], mode="policy")
            for sentence, location in policy.clauses
        )
        return Decision(target, policy.reason, rows, policy.text, policy=True, claims=claims)
    if choice.kind == "combine" and len(set(choice.refs)) < 2:
        return Decision(target, "incomplete_chain", gap="rule")
    selected = tuple(book.rows[k] for k in choice.refs)
    if len({(r.section.product, r.section.edition) for r in selected}) > 1:
        return Decision(target, "scope_mismatch")
    if error := _incompatible(question, selected, book, snapshot.manifest.terms):
        return Decision(target, error)
    return Decision(target, "ok", _with_context(choice, book, cautions=cautions))
