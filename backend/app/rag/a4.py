"""A4 只在已通过证据核验的子问上应用用户条件。数字不会加入全局白名单。"""

import re
from dataclasses import dataclass, replace
from unicodedata import normalize

from ..schemas import Capacity, Claim, Draft, EditIssue, FallbackDetail, ReasonedDraft
from .evidence import Book
from .questions import redact, split_context
from .validation import Decision

# 仅识别明确的整数容量，如“每份最多附加 6 个文件”。不执行模型给出的算式。
_SEPARATOR = re.compile(r"[,;。!?\n]")
_LIMIT = re.compile(
    r"(?:最多|上限|不超过)[^\d,;。!?]{0,8}?(?P<count>[0-9]{1,8})"
    r"(?P<unit>(?:名|个|位|张|份|台|门|条|节|本|人|次)[一-龥]{0,8}|GB|MB)$"
)
_DIGITS = "零一二三四五六七八九"
_COUNT = re.compile(
    r"([0-9]{1,8}|[零一二三四五六七八九两]?十[一二三四五六七八九]?|[零一二三四五六七八九两])(.+)"
)
_ADD = re.compile(r"加|新增|放入|上传|放进|附上|再放|存入")
_NUMBER = r"[0-9零一二三四五六七八九十百千万两]+"
_PROPOSED = re.compile(r"再|还[能可]|想|计划|准备|拟|如果|打算|可以|新增|能否|可否|要加")
_UNCERTAIN = re.compile(
    r"约|大概|至少|不到|不止|多于|少于|左右|将近|接近|减去|移除|删除|扣除|"
    r"分别|各有|包含|其中|算在|计入|不是|并非|不再|剩余|还剩|剩下"
)
_UNSAFE_RULE = re.compile(
    r"不支持|禁止|除非|如果|仅当|否则|不同|可能|需另|临时|示例|例如|权限|仅限|只有|必须|另需|不可|不得|无权|但|时才|除外"
)


def _plain(text: str) -> str:
    return "".join(normalize("NFKC", text).split())


def _integer(value: str) -> int:
    if value.isascii():
        return int(value)
    value = value.replace("两", "二")
    if "十" in value:
        tens, _, ones = value.partition("十")
        return 10 * _DIGITS.index(tens or "一") + _DIGITS.index(ones or "零")
    return _DIGITS.index(value)


@dataclass(frozen=True)
class Bound:
    clause: str
    limit: int
    unit: str

    @property
    def edition(self) -> str:
        # 按分句区分同一原文中的不同套餐，不维护套餐名称词典。
        return self.clause.partition("版")[0] + "版" if "版" in self.clause else ""


def _bounds(text: str) -> list[Bound]:
    return [
        Bound(clause, int(m["count"]), m["unit"])
        for clause in _SEPARATOR.split(_plain(text))
        if (m := _LIMIT.search(clause))
    ]


def _wrong_scope(question: str, text: str, source: str) -> bool:
    """同一来源中的并列上限不得互换，包括只在原问中点明版本的情形。"""
    bounds = _bounds(source)
    editions = {b.edition for b in bounds if b.edition}
    requested = {e for e in editions if e in question}
    for clause in _SEPARATOR.split(_plain(text)):
        owners = {e for e in editions if e in clause}
        for value in re.findall(r"[0-9]+", clause):
            bindings = {b.edition for b in bounds if b.limit == int(value) and b.edition}
            if not bindings:
                continue
            # 并列数字不能用集合相等证明对应关系。客户只问一个对象时不能换答另一个。
            if len(owners) > 1 or (len(requested) == 1 and owners and owners != requested):
                return True
            if len(owners or requested) != 1 or not (owners or requested).intersection(bindings):
                return True
    return False


def _mentions(q: str, unit: str) -> list[re.Match]:
    return list(re.finditer(rf"{_NUMBER}{re.escape(unit)}", q))


def _needs_count(q: str, sources: list[str]) -> list[Bound]:
    """模型漏填 calculation 时，后端仍能从明确的同量纲加法中诊断出缺失。"""
    return [
        b
        for source in sources
        for b in _bounds(source)
        if len(counts := _mentions(q, b.unit)) >= 2 and _ADD.search(q[counts[0].end() :])
    ]


def _infer(q: str, bounds: list[Bound], ref: str) -> Capacity | None:
    applicable = [b for b in bounds if not b.edition or b.edition in q]
    if len(applicable) != 1:
        return None
    bound = applicable[0]
    counts = _mentions(q, bound.unit)
    if len(counts) != 2 or len(bound.clause) > 150 or any(len(m[0]) > 32 for m in counts):
        return None
    return Capacity(ref=ref, rule=bound.clause, current=counts[0][0], increase=counts[1][0])


def _operands(q: str, calc: Capacity, bound: Bound) -> tuple[int, int] | None:
    amounts = []
    for raw in (calc.current, calc.increase):
        match = _COUNT.fullmatch(_plain(raw))
        if not match or match[2] != bound.unit:
            return None
        amounts.append(_integer(match[1]))
    # 在原问题中独立查找两个完整数量，不允许把 115 截成 15、重复消费同一位置，
    # 或在有第三个同类数量时任意选两个。其他计数对象不自动成为操作数。
    matches = _mentions(q, bound.unit)
    if len(matches) != 2 or [m[0] for m in matches] != [
        _plain(calc.current),
        _plain(calc.increase),
    ]:
        return None
    if any(m.start() and q[m.start() - 1] in "+-.0123456789" for m in matches):
        return None
    # 增量前需有新增意图。也允许“能把…的一名…加进…”的倒装。
    intent = q[matches[0].end() : matches[1].start()]
    if (
        not amounts[1]
        or _UNCERTAIN.search(q)
        or not _PROPOSED.search(intent)
        or not _ADD.search(q[matches[0].end() : matches[1].end() + 6])
    ):
        return None
    return amounts[0], amounts[1]


def _apply(q: str, source: str, calc: Capacity) -> str | None:
    bounds = _bounds(source)
    rule = _plain(calc.rule).strip(",;。!?")
    candidates = [b for b in bounds if b.clause == rule]
    if len(candidates) != 1 or _UNSAFE_RULE.search(source):
        return None
    bound = candidates[0]
    if bound.edition and bound.edition not in q:
        return None
    alternatives = [b for b in bounds if b.unit == bound.unit]
    if len(alternatives) > 1 and [b for b in alternatives if b.edition and b.edition in q] != [
        bound
    ]:
        return None
    operands = _operands(q, calc, bound)
    if not operands or operands[0] > bound.limit:
        return None

    current, increase = operands
    total = current + increase
    unit, maximum = bound.unit, f"{bound.limit} {bound.unit}"
    if total > bound.limit:
        outcome = f"无法全部添加。加上后会有 {total} {unit}，超过{bound.edition}上限 {maximum}。"
    elif total == bound.limit:
        outcome = f"可以添加。加上后正好达到{bound.edition}上限 {maximum}。"
    else:
        outcome = f"可以添加。加上后共 {total} {unit}，未超过{bound.edition}上限 {maximum}。"
    # 附加说明始终用原句，不能把其它对象计入本次算式。
    exemptions = [
        part
        for part in _SEPARATOR.split(_plain(source))
        if re.fullmatch(r"[一-龥]{1,10}不占[一-龥]{1,12}", part)
        and bound.unit[1:]
        and bound.unit[1:] in part
    ]
    return "按您提供的数量，" + outcome + "".join(s + "。" for s in exemptions)


def _different_subject(question: str, proposal: ReasonedDraft, book: Book) -> bool:
    """只做反证。多项陈述中，所问对象和表格状态明确分属不同陈述时不套用该分支。"""
    parts = split_context(question)
    context, ask = parts["context"], parts["ask"]
    if len(context) < 2:
        return False
    name = proposal.subject if proposal.subject and proposal.subject[:2] in ask else ask
    # 从被问对象中找出在前文再次出现的最长前缀，不把类别相同当作对象相同。
    subject = next(
        (
            name[:n]
            for n in range(min(len(name), 32), 1, -1)
            if name[:n] in ask and any(name[:n] in s for s in context)
        ),
        None,
    )
    if not subject:
        return False
    for key in proposal.selection().refs:
        raw = book.rows[key].raw.strip()
        if not raw.startswith("|"):
            continue
        label = raw.split("|")[1].strip()
        labels = {label[i : i + 2] for i in range(len(label) - 1)}
        mentions = [s for s in context if any(token in s for token in labels)]
        if mentions and all(subject not in s for s in mentions):
            return True
    return False


def _withhold(item: Decision, reason: EditIssue) -> Decision:
    issue = FallbackDetail(target=item.target, ref=item.rows[0].id, reason=reason, protected=True)
    return Decision(
        item.target, "incomplete_chain", gap="condition", fallback=reason, issues=(issue,)
    )


def validate_proposal(question: str, book: Book, proposal: Draft, decision: Decision) -> Decision:
    """只有经过既有权限、引用、适用范围检查的普通改写能进入。不能覆盖业务裁决。"""
    if decision.reason != "ok" or decision.policy or not decision.rows:
        return decision
    if not isinstance(proposal, ReasonedDraft):
        return decision
    question = redact(question)
    q = _plain(question)
    if any(_plain(span) not in q for span in proposal.conditions) or _different_subject(
        question, proposal, book
    ):
        return _withhold(decision, "condition_mismatch")

    calc = proposal.calculation
    counts = _needs_count(q, [r.text for r in decision.rows])
    if calc or counts:
        if not calc:
            calc = _infer(q, counts, decision.rows[0].id)
            if not calc:
                return _withhold(decision, "invalid_calculation")
        # 只替换单一容量结论，绝不删除其他强制前提。仅允许清除旧的数字差集告警。
        if (
            proposal.kind != "direct"
            or len(proposal.claims) != 1
            or proposal.claims[0].refs != [calc.ref]
            or [r.id for r in decision.rows] != [calc.ref]
            or book.required.get(calc.ref)
            or any(issue.reason != "number_changed" or issue.protected for issue in decision.issues)
        ):
            return _withhold(decision, "invalid_calculation")
        text = _apply(q, book.rows[calc.ref].text, calc)
        if not text:
            return _withhold(decision, "invalid_calculation")
        claim = Claim(text=text, refs=[calc.ref], mode="policy")
        return replace(
            decision,
            claims=(claim,),
            issues=(),
            fallback=None,
            calculation="proposed" if proposal.calculation else "inferred",
        )

    for claim in decision.claims:
        if claim.mode != "draft":
            continue
        source = "。".join(book.rows[k].text for k in claim.refs)
        if _wrong_scope(q, claim.text, source):
            return _withhold(decision, "quantity_scope")
        # 可能性被改成确定性时，保留原文中的限定，不把推测写成事实。
        if (
            "可能" in source
            and "可能" not in claim.text
            and re.search(r"仍会|总会|必然|一定|必定|肯定|会被", claim.text)
        ):
            issue = FallbackDetail(
                target=proposal.target,
                ref=claim.refs[0],
                reason="unsupported_wording",
                protected=True,
            )
            return replace(
                decision,
                fallback="unsupported_edit",
                issues=(issue,),
                claims=tuple(
                    Claim(text=r.text, refs=[r.id], mode="original") for r in decision.rows
                ),
            )
    return decision
