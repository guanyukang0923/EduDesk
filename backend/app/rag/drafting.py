"""A1 在已核准的原文范围内编辑。引用或证据失败不能通过原文回退绕过。"""

import re
from dataclasses import replace
from unicodedata import normalize

from ..knowledge.chunking import tokenize
from ..knowledge.store import Snapshot
from ..models import ModelError
from ..schemas import Claim, Draft, EditIssue, FallbackDetail, SearchDraft
from .evidence import Book, Evidence
from .natural import natural_wording
from .notices import notice
from .questions import clearly_personal
from .validation import Decision, validate

# 有条件的规则保留整段。只在普通叙述中允许抽取和轻量措辞变换。
_PROTECTED = re.compile(
    r"\d|授权|权限|付费|退款|金额|扣费|删除|恢复|有效期|起算|到账|不得|禁止|仅限|"
    r"仅|除非|否则|只有|如果|如需|若|不能|不可|不会|无需|不支持|不含|不包含|必须|前提"
)
_GUIDE = re.compile(r"(?:查看|查询|以).{0,40}(?:记录|状态|进度|结果|明细|为准)")
_WRITES = re.compile("删除|发布|提交|修改|转交|确认支付|申请|取消")
_DIRECTIONS = re.compile(r"「[^」]+」|页面|菜单|入口")
_LABEL = re.compile(r"「[^」]+」|【[^】]+】|“[^”]+”")
_METHOD = re.compile(r"怎么|如何|怎样|步骤|流程|在哪|方法|操作顺序")
_BOUNDARY = re.compile(r"(?<=[。！？])")


def _normal(text: str) -> str:
    """只接受可枚举的表述差异，不删除否定词、角色、条件、动作或数字。"""
    text = normalize("NFKC", text).strip().removesuffix("。")
    text = re.sub(r"^(?:您|请您|请|您可以|您可)(?=在|打开|点击|选择|进入|先)", "", text)
    text = text.replace("老师", "教师").replace("可以", "可")
    text = re.sub(r"^您(?=可|需要)", "", text)
    text = re.sub(r"[,，](?:然后|再|接着)", ",", text)
    return text


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in _BOUNDARY.split(text) if s.strip()]


def _edit_issue(texts: list[str], original: str, *, polite: bool = True) -> EditIssue | None:
    """返回首个失败原因。原文风险和失败原因独立，不能由保护词推断改错了什么。"""

    def key(value: str) -> str:
        normalized = _normal(value)
        return normalized.replace(",请先", ",先") if polite else normalized

    source = _sentences(original)
    keys = [key(s) for s in source]
    indexes = []
    for text in texts:
        if len(text.splitlines()) != 1:
            return "multiline"
        for sentence in _sentences(text):
            prior = indexes[-1] if indexes else -1
            value = key(sentence)
            matches = [i for i, k in enumerate(keys) if k == value and value]
            if not matches:
                # 只把能定位到同一原句、但引号内内容变化的情况归为按钮名变化。
                if _LABEL.search(sentence) and any(
                    _LABEL.sub("□", key(s)) == _LABEL.sub("□", value) for s in source
                ):
                    return "label_changed"
                return "sentence_mismatch"
            later = [i for i in matches if i > prior]
            if not later:
                return "sentence_order"
            match = next(
                (i for i in later if _LABEL.findall(sentence) == _LABEL.findall(source[i])), None
            )
            if match is None:
                return "label_changed"
            indexes.append(match)
    if not indexes:
        return "sentence_mismatch"
    if len(indexes) != len(source) and _PROTECTED.search(original):
        return "missing_protected_sentence"
    return None


def _issue(target: int, row: Evidence, reason: EditIssue) -> FallbackDetail:
    return FallbackDetail(
        target=target, ref=row.id, reason=reason, protected=bool(_PROTECTED.search(row.text))
    )


def _original(row: Evidence) -> Claim:
    return Claim(text=row.text, refs=[row.id], mode="original")


def _guide(question: str, draft: Draft, book: Book, terms: tuple[str, ...]) -> Decision:
    # 只交付明确可查的位置，不把其他用户或机构的记录当成当前客户的记录。
    rows = []
    claims = []
    for ref in dict.fromkeys(draft.guide_refs):
        row = book.rows[ref]
        if _WRITES.search(row.text):
            continue
        # 查询入口、查询对象和问句中的线索必须在同一句，避免附带别的数字或操作。
        for sentence in _sentences(row.text):
            if not (_GUIDE.search(sentence) and _DIRECTIONS.search(sentence)):
                continue
            if not any(question[i : i + 2] in sentence for i in range(len(question) - 1)):
                continue
            claims.append(Claim(text=sentence, refs=[ref], mode="guide"))
            rows.append(row)
            break
    return Decision(
        draft.target,
        "account_required",
        tuple(rows),
        claims=tuple(claims),
        notice=notice(question, draft.topic, draft.gap, book, terms, account=True),
    )


def _wording(decision: Decision, draft: Draft, question: str) -> Decision:
    """单行草稿逐项比较。任一不合格的草稿仅使关联原文整行回退。"""
    if decision.policy and decision.claims:
        return decision
    groups = {}
    for proposal in draft.claims:
        for ref in proposal.refs:
            groups.setdefault(ref, []).append(proposal)
    verified = []
    issues = []
    rows = decision.rows
    # 仅对独立的规则答案按模型的主次顺序展示。操作、必要上下文和权限条款保持原顺序。
    if (
        draft.kind == "direct"
        and not decision.policy
        and set(groups) == {r.id for r in rows}
        and not _METHOD.search(question)
        and re.search(r"吗|是否|能否|会不会|可以|几|多少|多久|什么|谁", question)
    ):
        by_id = {r.id: r for r in rows}
        if not any(r.section.required for r in rows):
            rows = tuple(by_id[ref] for ref in groups)
    for row in rows:
        proposals = groups.get(row.id, [])
        # 补回必要上下文，保留受保护的条款。未经额外核验的跨行推断只展示原文。
        if not proposals or decision.policy:
            verified.append(_original(row))
            continue
        texts = [p.text for p in proposals]
        issue = (
            "multi_reference"
            if any(len(p.refs) != 1 for p in proposals)
            else _edit_issue(texts, row.text)
        )
        if issue:
            issues.append(_issue(draft.target, row, issue))
            verified.append(_original(row))
            continue
        if texts == [row.text]:
            verified.append(_original(row))
        else:
            verified.extend(Claim(text=t, refs=[row.id], mode="draft") for t in texts)
    # 保留原有分类，历史统计仍能按子问计数。新诊断精确到每次回退的证据行。
    fallback = None
    if issues:
        fallback = "protected" if any(i.protected for i in issues) else "unsupported_edit"
    return replace(
        decision, rows=rows, claims=tuple(verified), fallback=fallback, issues=tuple(issues)
    )


_INDIRECT = re.compile(r"刚才|刚刚|上一步|(?:这|那)(?:个|次|一)?(?:步|操作|按钮|功能|选项)")
_AUDIO = re.compile(r"声音|音量|静音|有声|无声|没声|听|外放|收音|麦克风|话筒|耳机|扬声器")


def _needs_operation(question: str, evidence: Decision, terms: tuple[str, ...]) -> bool:
    """对省略操作对象的指代问句做反证检查。词面重合本身不能授予回答资格。"""
    if not _INDIRECT.search(question) or evidence.policy or evidence.reason != "ok":
        return False
    words = {
        w
        for w in tokenize(question, terms)
        if len(w) > 1
        and not _INDIRECT.search(w)
        and w
        not in {"操作", "按钮", "功能", "确认", "点击", "怎么", "如何", "页面", "这个", "那个"}
    }
    return not any(word in row.text.casefold() for word in words for row in evidence.rows)


def assess(
    snapshot: Snapshot,
    book: Book,
    question: str,
    draft: Draft,
    *,
    policy_checked: bool = False,
    natural: bool = False,
) -> Decision:
    choice = draft.selection()
    if any(ref not in book.rows for ref in (*choice.refs, *draft.guide_refs)):
        raise ModelError("invalid_reference")
    if choice.kind == "account" or clearly_personal(question):
        return _guide(question, draft, book, snapshot.manifest.terms)
    evidence = validate(
        snapshot,
        book,
        question,
        choice,
        cautions=bool(_METHOD.search(question)),
        policy_checked=policy_checked,
    )
    if evidence.reason == "clarify" and evidence.gap == "symptom" and not _AUDIO.search(question):
        # 模型把通用故障标作 symptom 时，不向没有提及音频的用户追问听音方向。
        return replace(evidence, gap="operation")
    # A2 的未解操作也可能只是指代不清，不能因为模型填写 unknown 就放弃澄清。
    if (
        isinstance(draft, SearchDraft)
        and draft.kind == "unknown"
        and draft.gap in {"rule", "condition", "operation"}
        and not draft.lookup
        and re.search(r"上一步|(?:这|那)(?:个|次|一)?(?:步|操作|按钮|选项)", question)
        and _METHOD.search(question)
        and not any(term in question for term in snapshot.manifest.terms)
    ):
        return Decision(draft.target, "clarify", gap="operation")
    if _needs_operation(question, evidence, snapshot.manifest.terms):
        return Decision(draft.target, "clarify", gap="operation")
    if evidence.reason in {
        "missing_evidence",
        "missing_value",
        "missing_duration",
        "scope_mismatch",
        "incomplete_chain",
    }:
        return replace(
            evidence,
            notice=notice(
                question,
                draft.topic,
                draft.gap,
                book,
                snapshot.manifest.terms,
                account=False,
                natural=natural,
            ),
        )
    if evidence.reason != "ok":
        return evidence
    # 操作入口不能授予资格。恢复同任务的显式前提，权限问法只展示限制。
    if not evidence.policy:
        scope = {
            k: book.rows[k]
            for ref in choice.refs
            for k in (ref, *book.required.get(ref, ()))
            if book.rows[k].text.startswith(("适用人员：", "适用范围：", "权限要求："))
            and re.search("仅|只有", book.rows[k].text)
        }
        if (
            scope
            and re.search(r"可以|有权|能否|能不能|谁能|谁可", question)
            and any(re.search("点击|选择|打开|进入", book.rows[k].text) for k in choice.refs)
            and not re.search("怎么|如何|在哪", question)
        ):
            return Decision(
                draft.target,
                "ok",
                tuple(scope.values()),
                claims=tuple(_original(r) for r in scope.values()),
                fallback="qualification",
                issues=tuple(
                    _issue(draft.target, book.rows[k], "qualification")
                    for k in choice.refs
                    if k not in scope
                ),
            )
        if scope and any(k not in {r.id for r in evidence.rows} for k in scope):
            rows = {**scope, **{r.id: r for r in evidence.rows}}
            evidence = replace(evidence, rows=tuple(rows.values()))
        if natural:
            # 问操作时保留显式资格前提。仅询问规则或结果时允许省略无关操作背景。
            needed = tuple(scope) if draft.kind == "steps" or _METHOD.search(question) else ()
            return natural_wording(evidence, draft, required=needed)
    return _wording(evidence, draft, question)
