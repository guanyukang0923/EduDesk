"""A1 在已核准的原文范围内编辑。引用或证据失败不能通过原文回退绕过。"""

import re
from dataclasses import replace
from unicodedata import normalize

from ..knowledge.store import Snapshot
from ..models import ModelError
from ..schemas import Claim, Draft
from .evidence import Book, Evidence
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


def _faithful(texts: list[str], original: str) -> bool:
    """在完整原句上接受称呼、语序连接等轻量编辑。限定语所在句一律保留。"""
    source = _sentences(original)
    indexes = []
    for text in texts:
        if len(text.splitlines()) != 1:
            return False
        for sentence in _sentences(text):
            # 逐句闭合，不能将未核实的话拆在两条 claim 中拼出一条新断言。
            key = _normal(sentence)
            prior = indexes[-1] if indexes else -1
            match = next(
                (i for i, s in enumerate(source) if i > prior and key and key == _normal(s)), None
            )
            if match is None or _LABEL.findall(sentence) != _LABEL.findall(source[match]):
                return False
            indexes.append(match)
    # 防止去掉条件或例外。含数字、前置条件、权限、否定的原子句禁止省略。
    return bool(indexes) and (len(indexes) == len(source) or not _PROTECTED.search(original))


def _original(row: Evidence) -> Claim:
    return Claim(text=row.text, refs=[row.id], mode="original")


def _guide(question: str, draft: Draft, book: Book) -> Decision:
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
    return Decision(draft.target, "account_required", tuple(rows), claims=tuple(claims))


def _wording(decision: Decision, draft: Draft) -> Decision:
    """单行草稿逐项比较。任一不合格的草稿仅使关联原文整行回退。"""
    if decision.policy and decision.claims:
        return decision
    groups = {}
    for proposal in draft.claims:
        for ref in proposal.refs:
            groups.setdefault(ref, []).append(proposal)
    verified = []
    fallback = None
    for row in decision.rows:
        proposals = groups.get(row.id, [])
        # 补回必要上下文，保留受保护的条款。未经额外核验的跨行推断只展示原文。
        if not proposals or decision.policy:
            verified.append(_original(row))
            continue
        texts = [p.text for p in proposals]
        if any(len(p.refs) != 1 for p in proposals) or not _faithful(texts, row.text):
            fallback = "protected" if _PROTECTED.search(row.text) else "unsupported_edit"
            verified.append(_original(row))
            continue
        if texts == [row.text]:
            verified.append(_original(row))
        else:
            verified.extend(Claim(text=t, refs=[row.id], mode="draft") for t in texts)
    return replace(decision, claims=tuple(verified), fallback=fallback)


def assess(snapshot: Snapshot, book: Book, question: str, draft: Draft) -> Decision:
    choice = draft.selection()
    if any(ref not in book.rows for ref in (*choice.refs, *draft.guide_refs)):
        raise ModelError("invalid_reference")
    if choice.kind == "account" or clearly_personal(question):
        return _guide(question, draft, book)
    evidence = validate(snapshot, book, question, choice)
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
            )
        if scope and any(k not in {r.id for r in evidence.rows} for k in scope):
            rows = {**scope, **{r.id: r for r in evidence.rows}}
            evidence = replace(evidence, rows=tuple(rows.values()))
    return _wording(evidence, draft)
