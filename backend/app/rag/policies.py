"""对已标注的课节身份、回放权限做额外核对。只接受问题和已召回的原文坐标。"""

import re
from dataclasses import dataclass
from unicodedata import normalize

from ..knowledge.schemas import Fact, Section
from ..knowledge.store import Snapshot

type Line = tuple[str, int]


@dataclass(frozen=True)
class PolicyDecision:
    reason: str
    lines: tuple[Line, ...] = ()
    text: str = ""
    clauses: tuple[tuple[str, Line], ...] = ()


_MISSING = PolicyDecision("missing_evidence")
_CONFLICT = PolicyDecision("conflict")
_CLARIFY = PolicyDecision("clarify")

_GRANTS = {"授予角色", "仅授予角色"}
_BY_ROLE = "凭该课节身份"


def _actions(text: str) -> list[str]:
    actions = []
    if "下载" in text or "存到本地" in text:
        actions.append("下载")
    if "播放" in text or "看回放" in text or "能看" in text:
        actions.append("在线播放")
    return actions


def _evidence(
    facts: list[Fact], sections: dict[str, Section], available: set[Line]
) -> PolicyDecision:
    """同一行可支持多项事实。正文序号与 Markdown 源文件行号不能混用。"""
    lines = {}
    scopes = set()
    for fact in facts:
        section = sections[fact.section_id]
        scopes.add((section.product, section.edition))
        line = (fact.section_id, section.source_lines[fact.body_line - 1])
        if line not in available:
            return _MISSING
        lines[line] = None
    if not lines or len(scopes) != 1:
        return _MISSING
    return PolicyDecision("ok", tuple(lines))


def _permission(
    rules: list[Fact], role: str, action: str, grant: Fact | None, question: str
) -> list[Fact] | PolicyDecision:
    """角色自身权限是必要前提。单独授权只能作为同动作、同资源的条件分支。"""
    # 当前标注约定“转交前已结束的课节”是“已结束的课节”的子集。
    matching = [
        f
        for f in rules
        if f.subject == role
        and f.relation == action
        and (grant is None or grant.scope.endswith(f.scope))
    ]
    base = [f for f in matching if f.condition == _BY_ROLE]
    if not base:
        return _MISSING
    if len(base) != 1:
        return _CONFLICT
    permission = base[0]
    if permission.value not in {"允许", "该身份不授予", "禁止"}:
        return _MISSING
    if grant and permission.value != "允许" and grant.relation != "仅授予角色":
        # 仅知道授予了某个身份，无法排除同一次操作还给了其他授权。
        return _MISSING
    exceptions = [f for f in matching if f.condition != _BY_ROLE and f.scope == permission.scope]
    if not exceptions and "单独授权" in question:
        return _MISSING
    if len({f.condition for f in exceptions}) != len(exceptions):
        return _CONFLICT
    return [permission, *exceptions]


def _answer(
    selected: list[Fact], sections: dict[str, Section], available: set[Line], grant: Fact | None
) -> PolicyDecision:
    decision = _evidence(selected, sections, available)
    if decision.reason != "ok":
        return decision
    # 仅对已证明的身份权限套用限定义务的话术。授予身份及例外完整保留原句。
    sentences = {}
    for fact in selected:
        section = sections[fact.section_id]
        location = (fact.section_id, section.source_lines[fact.body_line - 1])
        if fact is grant or fact.condition != _BY_ROLE:
            sentences[section.lines[fact.body_line - 1]] = location
            continue
        if fact.value == "允许":
            clause = f"{fact.subject}可以{fact.relation}{fact.object}"
        elif fact.value == "该身份不授予":
            clause = f"仅凭{fact.subject}身份不会获得{fact.object}的{fact.relation}权限"
        else:
            clause = f"{fact.subject}不得{fact.relation}{fact.object}"
        sentences[f"对于{fact.scope}，{clause}。"] = location
    return PolicyDecision("ok", decision.lines, "".join(sentences), tuple(sentences.items()))


def check_policy(snapshot: Snapshot, question: str, available: set[Line]) -> PolicyDecision | None:
    """返回 None 表示交给通用流程。个案查询由上游先行拦截。

    先按本版全部标注和原问题确定待证关系，最后才核对候选。模型改引操作说明、
    只引用授予角色的条款，或少选一条例外，都无法改变待证关系。
    """
    q = "".join(normalize("NFKC", question).split()).replace("老师", "教师")
    q = q.replace("已经", "已")
    if not snapshot.facts or any(w in q for w in ("多久", "多大", "多少", "几天", "大小")):
        return None
    # “有权限的教师怎么下载”只问操作。“不问怎么下，只问能否下”仍须核验授权。
    method = any(w in q for w in ("如何", "怎么", "在哪", "入口"))
    if method and not any(w in q for w in ("能否", "能不能", "是否", "有没有", "权限吗")):
        return None
    events = [f for f in snapshot.facts if f.condition == "课程转交生效"]
    grants = [f for f in events if f.relation in _GRANTS and f.object == "课节身份"]
    rights = [f for f in snapshot.facts if f.object == "课节回放"]
    if not grants and not rights:
        return None
    roles = {f.value for f in grants} | {f.subject for f in rights}
    named = [role for role in roles if role in q]
    transfer = "转交" in q or "转给" in q or any(f.subject in q for f in grants)
    if not transfer and not named:
        return None
    sections = {s.section_id: s for s in snapshot.sections}
    actions = _actions(q)
    role_question = "身份" in q or "角色" in q
    change = "授权" in q and any(w in q for w in ("撤销", "延长", "保留"))
    if not actions and not (transfer and (role_question or change)):
        return None
    if actions and "回放" not in q and "录播" not in q:
        return _CLARIFY
    if len(named) > 1:
        return _CLARIFY
    # “没上完”包含“上完”，且历史课也可能尚未结束。先检查否定和进行状态。
    if any(w in q for w in ("进行中", "上课中", "正在上课")):
        return _MISSING
    if re.search(r"(?:未|没(?:有)?)(?:结束|上完)", q):
        return _CLARIFY if transfer else _MISSING
    if actions:
        if "未开始" in q:
            return _MISSING
        # 并列动作都需要各自的依据，不能让已识别的一项代表整组请求。
        clauses = re.split(r"并且?|以及|和|、|再|然后|(?<=下载)后|(?<=回放)后", q)
        if len(clauses) > 1 and not all(_actions(clause) for clause in clauses if clause):
            return _MISSING
    grant = None
    if transfer:
        past = any(w in q for w in ("历史", "已结束", "上完", "之前", "以前"))
        pending = "未开始" in q
        if past == pending:
            return _CLARIFY
        scope = "已结束" if past else "未开始"
        eligible = [f for f in grants if scope in f.scope]
        if not eligible:
            return _MISSING
        if len(eligible) != 1:
            return _CONFLICT
        grant = eligible[0]
        actor = q.replace("新教师", "接手教师")
        if ("教师" in actor and grant.subject not in actor) or "学生" in q or "家长" in q:
            return _MISSING
        if change:
            changes = [
                f
                for f in events
                if f.relation == "授权变更"
                and f.subject == grant.subject
                and f.scope == grant.scope
            ]
            return _evidence(changes, sections, available) if len(changes) <= 1 else _CONFLICT
        if not actions:
            return _evidence([grant], sections, available)
        if named and named[0] != grant.value:
            return _MISSING
        role = grant.value
    else:
        role = named[0]

    selected = [grant] if grant else []
    for action in actions:
        result = _permission(rights, role, action, grant, q)
        if isinstance(result, PolicyDecision):
            return result
        selected.extend(result)
    return _answer(selected, sections, available, grant)
