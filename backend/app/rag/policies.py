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


@dataclass(frozen=True)
class PolicyDiagnosis:
    """待回读坐标只供检索使用。原文不足时 decision 不含可发布结论。"""

    decision: PolicyDecision
    missing: tuple[Line, ...] = ()
    terms: tuple[str, ...] = ()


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
) -> PolicyDiagnosis:
    """同一行可支持多项事实。正文序号与 Markdown 源文件行号不能混用。"""
    lines = {}
    scopes = set()
    for fact in facts:
        section = sections[fact.section_id]
        scopes.add((section.product, section.edition))
        line = (fact.section_id, section.source_lines[fact.body_line - 1])
        lines[line] = None
    if not lines or len(scopes) != 1:
        return PolicyDiagnosis(_MISSING)
    missing = tuple(line for line in lines if line not in available)
    if missing:
        return PolicyDiagnosis(_MISSING, missing)
    return PolicyDiagnosis(PolicyDecision("ok", tuple(lines)))


def _permission(
    rules: list[Fact], role: str, action: str, grant: Fact | None, question: str, *, later: bool
) -> list[Fact] | PolicyDecision:
    """角色自身权限是必要前提。单独授权只能作为同动作、同资源的条件分支。"""
    # 当前标注约定“转交前已结束的课节”是“已结束的课节”的子集。
    matching = [
        f
        for f in rules
        if f.subject == role
        and f.relation == action
        and (f.scope == "已结束的课节" if later else grant is None or grant.scope.endswith(f.scope))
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
    selected: list[Fact],
    sections: dict[str, Section],
    available: set[Line],
    grant: Fact | None,
    *,
    later: bool,
) -> PolicyDiagnosis:
    proof = _evidence(selected, sections, available)
    if proof.decision.reason != "ok":
        return proof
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
        if later:
            # 身份延续仅是提问中的假设，不能声称转交会永久授予该身份。
            sentences[f"如果之后没有更换教师，等该课节结束并生成回放后，{clause}。"] = location
        else:
            sentences[f"对于{fact.scope}，{clause}。"] = location
    return PolicyDiagnosis(
        PolicyDecision("ok", proof.decision.lines, "".join(sentences), tuple(sentences.items()))
    )


def check_policy(snapshot: Snapshot, question: str, available: set[Line]) -> PolicyDecision | None:
    """A0/A1 单轮基线不启用跨时间推理。"""
    report = _diagnose(snapshot, question, available, a2=False)
    return report.decision if report else None


def diagnose_policy(
    snapshot: Snapshot, question: str, available: set[Line]
) -> PolicyDiagnosis | None:
    """A2 按原问题和本版事实诊断，不依赖生成模型是否主动要求补查。

    返回 None 表示未启用该规则核验。个案由上游先行拦截。
    """
    return _diagnose(snapshot, question, available, a2=True)


def _single_time(q: str, transfer: bool, actions: list[str]) -> str | PolicyDecision:
    # “没上完”包含“上完”，且历史课也可能尚未结束。先检查否定和进行状态。
    if any(w in q for w in ("进行中", "上课中", "正在上课")):
        return _MISSING
    if re.search(r"(?:未|没(?:有)?)(?:结束|上完)", q):
        return _CLARIFY if transfer else _MISSING
    if actions and ("未开始" in q or _unsupported_actions(q)):
        return _MISSING
    if transfer:
        past = any(w in q for w in ("历史", "已结束", "上完", "之前", "以前"))
        pending = "未开始" in q
        if past == pending:
            return _CLARIFY
        return "已结束" if past else "未开始"
    return ""


def _unsupported_actions(q: str) -> bool:
    """并列动作都需要各自的依据，不能让已识别的一项代表整组请求。"""
    clauses = re.split(r"并且?|以及|和|、|再|然后|(?<=下载)后|(?<=回放)后", q)
    return len(clauses) > 1 and not all(_actions(clause) for clause in clauses if clause)


# “之前”需要有参照点，开课之前和转交之前对应不同状态。“没上完”也不等于“还没上”。
_NOT_STARTED = re.compile(
    r"(?:未|没(?:有)?)(?:开(?!启|通)(?:始|课)?|上(?!完|传|线|架|交|到))"
    r"|(?:开课|上课|开始|(?<![下完结])课)[之以]?前"
)
_HISTORY = re.compile(
    r"历史|(?:转交|转给)(?:生效|成功)?(?:[之以]?前|时)[^等待后]{0,12}(?:结束|上完|下课|完课)"
    r"|(?:结束|上完|下课|完课).{0,12}(?:转交|转给)"
    r"|(?:之前|以前|原来|此前).{0,6}(?:上完|结束|回放|录播|授权)"
    r"|(?:转交|转给)前的(?:课节|课|课程)?(?:的)?(?:回放|录播)"
)
_OTHER_LESSON = re.compile(
    r"(?:别的|其[他它]|不同|另外|另一|非本|下[一1]?节|上[一1]?节).{0,6}(?:课|班|回放|录播)"
)
_SAME_TEACHER = re.compile(
    r"(?:未|没(?:有)?|不)(?:再)?(?:更)?换(?:过)?(?:主讲|任课|授课)?(?:教师|人)"
    r"|(?:教师|主讲)(?:一直)?(?:未变|不变|没(?:有)?变|没(?:有)?换)"
    r"|(?:还是|仍然?是|一直是)(?:同一[名位]?|接手)教师"
)
_FINISHED = re.compile(r"结束|上完|下课|(?<![开上])课后|完课")


def _timing(q: str, transfer: bool, actions: list[str]) -> tuple[str, bool] | PolicyDecision:
    """返回转交适用状态和是否另有明确的课后操作时点。"""
    if actions and _OTHER_LESSON.search(q):
        return _MISSING
    if re.search(r"讲了?一半|上了?一半|上课途中|课中转交|正在上课|上课中|进行中", q):
        return _MISSING
    start = _NOT_STARTED.search(q)
    if not start:
        if transfer and re.search(
            r"(?:结束|上完|下课|完课)[之以]?前|(?:未|没(?:有)?)(?:上完|结束)", q
        ):
            return _CLARIFY
        # 只知道课后要下载，不能反推转交时已结束。“再转交”描述时序，非并列动作。
        if transfer and not _HISTORY.search(q):
            return _CLARIFY
        status = _single_time(re.sub(r"再(?=转交|转给)", "", q), False, actions)
        if isinstance(status, PolicyDecision):
            return status
        return ("已结束" if transfer else ""), False
    if not transfer:
        return _MISSING
    if "历史" in q or _FINISHED.search(q, 0, start.start()):
        return _CLARIFY
    if not actions:
        return "未开始", False
    if re.search(r"(?:未|没(?:有)?)(?:结束|上完|生成)|(?:结束|上完|下课|生成)[以之]?前", q):
        return _MISSING
    remaining, stable = _SAME_TEACHER.subn("", q[start.end() :])
    if re.search(r"换.{0,5}教师|换人|再次转交|又转交|教师被换", remaining):
        return _MISSING
    if not stable:
        return _CLARIFY
    # 只解析课后询问的动作，避免把“没再换教师”“结束并生成”当作并列请求。
    action = re.search(r"下载|存到本地|播放|看回放|能看", q)
    if not action or not _FINISHED.search(q, start.end(), action.start()):
        return _CLARIFY
    if _unsupported_actions(q[action.start() :]):
        return _MISSING
    return "未开始", True


def _diagnose(
    snapshot: Snapshot, question: str, available: set[Line], *, a2: bool
) -> PolicyDiagnosis | None:
    q = "".join(normalize("NFKC", question).split()).replace("老师", "教师")
    q = q.replace("已经", "已")
    if a2:
        q = q.replace("交接", "转交").replace("移交", "转交")
    if not snapshot.facts or any(w in q for w in ("多久", "多大", "多少", "几天", "大小")):
        return None
    # “有权限的教师怎么下载”只问操作。“不问怎么下，只问能否下”仍须核验授权。
    method = any(w in q for w in ("如何", "怎么", "在哪", "入口"))
    if a2 and re.search(r"从哪|哪里|哪儿|步骤|怎样|路径|按钮|点哪|哪个菜单|什么地方", q):
        method = True
    if a2 and method and re.search(r"(?:是否有|有没有|能否找到).{0,12}(?:入口|路径|按钮)", q):
        if not re.search(r"(?:有没有|是否有)(?:下载|播放)?权限|能不能(?:下载|播放)", q):
            return None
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
        return PolicyDiagnosis(_CLARIFY)
    if len(named) > 1:
        return PolicyDiagnosis(_CLARIFY)
    timing = _timing(q, transfer, actions) if a2 else _single_time(q, transfer, actions)
    if isinstance(timing, PolicyDecision):
        return PolicyDiagnosis(timing)
    scope, later = timing if isinstance(timing, tuple) else (timing, False)
    grant = None
    if transfer:
        eligible = [f for f in grants if scope in f.scope]
        if not eligible:
            return PolicyDiagnosis(_MISSING)
        if len(eligible) != 1:
            return PolicyDiagnosis(_CONFLICT)
        grant = eligible[0]
        actor = q.replace("新教师", "接手教师")
        if ("教师" in actor and grant.subject not in actor) or "学生" in q or "家长" in q:
            return PolicyDiagnosis(_MISSING)
        if change:
            changes = [
                f
                for f in events
                if f.relation == "授权变更"
                and f.subject == grant.subject
                and f.scope == grant.scope
            ]
            return (
                _evidence(changes, sections, available)
                if len(changes) <= 1
                else PolicyDiagnosis(_CONFLICT)
            )
        if not actions:
            return _evidence([grant], sections, available)
        if named and named[0] != grant.value:
            return PolicyDiagnosis(_MISSING)
        role = grant.value
    else:
        role = named[0]

    selected = [grant] if grant else []
    for action in actions:
        result = _permission(rights, role, action, grant, q, later=later)
        if isinstance(result, PolicyDecision):
            # 标注被撤下或不完整时，可按已证实的角色查原文，仍须通过同一规则核验。
            if (
                a2
                and result == _MISSING
                and grant
                and re.fullmatch(r"[\u4e00-\u9fff]{2,14}", role)
                and role in sections[grant.section_id].lines[grant.body_line - 1]
                and _evidence([grant], sections, available).decision.reason == "ok"
                and not any(
                    f.subject == role and f.relation == action and f.condition == _BY_ROLE
                    for f in rights
                )
            ):
                return PolicyDiagnosis(_MISSING, terms=(role, "回放", action))
            return PolicyDiagnosis(result)
        selected.extend(result)
    return _answer(selected, sections, available, grant, later=later)


def linked_permission(
    snapshot: Snapshot,
    origins: set[Line],
    question: str,
    context: str,
    available: set[Line],
    *,
    gate: str = "",
    guide_doc: str = "",
) -> PolicyDiagnosis | None:
    """沿上游已核验的授予规则查角色权限。待回读坐标能规划缺口，不能发布答案。"""
    if not origins:
        return None
    sections = {s.section_id: s for s in snapshot.sections}
    grants = [
        f
        for f in snapshot.facts
        if f.relation in _GRANTS
        and f.object == "课节身份"
        and f.condition == "课程转交生效"
        and (f.section_id, sections[f.section_id].source_lines[f.body_line - 1]) in origins
    ]
    if len(grants) != 1:
        return None
    # 去掉 scoped_question 复制的逗号前情境，再核对当前子问自身的主语和时点。
    prefix, comma, _ = context.replace(",", "，").partition("，")
    q = question.removeprefix(prefix + comma) if comma else question
    q = q.replace("老师", "教师")
    rights = [f for f in snapshot.facts if f.object == "课节回放"]
    actions = _actions(q)
    # 没有入口证据时必须有明确的权限问题，不能拿角色规则回答纯操作问题。
    if not gate and not (actions and re.search(r"能|可以|可否|权限|有权|是否|凭", q)):
        return None
    grant = grants[0]
    # 模型声明只能收紧发布条件。接续上一身份需有明确指代，或同一句省略
    # 主语的操作问句。独立的新问题即使引用同一个入口也不继承授予。
    same_role = re.match(r"^(?:只|仅|光)?(?:凭|靠|以)?(?:该|这[个种]?|此|上述)身份", q)
    method = context.endswith(("，", ",")) and re.match(
        r"^(?:那|请问|我)?(?:从哪|在哪|哪里|哪儿|如何|怎么|怎样|点哪)", q
    )
    if (
        not (same_role or (gate and method))
        or _OTHER_LESSON.search(q)
        or isinstance(_timing(q, False, actions), PolicyDecision)
        or _NOT_STARTED.search(q)
        or any(f.subject in q and f.subject != grant.value for f in rights)
        or not any(w in q + context for w in ("回放", "录播"))
    ):
        return PolicyDiagnosis(_MISSING)
    if gate:
        # 前提由操作原文限定。只在同一份操作手册中消歧，不用“播放”推断下载。
        matches = {
            f.relation
            for f in rights
            if f.relation.endswith(gate) and sections[f.section_id].doc_id == guide_doc
        }
        if len(matches) != 1:
            return PolicyDiagnosis(_MISSING)
        expected = actions or (_actions(context) if method else [])
        if expected and set(expected) != matches:
            return PolicyDiagnosis(PolicyDecision("scope_mismatch"))
        actions = sorted(matches)
    selected = [grant]
    for action in actions:
        result = _permission(rights, grant.value, action, grant, q, later=False)
        if isinstance(result, PolicyDecision):
            return PolicyDiagnosis(result)
        selected.extend(result)
    return _answer(selected, sections, available, grant, later=False)
