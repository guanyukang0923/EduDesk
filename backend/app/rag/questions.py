"""只提前识别明确的边界和并列提问。保留每个问题的原话供模型联合消歧。"""

import re
from unicodedata import normalize

from ..models import ModelError

_INTERROGATIVE = re.compile("吗|呢|么|是否|能否|如何|多少|多久|几|哪|谁|什么|可否|能不能|会不会")
_BOUNDARY = r"(?<=[，,])|(?=以及|并且|另外)"
_REQUEST = r"(?:帮我|替我|请你)(?:查|看|确认|核实)"
_TARGET = re.compile(
    rf"{_INTERROGATIVE.pattern}|有没有|是不是|可不可以|行不行|顺便|"
    rf"{_REQUEST}(?:一下|下|查|看)?+(?=[^，,。；;？?\s])"
)


def split_questions(text: str) -> dict[int, str]:
    """A0 保留原有问句识别和分隔方式。"""
    return _split(text, _INTERROGATIVE, _BOUNDARY)


def split_targets(text: str, *, merge_statements: bool = False) -> dict[int, str]:
    """A1 保留原句与标点。并列的代查请求和疑问分别编号，条件前缀随首问保留。"""
    parts = _split(text, _TARGET, _BOUNDARY + r"|(?=顺便)")
    if not merge_statements:
        return parts
    # “操作了几项。”中的不定数可能使情境被误拆成前置子问。保留真正的数量提问。
    merged = []
    prefix = ""
    for i, part in parts.items():
        if (
            i < len(parts)
            and part.endswith("。")
            and not _TARGET.search(part.replace("了几", "了"))
        ):
            prefix += part
        else:
            merged.append(prefix + part)
            prefix = ""
    return dict(enumerate(merged, 1))


def _split(text: str, intent: re.Pattern[str], boundary: str) -> dict[int, str]:
    parts = []
    buffer = ""
    for phrase in re.split(r"(?<=[？?；;。\n])", text):
        for item in re.split(boundary, phrase):
            if not item.strip():
                continue
            if buffer and intent.search(buffer) and intent.search(item):
                parts.append(buffer.strip())
                buffer = ""
            buffer += item
        if buffer and intent.search(buffer):
            parts.append(buffer.strip())
            buffer = ""
    if buffer:
        parts.append(buffer.strip())
    if not parts:
        raise ModelError("empty_question")
    if len(parts) > 32:
        raise ModelError("too_many_targets")
    return dict(enumerate(parts, 1))


def account_query(text: str) -> bool:
    """只拦截明确的个案请求。问查询方法、条件假设交给语义选择器。"""
    q = normalize("NFKC", text).strip()
    if re.search("怎么|如何|在哪|如果|假如|假设", q):
        return False
    return bool(
        re.search(r"(?:帮我|替我|请你)(?:查|看|确认|核实)", q)
        or re.search(
            r"(?:老师|同学|我的|我校|我司|账号|我们学校).{0,10}(?:现在|实际|当前|目前|到底)", q
        )
        or re.search(r"(?:现在|实际|当前|目前).{0,8}(?:我的|我校|我司|该账号|我们学校)", q)
    )


_EMAIL = re.compile(r"[a-z0-9._%+-]+[@＠][a-z0-9-]+(?:[.．][a-z0-9-]+)+", re.I)
_MOBILE = re.compile(r"(?<![a-z\d_])(?:\+?86[ -]?)?1[3-9]\d[ -]?\d{4}[ -]?\d{4}(?![a-z\d_])", re.I)
_IDENTIFIER = re.compile(
    r"((?:(?:账[号户]|帐号|订单|工单)(?:\s*(?:编?号|ID))?+|用户\s*(?:编?号|ID)|UID)"
    r"\s*(?:是|为)?\s*[:：#=]?\s*)[a-z\d][a-z\d._-]+",
    re.I,
)


def redact(text: str) -> str:
    """外发前遮盖明显联系方式和带标签的编号。保留问句中的时间、数量等业务条件。"""
    text = re.sub(r"[Ａ-Ｚａ-ｚ０-９＋＿－]", lambda m: normalize("NFKC", m[0]), text)
    text = _EMAIL.sub("[邮箱]", text)
    text = _MOBILE.sub("[手机号]", text)
    return _IDENTIFIER.sub(r"\1[编号]", text)


def clearly_personal(text: str) -> bool:
    """A1 的个案断言保护。只标记有具体对象的实况，不据此跳过检索。"""
    q = "".join(normalize("NFKC", text).split())
    if re.search(r"如果|假[如设定]|要是|[仅单]凭|如何|怎么|怎样|在哪|哪[里儿]|步骤|方法", q):
        return False
    status = r"有没有|是否已|了吗|剩余|还剩|还有[几多]|到期|进度|状态"
    live = r"现在|实际|当前|目前|到底"
    requested = re.search(_REQUEST, q)
    if not requested and not re.search(f"{status}|{live}", q.rstrip(",").rsplit(",", 1)[-1]):
        return False
    if re.search(
        r"我校|我司|本校|本机构|我们(?:的)?(?:学校|公司|机构|团队)|"
        rf"我(?:们)?(?:{live})?(?:还有|还剩|剩余|有没有|有.{{0,8}}权限)|"
        r"(?:我的|这个|该|这笔)(?:账[号户]|帐号|订单|权限|授权|套餐|试用)|"
        r"\[(?:编号|手机号|邮箱)\]",
        redact(q),
    ):
        return True
    # 称呼前要有指向个人的信息，避免把“主讲老师现在……”当作查个人实况。
    subject = re.sub(_REQUEST + r"(?:一下|下|查|看)?", "", q)
    person = re.search(r"([\u4e00-\u9fff]{1,4}|[a-zA-Z]+)(?:老师|教师|同学|女士|先生)", subject)
    return bool(
        person
        and not person[1].endswith(
            ("主讲", "授课", "任课", "协作", "接手", "新", "所有", "每位", "的", "请问", "现在")
        )
    )


def scoped_question(targets: dict[int, str], target: int) -> str:
    """同句后半问继承紧邻前文中逗号前的情境，不把另一个问句的动作带进来。"""
    current = targets[target]
    prior = targets.get(target - 1, "")
    if prior.endswith(("，", ",")) or current.startswith(("以及", "并且")):
        context, sep, _ = prior.replace(",", "，").partition("，")
        if sep and not _INTERROGATIVE.search(context):
            return context + sep + current
    return current


def split_context(question: str) -> dict:
    """保留所有原话，显式区分前文中的多件事和最后询问的对象。"""
    pieces = [s for s in re.split(r"(?<=[，,；;。！？?])", question) if s.strip()]
    return {"context": pieces[:-1], "ask": pieces[-1]}
