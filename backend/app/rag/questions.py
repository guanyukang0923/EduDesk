"""只提前识别明确的边界和并列提问。保留每个问题的原话供模型联合消歧。"""

import re
from unicodedata import normalize

from ..models import ModelError

_INTERROGATIVE = re.compile("吗|呢|么|是否|能否|如何|多少|多久|几|哪|谁|什么|可否|能不能|会不会")


def split_questions(text: str) -> dict[int, str]:
    """保留逗号前的情境，两个明显疑问才分开。不给模型删除问题的权限。"""
    parts = []
    buffer = ""
    for phrase in re.split(r"(?<=[？?；;。\n])", text):
        for item in re.split(r"(?<=[，,])|(?=以及|并且|另外)", phrase):
            if not item.strip():
                continue
            if buffer and _INTERROGATIVE.search(buffer) and _INTERROGATIVE.search(item):
                parts.append(buffer.strip())
                buffer = ""
            buffer += item
        if buffer and _INTERROGATIVE.search(buffer):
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


def scoped_question(targets: dict[int, str], target: int) -> str:
    """同句后半问继承紧邻前文中逗号前的情境，不把另一个问句的动作带进来。"""
    current = targets[target]
    prior = targets.get(target - 1, "")
    if prior.endswith(("，", ",")) or current.startswith(("以及", "并且")):
        context, sep, _ = prior.replace(",", "，").partition("，")
        if sep and not _INTERROGATIVE.search(context):
            return context + sep + current
    return current
