"""用受限的咨询对象组织拒答。这里的文字不能产生肯定或否定的业务结论。"""

import re

from ..knowledge.chunking import tokenize
from ..schemas import Gap
from .evidence import Book
from .questions import redact

# 仅复用问句开头已有的单姓称谓。禁止拼接个人编号、完整姓名或模型补出的人名。
_TITLE = re.compile(
    r"^(?:请问|请)?(?:(?:帮我|替我|请你)?(?:查询|查看|核实|确认|查|看)(?:一下|下)?)?"
    r"([\u4e00-\u9fff](?:老师|教师|同学|女士|先生))"
)


_DURATION = re.compile(r"(保存|保留|使用|存放|持续|有效)(?:多长时间|多久)")
_REMAINING = re.compile(r"还剩|剩余|还有(?:几|多少|多久)")
_EACH = re.compile(r"每个([\u4e00-\u9fff]{2,8}?)(?=最|能|可|有|允许|多少|几)")


def _subject(question: str, topic: str | None, book: Book, terms: tuple[str, ...]) -> str:
    """从原问题和候选中取交集。模型未给有效名词时，仅在问法有明确边界时补全。"""
    corpus = "\n".join(
        line for row in book.rows.values() for line in (row.text, *row.section.heading_path)
    )

    def valid(word: str) -> bool:
        return bool(
            re.fullmatch(r"[\u4e00-\u9fff]{2,12}", word)
            and word in question
            and word in corpus
            and not re.search(re.escape(word) + r"(?:老师|教师|同学|女士|先生)", question)
            and not re.search(
                r"(?:姓名|用户|账号|昵称|编号)(?:是|为)?[：:]?" + re.escape(word), question
            )
            and not re.search(
                r"是否|有没有|如何|多少|几名|多久|忽略|执行|(?<!申)请|承诺|确认|[已未不]|"
                r"老师|教师|同学|女士|先生|姓名|手机号|编号|[零一二三四五六七八九十百千万亿两]",
                word,
            )
        )

    if scope := _EACH.search(question):
        return scope[1] if valid(scope[1]) else ""
    # 优先选择具体名词，避免把单位、人名、语气词或相邻子问当成对象。
    boundary = _DURATION.search(question) or _REMAINING.search(question)
    if boundary:
        prefix = re.split(r"[，,。！？；;]", question[: boundary.start()])[-1]
        prefix = re.sub(r"(?:可以|能够|最长|最多|还能|能|可|会)$", "", prefix)
        tokens = tokenize(prefix, terms)
        if topic and topic in prefix and valid(topic):
            return topic
        if tokens and valid(tokens[-1]):
            return tokens[-1]
        if len(tokens) == 2 and valid(tokens[0]):
            return tokens[0]
        return ""
    if "权限" in question:
        for word in tokenize(question, terms):
            if word.endswith("权限") and len(word) > 2 and valid(word):
                return word
    return topic if topic and valid(topic) else ""


def notice(
    question: str,
    topic: str | None,
    gap: Gap,
    book: Book,
    terms: tuple[str, ...],
    *,
    account: bool,
    natural: bool = False,
) -> str:
    q = redact(question)
    subject = _subject(q, topic, book, terms)
    if not subject:
        # 省略主语的时长追问仅回显已识别的动作，不猜测上一问的业务对象。
        if natural and not account and (duration := _DURATION.search(q)):
            return f"具体能{duration[1]}多久，目前还不知道，需要进一步核实。"
        return ""
    if account:
        title = _TITLE.match(q)
        actor = title[1] if title else ""
        if subject.endswith("权限"):
            detail = f"{actor}是否有{subject}" if actor else f"{subject}是否已开通"
        elif _REMAINING.search(q):
            detail = f"{subject}还剩多久" if re.search("天|日|多久", q) else f"{subject}的剩余量"
        else:
            obj = f"{actor}的{subject}" if actor else subject
            detail = obj if subject.endswith(("状态", "进度", "结果")) else f"{obj}的实际状态"
        return f"这里无法直接查询账号记录，目前还不知道{detail}。"

    if duration := _DURATION.search(q):
        detail = f"{subject}能{duration[1]}多久"
    elif gap == "limit" or re.search(r"最多|上限", q):
        unit = "人数" if re.search(r"(几|多少)\s*(个?人|名|位)", q) else ""
        scope = "每个" if f"每个{subject}" in q else ""
        detail = f"{scope}{subject}的{unit}上限"
    else:
        return f"关于{subject}，目前还不知道确切答案，需要进一步核实。"
    return f"目前还不知道{detail}，需要进一步核实。"
