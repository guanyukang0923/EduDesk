"""在原文坐标内切分。独立保存正文和检索文本，后者可带标题与 FAQ 问句。"""

import logging
import re
from collections.abc import Iterator
from functools import lru_cache

import jieba

from .parser import MARKDOWN
from .schemas import Chunk, KnowledgeError, Section, digest

TARGET = 450
MAX_CHARS = 800
OVERLAP = 50
PIPELINE = "markdown-structure-v1"
VECTOR_REVISION = "text-v1/l2-f32"
type Span = tuple[tuple[int, ...], str]


def platforms(text: str) -> set[str]:
    """只认明确提到的操作系统，不用「电脑」之类泛称推断具体平台。"""
    names = {
        "mac": r"(?<![a-z])mac(?:os)?(?![a-z])|苹果电脑",
        "windows": r"(?<![a-z])windows(?![a-z])",
    }
    return {name for name, pattern in names.items() if re.search(pattern, text.casefold())}


@lru_cache(maxsize=2)
def _dictionary(terms: tuple[str, ...]) -> jieba.Tokenizer:
    jieba.setLogLevel(logging.WARNING)
    tokenizer = jieba.Tokenizer()
    tokenizer.initialize()
    for word in terms:
        tokenizer.add_word(word)
    return tokenizer


def tokenize(text: str, terms: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(
        token
        for token in _dictionary(terms).cut(text.casefold(), HMM=False)
        if any(c.isalnum() for c in token)
    )


def _long_line(number: int, line: str) -> Iterator[Span]:
    """优先在整句之间断开。无可用标点的长串才保留重叠。"""
    start = 0
    while len(line) - start > MAX_CHARS:
        window = line[start : start + MAX_CHARS]
        marks = [m.end() for m in re.finditer(r"[。！？；]", window)]
        end = marks[-1] if marks and marks[-1] >= TARGET // 2 else MAX_CHARS
        yield (number,), window[:end]
        start += end - (OVERLAP if end == MAX_CHARS else 0)
    yield (number,), line[start:]


def _blocks(section: Section) -> Iterator[list[int]]:
    """保留同一列表、表格、自然段的正文行。索引均为节内行下标。"""
    group: list[int] = []
    previous = None
    for i, line in enumerate(section.lines):
        kind = "paragraph"
        if line.lstrip().startswith("|"):
            kind = "table"
        elif re.match(r"\s*(?:\d+[.)]|[-*+])\s+", line):
            kind = "list"
        if group and (
            previous != kind or section.source_lines[i] != section.source_lines[i - 1] + 1
        ):
            yield group
            group = []
        group.append(i)
        previous = kind
    if group:
        yield group


def split_section(section: Section) -> Iterator[Span]:
    def span(ids: list[int]) -> Span:
        return (
            tuple(section.source_lines[i] for i in ids),
            "\n".join(section.lines[i] for i in ids),
        )

    if len("\n".join(section.lines)) <= MAX_CHARS:
        yield span(list(range(len(section.lines))))
        return

    pending: list[int] = []
    for block in _blocks(section):
        text = span(block)[1]
        if pending and (
            len(span(pending + block)[1]) > MAX_CHARS or len(span(pending)[1]) >= TARGET
        ):
            yield span(pending)
            pending = []
        if len(text) <= MAX_CHARS:
            pending.extend(block)
            continue
        # 长表只按行拆，每组重复表头及分隔行。超长单元格留给维护者审核。
        table = text.lstrip().startswith("|") and len(block) >= 2
        header = block[:2] if table else []
        batch = header.copy()
        for i in block[len(header) :]:
            if len(span(header + [i])[1]) > MAX_CHARS:
                if table:
                    raise KnowledgeError(f"{section.section_id} 表格单行过长，请拆分后复核")
                if batch:
                    yield span(batch)
                    batch = []
                yield from _long_line(section.source_lines[i], section.lines[i])
                continue
            if len(span(batch + [i])[1]) > MAX_CHARS:
                yield span(batch)
                batch = header.copy()
            batch.append(i)
        if batch:
            yield span(batch)
    if pending:
        yield span(pending)


def _image_captions(text: str) -> str:
    if "![" not in text:
        return text
    captions = []
    for token in MARKDOWN.parseInline(text):
        for item in token.children or ():
            if item.type in {"text", "code_inline", "image"}:
                captions.append(item.content)
            if item.type in {"hardbreak", "softbreak"}:
                captions.append("\n")
    result = "".join(captions)
    if "![" in result:
        raise KnowledgeError("图片引用无法完整解析，请检查原文或缩短链接")
    return result


def make_chunks(
    sections: list[Section],
    terms: tuple[str, ...],
    model: str,
    dimensions: int,
    revision: str = VECTOR_REVISION,
) -> list[Chunk]:
    chunks = []
    for section in sections:
        if section.image_only:
            continue
        parts = list(split_section(section))
        prefix = f"{section.product} {section.edition}\n" + " > ".join(section.heading_path)
        for n, (numbers, original) in enumerate(parts, start=1):
            chunk_id = section.section_id if len(parts) == 1 else f"{section.section_id}:{n}"
            # 保留图注，不向外部模型发送图片 URL。
            content = _image_captions(original)
            retrieval = f"{prefix}\n{content}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    section_id=section.section_id,
                    parent_id=section.parent_id,
                    source_lines=numbers,
                    original_text=original,
                    retrieval_text=retrieval,
                    tokens=tokenize(retrieval, terms),
                    embedding_key=digest(model, dimensions, revision, retrieval),
                )
            )
    if not chunks:
        raise KnowledgeError("没有可检索的正文")
    return chunks
