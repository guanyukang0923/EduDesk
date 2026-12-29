"""证据只来自当前快照成功展开的正文。标题可帮助理解上下文，没有引用编号。"""

import re
from dataclasses import dataclass

from ..knowledge.schemas import Section
from ..knowledge.store import Snapshot
from .retrieval import Hit

type Location = tuple[str, int]  # 章节 ID 和 Markdown 源文件的实际行号，非正文偏移


@dataclass(frozen=True)
class Evidence:
    id: str
    section: Section
    line: int
    raw: str
    text: str

    @property
    def location(self) -> Location:
        return self.section.section_id, self.line


@dataclass
class Book:
    rows: dict[str, Evidence]
    # 当操作步骤依赖同一任务的前提和注意事项时，随答案一起保留。
    required: dict[str, tuple[str, ...]]
    kb_version: str | None = None

    def prompt_rows(self) -> list[dict]:
        groups = {}
        for row in self.rows.values():
            section = row.section
            group = groups.setdefault(
                section.section_id,
                {
                    "path": section.heading_path,
                    "product": section.product,
                    "edition": section.edition,
                    "required": section.required,
                    "lines": {},
                },
            )
            group["lines"][row.id] = row.text
        return list(groups.values())


def _plain(line: str) -> str:
    # 原始 Markdown 另存，复制话术只清除外层展示标记。整行保留，避免裁掉限定词。
    line = re.sub(r"^\*\*([^*：:]{1,12})\*\*\s+", r"\1：", line)
    line = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", line).replace("**", "").strip()
    line = re.sub(r"^(?:答复|回答|答|A)\s*[：:]\s*", "", line)
    return re.sub(r"^(?:[-*+] |\d+[.] )", "", line).strip()


def _body(section: Section):
    header = None
    for line, raw in zip(section.source_lines, section.lines, strict=True):
        text = _plain(raw)
        if not text:
            continue
        if text.startswith("|") and text.endswith("|"):
            cells = [s.strip() for s in text[1:-1].split("|")]
            if all(re.fullmatch(r":?-+:?", s) for s in cells):
                continue
            if header is None:
                header = cells
                continue
            if len(header) == len(cells):
                text = "。".join(f"{k}：{v}" for k, v in zip(header, cells, strict=True)) + "。"
        else:
            header = None
        yield line, raw, text


def make_book(snapshot: Snapshot, hits: tuple[Hit, ...], *, base: Book | None = None) -> Book:
    """按完整章节追加，保留第一轮编号、共享条件及旧证据集合。"""
    sections = {s.section_id: s for s in snapshot.sections}
    rows = base.rows.copy() if base else {}
    required = base.required.copy() if base else {}
    indexed: dict[str, list[str]] = {}
    if base and base.kb_version not in (None, snapshot.manifest.kb_version):
        raise ValueError("两轮知识版本不一致")
    for key, row in rows.items():
        sid = row.section.section_id
        if sections.get(sid) != row.section:
            raise ValueError("首轮原文定位不一致")
        indexed.setdefault(sid, []).append(key)
    next_id = max((int(key[1:]) for key in rows), default=0) + 1
    for hit in hits:
        if not hit.context.complete:
            continue
        focus, *shared = hit.context.parts
        for part in hit.context.parts:
            sid = part.section_id
            section = sections[sid]
            # complete 表示整节回读成功。不能凭一个行号把截断或错版的正文变成证据。
            if part.source_lines != section.source_lines or part.text != "\n".join(section.lines):
                raise ValueError("原文定位不一致")
            if sid in indexed:
                continue
            indexed[sid] = []
            for number, raw, text in _body(section):
                key = f"E{next_id}"
                next_id += 1
                rows[key] = Evidence(key, section, number, raw, text)
                indexed[sid].append(key)
        for key in indexed[focus.section_id]:
            required[key] = tuple(k for p in shared for k in indexed[p.section_id])
    return Book(rows, required, snapshot.manifest.kb_version)
