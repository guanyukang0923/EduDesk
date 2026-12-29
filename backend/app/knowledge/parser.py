"""解析受控目录中的 Markdown。保留实际正文行号，标题只参与定位与召回。"""

import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import yaml
from markdown_it import MarkdownIt

from .schemas import Document, KnowledgeError, Section, digest

MARKDOWN = MarkdownIt("commonmark").enable("table")
QUESTION = re.compile(r"^\s*(?:\*\*)?(?:问题|问|Q)(?:\*\*)?\s*[：:](?:\*\*)?\s*(.+)$")
ANSWER = re.compile(r"^\s*(?:\*\*)?(?:答复|回答|答|A)(?:\*\*)?\s*[：:](?:\*\*)?\s*\S")
CONTEXT = (
    "适用人员",
    "适用范围",
    "前提",
    "前置条件",
    "注意事项",
    "限制",
    "例外",
    "先检查",
    "先确认",
    "现象描述",
    "复测",
    "权限要求",
    "操作前",
)


@dataclass
class Heading:
    level: int
    title: str
    anchor: str
    task: str


def _metadata(lines: list[str], filename: str) -> tuple[Document, int]:
    try:
        if lines[0].strip() != "---":
            raise ValueError
        end = lines.index("---", 1)
        return Document.model_validate(yaml.safe_load("\n".join(lines[1:end]))), end + 1
    except (IndexError, ValueError, yaml.YAMLError):
        raise KnowledgeError(f"{filename} 缺少有效文首元数据") from None


def parse_document(path: Path) -> list[Section]:
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    doc, offset = _metadata(lines, path.name)
    body = lines[offset:]
    tokens = MARKDOWN.parse("\n".join(body))
    headings = {}
    images = defaultdict(list)
    paragraphs = set()
    for i, token in enumerate(tokens):
        if not token.map:
            continue
        start, end = token.map
        if token.type == "heading_open" and token.level == 0:
            headings[start] = (end, int(token.tag[1]), tokens[i + 1].content.strip())
        if token.type == "paragraph_open" and token.level == 0:
            paragraphs.update(range(start, end))
        if token.type == "inline":
            row = start
            for item in token.children or ():
                if item.type in {"softbreak", "hardbreak"}:
                    row += 1
                if item.type == "image":
                    images[row].append(item.attrGet("src") or "")

    if not headings:
        raise KnowledgeError(f"{path.name} 缺少文档标题")
    first = min(headings)
    if any(line.strip() for line in body[:first]) or headings[first][1] != 1:
        raise KnowledgeError(f"{path.name} 正文应以一级文档标题开始")
    _, _, title = headings[first]
    if not title:
        raise KnowledgeError(f"{path.name} 标题为空")

    sections: list[Section] = []
    seen: set[str] = set()
    stack = [Heading(0, title, doc.doc_id, doc.doc_id)]
    positions = list(headings)
    # 例如整页只有一个操作，H3「适用人员」「注意事项」「步骤」共同描述它。
    outer_level = min((headings[n][1] for n in positions[1:]), default=1)
    single_task = outer_level > 1 and any(
        depth == outer_level and label.startswith(CONTEXT) for _, depth, label in headings.values()
    )
    for index, start in enumerate(positions):
        end, level, name = headings[start]
        stop = positions[index + 1] if index + 1 < len(positions) else len(body)
        if start != first:
            while stack[-1].level >= level:
                stack.pop()
            if not name:
                raise KnowledgeError(f"{path.name} 标题为空")
            match = re.match(rf"^({re.escape(doc.doc_id)}-[\w-]+)\s+(.+)$", name)
            anchor = match[1] if match else f"{stack[-1].anchor}.{digest(name)[:12]}"
            # 同级业务操作可以用 H1 或 H2。跳级的 H3/H4 继续归属当前任务。
            new_task = match or (len(stack) == 1 and not single_task)
            task = anchor if new_task else stack[-1].task
            stack.append(Heading(level, match[2] if match else name, anchor, task))
        current = stack[-1]
        if current.anchor in seen:
            raise KnowledgeError(f"{path.name} 重复章节 {current.anchor}")
        seen.add(current.anchor)
        heading_path = tuple(h.title for h in stack)
        rows = [j for j in range(end, stop) if body[j].strip()]
        if not rows:
            if stop == len(body) or (start != first and headings[stop][1] <= level):
                raise KnowledgeError(f"{current.anchor} 没有正文")
            continue

        # FAQ 的问题进入标题路径，证据只能来自答复。保留多段回答和列表。
        questions = {j: m[1] for j in rows if j in paragraphs and (m := QUESTION.match(body[j]))}
        if doc.kind == "faq" and not questions and not current.title.endswith(("?", "？")):
            raise KnowledgeError(f"{current.anchor} 无法识别 FAQ 问题与答复")
        if questions and rows[0] != min(questions):
            raise KnowledgeError(f"{current.anchor} 问答前的说明应单列章节")
        starts = list(questions) or [rows[0]]
        for j, next_j in zip(starts, [*starts[1:], stop], strict=True):
            ids = [n for n in rows if j <= n < next_j and n not in questions]
            section_id, parent_id = current.anchor, current.task
            route = heading_path
            if questions:
                if not ids or not ANSWER.match(body[ids[0]]):
                    raise KnowledgeError(f"{path.name} 第 {j + offset + 1} 行问题缺少答复")
                section_id = parent_id = f"{current.anchor}.q{digest(questions[j])[:12]}"
                route = (*route, questions[j])
            original = tuple(body[n] for n in ids)
            is_intro = (
                current.anchor == current.task and stop < len(body) and headings[stop][1] > level
            )
            required = not questions and (current.title.startswith(CONTEXT) or is_intro)
            links = tuple(link for n in ids for link in images[n])
            image_only = bool(links) and all(
                re.fullmatch(r"\s*!\[.*\]\(.*\)\s*", s) for s in original
            )
            sections.append(
                Section(
                    section_id=section_id,
                    parent_id=parent_id,
                    doc_id=doc.doc_id,
                    doc_version=doc.version,
                    product=doc.product,
                    edition=doc.edition,
                    effective_from=doc.effective_from,
                    simulated=doc.simulated,
                    source_file=f"articles/{path.name}",
                    heading_path=route,
                    lines=original,
                    source_lines=tuple(offset + n + 1 for n in ids),
                    required=required,
                    images=links,
                    image_only=image_only,
                    question_line=offset + j + 1 if questions else None,
                    source_hash="pending",
                )
            )
    if len({s.section_id for s in sections}) != len(sections):
        raise KnowledgeError(f"{path.name} 问题编号重复")
    # 适用条件或例外即使写在另一个子节，也使同一任务的事实需要复审。
    groups = defaultdict(list)
    for section in sections:
        groups[section.parent_id].append((section.heading_path, section.lines))
    hashes = {
        task: digest(doc.product, doc.edition, doc.effective_from.isoformat(), content)
        for task, content in groups.items()
    }
    return [s.model_copy(update={"source_hash": hashes[s.parent_id]}) for s in sections]
