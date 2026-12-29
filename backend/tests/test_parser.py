"""结构边界、FAQ 引用、超长段落和表格拆分的最小反例。"""

import pytest

from backend.app.knowledge.chunking import MAX_CHARS, OVERLAP, make_chunks, split_section
from backend.app.knowledge.parser import parse_document
from backend.app.knowledge.schemas import KnowledgeError

HEADER = """---
doc_id: T
version: v1
product: 云课台
edition: 机构版
effective_from: 2026-06-01
simulated: true
kind: guide
---

# 操作手册

"""


def parse(tmp_path, body, kind="guide"):
    path = tmp_path / "test.md"
    path.write_text(HEADER.replace("guide", kind) + body, encoding="utf-8")
    return parse_document(path)


@pytest.mark.parametrize("level", ["##", "###"])
def test_page_level_instructions_form_one_operation(tmp_path, level):
    sections = parse(
        tmp_path,
        f"{level} 适用人员\n仅限教师\n{level} 具体步骤\n选择下载\n{level} 例外\n需另行审核",
    )
    assert len({s.parent_id for s in sections}) == 1
    assert [s.required for s in sections] == [True, False, True]


def test_nested_conditions_share_scope_without_crossing_tasks(tmp_path):
    body = """# T-01 资料下载
仅限教师
## 操作步骤
点击课件
## 例外
有授权时除外
# T-02 资料上传
### 适用人员
管理员
### 操作步骤
添加文件
"""
    sections = parse(tmp_path, body)
    assert [s.parent_id for s in sections] == ["T-01"] * 3 + ["T-02"] * 2
    assert [s.required for s in sections[:3]] == [True, False, True]
    changed = parse(tmp_path, body.replace("有授权", "有效期内有授权"))
    assert sections[0].source_hash != changed[0].source_hash
    assert sections[-1].source_hash == changed[-1].source_hash


def test_faq_and_image_in_same_paragraph(tmp_path):
    sections = parse(
        tmp_path,
        "**问**：谁能上传？\n**答**：管理员。\n![操作示意](../images/guide(1).png)\n\n问：如何授权？\n答：联系管理员。\n",
        "faq",
    )
    first, second = sections
    assert first.images == ("../images/guide(1).png",)
    assert first.parent_id != second.parent_id
    first_chunk, _ = make_chunks(sections, (), "example", 3)
    assert "谁能上传" not in first_chunk.original_text
    assert "谁能上传" in first_chunk.retrieval_text
    assert "操作示意" in first_chunk.retrieval_text
    assert ".png" not in first_chunk.retrieval_text


@pytest.mark.parametrize(
    ("text", "kind"),
    [
        ("## T-01 规则\n正文\n## T-01 另一条\n正文", "guide"),
        ("## 空章节\n", "guide"),
        ("问题：多久？", "faq"),
        ("提问→能否加入\n解答→可加入", "faq"),
        ("问题：步骤？\n答：未知\n问题：步骤？\n答：相同", "faq"),
    ],
)
def test_ambiguous_documents_block_build(tmp_path, text, kind):
    with pytest.raises(KnowledgeError):
        parse(tmp_path, text, kind)


def test_long_table_repeats_header_and_preserves_source_lines(tmp_path):
    table = ["| 参数 | 限制 |", "| --- | --- |"] + [
        f"| 项目 {n} | {'说明' * 40} |" for n in range(22)
    ]
    (section,) = parse(tmp_path, "\n".join(table))
    parts = list(split_section(section))
    assert len(parts) > 1
    assert [n for positions, _ in parts for n in positions[2:]] == list(section.source_lines[2:])
    for positions, text in parts:
        assert positions[:2] == section.source_lines[:2]
        assert text.splitlines()[:2] == table[:2]
        assert len(text) <= MAX_CHARS


def test_hard_wrap_is_last_resort(tmp_path):
    original = "甲" * 800 + "乙" * 300
    (section,) = parse(tmp_path, original)
    first, second = split_section(section)
    assert first[0] == second[0] == section.source_lines
    assert first[1] + second[1][OVERLAP:] == original


def test_headings_in_code_are_not_sections(tmp_path):
    (section,) = parse(tmp_path, "## T-01 规则\n~~~text\n# 伪标题\n问：示意\n~~~\n")
    assert "# 伪标题" in section.lines
