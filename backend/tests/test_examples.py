"""用仓库中的云课台手册验证离线构建、重载和证据展开。"""

from pathlib import Path

import pytest

from backend.app.knowledge.build import build
from backend.app.knowledge.store import load_current

KNOWLEDGE = Path(__file__).resolve().parents[2] / "knowledge"


def _expand(snapshot, task, heading):
    (section,) = [
        s for s in snapshot.sections if s.parent_id == task and s.heading_path[-1] == heading
    ]
    chunk = next(c for c in snapshot.chunks if c.section_id == section.section_id)
    result = snapshot.expand(chunk.chunk_id, budget=1500)
    assert result.complete
    return "\n".join(part.text for part in result.parts)


@pytest.mark.anyio
async def test_task_context_and_platform_isolation(tmp_path, mock_embedder):
    await build(KNOWLEDGE, tmp_path, mock_embedder)
    snapshot = load_current(tmp_path)

    deletion = _expand(snapshot, "LS-03", "删除单个课节")
    assert "仅机构管理员可删除尚未开始的课节" in deletion
    assert "在「更多」中选择「删除」" in deletion
    assert "已删除的课节不能直接恢复" in deletion
    assert "批量删除" not in deletion

    windows = _expand(snapshot, "AV-02", "Windows 11")
    assert "刷新设备" in windows
    assert "允许桌面应用访问你的麦克风" in windows
    assert "请对方试听" in windows
    assert "苹果菜单" not in windows
    assert "音量合成器" not in windows


@pytest.mark.anyio
async def test_faq_question_is_searchable_but_not_evidence(tmp_path, mock_embedder):
    await build(KNOWLEDGE, tmp_path, mock_embedder)
    snapshot = load_current(tmp_path)
    unanswered = "每个小组最多能安排几名学生"
    (section,) = [s for s in snapshot.sections if unanswered in s.heading_path[-1]]
    source = (KNOWLEDGE / "articles/plans.md").read_text(encoding="utf-8").splitlines()
    assert section.question_line is not None
    assert unanswered in source[section.question_line - 1]
    assert section.question_line not in section.source_lines

    (chunk,) = [c for c in snapshot.chunks if c.section_id == section.section_id]
    assert unanswered in chunk.retrieval_text
    assert unanswered not in chunk.original_text
    assert "专业版支持分组讨论" in chunk.original_text
    assert section.question_line not in chunk.source_lines
    result = snapshot.expand(chunk.chunk_id, budget=1500)
    assert result.complete
    assert {part.section_id for part in result.parts} == {section.section_id}
    for part in result.parts:
        assert unanswered not in part.text
        assert section.question_line not in part.source_lines


@pytest.mark.anyio
async def test_lesson_table_and_image_keep_their_source_context(tmp_path, mock_embedder):
    await build(KNOWLEDGE, tmp_path, mock_embedder)
    snapshot = load_current(tmp_path)
    table = _expand(snapshot, "LS-01", "预览中出现提示时怎么处理")
    assert "授课教师已经加入本机构" in table
    assert "重新生成预览会覆盖" in table
    assert "| 预览状态 | 出现原因 | 处理方法 |" in table
    assert "| 教师冲突 | 主讲教师在这段时间已有其他授课安排 |" in table
    assert "| 已跳过 |" in table

    (batch,) = [
        s for s in snapshot.sections if s.parent_id == "LS-01" and s.heading_path[-1] == "批量创建"
    ]
    assert batch.images == ("../images/lesson-preview.svg",)
    assert (KNOWLEDGE / "articles" / batch.images[0]).is_file()
    assert not batch.image_only
    batch_chunks = [c for c in snapshot.chunks if c.section_id == batch.section_id]
    assert any("批量排课预览示意" in c.retrieval_text for c in batch_chunks)
    assert all("lesson-preview.svg" not in c.retrieval_text for c in batch_chunks)


@pytest.mark.anyio
async def test_repeated_subtask_requirements_do_not_mix(tmp_path, mock_embedder):
    articles = tmp_path / "articles"
    articles.mkdir()
    header = (KNOWLEDGE / "articles/lessons.md").read_text(encoding="utf-8").split("# LS-01")[0]
    (articles / "downloads.md").write_text(
        header
        + """# LS-01 下载资料
仅限本机构资料。
## 单个下载
### 适用人员
教师可下载单份课件。
### 操作步骤
点击下载。
## 批量下载
### 适用人员
仅限管理员。
### 操作步骤
选择全部文件。
""",
        encoding="utf-8",
    )
    root = tmp_path / "output"
    await build(tmp_path, root, mock_embedder)
    snapshot = load_current(root)
    chunk = next(c for c in snapshot.chunks if "点击下载" in c.original_text)
    result = snapshot.expand(chunk.chunk_id)
    text = "\n".join(p.text for p in result.parts)
    assert result.complete and "仅限本机构资料" in text and "教师可下载单份课件" in text
    assert "仅限管理员" not in text and "全部文件" not in text
