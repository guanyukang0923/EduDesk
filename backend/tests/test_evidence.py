from dataclasses import replace

import pytest

from backend.app.config import KNOWLEDGE_SOURCE
from backend.app.knowledge.build import build
from backend.app.knowledge.store import load_current
from backend.app.rag.evidence import make_book
from backend.app.rag.retrieval import Hit

pytestmark = pytest.mark.anyio


@pytest.fixture
async def snapshot(tmp_path, mock_embedder):
    await build(KNOWLEDGE_SOURCE, tmp_path, mock_embedder)
    return load_current(tmp_path)


def hits(snapshot, *needles):
    keys = [
        next(c.chunk_id for c in snapshot.chunks if needle in c.original_text) for needle in needles
    ]
    return tuple(Hit(k, snapshot.expand(k)) for k in keys)


async def test_raw_coordinates_and_expansion(snapshot):
    candidates = hits(snapshot, "找到误排", "找到误排", "专业版支持分组")
    book = make_book(snapshot, candidates)
    assert len(book.rows) == 4
    focus = book.rows["E1"]
    assert focus.line == 76
    assert {book.rows[k].line for k in book.required["E1"]} == {72, 84}
    assert all("每个小组" not in r.raw for r in book.rows.values())
    for row in book.rows.values():
        source = KNOWLEDGE_SOURCE / row.section.source_file
        assert source.read_text(encoding="utf-8").splitlines()[row.line - 1] == row.raw
    assert "每个小组" in str(book.prompt_rows()[-1]["path"])


async def test_partial_and_stale_context_do_not_become_proof(snapshot):
    (hit,) = hits(snapshot, "找到误排")
    incomplete = replace(hit.context, complete=False)
    assert not make_book(snapshot, (replace(hit, context=incomplete),)).rows
    corrupt = replace(hit.context.parts[0], text="另一个版本的原文")
    with pytest.raises(ValueError, match="原文定位"):
        make_book(snapshot, (replace(hit, context=replace(hit.context, parts=(corrupt,))),))


async def test_table_cells_keep_their_labels_and_image_is_not_evidence(snapshot):
    book = make_book(snapshot, hits(snapshot, "教师冲突 |", "选定首课日期"))
    assert not any(row.line in (43, 47, 48) for row in book.rows.values())
    row = next(r for r in book.rows.values() if r.line == 50)
    assert "预览状态：教师冲突" in row.text
    assert "处理方法：改到空闲时段" in row.text
    assert row.raw.startswith("|")
    assert ".svg" not in str(book.prompt_rows())
