"""固定手册与离线向量。覆盖两轮间的原文、调用限额、过滤和编号。"""

import json
from dataclasses import replace
from datetime import date
from unittest.mock import AsyncMock

import numpy as np
import pytest

from backend.app.config import KNOWLEDGE_SOURCE
from backend.app.knowledge.build import build
from backend.app.knowledge.schemas import KnowledgeError
from backend.app.knowledge.store import load_current
from backend.app.models import ModelError, ModelResult
from backend.app.rag.evidence import make_book
from backend.app.rag.retrieval import Hit
from backend.app.rag.supplement import candidate_locations, supplement

pytestmark = pytest.mark.anyio
DAY = date(2026, 6, 1)


@pytest.fixture
async def kb(tmp_path, mock_embedder):
    await build(KNOWLEDGE_SOURCE, tmp_path, mock_embedder)
    mock_embedder.calls.clear()
    return load_current(tmp_path)


def chunk_for(kb, doc, number):
    return next(
        c for c in kb.chunks if c.section_id.startswith(doc + "-") and number in c.source_lines
    )


def book_for(kb, *keys):
    return make_book(kb, tuple(Hit(key, kb.expand(key)) for key in keys))


async def test_exact_recovery_stable_originals_and_exception(kb, mock_embedder):
    book = book_for(kb, "TR-03", "RP-02")
    original = book.rows.copy()
    result = await supplement(
        kb,
        mock_embedder,
        book,
        locations=(("TR-02", 19), ("TR-02", 19), ("RP-02", 19), ("RP-03", 23)),
        queries=(),
        scope="课程转交",
        as_of=DAY,
    )
    assert result.embedding is None and not mock_embedder.calls
    assert book.rows == original
    assert all(result.book.rows[k] is old for k, old in original.items())
    assert result.added == ("E4", "E5", "E6")
    assert [result.book.rows[k].location for k in result.added] == [
        ("TR-02", 19),
        ("RP-03", 23),
        ("RP-03", 24),
    ]
    assert result.diagnostics["local_chunks"] == ["TR-02", "RP-03"]
    repeated = await supplement(
        kb,
        mock_embedder,
        result.book,
        locations=(("TR-02", 19), ("TR-03", 24), ("RP-01", 999), ("missing", 1)),
        queries=(),
        scope="课程转交",
        as_of=DAY,
    )
    assert not repeated.added and not mock_embedder.calls


async def test_shared_prerequisites_keep_first_round_ids(kb, mock_embedder):
    single = chunk_for(kb, "LS", 76)
    batch = chunk_for(kb, "LS", 80)
    book = book_for(kb, single.chunk_id)
    result = await supplement(
        kb,
        mock_embedder,
        book,
        locations=((batch.section_id, 80),),
        queries=(),
        scope="删除课节",
        as_of=DAY,
    )
    assert len(result.added) == 1
    assert result.book.required[result.added[0]] == book.required["E1"]
    assert {result.book.rows[k].line for k in book.required["E1"]} == {72, 84}


async def test_pool_reuses_only_complete_new_focus(kb):
    book = book_for(kb, "TR-03")
    pool = ("TR-03", "RP-02", "TR-02")
    params = dict(pool=pool, scope="课程转交", as_of=DAY)
    assert candidate_locations(kb, book, query="课程转交 尚未开始", **params) == (("TR-02", 19),)
    assert not candidate_locations(kb, book, query="课程转交 尚未开始 录音", **params)
    assert not candidate_locations(kb, book, query="课程转交", **params)
    assert not candidate_locations(
        kb, book, pool=pool, scope="课程转交", query="课程转交 尚未开始", as_of=date(2026, 5, 31)
    )


async def test_original_and_branch_scope_survive_rewrites(kb, mock_embedder):
    book = book_for(kb)
    windows, mac = (chunk_for(kb, "AV", n) for n in (33, 37))
    pool = (windows.chunk_id, mac.chunk_id)
    assert not candidate_locations(
        kb, book, pool=pool, scope="苹果电脑", query="Windows 麦克风", as_of=DAY
    )
    for scope, rewrite in [
        ("Mac 上遇到问题", "系统 麦克风"),
        ("Windows 和 Mac 分别怎么排查", "Mac 麦克风"),
    ]:
        result = await supplement(
            kb,
            mock_embedder,
            book,
            locations=(),
            queries=(rewrite,),
            scope=scope,
            as_of=DAY,
        )
        report = result.diagnostics["searches"][0]
        assert report["filtered"][windows.section_id] == "platform_mismatch"
        assert mac.section_id not in report["filtered"]
        assert windows.section_id not in {r.section.section_id for r in result.book.rows.values()}
    result = await supplement(
        kb,
        mock_embedder,
        book,
        locations=((windows.section_id, 33), (mac.section_id, 37)),
        queries=(),
        scope="Mac",
        as_of=DAY,
    )
    assert result.diagnostics["local_chunks"] == [mac.chunk_id]
    # 本机分支之外必须保留同任务的前置检查和复测提示。
    assert {number for _, number in result.diagnostics["added_locations"].values()} == {29, 37, 41}


async def test_batch_order_focus_budget_and_diagnostics(kb, mock_embedder):
    queries = ("Ｍａｃ 麦克风", "课程转交 课节")
    result = await supplement(
        kb,
        mock_embedder,
        book_for(kb),
        locations=(),
        queries=queries,
        scope="示例不留存",
        as_of=DAY,
    )
    assert mock_embedder.calls == [["Mac 麦克风", "课程转交 课节"]]
    assert result.embedding.input_tokens == 2
    reports = result.diagnostics["searches"]
    assert reports[0]["selected"] == [chunk_for(kb, "AV", 37).chunk_id]
    assert len(reports[1]["selected"]) == 2
    assert result.matched[queries[0]] == (chunk_for(kb, "AV", 37).section_id,)
    assert set(result.matched[queries[1]]) == {"TR-02", "TR-03"}
    assert len(result.added) == len({row.location for row in result.book.rows.values()})
    log = json.dumps(result.diagnostics, ensure_ascii=False, allow_nan=False)
    for secret in ("示例不留存", "麦克风", "课程转交", "目标客户", "系统设置"):
        assert secret not in log and secret not in repr(result)


async def test_irrelevant_vectors_and_duplicates_do_not_trigger_growth(kb, mock_embedder):
    result = await supplement(
        kb,
        mock_embedder,
        book_for(kb),
        locations=(),
        queries=("qxyz987", " qxyz987 "),
        scope="",
        as_of=DAY,
    )
    assert mock_embedder.calls == [["qxyz987"]]
    assert result.diagnostics["searches"][0]["vector"]
    assert result.matched == {"qxyz987": (), " qxyz987 ": ()}
    assert not result.added and not result.book.rows


async def test_remote_and_local_hits_share_one_deduplication_set(kb, mock_embedder):
    book = book_for(kb, "TR-03")
    result = await supplement(
        kb,
        mock_embedder,
        book,
        locations=(("TR-02", 19),),
        queries=("课程转交 课节",),
        scope="转交",
        as_of=DAY,
    )
    assert result.diagnostics["local_chunks"] == ["TR-02"]
    assert result.diagnostics["searches"][0]["selected"] == []
    assert result.matched == {"课程转交 课节": ("TR-02",)}
    assert result.added == ("E3",)
    assert result.book.rows["E3"].location == ("TR-02", 19)


async def test_two_queries_can_share_the_same_new_focus(kb, mock_embedder):
    result = await supplement(
        kb,
        mock_embedder,
        book_for(kb, "TR-03"),
        locations=(),
        queries=("课程转交 课节", "课程转交 尚未开始"),
        scope="转交",
        as_of=DAY,
    )
    assert result.matched == {"课程转交 课节": ("TR-02",), "课程转交 尚未开始": ("TR-02",)}
    assert result.added == ("E3",)


async def test_unrelated_local_policy_cannot_be_claimed_by_failed_query(kb, mock_embedder):
    result = await supplement(
        kb,
        mock_embedder,
        book_for(kb, chunk_for(kb, "AV", 37).chunk_id),
        locations=(("RP-03", 23),),
        queries=("Mac 麦克风",),
        scope="Mac",
        as_of=DAY,
    )
    assert result.matched == {"Mac 麦克风": ()}
    assert result.added
    assert {result.book.rows[k].section.section_id for k in result.added} == {"RP-03"}


async def test_truncated_or_inactive_proofs_ignored(kb, mock_embedder, monkeypatch):
    before = await supplement(
        kb,
        mock_embedder,
        book_for(kb),
        locations=(("TR-02", 19),),
        queries=("课程转交 课节",),
        scope="",
        as_of=date(2026, 5, 31),
    )
    assert not before.added
    original = type(kb).expand

    def truncated(self, key, **kwargs):
        return original(self, key, budget=1)

    monkeypatch.setattr(type(kb), "expand", truncated)
    result = await supplement(
        kb,
        mock_embedder,
        book_for(kb),
        locations=(("TR-02", 19),),
        queries=("课程转交 课节",),
        scope="",
        as_of=DAY,
    )
    assert not result.added


async def test_supplement_preflights_and_shape(kb, mock_embedder):
    book = book_for(kb, "TR-02")
    args = dict(locations=(("TR-03", 23),), scope="", as_of=DAY)
    for queries in (("A", "B", "C"), ("",)):
        with pytest.raises(ValueError):
            await supplement(kb, mock_embedder, book, queries=queries, **args)
    another = replace(kb, manifest=kb.manifest.model_copy(update={"kb_version": "kb-" + "a" * 32}))
    with pytest.raises(ValueError, match="知识版本"):
        await supplement(another, mock_embedder, book, queries=("课程转交",), **args)
    old = replace(kb, manifest=kb.manifest.model_copy(update={"vector_revision": "old"}))
    with pytest.raises(KnowledgeError, match="未发送"):
        await supplement(old, mock_embedder, book, queries=("课程转交",), **args)
    assert not mock_embedder.calls
    mock_embedder.embed = AsyncMock(return_value=ModelResult(np.ones((1, 3)), 1, 1))
    with pytest.raises(ModelError, match="embedding_shape_mismatch"):
        await supplement(kb, mock_embedder, book, queries=("课程转交", "下载授权"), **args)
    mock_embedder.embed.assert_awaited_once()
