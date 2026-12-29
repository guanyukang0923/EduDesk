"""固定向量和仓库手册上的单轮检索回归。不请求外部服务。"""

import json
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import numpy as np
import pytest

from backend.app.knowledge.build import build
from backend.app.knowledge.schemas import KnowledgeError
from backend.app.knowledge.store import load_current
from backend.app.models import ModelError, ModelResult
from backend.app.rag.retrieval import rank_candidates, retrieve

pytestmark = pytest.mark.anyio
KNOWLEDGE = Path(__file__).resolve().parents[2] / "knowledge"
DAY = date(2026, 6, 1)


@pytest.fixture
async def snapshot(tmp_path, mock_embedder):
    await build(KNOWLEDGE, tmp_path, mock_embedder)
    mock_embedder.calls.clear()
    return load_current(tmp_path)


async def test_hybrid_usage_scope_and_redacted_diagnostics(snapshot, mock_embedder):
    result = await retrieve(
        snapshot, "  Ｍａｃ 麦克风权限问题 编号私密九七  ", mock_embedder, as_of=DAY
    )
    assert mock_embedder.calls == [["Mac 麦克风权限问题 编号私密九七"]]
    assert result.embedding.input_tokens == 1 and result.embedding.elapsed_ms == 1
    assert len(result.hits) == len({hit.chunk_id for hit in result.hits}) == 5
    diagnostics = result.diagnostics
    assert len(diagnostics["vector"]) == 10
    assert 0 < len(diagnostics["bm25"]) <= 10
    assert len(diagnostics["expanded"]) == 5
    serialized = json.dumps(diagnostics, ensure_ascii=False, allow_nan=False)
    assert "私密九七" not in serialized and "麦克风" not in serialized
    for hit in result.hits:
        assert hit.context.complete
        for part in hit.context.parts:
            assert part.text not in serialized
            assert "允许桌面应用" not in part.text
    for lane in ("bm25", "vector", "rrf"):
        assert not any(
            snapshot.original(row["chunk_id"]).section_id in diagnostics["filtered"]
            for row in diagnostics[lane]
        )


async def test_rrf_uses_rank_not_raw_value_and_breaks_ties_by_id(snapshot, mock_embedder):
    # 两路名次相反。其他条目 BM25 全为零、向量余弦并列，按片段号取第三名。
    ids = [c.chunk_id for c in snapshot.chunks]
    lexical = np.zeros(len(ids))
    lexical[ids.index("TR-03")] = 10000
    lexical[ids.index("RP-03")] = 0.1
    vectors = np.tile(np.array([0, 0, 1], dtype=np.float32), (len(ids), 1))
    vectors[ids.index("TR-03")] = [0.6, 0.8, 0]
    vectors[ids.index("RP-03")] = [1, 0, 0]
    controlled = replace(
        snapshot, vectors=vectors, bm25=SimpleNamespace(get_scores=lambda _: lexical)
    )
    usage = ModelResult(np.array([[7, 0, 0]], dtype=np.float32), 37, None)
    mock_embedder.embed = AsyncMock(return_value=usage)
    result = await retrieve(controlled, "提问", mock_embedder, lane_limit=3, as_of=DAY)
    assert result.embedding is usage
    d = result.diagnostics
    assert len(d["bm25"]) == 2
    assert [row["score"] for row in d["vector"]] == pytest.approx([1, 0.6, 0])
    assert [hit.chunk_id for hit in result.hits] == ["RP-03", "TR-03", min(ids)]
    assert [row["score"] for row in d["rrf"]] == pytest.approx(
        [1 / 61 + 1 / 62, 1 / 61 + 1 / 62, 1 / 63]
    )
    assert [row["rank"] for row in d["rrf"]] == [1, 2, 3]


@pytest.mark.parametrize(
    "question,excluded",
    [
        ("苹果电脑怎么设置麦克风", "Windows 11"),
        ("Windows 怎么设置麦克风", "Mac"),
        ("电脑怎么设置麦克风", None),
        ("Windows 和 Mac 的设置分别在哪", None),
        ("我不是 Mac 用户，麦克风权限怎么改", None),
        ("不用 Windows 的电脑，麦克风权限怎么改", None),
    ],
)
async def test_explicit_platform_only(snapshot, question, excluded):
    _, diagnostics = rank_candidates(snapshot, question, mode="bm25", as_of=DAY)
    expected = {s.section_id for s in snapshot.sections if s.heading_path[-1] == excluded}
    assert diagnostics["filtered"] == dict.fromkeys(expected, "platform_mismatch")


async def test_time_scope_and_single_lane_compare(snapshot, mock_embedder):
    before = await retrieve(snapshot, "课程转交", mock_embedder, as_of=date(2026, 5, 31))
    assert not before.hits
    assert set(before.diagnostics["filtered"].values()) == {"not_effective"}
    hits, diagnostics = rank_candidates(
        snapshot, "课程转交", snapshot.vectors[0], mode="vector", top_k=1, as_of=DAY
    )
    assert len(hits) == 1 and hits[0].chunk_id == snapshot.chunks[0].chunk_id
    assert not diagnostics["bm25"] and not diagnostics["filtered"]
    empty, _ = rank_candidates(snapshot, "qxyz9876", mode="bm25", as_of=DAY)
    assert not empty


async def test_expand_inherits_limits_and_reports_truncation(snapshot):
    question = "谁能在网页管理端删除单个课节，怎么删，误删能恢复吗？"
    hits, diagnostics = rank_candidates(snapshot, question, mode="bm25", top_k=1, as_of=DAY)
    assert not diagnostics["vector"]
    text = "\n".join(part.text for part in hits[0].context.parts)
    assert "仅机构管理员" in text and "已删除的课节不能直接恢复" in text
    assert "批量删除" not in text
    limited, d = rank_candidates(snapshot, question, mode="bm25", top_k=1, budget=1, as_of=DAY)
    assert not limited[0].context.complete
    assert not d["expanded"][0]["complete"]


async def test_preflight_and_upstream_failures(snapshot, mock_embedder):
    with pytest.raises(ValueError):
        await retrieve(snapshot, "  ", mock_embedder)
    with pytest.raises(ValueError):
        await retrieve(snapshot, "问题", mock_embedder, lane_limit=0)
    bad = snapshot.manifest.model_copy(update={"vector_revision": "old"})
    with pytest.raises(KnowledgeError, match="未发送"):
        await retrieve(replace(snapshot, manifest=bad), "问题", mock_embedder)
    assert not mock_embedder.calls
    mock_embedder.embed = AsyncMock(side_effect=ModelError("timeout"))
    with pytest.raises(ModelError, match="timeout"):
        await retrieve(snapshot, "问题", mock_embedder)
    mock_embedder.embed.assert_awaited_once()
    mock_embedder.embed = AsyncMock(return_value=ModelResult(np.zeros((1, 3)), 5, 3))
    with pytest.raises(ModelError, match="invalid_embedding"):
        await retrieve(snapshot, "问题", mock_embedder)
