"""混合检索。分数只决定候选顺序，不能证明原文支持答案。"""

import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from heapq import nsmallest
from typing import Literal
from unicodedata import normalize

import numpy as np
from numpy.typing import NDArray

from ..knowledge.chunking import VECTOR_REVISION, platforms, tokenize
from ..knowledge.schemas import KnowledgeError
from ..knowledge.store import Context, Snapshot
from ..models import ModelClient, ModelError, ModelResult


@dataclass(frozen=True)
class Hit:
    chunk_id: str
    context: Context = field(repr=False)


@dataclass(frozen=True)
class SearchResult:
    hits: tuple[Hit, ...]
    embedding: ModelResult[NDArray[np.float32]]
    diagnostics: dict


def excluded_sections(snapshot: Snapshot, question: str, as_of: date) -> dict[str, str]:
    """按章节记录剔除原因。没说平台、同时问多个平台时保留所有可用分支。"""
    question = normalize("NFKC", question)
    wanted = platforms(question)
    # “不是 Mac 用户”不能推断为使用 Windows。否定范围不清时也保留各平台。
    if re.search(r"不是|非(?!常)|不(?:使)?用|排除|除了|以外", question):
        wanted.clear()
    excluded = {}
    for section in snapshot.sections:
        if section.effective_from > as_of:
            excluded[section.section_id] = "not_effective"
        elif len(wanted) == 1:
            for heading in reversed(section.heading_path):
                available = platforms(heading)
                if available:
                    if wanted.isdisjoint(available):
                        excluded[section.section_id] = "platform_mismatch"
                    break
    return excluded


def _top(scores: dict[str, float], limit: int) -> list[dict]:
    ordered = nsmallest(limit, scores, key=lambda key: (-scores[key], key))
    return [
        {"chunk_id": key, "rank": rank, "score": scores[key]}
        for rank, key in enumerate(ordered, start=1)
    ]


def rank_candidates(
    snapshot: Snapshot,
    question: str,
    query_vector: NDArray[np.float32] | None = None,
    *,
    mode: Literal["hybrid", "bm25", "vector"] = "hybrid",
    lane_limit: int = 10,
    top_k: int = 5,
    rrf_k: int = 60,
    budget: int = 1500,
    as_of: date | None = None,
    scope: str | None = None,
) -> tuple[tuple[Hit, ...], dict]:
    """只做本地计算。离线评测可复用同一个查询向量，或只走 BM25。"""
    if mode not in ("hybrid", "bm25", "vector") or min(lane_limit, top_k, budget) <= 0 or rrf_k < 0:
        raise ValueError("无效的检索参数")
    query = normalize("NFKC", question).strip()
    day = as_of or datetime.now(timezone(timedelta(hours=8))).date()
    excluded = excluded_sections(snapshot, query, day)
    if scope:
        # 改写只改变召回词，不能抹掉用户原有的平台限制。
        excluded.update(excluded_sections(snapshot, scope, day))
    eligible = {
        c.chunk_id: i for i, c in enumerate(snapshot.chunks) if c.section_id not in excluded
    }
    bm25, vector = [], []
    if mode != "vector":
        lexical = snapshot.bm25.get_scores(tokenize(query, snapshot.manifest.terms))
        # 零分不占关键词候选名额，避免把任意片段按编号推到融合结果前面。
        bm25 = _top(
            {key: float(lexical[i]) for key, i in eligible.items() if lexical[i] != 0},
            lane_limit,
        )
    if mode != "bm25":
        if query_vector is None or query_vector.shape != (snapshot.manifest.dimensions,):
            raise ModelError("embedding_shape_mismatch")
        norm = np.linalg.norm(query_vector)
        if not np.isfinite(norm) or norm == 0:
            raise ModelError("invalid_embedding")
        cosine = snapshot.vectors @ (query_vector / norm)
        vector = _top({key: float(cosine[i]) for key, i in eligible.items()}, lane_limit)

    scores = defaultdict(float)
    for row in bm25 + vector:
        scores[row["chunk_id"]] += 1 / (rrf_k + row["rank"])
    hits = []
    expanded = []
    rrf = _top(scores, len(scores))
    restored = set()
    for row in rrf:
        key = row["chunk_id"]
        section_id = snapshot.original(key).section_id
        if section_id in restored:
            continue
        context = snapshot.expand(key, budget=budget)
        ids = [part.section_id for part in context.parts]
        if any(sid in excluded for sid in ids):
            # 不能让展开把已排除的平台或未生效的条件重新带入证据。
            expanded.append({"chunk_id": key, "skipped": "excluded_context"})
            continue
        if context.complete:
            restored.add(section_id)
        hits.append(Hit(key, context))
        expanded.append({"chunk_id": key, "sections": ids, "complete": context.complete})
        if len(hits) == top_k:
            break
    return tuple(hits), {
        "mode": mode,
        "bm25": bm25,
        "vector": vector,
        "rrf": rrf,
        "filtered": excluded,
        "expanded": expanded,
    }


async def embed_queries(
    snapshot: Snapshot, client: ModelClient, queries: list[str]
) -> ModelResult[NDArray[np.float32]]:
    """两轮共用配置与形状检查，短查询批量发送。"""
    manifest = snapshot.manifest
    if (
        client.settings.embedding_model != manifest.embedding_model
        or client.settings.embedding_dimensions != manifest.dimensions
        or manifest.vector_revision != VECTOR_REVISION
    ):
        raise KnowledgeError("查询向量配置与知识版本不符，未发送")
    embedding = await client.embed(queries)
    if embedding.data.shape != (len(queries), manifest.dimensions):
        raise ModelError("embedding_shape_mismatch")
    return embedding


async def retrieve(
    snapshot: Snapshot,
    question: str,
    client: ModelClient,
    *,
    lane_limit: int = 10,
    top_k: int = 5,
    rrf_k: int = 60,
    budget: int = 1500,
    as_of: date | None = None,
) -> SearchResult:
    """只向量化一次，保留模型返回的耗时与实际用量。异常交由流程层处理。"""
    query = normalize("NFKC", question).strip()
    if not query or min(lane_limit, top_k, budget) <= 0 or rrf_k < 0:
        raise ValueError("问题为空或检索参数无效")
    embedding = await embed_queries(snapshot, client, [query])
    hits, diagnostics = rank_candidates(
        snapshot,
        query,
        embedding.data[0],
        lane_limit=lane_limit,
        top_k=top_k,
        rrf_k=rrf_k,
        budget=budget,
        as_of=as_of,
    )
    return SearchResult(hits, embedding, diagnostics)
