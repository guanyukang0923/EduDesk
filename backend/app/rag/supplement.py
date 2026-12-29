"""同一知识快照内的单轮补查。只接受后端已核准的坐标与短查询。"""

from dataclasses import dataclass, field
from datetime import date
from unicodedata import normalize

import numpy as np
from numpy.typing import NDArray

from ..knowledge.chunking import tokenize
from ..knowledge.store import Snapshot
from ..models import ModelClient, ModelResult
from .evidence import Book, Location, make_book
from .retrieval import Hit, embed_queries, excluded_sections, rank_candidates

MAX_QUERIES = 2
MAX_FOCUS = 2


@dataclass(frozen=True)
class SupplementResult:
    book: Book = field(repr=False)
    embedding: ModelResult[NDArray[np.float32]] | None
    diagnostics: dict
    added: tuple[str, ...]
    # 本次请求内按原查询归属焦点，含多条查询共同命中的章节。不得写入 trace。
    matched: dict[str, tuple[str, ...]] = field(default_factory=dict, repr=False)


def _anchors(snapshot: Snapshot, query: str) -> set[str]:
    """改写词已有来源约束。单字和单个数字不能单独触发新证据。"""
    return {t for t in tokenize(normalize("NFKC", query), snapshot.manifest.terms) if len(t) > 1}


def _expand(snapshot: Snapshot, key: str, excluded: dict[str, str]) -> Hit | None:
    context = snapshot.expand(key)
    if not context.complete or any(part.section_id in excluded for part in context.parts):
        return None
    return Hit(key, context)


def candidate_locations(
    snapshot: Snapshot,
    book: Book,
    *,
    pool: tuple[str, ...],
    query: str,
    scope: str,
    as_of: date,
) -> tuple[Location, ...]:
    """仅复用首轮排名中尚未展开且完整覆盖查询线索的焦点，未命中再考虑远程请求。"""
    terms = _anchors(snapshot, query)
    if len(terms) < 2:
        return ()
    excluded = excluded_sections(snapshot, query, as_of)
    excluded.update(excluded_sections(snapshot, scope, as_of))
    seen = {r.section.section_id for r in book.rows.values()}
    locations = []
    for key in pool:
        chunk = snapshot.original(key)
        if chunk.section_id in seen or not terms.issubset(chunk.tokens):
            continue
        if _expand(snapshot, key, excluded):
            locations.append((chunk.section_id, chunk.source_lines[0]))
            seen.add(chunk.section_id)
            if len(locations) == MAX_FOCUS:
                break
    return tuple(locations)


def _local(
    snapshot: Snapshot,
    locations: tuple[Location, ...],
    seen: set[str],
    scope: str,
    as_of: date,
) -> list[Hit]:
    """精确坐标只用于回读，章节仍经展开和 make_book 核对后才能引用。"""
    if not locations:
        return []
    excluded = excluded_sections(snapshot, scope, as_of)
    wanted = set(locations)
    sections = {sid for sid, _ in wanted} - seen - excluded.keys()
    keys = {}
    for chunk in snapshot.chunks:
        if chunk.section_id not in sections:
            continue
        for number in chunk.source_lines:
            location = (chunk.section_id, number)
            if location in wanted:
                keys.setdefault(location, chunk.chunk_id)
    hits = []
    for location in locations:
        sid, _ = location
        if sid in seen or location not in keys:
            continue
        hit = _expand(snapshot, keys[location], excluded)
        if hit:
            hits.append(hit)
            seen.update(part.section_id for part in hit.context.parts)
    return hits


async def supplement(
    snapshot: Snapshot,
    client: ModelClient,
    book: Book,
    *,
    locations: tuple[Location, ...],
    queries: tuple[str, ...],
    scope: str,
    as_of: date,
) -> SupplementResult:
    """一批向量请求，按查询分别融合。所有路径只增加新焦点，不能改变已有证据编号。"""
    if len(queries) > MAX_QUERIES or any(not q.strip() for q in queries):
        raise ValueError("补查仅接受最多两个非空短查询")
    if book.kb_version not in (None, snapshot.manifest.kb_version):
        raise ValueError("两轮知识版本不一致")
    aliases = {q: " ".join(normalize("NFKC", q).split()) for q in queries}
    normalized = list(dict.fromkeys(aliases.values()))
    existing = {row.section.section_id for row in book.rows.values()}
    hits = _local(snapshot, locations, existing.copy(), scope, as_of)
    local = [hit.chunk_id for hit in hits]
    focused = {hit.context.parts[0].section_id for hit in hits}
    matches: dict[str, list[str]] = {}
    searches = []
    embedding = None
    if normalized:
        embedding = await embed_queries(snapshot, client, normalized)
        for query, vector in zip(normalized, embedding.data, strict=True):
            # 双路各取十条。过滤已见与低相关项后才占用新焦点预算。
            candidates, report = rank_candidates(
                snapshot, query, vector, top_k=20, scope=scope, as_of=as_of
            )
            terms = _anchors(snapshot, query)
            groups = [
                _anchors(snapshot, part) for part in set(query.casefold().split()) if len(part) > 1
            ]
            selected = []
            matches[query] = []
            for hit in candidates:
                chunk = snapshot.original(hit.chunk_id)
                if chunk.section_id in existing or not hit.context.complete:
                    continue
                # 纯向量后排通常仍能凑满 K 条。至少保留两个有来源的词面锚点，
                # 单术语查询要求命中该术语。通过此筛选也只代表候选相关。
                matched_terms = terms.intersection(chunk.tokens)
                if not terms or len(matched_terms) < min(2, len(terms)):
                    continue
                # 不同线索分别匹配，避免一个短语的两个分词认领另一个子问的资料。
                if len(groups) > 1 and sum(bool(g & matched_terms) for g in groups) < 2:
                    continue
                # 证据只回读一次，相关性和配额按每个查询独立判断。
                matches[query].append(chunk.section_id)
                if chunk.section_id not in focused:
                    hits.append(hit)
                    selected.append(hit.chunk_id)
                    focused.add(chunk.section_id)
                if len(matches[query]) == MAX_FOCUS:
                    break
            searches.append({**report, "selected": selected, "matched_sections": matches[query]})
    merged = make_book(snapshot, tuple(hits), base=book)
    added = tuple(key for key in merged.rows if key not in book.rows)
    added_sections = {merged.rows[k].section.section_id for k in added}
    return SupplementResult(
        merged,
        embedding,
        {
            "local_chunks": local,
            "searches": searches,
            "added_locations": {k: merged.rows[k].location for k in added},
        },
        added,
        {
            q: tuple(sid for sid in matches[normalized_q] if sid in added_sections)
            for q, normalized_q in aliases.items()
        },
    )
