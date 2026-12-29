"""重新解析全部来源，只向量化缺失的文本。校验整包后才替换当前指针。"""

import json
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

import numpy as np

from ..models import ModelClient, ModelError
from .chunking import PIPELINE, VECTOR_REVISION, make_chunks
from .facts import load_facts
from .parser import parse_document
from .schemas import Chunk, Fact, KnowledgeError, Manifest, Section, file_hash
from .store import Snapshot, load_current, load_snapshot

BATCH_SIZE = 20
DEFAULT_LIMIT = 100_000


@dataclass
class Plan:
    manifest: Manifest
    sections: list[Section]
    facts: list[Fact]
    chunks: list[Chunk]
    previous: Snapshot | None
    missing: dict[str, str]
    removed: tuple[str, ...]

    @property
    def input_bytes(self) -> int:
        return sum(len(text.encode()) for text in self.missing.values())


@dataclass(frozen=True)
class BuildReport:
    kb_version: str
    documents: int
    chunks: int
    facts: int
    new_vectors: int
    reused: int
    removed: tuple[str, ...]
    calls: int
    input_tokens: int | None
    embedding_ms: int


def read_sections(source: Path) -> list[Section]:
    sections = []
    documents = set()
    for path in sorted((source / "articles").glob("*.md")):
        rows = parse_document(path)
        if not rows or rows[0].doc_id in documents:
            raise KnowledgeError(f"{path.name} 无正文或文档编号重复")
        documents.add(rows[0].doc_id)
        sections.extend(rows)
    if not sections:
        raise KnowledgeError("未找到 Markdown 知识文档")
    if len({s.section_id for s in sections}) != len(sections):
        raise KnowledgeError("重复章节编号")
    return sections


def _sources(source: Path) -> dict[str, str]:
    paths = [*(source / "articles").glob("*.md"), source / "facts.csv", source / "terms.txt"]
    return {p.relative_to(source).as_posix(): file_hash(p) for p in paths if p.is_file()}


def _check_changes(
    old: Snapshot,
    sections: list[Section],
    facts: list[Fact],
    sources: dict[str, str],
    confirm_removed: set[str],
) -> None:
    before = {s.doc_id: s for s in old.sections}
    for section in sections:
        previous = before.get(section.doc_id)
        if (
            previous
            and previous.doc_version == section.doc_version
            and old.manifest.sources[previous.source_file] != sources[section.source_file]
        ):
            raise KnowledgeError(f"{section.doc_id} 原文变化但文档未升版")

    # 不能通过删表、移走规则或复用既有 ID 静默移除此前的保护。
    def coverage(f: Fact, scope: Section) -> tuple:
        return (
            f.fact_id,
            f.section_id,
            f.scope,
            f.subject,
            f.relation,
            f.object,
            f.condition,
            scope.product,
            scope.edition,
        )

    new_sections = {s.section_id: s for s in sections}
    old_sections = {s.section_id: s for s in old.sections}
    positions = {coverage(f, new_sections[f.section_id]) for f in facts}
    removed = {
        f.fact_id for f in old.facts if coverage(f, old_sections[f.section_id]) not in positions
    }
    # 同一份原文上修改引用行或业务结论，也应让复核者看到旧保护的变动。
    previous_facts = {f.fact_id: f for f in old.facts}
    for fact in facts:
        last = previous_facts.get(fact.fact_id)
        if (
            last
            and fact.source_hash == last.source_hash
            and (fact.value, fact.body_line) != (last.value, last.body_line)
        ):
            removed.add(fact.fact_id)
    if removed != confirm_removed:
        raise KnowledgeError(
            "请核对事实覆盖变动并准确指定 --confirm-removed " + " ".join(sorted(removed))
        )


def prepare(
    source: Path,
    root: Path,
    model: str,
    dimensions: int,
    *,
    revision: str = VECTOR_REVISION,
    confirm_removed: set[str] | None = None,
) -> Plan:
    sources = _sources(source)
    sections = read_sections(source)
    facts = load_facts(source / "facts.csv", sections)
    pointer = root / "current.json"
    if not pointer.exists() and (pointer.is_symlink() or any(root.glob("kb-*"))):
        raise KnowledgeError("检测到已有知识包但当前版本指针丢失，请先恢复")
    previous = load_current(root) if pointer.exists() else None
    if previous:
        _check_changes(previous, sections, facts, sources, confirm_removed or set())
    elif confirm_removed:
        raise KnowledgeError("无上一版本，不能确认删除事实")
    terms = ()
    if "terms.txt" in sources:
        words = (source / "terms.txt").read_text(encoding="utf-8-sig").splitlines()
        terms = tuple(sorted({w.strip().casefold() for w in words if w.strip()}))
    chunks = make_chunks(sections, terms, model, dimensions, revision)
    if _sources(source) != sources:
        raise KnowledgeError("读取期间知识源发生变化，请重新检查")
    cached = {c.embedding_key for c in previous.chunks} if previous else set()
    missing = {c.embedding_key: c.retrieval_text for c in chunks if c.embedding_key not in cached}
    manifest = Manifest(
        kb_version="kb-" + uuid4().hex,
        embedding_model=model,
        dimensions=dimensions,
        vector_revision=revision,
        pipeline=PIPELINE,
        terms=terms,
        chunk_ids=tuple(c.chunk_id for c in chunks),
        fact_ids=tuple(f.fact_id for f in facts),
        doc_versions={s.doc_id: s.doc_version for s in sections},
        sources=sources,
        files={},
    )
    removed = set(previous.manifest.chunk_ids) - set(manifest.chunk_ids) if previous else set()
    return Plan(manifest, sections, facts, chunks, previous, missing, tuple(sorted(removed)))


def _publish(source: Path, root: Path, plan: Plan, matrix: np.ndarray) -> None:
    root.mkdir(parents=True, exist_ok=True)
    version = plan.manifest.kb_version
    with TemporaryDirectory(dir=root) as staging:
        stage = Path(staging)
        package = stage / version
        package.mkdir()
        for name, rows in (
            ("sections", plan.sections),
            ("chunks", plan.chunks),
            ("facts", plan.facts),
        ):
            if rows:
                with (package / f"{name}.jsonl").open("w", encoding="utf-8") as output:
                    for row in rows:
                        output.write(row.model_dump_json() + "\n")
        np.save(package / "vectors.npy", matrix, allow_pickle=False)
        files = {p.name: file_hash(p) for p in package.iterdir()}
        manifest = plan.manifest.model_copy(update={"files": files})
        (package / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
        load_snapshot(package)
        if _sources(source) != manifest.sources:
            raise KnowledgeError("构建期间知识源发生变化，未发布")
        pointer = stage / "current.json"
        pointer.write_text(json.dumps({"kb_version": version}), encoding="utf-8")
        package.rename(root / version)
        pointer.replace(root / "current.json")


async def build(
    source: Path,
    root: Path,
    client: ModelClient,
    *,
    revision: str = VECTOR_REVISION,
    confirm_removed: set[str] | None = None,
    max_input_bytes: int = DEFAULT_LIMIT,
) -> BuildReport:
    plan = prepare(
        source,
        root,
        client.settings.embedding_model,
        client.settings.embedding_dimensions,
        revision=revision,
        confirm_removed=confirm_removed,
    )
    if plan.missing and max_input_bytes and not all(s.simulated for s in plan.sections):
        raise KnowledgeError("当前演示构建仅允许向量化模拟资料，未发送")
    if plan.input_bytes > max_input_bytes:
        raise KnowledgeError(
            f"需向量化 {len(plan.missing)} 条共 {plan.input_bytes} 字节，超出本次限制，未发送"
        )
    vectors = {}
    if old := plan.previous:
        vectors = {c.embedding_key: v for c, v in zip(old.chunks, old.vectors, strict=True)}
    keys = list(plan.missing)
    tokens, elapsed, calls = 0, 0, 0
    for start in range(0, len(keys), BATCH_SIZE):
        batch = keys[start : start + BATCH_SIZE]
        try:
            result = await client.embed([plan.missing[key] for key in batch])
        except ModelError as exc:
            raise ModelError(
                f"{exc}，已完成 {calls} 批，用量 {tokens} Token，失败批次用量未知"
            ) from None
        calls += 1
        elapsed += result.elapsed_ms
        tokens = (
            tokens + result.input_tokens
            if tokens is not None and result.input_tokens is not None
            else None
        )
        if result.data.shape != (len(batch), plan.manifest.dimensions):
            raise KnowledgeError("向量响应与批次不符")
        vectors.update(zip(batch, result.data, strict=True))
    matrix = np.stack([vectors[c.embedding_key] for c in plan.chunks])
    _publish(source, root, plan, matrix)
    return BuildReport(
        plan.manifest.kb_version,
        len(plan.manifest.doc_versions),
        len(plan.chunks),
        len(plan.facts),
        len(keys),
        len(plan.chunks) - len(keys),
        plan.removed,
        calls,
        tokens,
        elapsed,
    )
