"""从同一发布包恢复检索索引与可核对的原文。加载和回读均不访问模型或源目录。"""

import json
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel
from rank_bm25 import BM25Okapi

from .chunking import split_section
from .facts import validate_facts
from .schemas import Chunk, Fact, KnowledgeError, Manifest, Section, digest, file_hash


@dataclass(frozen=True)
class Excerpt:
    section_id: str
    source_file: str
    source_lines: tuple[int, ...]
    text: str


@dataclass(frozen=True)
class Context:
    """complete 为假时缺少完整上下文，不能仅凭返回的部分正文作答。"""

    parts: tuple[Excerpt, ...]
    complete: bool


@dataclass(frozen=True)
class Snapshot:
    manifest: Manifest
    chunks: list[Chunk]
    sections: list[Section]
    facts: list[Fact]
    vectors: NDArray[np.float32] = field(repr=False)
    bm25: BM25Okapi = field(repr=False)

    @cached_property
    def _by_chunk(self) -> dict[str, Chunk]:
        return {c.chunk_id: c for c in self.chunks}

    @cached_property
    def _by_section(self) -> dict[str, Section]:
        return {s.section_id: s for s in self.sections}

    @cached_property
    def _required(self) -> dict[tuple[str, str], list[Section]]:
        by_task: dict[tuple[str, str], list[Section]] = {}
        for section in self.sections:
            if section.required:
                by_task.setdefault((section.doc_id, section.parent_id), []).append(section)
        return by_task

    def original(self, chunk_id: str) -> Chunk:
        """只接受本包的片段编号，绝不把外部输入当文件路径或数组下标。"""
        if not isinstance(chunk_id, str) or chunk_id not in self._by_chunk:
            raise KnowledgeError("知识版本中找不到该片段")
        return self._by_chunk[chunk_id]

    def expand(self, chunk_id: str, *, budget: int = 1500) -> Context:
        """预算计正文字符及段间换行。保留命中块，补齐同任务的前提和例外。"""
        hit = self.original(chunk_id)
        focus = self._by_section[hit.section_id]
        remaining = budget - len(hit.original_text)
        if remaining < 0:
            return Context((), False)
        parts = [Excerpt(hit.section_id, focus.source_file, hit.source_lines, hit.original_text)]
        complete = True
        for section in self._required.get((focus.doc_id, focus.parent_id), []):
            if section.section_id == focus.section_id:
                continue
            # 同一操作可分单个/批量等子流程。仅继承本分支及上级的共享条件。
            scope = section.heading_path[:-1]
            if focus.heading_path[: len(scope)] != scope:
                continue
            text = "\n".join(section.lines)
            if section.image_only or len(text) + 1 > remaining:
                complete = False
                continue
            parts.append(
                Excerpt(section.section_id, section.source_file, section.source_lines, text)
            )
            remaining -= len(text) + 1

        # 长章节可能拆成多个检索块。尽可能恢复同节正文，不能用半句替代完整条件。
        full = "\n".join(focus.lines)
        if len(full) - len(hit.original_text) <= remaining:
            parts[0] = Excerpt(focus.section_id, focus.source_file, focus.source_lines, full)
        else:
            complete = False
        return Context(tuple(parts), complete)


def _file(path: Path) -> Path:
    if path.is_symlink() or not path.is_file():
        raise KnowledgeError(f"知识包缺少有效文件 {path.name}")
    return path


def _records[T: BaseModel](path: Path, schema: type[T]) -> list[T]:
    with path.open("rb") as stream:
        return [schema.model_validate_json(line, strict=True) for line in stream]


def _check_files(directory: Path, manifest: Manifest) -> None:
    names = {"chunks.jsonl", "sections.jsonl", "vectors.npy"}
    if ("facts.csv" in manifest.sources) != bool(manifest.fact_ids):
        raise KnowledgeError("事实来源与知识包标注不符")
    if manifest.fact_ids:
        names.add("facts.jsonl")
    elif (directory / "facts.jsonl").exists():
        raise KnowledgeError("知识包出现未声明的事实文件")
    # 只读固定文件，不将清单中的任意名称拼成路径。
    if manifest.files.keys() != names:
        raise KnowledgeError("知识包文件清单不符")
    for name in names:
        if file_hash(_file(directory / name)) != manifest.files[name]:
            raise KnowledgeError(f"{name} 摘要不符")


def _check_links(
    manifest: Manifest, sections: list[Section], chunks: list[Chunk], facts: list[Fact]
) -> None:
    if not chunks or tuple(c.chunk_id for c in chunks) != manifest.chunk_ids:
        raise KnowledgeError("片段为空或顺序与清单不符")
    if len(set(manifest.chunk_ids)) != len(chunks):
        raise KnowledgeError("片段编号重复")
    if tuple(f.fact_id for f in facts) != manifest.fact_ids:
        raise KnowledgeError("事实顺序与清单不符")
    validate_facts(facts, sections)
    if {s.doc_id for s in sections} != manifest.doc_versions.keys():
        raise KnowledgeError("来源文档清单不符")

    for section in sections:
        numbers = section.source_lines
        if (
            section.source_file not in manifest.sources
            or section.doc_version != manifest.doc_versions[section.doc_id]
            or len(numbers) != len(section.lines)
            or not numbers
            or numbers[0] < 1
            or tuple(sorted(set(numbers))) != numbers
        ):
            raise KnowledgeError("原文章节版本或定位不符")

    # 复用原来的切分规则，涵盖表头重复和超长单行。无需再次分词或向量化。
    spans = (
        (section, numbers, text)
        for section in sections
        if not section.image_only
        for numbers, text in split_section(section)
    )
    for chunk, (section, numbers, text) in zip(chunks, spans, strict=True):
        if (
            chunk.section_id != section.section_id
            or chunk.parent_id != section.parent_id
            or chunk.source_lines != numbers
            or chunk.original_text != text
            or not chunk.tokens
        ):
            raise KnowledgeError("片段与原文、定位或分词不符")
        if chunk.embedding_key != digest(
            manifest.embedding_model,
            manifest.dimensions,
            manifest.vector_revision,
            chunk.retrieval_text,
        ):
            raise KnowledgeError("片段与向量配置不符")


def _vectors(path: Path, shape: tuple[int, int]) -> NDArray[np.float32]:
    with path.open("rb") as stream:
        matrix = np.lib.format.read_array(stream, allow_pickle=False)
        if stream.read(1) or matrix.dtype != np.float32 or matrix.shape != shape:
            raise KnowledgeError("向量文件格式、行数或维度不符")
    if not np.isfinite(matrix).all() or not np.allclose(np.linalg.norm(matrix, axis=1), 1):
        raise KnowledgeError("向量包含非有限值、零行或未归一化")
    matrix.flags.writeable = False
    return matrix


def load_snapshot(
    directory: Path, *, model: str | None = None, dimensions: int | None = None
) -> Snapshot:
    """直接校验单个发布包，允许构建期间的临时目录。"""
    try:
        if directory.is_symlink():
            raise KnowledgeError("知识包目录不能使用符号链接")
        data = _file(directory / "manifest.json").read_bytes()
        manifest = Manifest.model_validate_json(data, strict=True)
        if model is not None and model != manifest.embedding_model:
            raise KnowledgeError("向量模型与知识包不符")
        if dimensions is not None and dimensions != manifest.dimensions:
            raise KnowledgeError("向量维度与知识包不符")
        _check_files(directory, manifest)
        sections = _records(directory / "sections.jsonl", Section)
        chunks = _records(directory / "chunks.jsonl", Chunk)
        facts = _records(directory / "facts.jsonl", Fact) if manifest.fact_ids else []
        _check_links(manifest, sections, chunks, facts)
        vectors = _vectors(directory / "vectors.npy", (len(chunks), manifest.dimensions))
        bm25 = BM25Okapi([c.tokens for c in chunks])
        return Snapshot(manifest, chunks, sections, facts, vectors, bm25)
    except KnowledgeError:
        raise
    except (OSError, ValueError, TypeError, EOFError, OverflowError):
        raise KnowledgeError("知识包文件无法读取或格式不正确") from None


def load_current(
    root: Path, *, model: str | None = None, dimensions: int | None = None
) -> Snapshot:
    """指针只读一次。版本号必须是单个合法目录名，禁止跳转到其他位置。"""
    try:
        pointer = json.loads(_file(root / "current.json").read_bytes())
        version = pointer.get("kb_version") if isinstance(pointer, dict) else None
    except (OSError, ValueError):
        raise KnowledgeError("无法读取当前知识版本") from None
    if not isinstance(version, str) or not re.fullmatch(r"kb-[0-9a-f]{32}", version):
        raise KnowledgeError("当前知识版本编号无效")
    snapshot = load_snapshot(root / version, model=model, dimensions=dimensions)
    if snapshot.manifest.kb_version != version:
        raise KnowledgeError("当前知识版本与清单不符")
    return snapshot
