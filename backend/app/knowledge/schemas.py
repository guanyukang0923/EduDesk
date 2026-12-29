"""原文章节是证据与复核单位，检索行可随切分配置改变。"""

import hashlib
import json
from datetime import date
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class KnowledgeError(ValueError):
    """知识源或快照无法安全使用。"""


def digest(*parts: object) -> str:
    data = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_min_length=1)


class Document(Record):
    doc_id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]*$")
    version: str
    product: str
    edition: str
    effective_from: date
    simulated: bool
    kind: Literal["guide", "faq"] = "guide"


class Section(Record):
    section_id: str
    parent_id: str
    doc_id: str
    doc_version: str
    product: str
    edition: str
    effective_from: date
    source_file: str
    heading_path: tuple[str, ...]
    lines: tuple[str, ...]
    source_lines: tuple[int, ...]
    source_hash: str
    required: bool = False
    question_line: int | None = None
    images: tuple[str, ...] = ()
    image_only: bool = False
    simulated: bool = True


class Fact(Record):
    fact_id: str
    section_id: str
    doc_version: str
    body_line: int = Field(ge=1)
    scope: str
    subject: str
    relation: str
    object: str
    value: str
    condition: str
    source_hash: str


class Chunk(Record):
    chunk_id: str
    section_id: str
    parent_id: str
    source_lines: tuple[int, ...]
    original_text: str
    retrieval_text: str
    tokens: tuple[str, ...]
    embedding_key: str


class Manifest(Record):
    schema_version: Literal[1] = 1
    kb_version: str = Field(pattern=r"^kb-[0-9a-f]{32}$")
    embedding_model: str
    dimensions: int = Field(gt=0)
    vector_revision: str
    chunk_ids: tuple[str, ...]
    fact_ids: tuple[str, ...]
    sources: dict[str, str]
    files: dict[str, str]
    doc_versions: dict[str, str]
    terms: tuple[str, ...]
    pipeline: str
