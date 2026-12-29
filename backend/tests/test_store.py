"""在临时目录改动发布包，确认重载只接受完整、可回查的快照。"""

import json
from pathlib import Path

import numpy as np
import pytest

from backend.app.knowledge.build import build
from backend.app.knowledge.schemas import KnowledgeError, file_hash
from backend.app.knowledge.store import load_current, load_snapshot

SOURCE = Path(__file__).resolve().parents[2] / "knowledge"


@pytest.fixture
async def package(tmp_path, mock_embedder, anyio_backend):
    report = await build(SOURCE, tmp_path, mock_embedder)
    return tmp_path / report.kb_version


def _rehash(file: Path):
    """单独测试格式、语义关联等防线，让目标文件先通过清单摘要校验。"""
    path = file.parent / "manifest.json"
    manifest = json.loads(path.read_bytes())
    manifest["files"][file.name] = file_hash(file)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_reload_restores_rankings_and_exact_source_without_api_calls(package, mock_embedder):
    mock_embedder.calls.clear()
    snap = load_current(package.parent, model="test-vector", dimensions=3)
    assert not mock_embedder.calls
    assert snap.manifest.kb_version == package.name
    assert snap.bm25.corpus_size == len(snap.chunks) == len(snap.vectors)
    assert snap.vectors.dtype == np.float32 and not snap.vectors.flags.writeable
    chunk = snap.original("RP-03")
    assert chunk.original_text != chunk.retrieval_text
    (part,) = snap.expand(chunk.chunk_id).parts
    assert part.source_lines == chunk.source_lines
    lines = (SOURCE / part.source_file).read_text(encoding="utf-8").splitlines()
    assert part.text == chunk.original_text == "\n".join(lines[n - 1] for n in part.source_lines)
    with pytest.raises(KnowledgeError):
        snap.original("../RP-03")
    with pytest.raises(KnowledgeError):
        load_current(package.parent, model="different-model")
    with pytest.raises(KnowledgeError):
        load_snapshot(package, dimensions=4)


def test_expansion_never_truncates_required_context(package):
    snap = load_snapshot(package)
    hit = next(c for c in snap.chunks if c.parent_id == "LS-03" and "确认删除" in c.original_text)
    full = snap.expand(hit.chunk_id)
    assert full.complete and len(full.parts) > 1
    size = len("\n".join(p.text for p in full.parts))
    assert snap.expand(hit.chunk_id, budget=size) == full
    small = snap.expand(hit.chunk_id, budget=size - 1)
    assert not small.complete
    assert small.parts[0].text == hit.original_text
    assert all(part in full.parts for part in small.parts)
    assert len("\n".join(p.text for p in small.parts)) < size
    empty = snap.expand(hit.chunk_id, budget=len(hit.original_text) - 1)
    assert not empty.complete and not empty.parts


@pytest.mark.anyio
async def test_long_line_and_image_only_section_without_facts(tmp_path, mock_embedder):
    articles = tmp_path / "source" / "articles"
    articles.mkdir(parents=True)
    header = (SOURCE / "articles/replay.md").read_text(encoding="utf-8").split("## RP-01")[0]
    line = "课堂回放的播放入口有权限限制。" * 60 + "请先核对该课程是否开放回放。"
    text = f"{header}## RP-01 回放\n\n{line}\n\n## RP-02 图示\n\n![图](diagram.svg)\n"
    (articles / "guide.md").write_text(text, encoding="utf-8")
    root = tmp_path / "releases"
    await build(articles.parent, root, mock_embedder)
    snap = load_current(root)
    assert not snap.facts and snap.sections[-1].image_only
    assert len(snap.chunks) > 1 and {c.section_id for c in snap.chunks} == {"RP-01"}
    first = snap.chunks[0]
    limited = snap.expand(first.chunk_id, budget=len(first.original_text))
    assert not limited.complete and limited.parts[0].text == first.original_text
    full = snap.expand(first.chunk_id, budget=len(line))
    assert full.complete and full.parts[0].text == line
    assert full.parts[0].source_lines == first.source_lines


def test_version_pointer_is_local_and_must_match_manifest(package):
    root = package.parent
    pointer = root / "current.json"
    for value in (f"../{root.name}/{package.name}", str(package), [package.name]):
        pointer.write_text(json.dumps({"kb_version": value}), encoding="utf-8")
        with pytest.raises(KnowledgeError):
            load_current(root)
    alias = root / ("kb-" + "0" * 32)
    alias.symlink_to(package, target_is_directory=True)
    with pytest.raises(KnowledgeError):
        load_snapshot(alias)
    package.rename(root / ("kb-" + "1" * 32))
    pointer.write_text(json.dumps({"kb_version": "kb-" + "1" * 32}), encoding="utf-8")
    with pytest.raises(KnowledgeError, match="清单"):
        load_current(root)


def test_reordered_vectors_or_missing_facts_block_loading(package):
    path = package / "vectors.npy"
    rows = np.load(path, allow_pickle=False)
    np.save(path, rows[::-1], allow_pickle=False)
    with pytest.raises(KnowledgeError, match="摘要"):
        load_snapshot(package)
    np.save(path, rows, allow_pickle=False)
    (package / "facts.jsonl").rename(package / "missing")
    with pytest.raises(KnowledgeError, match="facts.jsonl"):
        load_snapshot(package)
    path = package / "manifest.json"
    manifest = json.loads(path.read_bytes())
    del manifest["files"]["facts.jsonl"]
    manifest["fact_ids"] = []
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(KnowledgeError, match="事实来源"):
        load_snapshot(package)


@pytest.mark.parametrize(
    ("name", "change"),
    [
        ("sections", {"doc_version": "v999"}),
        ("chunks", {"source_lines": [0]}),
        ("chunks", {"original_text": "不是该片段的原文"}),
        ("chunks", {"embedding_key": "wrong-vector"}),
        ("chunks", {"chunk_id": "wrong-order"}),
        ("facts", {"body_line": 999}),
    ],
)
def test_inconsistent_records_block_loading(package, name, change):
    path = package / f"{name}.jsonl"
    rows = path.read_text(encoding="utf-8").splitlines()
    rows[0] = json.dumps(json.loads(rows[0]) | change)
    path.write_text("\n".join(rows), encoding="utf-8")
    _rehash(path)
    with pytest.raises(KnowledgeError):
        load_snapshot(package)


@pytest.mark.parametrize("error", ["rows", "dimensions", "dtype", "object", "zero", "nan", "scale"])
def test_malformed_vectors_block_loading(package, error):
    path = package / "vectors.npy"
    matrix = np.load(path, allow_pickle=False)
    match error:
        case "rows":
            matrix = matrix[:-1]
        case "dimensions":
            matrix = matrix[:, :-1]
        case "dtype":
            matrix = matrix.astype(np.float64)
        case "object":
            matrix = matrix.astype(object)
        case "zero":
            matrix[0] = 0
        case "nan":
            matrix[0, 0] = np.nan
        case "scale":
            matrix[0] *= 2
    np.save(path, matrix, allow_pickle=error == "object")
    _rehash(path)
    with pytest.raises(KnowledgeError):
        load_snapshot(package)
