"""以独立的两篇手册验证版本演进，故意制造失败时检查线上指针不变。"""

import json
import shutil
from pathlib import Path

import numpy as np
import pytest

from backend.app.knowledge.build import build, prepare, read_sections
from backend.app.knowledge.facts import approve_facts
from backend.app.knowledge.schemas import KnowledgeError
from backend.app.knowledge.store import load_current, load_snapshot
from backend.app.models import ModelError

pytestmark = pytest.mark.anyio
KNOWLEDGE = Path(__file__).resolve().parents[2] / "knowledge"


@pytest.fixture
def source(tmp_path):
    base = tmp_path / "source"
    (base / "articles").mkdir(parents=True)
    for name in ("transfer.md", "replay.md"):
        shutil.copy(KNOWLEDGE / "articles" / name, base / "articles" / name)
    return base


def _edit(path, changes):
    text = path.read_text(encoding="utf-8")
    for old, new in changes:
        assert old in text
        text = text.replace(old, new)
    path.write_text(text, encoding="utf-8")


async def test_base_versions_and_no_unconfirmed_loss(tmp_path, source, mock_embedder):
    root = tmp_path / "snapshots"
    first = await build(source, root, mock_embedder)
    assert (first.facts, first.chunks, first.new_vectors, first.calls) == (0, 6, 6, 1)
    initial = load_current(root)
    assert initial.original("RP-03").source_lines == (23, 24)
    assert not (root / first.kb_version / "facts.jsonl").exists()

    shutil.copy(KNOWLEDGE / "facts.csv", source)
    second = await build(source, root, mock_embedder, max_input_bytes=0)
    assert (second.facts, second.reused, second.calls) == (8, 6, 0)
    np.testing.assert_array_equal(initial.vectors, load_current(root).vectors)
    assert not load_snapshot(root / first.kb_version).facts
    (source / "facts.csv").rename(source / "archived.csv")
    with pytest.raises(KnowledgeError, match="F08"):
        await build(source, root, mock_embedder)
    assert load_current(root).manifest.kb_version == second.kb_version
    third = await build(
        source, root, mock_embedder, confirm_removed={f"F{i:02}" for i in range(1, 9)}
    )
    assert third.facts == third.calls == 0


async def test_only_reembed_effective_text_changes(tmp_path, source, mock_embedder):
    first = await build(source, tmp_path, mock_embedder)
    unchanged = await build(source, tmp_path, mock_embedder)
    assert unchanged.reused == first.new_vectors == 6 and unchanged.calls == 0
    path = source / "articles/replay.md"
    _edit(path, [("下载到本地", "保存到电脑")])
    with pytest.raises(KnowledgeError, match="升版"):
        await build(source, tmp_path, mock_embedder)
    _edit(path, [("version: v1", "version: v2")])
    updated = await build(source, tmp_path, mock_embedder)
    assert updated.new_vectors == 1 and updated.reused == 5
    assert len(mock_embedder.calls) == 2 and "保存到电脑" in mock_embedder.calls[-1][0]
    (source / "terms.txt").write_text("下载权限\n", encoding="utf-8")
    path.rename(path.with_name("z-replay.md"))
    moved = await build(source, tmp_path, mock_embedder)
    assert moved.calls == 0
    snapshot = load_current(tmp_path)
    old = load_snapshot(tmp_path / updated.kb_version)
    assert snapshot.manifest.chunk_ids != old.manifest.chunk_ids
    for i, key in enumerate(snapshot.manifest.chunk_ids):
        np.testing.assert_array_equal(
            snapshot.vectors[i], old.vectors[old.manifest.chunk_ids.index(key)]
        )
    for field, value in [("embedding_model", "new"), ("embedding_dimensions", 5)]:
        setattr(mock_embedder.settings, field, value)
        assert (await build(source, tmp_path, mock_embedder)).new_vectors == 6
    assert (await build(source, tmp_path, mock_embedder, revision="test-v2")).new_vectors == 6


async def test_append_and_remove(tmp_path, source, mock_embedder):
    await build(source, tmp_path, mock_embedder)
    path = source / "articles/replay.md"
    old = path.read_text(encoding="utf-8")
    path.write_text(old.replace("v1", "v2") + "\n## RP-04 新增规则\n\n新规则。\n", encoding="utf-8")
    assert (await build(source, tmp_path, mock_embedder)).new_vectors == 1
    path.write_text(old.replace("v1", "v3"), encoding="utf-8")
    result = await build(source, tmp_path, mock_embedder)
    assert result.removed == ("RP-04",) and result.new_vectors == 0
    assert load_current(tmp_path).vectors.shape == (6, 3)


async def test_review_before_spending(tmp_path, source, mock_embedder):
    path = source / "articles/replay.md"
    shutil.copy(KNOWLEDGE / "facts.csv", source)
    await build(source, tmp_path, mock_embedder)
    _edit(path, [("version: v1", "version: v2"), ("仍然有效", "仍在有效期内")])
    with pytest.raises(KnowledgeError, match="复核"):
        await build(source, tmp_path, mock_embedder)
    assert len(mock_embedder.calls) == 1
    approve_facts(source / "facts.csv", read_sections(source), {"RP-02", "RP-03"})
    assert (await build(source, tmp_path, mock_embedder)).new_vectors == 1


async def test_preflight_and_no_partial_release(tmp_path, source, mock_embedder):
    plan = prepare(source, tmp_path, "test-vector", 3)
    with pytest.raises(KnowledgeError, match="未发送"):
        await build(source, tmp_path, mock_embedder, max_input_bytes=plan.input_bytes - 1)
    assert not mock_embedder.calls
    first = await build(source, tmp_path, mock_embedder)
    previous = (tmp_path / "current.json").read_bytes()
    mock_embedder.settings.embedding_model = "test-other"
    saved = mock_embedder.embed

    async def fail(texts):
        raise ModelError("timeout")

    mock_embedder.embed = fail
    with pytest.raises(ModelError):
        await build(source, tmp_path, mock_embedder)

    async def change_source(texts):
        (source / "terms.txt").write_text("直播课\n", encoding="utf-8")
        return await saved(texts)

    mock_embedder.embed = change_source
    with pytest.raises(KnowledgeError, match="构建期间"):
        await build(source, tmp_path, mock_embedder)
    assert (tmp_path / "current.json").read_bytes() == previous
    assert load_current(tmp_path).manifest.kb_version == first.kb_version


async def test_multiple_batches_and_no_partial_publication(tmp_path, mock_embedder):
    saved = mock_embedder.embed

    async def fail_second(texts):
        if mock_embedder.calls:
            raise ModelError("upstream_http_429")
        return await saved(texts)

    mock_embedder.embed = fail_second
    with pytest.raises(ModelError):
        await build(KNOWLEDGE, tmp_path, mock_embedder)
    assert len(mock_embedder.calls[0]) == 20
    assert not (tmp_path / "current.json").exists()
    mock_embedder.embed = saved
    report = await build(KNOWLEDGE, tmp_path, mock_embedder)
    assert all(len(c) <= 20 for c in mock_embedder.calls)
    assert report.calls >= 2 and report.input_tokens == report.chunks
    assert json.loads((tmp_path / "current.json").read_text())["kb_version"] == report.kb_version


async def test_missing_pointer_does_not_trigger_paid_rebuild(tmp_path, source, mock_embedder):
    await build(source, tmp_path, mock_embedder)
    (tmp_path / "current.json").rename(tmp_path / "backup.json")
    with pytest.raises(KnowledgeError, match="指针"):
        await build(source, tmp_path, mock_embedder)
    assert len(mock_embedder.calls) == 1


@pytest.mark.parametrize(
    "old,new",
    [
        ("该身份不授予", "允许"),
        ("下载,课节回放,该身份不授予,凭该课节身份", "下载,课节回放,该身份不授予,仅试听课"),
    ],
)
async def test_fact_replacement_demands_confirmation(tmp_path, source, mock_embedder, old, new):
    shutil.copy(KNOWLEDGE / "facts.csv", source)
    await build(source, tmp_path, mock_embedder)
    _edit(source / "facts.csv", [(old, new)])
    with pytest.raises(KnowledgeError, match="F07"):
        await build(source, tmp_path, mock_embedder)
    assert len(mock_embedder.calls) == 1
