"""在固定召回上故意让选择器犯错。这里不测模型的命中率。"""

import json
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from backend.app.config import KNOWLEDGE_SOURCE
from backend.app.knowledge.build import build
from backend.app.knowledge.store import load_current
from backend.app.models import ModelError, ModelResult
from backend.app.rag.evidence import make_book
from backend.app.rag.pipeline import answer
from backend.app.rag.questions import account_query, scoped_question, split_questions
from backend.app.rag.retrieval import Hit, SearchResult
from backend.app.rag.validation import validate
from backend.app.schemas import Choice, Diagnostics, Plan
from backend.app.traces import Trace

pytestmark = pytest.mark.anyio


@pytest.fixture
async def snapshot(tmp_path, mock_embedder):
    await build(KNOWLEDGE_SOURCE, tmp_path, mock_embedder)
    return load_current(tmp_path)


def choice(*refs, kind="direct", i=1, gap="none"):
    return Choice(target=i, kind=kind, refs=list(refs), gap=gap)


def candidates(snapshot, *needles):
    keys = [next(c.chunk_id for c in snapshot.chunks if n in c.original_text) for n in needles]
    return tuple(Hit(k, snapshot.expand(k)) for k in keys)


def run(monkeypatch, snapshot, hits, choices, question, reviewer=None):
    result = SearchResult(hits, ModelResult(None, 15, 8), {})
    monkeypatch.setattr("backend.app.rag.pipeline.retrieve", AsyncMock(return_value=result))
    model = AsyncMock()
    model.generate_json.return_value = ModelResult(Plan(choices=choices), 120, 311, 24)
    trace = Trace(snapshot.manifest.kb_version, "fake", "fake", "test")
    coro = answer(question, snapshot, model, trace, Diagnostics(), reviewer=reviewer)
    return coro, model


async def test_operational_answer_adds_conditions_without_model_prose(snapshot, monkeypatch):
    hits = candidates(snapshot, "找到误排")
    coro, model = run(monkeypatch, snapshot, hits, [choice("E1", kind="steps")], "怎么删除一节课？")
    data = await coro
    assert data.status == "answered"
    assert [r.line for r in data.sources] == [72, 76, 84]
    assert "不能直接恢复" in data.copy_text and "仅机构管理员" in data.copy_text
    assert "永久" not in data.copy_text and "E1" not in data.copy_text
    assert data.diagnostics.generation_calls == data.diagnostics.embedding_calls == 1
    model.generate_json.assert_awaited_once()
    payload = json.loads(model.generate_json.await_args.args[1])
    assert payload["targets"] == {"1": "怎么删除一节课？"}
    assert "E1" in payload["evidence"][0]["lines"]


async def test_sibling_question_cannot_supply_a_value(snapshot, monkeypatch):
    hits = candidates(snapshot, "专业版支持分组讨论", "24 名")
    coro, _ = run(
        monkeypatch,
        snapshot,
        hits,
        [choice("E1"), choice("E2", i=2)],
        "专业版能分组讨论吗？每个小组最多能安排几名学生？",
    )
    data = await coro
    assert data.status == "partial"
    assert data.parts[1].reason_code == "scope_mismatch"
    assert [s.line for s in data.sources] == [35]
    assert "不知道" in data.copy_text and "24" not in data.copy_text


async def test_reject_duration_borrowed_from_different_subject(snapshot):
    book = make_book(snapshot, candidates(snapshot, "10 个自然日", "查看回放"))
    decision = validate(snapshot, book, "试用期内课程回放会保存多久？", choice("E1", "E2"))
    assert decision.reason == "scope_mismatch"
    assert validate(snapshot, book, "基础版试用多久？", choice("E1")).reason != "ok"
    assert validate(snapshot, book, "回放保留多久？", choice("E2")).reason == "missing_duration"
    assert validate(snapshot, book, "试用期有几天？", choice("E1")).reason == "ok"


async def test_reject_wrong_tier(snapshot):
    book = make_book(snapshot, candidates(snapshot, "24 名", "8 名"))
    assert validate(snapshot, book, "基础版能让多少名学生同时开麦？", choice("E1")).reason != "ok"
    assert validate(snapshot, book, "基础版能让多少名学生同时开麦？", choice("E2")).reason == "ok"


async def test_reviewer_can_only_veto_an_existing_target(snapshot, monkeypatch):
    reviewer = AsyncMock()
    reviewer.reject.return_value = ModelResult({1}, 56, 400, 24)
    hits = candidates(snapshot, "专业版支持分组讨论")
    coro, _ = run(monkeypatch, snapshot, hits, [choice("E1")], "专业版支持分组吗？", reviewer)
    data = await coro
    reviewer.reject.assert_awaited_once()
    assert data.status == "unknown" and data.reason_code == "review_rejected"
    assert not data.sources and "不知道" in data.copy_text
    reviewer.reject.return_value = ModelResult({2}, 56, 400, 24)
    coro, _ = run(monkeypatch, snapshot, hits, [choice("E1")], "专业版支持分组吗？", reviewer)
    with pytest.raises(ModelError, match="invalid_review"):
        await coro


async def test_known_policy_needs_real_coverage_then_checks_the_same_case_without_facts(
    snapshot, monkeypatch
):
    q = "课程转交后，接手教师能下载历史课节回放吗？"
    a = candidates(snapshot, "只授予")
    ab = candidates(snapshot, "只授予", "身份本身")
    for hits, flags, selection, status in [
        (a, True, choice("E1"), "unknown"),
        (ab, True, choice("E1"), "answered"),
        (ab, False, choice("E1", "E3", kind="combine"), "answered"),
        (a, False, choice("E1", kind="combine"), "unknown"),
    ]:
        kb = snapshot if flags else replace(snapshot, facts=[])
        coro, _ = run(monkeypatch, kb, hits, [selection], q)
        data = await coro
        assert data.status == status
        if status == "answered":
            assert len({s.doc_id for s in data.sources}) == 2
            assert "仍然有效" in data.copy_text
        else:
            assert not data.sources and "不知道" in data.copy_text


async def test_malformed_plans_and_target_coverage(snapshot, monkeypatch):
    for changes in (
        {"target": True},
        {"refs": []},
        {"gap": "rule"},
        {"answer": "永久免费"},
        {"kind": "unknown"},
    ):
        with pytest.raises(ValidationError):
            Choice.model_validate({**choice("E1").model_dump(), **changes})
    hits = candidates(snapshot, "专业版支持分组讨论")
    for items, reason in [
        ([choice("E80")], "invalid_reference"),
        ([choice("E1"), choice("E1")], "invalid_target"),
        ([choice("E1")], "incomplete_targets"),
    ]:
        coro, _ = run(monkeypatch, snapshot, hits, items, "可以分组吗？每组多少人？")
        with pytest.raises(ModelError, match=reason):
            await coro


async def test_mixed_and_cross_clause_context():
    assert len(split_questions("回放在哪看以及会保留多久？")) == 2
    targets = split_questions("课程转交后，新老师是什么角色，能下载历史回放吗？")
    assert scoped_question(targets, 2) == "课程转交后，能下载历史回放吗？"
    assert account_query("李老师目前到底是什么身份？")
    assert not account_query("我怎么查看账号当前的授权信息？")


@pytest.mark.parametrize("number", [None, 37, 65, "conflict"])
async def test_unseen_document_changes_without_terms_facts_or_static_identifiers(
    tmp_path, mock_embedder, monkeypatch, number
):
    src = tmp_path / "input"
    (src / "articles").mkdir(parents=True)
    raw = """---
doc_id: ZX
version: v2
product: 渲染工作室
edition: 专业服务
simulated: true
effective_from: "2020-01-01"
---
# 渲染任务说明
## 移除及找回
可在任务列表预览成品。
"""
    if number == "conflict":
        raw += "渲染成品保存 37 天。\n渲染成品保存 65 天。\n"
    elif number:
        raw += f"渲染成品保存 {number} 天。\n"
    (src / "articles" / "guide.md").write_text(raw, encoding="utf-8")
    await build(src, tmp_path / "index", mock_embedder)
    kb = load_current(tmp_path / "index")
    hits = candidates(kb, "预览成品")
    coro, _ = run(monkeypatch, kb, hits, [choice("E2" if number else "E1")], "渲染成品能保存多久？")
    result = await coro
    if type(number) is int:
        assert f"{number} 天" in result.copy_text
        assert result.status == "answered"
    else:
        assert result.status == "unknown" and not result.sources


async def test_rule_does_not_copy_preparation_steps(snapshot):
    hits = candidates(snapshot, "在预览中取消勾选")
    book = make_book(snapshot, hits)
    key = next(k for k, r in book.rows.items() if "在预览中取消勾选" in r.text)
    data = validate(snapshot, book, "预览里去掉这一行，会自动补吗？", choice(key))
    assert data.reason == "ok" and [r.line for r in data.rows] == [40]
