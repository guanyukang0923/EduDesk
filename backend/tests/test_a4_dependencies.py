"""A4 只在同一问题里连接有据身份、权限及带条件的操作。"""

import json
from dataclasses import replace
from datetime import date
from unittest.mock import AsyncMock

import pytest

from backend.app.config import KNOWLEDGE_SOURCE
from backend.app.knowledge.build import build
from backend.app.knowledge.store import load_current
from backend.app.models import ModelResult
from backend.app.rag.dependencies import check_dependencies
from backend.app.rag.evidence import make_book
from backend.app.rag.pipeline import answer
from backend.app.rag.retrieval import Hit, SearchResult
from backend.app.rag.validation import Decision
from backend.app.schemas import Diagnostics, ReasonedDraft, ReasonedPlan
from backend.app.traces import Trace

pytestmark = pytest.mark.anyio
QUESTION = "接手交接之前上完的课，课节回放已生成，我的角色是什么，从哪里打开？"
RIGHT = "接手交接之前上完的课，课节回放已生成，我的身份是什么，仅凭该身份能下载吗？"


@pytest.fixture
async def kb(tmp_path, mock_embedder):
    await build(KNOWLEDGE_SOURCE, tmp_path, mock_embedder)
    return load_current(tmp_path)


def hits(kb, *locations):
    for doc, line in locations:
        key = next(
            c.chunk_id
            for c in kb.chunks
            if c.section_id.startswith(doc + "-") and line in c.source_lines
        )
        yield Hit(key, kb.expand(key))


async def simulate(monkeypatch, kb, client, question, *, ref="E1", declared=(), extra=()):
    result = SearchResult(tuple(hits(kb, ("RP", 14), *extra)), ModelResult(None, 1, 3), {})
    monkeypatch.setattr("backend.app.rag.pipeline.retrieve", AsyncMock(return_value=result))
    choices = [
        ReasonedDraft(target=1, kind="unknown", claims=[], gap="condition"),
        ReasonedDraft(
            target=2,
            kind="direct",
            claims=[{"text": "您已经获得资格，可以直接操作。", "refs": [ref]}],
            gap="none",
            depends_on=list(declared),
        ),
    ]
    client.generate_json = AsyncMock(
        return_value=ModelResult(ReasonedPlan(choices=choices), 1, 4, 2)
    )
    trace = Trace(kb.manifest.kb_version, "fake", "fake", "answer_v5")
    reply = await answer(question, kb, client, trace, Diagnostics(), variant="A4")
    assert "已经获得资格" not in reply.copy_text
    assert question not in str(trace._stages)
    return reply, [json.loads(raw) for name, _, raw in trace._stages if name == "dependencies"]


@pytest.mark.parametrize("declared", [(), (1,)])
@pytest.mark.parametrize(
    "extra,rounds", [([], 2), ([("RP", 23)], 2), ([("RP", 23), ("TR", 23)], 1)]
)
async def test_role_to_method_requires_permission(
    kb, mock_embedder, monkeypatch, declared, extra, rounds
):
    reply, events = await simulate(
        monkeypatch, kb, mock_embedder, QUESTION, declared=declared, extra=extra
    )
    assert reply.status == "answered", (reply.copy_text, reply.reason_code)
    assert [(s.doc_id, s.line) for s in reply.sources] == [("TR", 23), ("RP", 23), ("RP", 14)]
    assert reply.diagnostics.retrieval_rounds == rounds
    assert reply.diagnostics.generation_calls == reply.diagnostics.embedding_calls == 1
    assert "协作教师可以在线播放" in reply.copy_text and "查看回放" in reply.copy_text
    assert reply.copy_text.count("只授予") == 1
    assert events[-1]["items"][-1]["reason"] == "permission_verified"


@pytest.mark.parametrize("declared", [(), (1,)])
async def test_role_to_negative_right_keeps_exception(kb, monkeypatch, mock_embedder, declared):
    reply, _ = await simulate(monkeypatch, kb, mock_embedder, RIGHT, ref="E2", declared=declared)
    assert reply.status == "answered", (reply.copy_text, reply.reason_code)
    assert "不会获得" in reply.copy_text and "仍然有效" in reply.copy_text
    assert "下载到本地" not in reply.copy_text
    assert [(s.doc_id, s.line) for s in reply.sources] == [("TR", 23), ("RP", 23), ("RP", 24)]


async def test_incomplete_right_never_upgraded_by_operation(kb, monkeypatch, mock_embedder):
    kb = replace(kb, facts=[f for f in kb.facts if f.relation != "在线播放"])
    reply, events = await simulate(monkeypatch, kb, mock_embedder, QUESTION)
    assert "有播放权限的教师" in reply.copy_text and "可以在线播放" not in reply.copy_text
    assert events[-1]["items"][-1]["reason"] == "conditional_only"
    assert reply.diagnostics.supplement_stop == "still_insufficient"


@pytest.mark.parametrize("depends", [{1: {2}, 2: {1}}, {1: {1}, 2: {1}}, {1: {5}, 2: {1}}])
async def test_invalid_dependencies_and_transitive_failure(kb, depends):
    book = make_book(kb, tuple(hits(kb, ("PL", 17))))
    items = {i: Decision(i, "ok", tuple(book.rows.values())) for i in (1, 2, 3)}
    check_dependencies(
        kb,
        book,
        {1: "问题一", 2: "问题二", 3: "独立"},
        depends,
        items,
        [],
        as_of=date(2027, 1, 1),
        trace=Trace("version", "fake", "fake", "answer_v5"),
    )
    assert items[1].reason == items[2].reason == "incomplete_chain"
    assert not items[2].rows and items[3].reason == "ok"


async def test_plain_operation_falls_back_to_conditional_source(kb):
    kb = replace(kb, facts=[])
    book = make_book(kb, tuple(hits(kb, ("RP", 14))))
    row = replace(book.rows["E1"], text="具备归档权限的编辑可在菜单中选择归档。")
    items = {1: Decision(1, "ok", (row,))}
    check_dependencies(
        kb,
        book,
        {1: "如何归档？"},
        {},
        items,
        [],
        as_of=date(2027, 1, 1),
        trace=Trace("version", "fake", "fake", "answer_v5"),
    )
    assert items[1].claims[0].text == row.text


@pytest.mark.parametrize(
    "other",
    [
        "学生可以看回放吗？",
        "家长能看回放吗？",
        "另一个老师能播放吗？",
        "能不能看还没结束的课的回放？",
        "仅凭该身份能播放另一节课的回放吗？",
    ],
)
async def test_switching_subject_or_time_does_not_inherit_permission(
    kb, monkeypatch, mock_embedder, other
):
    question = "转交之前上完的课生成了回放，接手教师是什么角色？" + other
    reply, _ = await simulate(monkeypatch, kb, mock_embedder, question, declared=(1,))
    assert reply.status == "partial"
    assert reply.parts[1].status != "answered"
    assert not reply.parts[1].refs
    assert "可以在线播放" not in reply.copy_text


async def test_wrong_operation_cannot_substitute_even_with_valid_permission(
    kb, monkeypatch, mock_embedder
):
    question = "想下载课程转交之前已上完的课节回放，接手教师是什么身份，从哪儿操作？"
    reply, _ = await simulate(monkeypatch, kb, mock_embedder, question, ref="E1")
    assert reply.parts[1].reason_code == "scope_mismatch"
    assert "查看回放" not in reply.copy_text
    assert reply.diagnostics.supplement_stop == "still_insufficient"


async def test_conditional_operation_keeps_necessary_warnings(kb):
    book = make_book(kb, tuple(hits(kb, ("RP", 14))))
    row = book.rows["E1"]
    warning = replace(book.rows["E2"], text="注意，预览会覆盖此前操作。")
    items = {1: Decision(1, "ok", (row, warning))}
    check_dependencies(
        kb,
        book,
        {1: "如何操作？"},
        {},
        items,
        [],
        as_of=date(2027, 1, 1),
        trace=Trace("version", "fake", "fake", "answer_v5"),
    )
    assert [c.text for c in items[1].claims] == [row.text, warning.text]


@pytest.mark.parametrize(
    "question,lines,status",
    [
        ("持有这门课的排课权限，没开始的课节我能单独改期吗？", (62, 64, 66), "answered"),
        ("持有这门课的排课权限，没开始的课节我能单独改期吗？", (62,), "unknown"),
        ("我能自己删除这节课吗？", (62, 72), "unknown"),
        ("帮我确认一下我的账号现在有没有排课权限？", (62, 64, 66), "unknown"),
    ],
)
async def test_eligibility_is_a_condition_not_an_account_grant(
    kb, mock_embedder, monkeypatch, question, lines, status
):
    found = tuple(hits(kb, ("LS", 62), ("LS", 72)))
    result = SearchResult(found, ModelResult(None, 1, 3), {})
    monkeypatch.setattr("backend.app.rag.pipeline.retrieve", AsyncMock(return_value=result))
    refs = [k for k, row in make_book(kb, found).rows.items() if row.line in lines]
    draft = ReasonedDraft(
        target=1,
        kind="direct",
        gap="none",
        claims=[{"text": "所有人都能操作，您的账号已获授权。", "refs": refs}],
    )
    mock_embedder.generate_json = AsyncMock(
        return_value=ModelResult(ReasonedPlan(choices=[draft]), 1, 4, 2)
    )
    trace = Trace(kb.manifest.kb_version, "fake", "fake", "answer_v5")
    reply = await answer(question, kb, mock_embedder, trace, Diagnostics(), variant="A4")
    assert reply.status == status
    assert "所有人" not in reply.copy_text and "已获授权" not in reply.copy_text
    if status == "answered":
        assert [s.line for s in reply.sources] == list(lines)
        assert "持有该课程排课权限的教务人员" in reply.copy_text
        assert "单独改期" in reply.copy_text and "仅此课节" in reply.copy_text
        assert all(c.mode == "original" for c in reply.parts[0].claims)


async def test_missing_dependent_answer_is_not_verified(kb, monkeypatch, mock_embedder):
    found = tuple(hits(kb, ("RP", 14), ("RP", 23)))
    result = SearchResult(found, ModelResult(None, 1, 3), {})
    monkeypatch.setattr("backend.app.rag.pipeline.retrieve", AsyncMock(return_value=result))
    choices = [
        ReasonedDraft(target=1, kind="unknown", gap="rule"),
        ReasonedDraft(target=2, kind="unknown", gap="condition", depends_on=[1]),
    ]
    mock_embedder.generate_json = AsyncMock(
        return_value=ModelResult(ReasonedPlan(choices=choices), 1, 4, 2)
    )
    trace = Trace(kb.manifest.kb_version, "fake", "fake", "answer_v5")
    reply = await answer(QUESTION, kb, mock_embedder, trace, Diagnostics(), variant="A4")
    assert reply.status == "partial" and reply.parts[1].reason_code == "missing_evidence"
    assert reply.diagnostics.supplement_stop == "still_insufficient"
    assert reply.diagnostics.generation_calls == reply.diagnostics.embedding_calls == 1
    checks = [json.loads(raw) for k, _, raw in trace._stages if k == "dependencies"]
    assert checks[-1]["items"][0]["reason"] == "missing_evidence"
