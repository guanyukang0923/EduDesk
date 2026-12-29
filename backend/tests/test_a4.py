"""A4 只用模拟材料。正例与单变量反例检查取数、条件、调用及发布边界。"""

import json
from dataclasses import replace
from datetime import date
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from backend.app.config import KNOWLEDGE_SOURCE
from backend.app.knowledge.build import build
from backend.app.knowledge.store import load_current
from backend.app.main import configured_variant
from backend.app.models import ModelError, ModelResult
from backend.app.rag.a4 import validate_proposal
from backend.app.rag.budget import Budget
from backend.app.rag.evidence import make_book
from backend.app.rag.gaps import diagnose
from backend.app.rag.generation import INSTRUCTIONS, REASONED_FOLLOWUP, select
from backend.app.rag.pipeline import answer
from backend.app.rag.questions import split_context, split_targets
from backend.app.rag.retrieval import Hit, SearchResult
from backend.app.schemas import Capacity, Diagnostics, ReasonedDraft, ReasonedPlan, SearchPlan
from backend.app.traces import Trace

pytestmark = pytest.mark.anyio


@pytest.fixture
async def kb(tmp_path, mock_embedder):
    await build(KNOWLEDGE_SOURCE, tmp_path, mock_embedder)
    return load_current(tmp_path)


def hit(kb, doc="PL", line=17):
    key = next(
        c.chunk_id
        for c in kb.chunks
        if c.section_id.startswith(doc + "-") and line in c.source_lines
    )
    return Hit(key, kb.expand(key))


def draft(text="可以加入。", refs=("E1",), **fields):
    return ReasonedDraft(
        target=1, kind="direct", claims=[{"text": text, "refs": list(refs)}], gap="none", **fields
    )


CAPACITY = Capacity(
    ref="E1", rule="基础版每班最多添加 60 名学生", current="59名学生", increase="一名学生"
)
Q = "基础版甲班已经有59名学生和两位老师，还能把乙班的一名学生也加进甲班吗？"


def validate(kb, question, proposal, source=None):
    book = make_book(kb, (hit(kb),))
    if source:
        book.rows["E1"] = replace(book.rows["E1"], text=source, raw=source)
    item, _ = diagnose(
        kb, book, question, proposal, multiple=False, as_of=date(2027, 1, 1), natural=True
    )
    return validate_proposal(question, book, proposal, item)


@pytest.mark.parametrize("supplied", [True, False])
async def test_recomputed_before_publication_and_only_for_a4(
    kb, monkeypatch, mock_embedder, supplied
):
    data = SearchResult((hit(kb),), ModelResult(None, 10, 20), {})
    monkeypatch.setattr("backend.app.rag.pipeline.retrieve", AsyncMock(return_value=data))
    proposal = draft(
        "不能添加，59名学生再加1名就超限了。", calculation=CAPACITY if supplied else None
    )
    mock_embedder.generate_json = AsyncMock(
        return_value=ModelResult(ReasonedPlan(choices=[proposal]), 5, 100, 40)
    )
    trace = Trace("test", "fake", "fake", "answer_v5")
    result = await answer(Q, kb, mock_embedder, trace, Diagnostics(), variant="A4")
    assert result.status == "answered" and result.diagnostics.fallback_count == 0
    assert "可以添加" in result.copy_text and "60 名学生" in result.copy_text
    assert "教师不占学生名额" in result.copy_text and "180" not in result.copy_text
    assert [(s.doc_id, s.line) for s in result.sources] == [("PL", 17)]
    assert mock_embedder.generate_json.await_args.args[2] is ReasonedPlan
    events = {k: json.loads(raw) for k, _, raw in trace._stages}
    assert events["validation"]["items"][0]["calculation"] == (
        "proposed" if supplied else "inferred"
    )
    for text in ("59名学生", "再加1名", "甲班", "乙班"):
        assert text not in str(events)
    assert "calculation" not in result.model_dump_json()
    baseline = SearchPlan.model_validate(
        {
            "choices": [
                proposal.model_dump(exclude={"calculation", "conditions", "subject", "depends_on"})
            ]
        }
    )
    mock_embedder.generate_json = AsyncMock(return_value=ModelResult(baseline, 5, 100, 40))
    old = await answer(
        Q,
        kb,
        mock_embedder,
        Trace("test", "fake", "fake", "answer_v4"),
        Diagnostics(),
        variant="A3",
    )
    assert old.diagnostics.fallbacks[0].reason == "number_changed" and "180" in old.copy_text


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("基础版已有59名学生，再加2名学生会超吗？", "超过基础版上限 60"),
        ("专业版已有59名学生，再加2名学生会超吗？", "未超过专业版上限 180"),
        ("基础版已有60名学生，再加1名学生行吗？", "无法全部添加"),
        ("基础版已有五十八名学生，再加两名学生行吗？", "正好达到"),
    ],
)
async def test_missing_declaration_does_not_bypass_calculation(kb, question, expected):
    decision = validate(kb, question, draft("完全没问题。"))
    assert decision.reason == "ok" and expected in decision.claims[0].text
    assert "完全没问题" not in decision.claims[0].text


@pytest.mark.parametrize(
    ("question", "changes"),
    [
        (Q, {"current": "9名学生"}),
        (Q, {"increase": "两位老师"}),
        (Q, {"increase": "59名学生"}),
        (Q, {"rule": "最多添加 60 名学生"}),
        (Q, {"rule": "专业版每班最多添加 180 名学生"}),
        (Q.replace("59", "-59"), {}),
        (Q.replace("59", "1.59"), {}),
        (Q.replace("59", "约59"), {}),
        (Q.replace("基础版", "专业版"), {}),
        (Q.replace("基础版", "基础版或专业版"), {}),
        ("基础版已有59名学生，刚加入的一名学生已经包含在内，还有多少空位？", {}),
        ("基础版已有59名学生，想再加一名学生和5名学生，能加吗？", {}),
        ("基础版已有59名学生，要减去一名学生，能加吗？", {}),
        ("基础版已有59名学生，能加吗？", {}),
    ],
)
async def test_unsubstantiated_operands_are_not_published(kb, question, changes):
    calc = CAPACITY.model_copy(update=changes)
    item = validate(kb, question, draft(calculation=calc))
    assert item.reason != "ok" and not item.claims


async def test_generic_integer_quota_no_facts_and_eligibility(kb):
    kb = replace(kb, facts=[])
    text = "每个目录最多存放30个文件。"
    query = "这个目录已有25个文件，再上传5个文件会不会超出限制？"
    assert "正好达到上限 30 个文件" in validate(kb, query, draft(), text).claims[0].text
    assert not validate(kb, query, draft(), "只有管理员可以上传，" + text).claims
    assert not validate(kb, query.replace("25", "9" * 160), draft(), text).claims


@pytest.mark.parametrize(
    "text",
    [
        "基础版每班最多添加180名学生。",
        "专业版最多添加180名学生。",
        "基础版和专业版分别最多添加180名学生和60名学生。",
        "最多可添加180名学生。",
    ],
)
async def test_number_in_same_row_bound_to_wrong_edition(kb, text):
    item = validate(kb, "基础版一个班的学生名额上限呢？", draft(text))
    assert item.reason != "ok" and not item.claims


async def test_exact_condition_and_disjoint_table_state(kb):
    invalid = validate(
        kb, "基础版一个班的学生上限呢？", draft("上限60名学生。", conditions=["已购专业版"])
    )
    assert invalid.fallback == "condition_mismatch"
    book = make_book(kb, (hit(kb, "LS", 52),))
    key = next(k for k, r in book.rows.items() if r.line == 52)
    text = "| 已暂停 | 勾选了暂停 | 不再推送 |"
    book.rows[key] = replace(book.rows[key], text=text, raw=text)
    for event, expected in [("旧项目已暂停", "incomplete_chain"), ("新项目已暂停", "ok")]:
        q = f"新项目今天开始，{event}，新项目会收到推送吗？"
        proposal = draft("不再推送。", [key], subject="新项目", conditions=[event])
        decision, _ = diagnose(
            kb, book, q, proposal, multiple=True, as_of=date(2027, 1, 1), natural=True
        )
        assert validate_proposal(q, book, proposal, decision).reason == expected


async def test_proposal_requires_claim_reference_even_on_followup(kb, mock_embedder):
    book = make_book(kb, (hit(kb),))
    trace = Trace("test", "fake", "fake", "answer_v5")
    assert "lookup" not in REASONED_FOLLOWUP and "lookup" in INSTRUCTIONS["A4"]
    for proposal in [
        draft(calculation=CAPACITY.model_copy(update={"ref": "E2"})),
        ReasonedDraft(target=1, kind="unknown", gap="condition", lookup={"anchors": ["E1"]}),
    ]:
        mock_embedder.generate_json = AsyncMock(
            return_value=ModelResult(ReasonedPlan(choices=[proposal]), 4, 11, 6)
        )
        stats = Diagnostics(variant="A4", generation_calls=1, input_tokens=200, output_tokens=50)
        with pytest.raises(ModelError, match="invalid_reference|invalid_generation"):
            await select(mock_embedder, {1: Q}, book, stats, trace, followup=Budget())
        assert mock_embedder.generate_json.await_args.args[0] == REASONED_FOLLOWUP


def test_non_positive_contract_and_context():
    for bad in [True, "1.0", "01", 0]:
        with pytest.raises(ValidationError):
            ReasonedDraft(target=bad, kind="unknown", gap="rule")
    assert not ReasonedDraft(target="1", kind="unknown", gap="rule").claims
    with pytest.raises(ValidationError):
        ReasonedDraft(target="1", kind="direct", gap="none")
    assert split_context("事先说明。甲已完结，乙呢？") == {
        "context": ["事先说明。", "甲已完结，"],
        "ask": "乙呢？",
    }


def test_indefinite_quantifier_preserves_context_without_swallowing_questions():
    q = "我勾选了几份附件。重新打开时还保留吗？最多能选几份？"
    assert len(split_targets(q)) == 3
    assert split_targets(q, merge_statements=True) == {
        1: "我勾选了几份附件。重新打开时还保留吗？",
        2: "最多能选几份？",
    }
    assert len(split_targets("我选了几份？能修改吗？", merge_statements=True)) == 2


async def test_lost_uncertainty_falls_back_to_the_cited_condition(kb):
    source = "弱网时，附件可能被暂停上传。"
    item = validate(kb, "弱网时会怎样？", draft("弱网时附件会被暂停上传。"), source)
    assert item.claims[0].mode == "original" and item.claims[0].text == source


@pytest.mark.parametrize("public", ["0", "1"])
@pytest.mark.parametrize(
    "requested, expected", [(None, "A1"), ("A2", "A2"), ("A4", "A4"), ("invalid", "A1")]
)
def test_version_switch_and_rollback(monkeypatch, public, requested, expected):
    monkeypatch.setenv("EDUDESK_PUBLIC", public)
    if requested is None:
        monkeypatch.delenv("EDUDESK_VARIANT", raising=False)
    else:
        monkeypatch.setenv("EDUDESK_VARIANT", requested)
    assert configured_variant() == expected
