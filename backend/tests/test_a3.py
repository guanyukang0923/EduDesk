"""只用模拟快照与本地替身，区分 A3 的表达自由和原有证据门槛。"""

import json
from datetime import date
from unittest.mock import AsyncMock

import pytest

from backend.app.config import KNOWLEDGE_SOURCE
from backend.app.knowledge.build import build
from backend.app.knowledge.store import load_current
from backend.app.models import ModelClient, ModelError, ModelResult
from backend.app.rag.drafting import assess
from backend.app.rag.evidence import make_book
from backend.app.rag.gaps import diagnose
from backend.app.rag.generation import INSTRUCTIONS, NATURAL_FOLLOWUP
from backend.app.rag.natural import check_wording
from backend.app.rag.pipeline import answer
from backend.app.rag.retrieval import Hit, SearchResult
from backend.app.schemas import Diagnostics, DraftPlan, SearchDraft, SearchPlan
from backend.app.traces import Trace
from backend.pilot_a3 import PilotClient, check_sources, probe_candidate

pytestmark = pytest.mark.anyio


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


def proposal(text, *refs, kind="direct"):
    return SearchDraft(target=1, kind=kind, claims=[{"text": text, "refs": list(refs)}], gap="none")


@pytest.mark.parametrize(
    "text,source,issue",
    [
        ("最多60名。", "最多 60 名。", None),
        ("最多600名。", "最多60名。", "number_changed"),
        ("10 个工作日", "10 个自然日", "number_changed"),
        ("两周", "两个月", "number_changed"),
        ("请点「保存」。", "请点「提交」。", "label_changed"),
        ("见E1。", "原文。", "unsupported_wording"),
        ("保证成功。", "可以重试。", "unsupported_wording"),
        # 明确记录局部检查的能力边界，数字存在不能证明其所属对象正确。
        ("基础版180名。", "基础版60名，专业版180名。", None),
    ],
)
def test_local_wording(text, source, issue):
    assert check_wording(text, source) == issue


async def test_same_proposal_only_a3_can_shorten(kb, monkeypatch, mock_embedder):
    result = SearchResult(tuple(hits(kb, ("LS", 84))), ModelResult(None, 1, 3), {})
    monkeypatch.setattr("backend.app.rag.pipeline.retrieve", AsyncMock(return_value=result))
    sentence = "误删的课节不能直接恢复。"
    draft = SearchPlan(choices=[proposal(sentence, "E1")])
    mock_embedder.generate_json = AsyncMock(return_value=ModelResult(draft, 10, 151, 23))
    for variant in ("A2", "A3"):
        trace = Trace(kb.manifest.kb_version, "fake", "fake", variant)
        reply = await answer(
            "误删课节能直接恢复吗？", kb, mock_embedder, trace, Diagnostics(), variant=variant
        )
        assert reply.status == "answered" and reply.diagnostics.generation_calls == 1
        assert mock_embedder.generate_json.await_args.args[0] == INSTRUCTIONS[variant]
        if variant == "A3":
            assert reply.copy_text == sentence and [s.line for s in reply.sources] == [84]
            assert "lookup" not in NATURAL_FOLLOWUP and "lookup" in INSTRUCTIONS[variant]
        else:
            assert "仅机构管理员" in reply.copy_text and reply.diagnostics.fallback_count == 1


async def test_operations_keep_eligibility_and_unselected_warning(kb):
    book = make_book(kb, tuple(hits(kb, ("LS", 76))))
    item = assess(
        kb, book, "怎么删除课节？", proposal("找到课节后点击「删除」。", "E1"), natural=True
    )
    assert [r.line for r in item.rows] == [72, 76, 84]
    assert "仅机构管理员" in item.claims[0].text and "不能直接恢复" in item.claims[-1].text


async def test_followup_uses_a3_prompt_and_new_evidence(kb, monkeypatch, mock_embedder):
    result = SearchResult(tuple(hits(kb, ("AV", 29))), ModelResult(None, 1, 3), {})
    monkeypatch.setattr("backend.app.rag.pipeline.retrieve", AsyncMock(return_value=result))
    text = "请从苹果菜单进入「系统设置」，在「隐私与安全性」的「麦克风」中允许「云课台」访问。"

    def respond(instruction, payload, schema, max_tokens):
        if schema is SearchPlan:
            gap = SearchDraft(
                target=1,
                kind="unknown",
                claims=[],
                gap="rule",
                lookup={"anchors": ["E1"], "terms": ["麦克风", "系统授权"]},
            )
            return ModelResult(SearchPlan(choices=[gap]), 10, 100, 20)
        assert schema is DraftPlan and instruction == NATURAL_FOLLOWUP
        ref = next(
            k
            for row in json.loads(payload)["evidence"]
            for k, v in row["lines"].items()
            if "苹果菜单" in v
        )
        return ModelResult(DraftPlan(choices=[proposal(text, ref)]), 10, 100, 20)

    mock_embedder.generate_json = AsyncMock(side_effect=respond)
    trace = Trace(kb.manifest.kb_version, "fake", "fake", "answer_v4")
    reply = await answer(
        "Mac 上耳麦已接好，麦克风灰色，下一步怎么做？",
        kb,
        mock_embedder,
        trace,
        Diagnostics(),
        variant="A3",
    )
    assert reply.diagnostics.generation_calls == 2 and reply.diagnostics.retrieval_rounds == 2
    assert reply.copy_text == text and [s.line for s in reply.sources] == [37]


async def test_multi_reference_same_task_only(kb):
    book = make_book(kb, tuple(hits(kb, ("LS", 50), ("LS", 84))))
    by_line = {r.line: k for k, r in book.rows.items()}
    text = "取消勾选冲突行，可先发布其他已通过的课节。"
    choice = proposal(text, by_line[50], by_line[56])
    item = assess(kb, book, "排课冲突怎么处理？", choice, natural=True)
    assert [c.text for c in item.claims] == [text]
    assert [r.line for r in item.rows] == [50, 56]
    invalid = proposal("可以直接恢复。", by_line[50], by_line[84])
    item = assess(kb, book, "排课冲突怎么处理？", invalid, natural=True)
    assert item.issues[0].reason == "multi_reference"
    assert all(c.mode == "original" for c in item.claims)


async def test_bad_number_is_not_published(kb):
    book = make_book(kb, tuple(hits(kb, ("PL", 17))))
    item = assess(
        kb, book, "基础版每班能加多少名学生？", proposal("只能加99名。", "E1"), natural=True
    )
    assert item.issues[0].reason == "number_changed"
    assert all("99" not in c.text and c.mode == "original" for c in item.claims)


async def test_duration_missing_and_fake_refs_cannot_pass(kb):
    book = make_book(kb, tuple(hits(kb, ("RP", 14))))
    item = assess(kb, book, "能保存多久？", proposal("能保存90天。", "E1"), natural=True)
    assert item.reason == "missing_duration" and not item.claims and "能保存多久" in item.notice
    with pytest.raises(ModelError, match="invalid_reference"):
        assess(kb, book, "能保存多久？", proposal("能保存90天。", "E999"), natural=True)


async def test_policy_overrides_wrong_proposal(kb):
    book = make_book(kb, tuple(hits(kb, ("TR", 23), ("RP", 23))))
    item, _ = diagnose(
        kb,
        book,
        "转交后接手教师能下载历史回放吗？",
        proposal("都能下载。", "E1"),
        multiple=False,
        as_of=date(2027, 1, 1),
        natural=True,
    )
    assert item.policy and all(c.mode == "policy" for c in item.claims)
    assert [(r.section.doc_id, r.line) for r in item.rows] == [("TR", 23), ("RP", 23), ("RP", 24)]


async def test_pilot_rejects_changed_original(kb):
    reply = probe_candidate(kb, "不能直接恢复。", [("LS", 84)])
    source = reply.sources[0]
    lines = {("LS", 84): source.original}
    check_sources(reply, lines)
    source.original = "伪造的原文"
    with pytest.raises(ValueError, match="快照"):
        check_sources(reply, lines)


async def test_pilot_stops_before_over_budget_or_on_missing_usage(monkeypatch):
    embed = AsyncMock(return_value=ModelResult(None, 2, None))
    monkeypatch.setattr(ModelClient, "embed", embed)
    client = object.__new__(PilotClient)
    with pytest.raises(ModelError, match="budget_exhausted"):
        await client.embed(["测" * 3000])
    embed.assert_not_awaited()
    with pytest.raises(ModelError, match="budget_exhausted"):
        await client.embed(["模拟问题"])
    embed.assert_awaited_once()
