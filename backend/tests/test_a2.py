"""固定首轮候选与错误模型选择。所有外部请求均由本地替身代替。"""

import json
from dataclasses import replace
from datetime import date
from time import perf_counter
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from backend.app.config import KNOWLEDGE_SOURCE
from backend.app.knowledge.build import build
from backend.app.knowledge.store import load_current
from backend.app.models import ModelError, ModelResult, _invalid_generation
from backend.app.rag.budget import Budget
from backend.app.rag.evidence import make_book
from backend.app.rag.gaps import GapRequest, diagnose, plan_supplement
from backend.app.rag.pipeline import answer
from backend.app.rag.retrieval import Hit, SearchResult
from backend.app.schemas import Diagnostics, DraftPlan, SearchDraft, SearchPlan
from backend.app.traces import Trace

pytestmark = pytest.mark.anyio
DAY = date(2027, 1, 1)
FUTURE = "转交时这节课还没开，之后没再换老师，等课结束并生成回放，接手老师能下载吗？"
AUDIO = "Mac 上耳麦已接好，麦克风灰色，下一步怎么做？"
HINT = {"anchors": ["E1"], "terms": ["麦克风", "系统授权"]}


@pytest.fixture
async def kb(tmp_path, mock_embedder):
    await build(KNOWLEDGE_SOURCE, tmp_path, mock_embedder)
    mock_embedder.calls.clear()
    return load_current(tmp_path)


def hit(kb, doc, number):
    key = next(
        c.chunk_id
        for c in kb.chunks
        if c.section_id.startswith(doc + "-") and number in c.source_lines
    )
    return Hit(key, kb.expand(key))


def draft(kind="unknown", refs=(), *, target=1, hint=None, gap=None):
    return SearchDraft(
        target=target,
        kind=kind,
        claims=[{"text": "我已设置，永远有效。", "refs": [ref]} for ref in refs],
        gap=gap or ("rule" if kind == "unknown" else "none"),
        lookup=hint,
    )


def run(monkeypatch, kb, client, question, hits, choices, *, second=None, pool=()):
    retrieval = SearchResult(
        tuple(hits), ModelResult(None, 15, 8), {"rrf": [{"chunk_id": h.chunk_id} for h in pool]}
    )
    monkeypatch.setattr("backend.app.rag.pipeline.retrieve", AsyncMock(return_value=retrieval))
    responses = [ModelResult(SearchPlan(choices=choices), 120, 311, 24)]
    if second:
        responses.append(second)
    client.generate_json = AsyncMock(side_effect=responses)
    stats = Diagnostics()
    trace = Trace(kb.manifest.kb_version, "fake", "fake", "answer_v3")
    return answer(question, kb, client, trace, stats, variant="A2"), stats, trace


@pytest.mark.parametrize(
    "choice", [draft(), draft("combine", ["E1", "E3", "E4"]), draft("direct", ["E1"])]
)
async def test_backend_recovers_missing_role_even_if_model_reports_none(
    kb, mock_embedder, monkeypatch, choice
):
    hits = [hit(kb, "TR", 23), hit(kb, "RP", 23), hit(kb, "RP", 19)]
    call, stats, trace = run(monkeypatch, kb, mock_embedder, FUTURE, hits, [choice])
    reply = await call
    assert reply.status == "answered"
    assert [(s.doc_id, s.line, s.id) for s in reply.sources] == [("TR", 19, "E6"), ("RP", 19, "E5")]
    assert "没有更换教师" in reply.copy_text and "协作教师" not in reply.copy_text
    assert stats.supplement_stop == "resolved" and stats.added_evidence == 1
    assert (stats.retrieval_rounds, stats.embedding_calls, stats.generation_calls) == (2, 1, 1)
    assert not mock_embedder.calls
    assert FUTURE not in str(trace._stages) and "我已设置" not in str(trace._stages)


async def test_history_keeps_exception_and_no_supplement_if_already_complete(
    kb, mock_embedder, monkeypatch
):
    hits = [hit(kb, "TR", 23), hit(kb, "RP", 23)]
    for n in (1, 2):
        call, stats, _ = run(
            monkeypatch,
            kb,
            mock_embedder,
            "转交后接手教师能下载历史回放吗？",
            hits[:n],
            [draft("direct", ["E1"])],
        )
        reply = await call
        assert reply.status == "answered" and "另有" in reply.copy_text
        assert "不会获得" in reply.copy_text and len(reply.sources) == 3
        assert stats.retrieval_rounds == 3 - n and stats.generation_calls == 1


@pytest.mark.parametrize(
    "kind, question, reason",
    [
        ("account", "帮我查李老师现在有没有下载权限？", "account_required"),
        ("unknown", "李老师现在有没有历史回放下载权限？", "account_required"),
        ("conflict", FUTURE, "conflict"),
        ("clarify", "音频没反应怎么办？", "clarify"),
        ("unknown", "生成回放最长要等多久？", "missing_evidence"),
    ],
)
async def test_stop_no_extra_calls(kb, mock_embedder, monkeypatch, kind, question, reason):
    call, stats, _ = run(
        monkeypatch, kb, mock_embedder, question, [hit(kb, "RP", 19)], [draft(kind)]
    )
    reply = await call
    assert reply.reason_code == reason and not reply.sources
    assert stats.supplement_stop == "no_actionable_gap" and not mock_embedder.calls


@pytest.mark.parametrize(
    "bad", ["30天", "永久", "李老师", "Windows", "开通", "未知术语", "张伟mac"]
)
async def test_rewrite_cannot_add_hypotheses_platform_or_names(kb, bad):
    book = make_book(kb, (hit(kb, "AV", 29),))
    bad_hint = {**HINT, "terms": [*HINT["terms"], bad]}
    _, gap = diagnose(kb, book, AUDIO, draft(hint=bad_hint), multiple=False, as_of=DAY)
    assert not gap


def _last(ref):
    return ModelResult(DraftPlan(choices=[draft("direct", [ref])]), 90, 401, 12)


async def test_no_facts_supplement_same_batch_one_generation_more(kb, mock_embedder, monkeypatch):
    kb = replace(kb, facts=[])
    original = hit(kb, "AV", 29)

    def respond(instruction, payload, schema, max_tokens):
        data = json.loads(payload)
        if schema is SearchPlan:
            return ModelResult(SearchPlan(choices=[draft(hint=HINT)]), 120, 311, 24)
        assert schema is DraftPlan and max_tokens == 1024
        assert "Windows" not in payload and "麦克风" in payload
        ref = next(
            k for row in data["evidence"] for k, v in row["lines"].items() if "苹果菜单" in v
        )
        return _last(ref)

    call, stats, trace = run(monkeypatch, kb, mock_embedder, AUDIO, [original], [draft(hint=HINT)])
    mock_embedder.generate_json.side_effect = respond
    reply = await call
    assert mock_embedder.calls == [["mac 麦克风 系统授权"]]
    assert (stats.embedding_calls, stats.generation_calls, stats.retrieval_rounds) == (2, 2, 2)
    assert (stats.embedding_tokens, stats.input_tokens, stats.output_tokens) == (9, 712, 36)
    assert (stats.generation_ms, stats.embedding_ms) == (210, 16)
    assert "苹果菜单" in reply.copy_text and "我已设置" not in reply.copy_text
    assert "约好" in reply.copy_text and all(s.line != 33 for s in reply.sources)
    assert stats.supplement_stop == "resolved" and stats.fallback_count == 1
    assert AUDIO not in str(trace._stages) and "系统授权" not in str(trace._stages)


async def test_pool_reuse_and_no_upgrade_on_old_evidence(kb, monkeypatch, mock_embedder):
    question = "Mac 电脑麦克风出问题，怎么检查？"
    # 从已读导引取得新术语，剩余候选包含对应分支。
    hint = {"anchors": ["E1"], "terms": ["麦克风", "系统"]}
    call, stats, _ = run(
        monkeypatch,
        kb,
        mock_embedder,
        question,
        [hit(kb, "AV", 29)],
        [draft(hint=hint)],
        second=_last("E1"),
        pool=[hit(kb, "AV", 37)],
    )
    reply = await call
    assert stats.generation_calls == 2 and not mock_embedder.calls
    assert stats.supplement_stop == "still_insufficient" and reply.status == "unknown"


async def test_no_increment_prevents_second_generation(kb, monkeypatch, mock_embedder):
    from backend.app.rag.supplement import SupplementResult

    hits = [hit(kb, "AV", 29)]
    book = make_book(kb, tuple(hits))
    result = SupplementResult(book, ModelResult(None, 1, 2), {}, ())
    monkeypatch.setattr("backend.app.rag.followup.supplement", AsyncMock(return_value=result))
    call, stats, _ = run(monkeypatch, kb, mock_embedder, AUDIO, hits, [draft(hint=HINT)])
    reply = await call
    assert stats.supplement_stop == "no_new_evidence" and reply.status == "unknown"
    assert stats.generation_calls == 1


async def test_other_targets_added_evidence_cannot_answer_audio(kb, monkeypatch, mock_embedder):
    from backend.app.rag.supplement import SupplementResult

    hits = [hit(kb, "AV", 29)]
    merged = make_book(kb, (*hits, hit(kb, "RP", 23)))
    result = SupplementResult(merged, ModelResult(None, 1, 2), {}, ("E3", "E4"))
    monkeypatch.setattr("backend.app.rag.followup.supplement", AsyncMock(return_value=result))
    call, stats, _ = run(
        monkeypatch,
        kb,
        mock_embedder,
        AUDIO + "协作教师能下载已结束课节的回放吗？",
        hits,
        [draft(hint=HINT), draft(target=2)],
        second=_last("E3"),
    )
    reply = await call
    assert reply.status == "partial" and reply.parts[0].status == "unknown"
    assert reply.parts[1].status == "answered" and stats.generation_calls == 1


async def test_exhausted_call_and_time_limits_are_errors(kb, monkeypatch, mock_embedder):
    call, _, _ = run(
        monkeypatch,
        kb,
        mock_embedder,
        AUDIO,
        [hit(kb, "AV", 29)],
        [draft(hint=HINT)],
        second=_last("E999"),
    )
    with pytest.raises(ModelError, match="invalid_reference"):
        await call
    with pytest.raises(ModelError, match="timeout"):
        Budget(deadline=perf_counter() - 1).remaining()
    with pytest.raises(ModelError, match="budget_exhausted"):
        Budget().check_generation(Diagnostics(input_tokens=12500, output_tokens=1), "{}", "说明")


async def test_two_short_query_cap_and_no_secret_in_schema_error(kb):
    book = make_book(kb, (hit(kb, "AV", 29),))
    gaps = [GapRequest(i, "model", query=f"query{i}") for i in range(3)]
    plan = plan_supplement(kb, book, gaps, pool=(), scopes=dict.fromkeys(range(3), ""), as_of=DAY)
    assert plan.queries == ("query0", "query1") and "query0" not in repr(plan)
    with pytest.raises(ValidationError) as error:
        SearchPlan.model_validate({"choices": [], "敏感字段": "敏感内容"})
    diagnostic = _invalid_generation(error.value)
    assert "敏感" not in diagnostic.schema_issue and str(diagnostic) == "invalid_generation"


@pytest.mark.parametrize(
    "refs,expected",
    [
        (("E1", "E3", "E4"), "answered"),
        (("E3", "E4"), "unknown"),
        (("E1", "E2"), "unknown"),
    ],
)
async def test_unannotated_grant_needs_role_and_action(
    kb, monkeypatch, mock_embedder, refs, expected
):
    from backend.app.rag.supplement import SupplementResult

    kb = replace(kb, facts=[])
    first = hit(kb, "TR", 23)
    merged = make_book(kb, (first, hit(kb, "RP", 23)))
    result = SupplementResult(
        merged, ModelResult(None, 1, 2), {}, ("E3", "E4"), {"协作教师 下载": ("RP-03",)}
    )
    monkeypatch.setattr("backend.app.rag.followup.supplement", AsyncMock(return_value=result))
    last = ModelResult(DraftPlan(choices=[draft("combine", refs)]), 104, 402, 40)
    call, stats, _ = run(
        monkeypatch,
        kb,
        mock_embedder,
        "课程转交后，仅凭转交能否下载历史回放？",
        [first],
        [draft("direct", ["E1"])],
        second=last,
    )
    reply = await call
    assert stats.generation_calls == stats.retrieval_rounds == 2
    assert reply.status == expected
    if expected == "answered":
        assert "有效" in reply.copy_text and "协作教师" in reply.copy_text
    else:
        assert not reply.sources and "不知道" in reply.copy_text


async def test_unrelated_industry_role_grant_is_not_action_evidence(kb):
    from backend.app.rag.relations import role_link

    book = make_book(kb, (hit(kb, "TR", 23),))
    row = replace(book.rows["E1"], text="转让后仅授予项目审阅员身份。")
    link = role_link(kb, "团队接手项目后能否发布新版报告？", (row,))
    assert link and link.role == "项目审阅员" and link.action == "发布"
    assert not link.covered((row, replace(row, id="E2", text="管理员可以发布新版报告。")))
    assert link.covered((row, replace(row, id="E3", text="项目审阅员不能发布报告。")))


@pytest.mark.parametrize("platform,line", [("Mac", 37), ("Windows", 33)])
async def test_platform_can_follow_unique_child_without_model_hint(
    kb, mock_embedder, monkeypatch, platform, line
):
    kb = replace(kb, facts=[])
    call, stats, trace = run(
        monkeypatch,
        kb,
        mock_embedder,
        f"{platform} 麦克风权限怎么打开？",
        [hit(kb, "AV", 29)],
        [draft()],
        second=_last("E3"),
    )
    reply = await call
    assert reply.status == "answered" and line in {s.line for s in reply.sources}
    assert len(mock_embedder.calls) == 0 and stats.generation_calls == 2
    assert "platform" in str(trace._stages)


async def test_multiple_possible_platform_topics_require_more_context(kb):
    book = make_book(kb, (hit(kb, "AV", 29), hit(kb, "AV", 47)))
    question = "Mac 上怎么在麦克风和扬声器之间选择？"
    _, gap = diagnose(kb, book, question, draft(), multiple=False, as_of=DAY)
    assert gap is None


@pytest.mark.parametrize(
    "question, expected",
    [
        ("在页面点了确认，怎么取消刚才那步？", "clarify"),
        ("这个按钮怎么操作？", "clarify"),
        ("批量删除这一步怎么恢复？", "unknown"),
        ("导出的文件最多保存多久？", "unknown"),
    ],
)
async def test_unresolved_action_vs_missing_rule(kb, question, expected):
    book = make_book(kb, (hit(kb, "LS", 76),))
    decision, gap = diagnose(kb, book, question, draft(), multiple=False, as_of=DAY)
    assert (decision.reason == "clarify") == (expected == "clarify") and not gap


async def test_unverified_topic_does_not_override_missing_operation(kb):
    book = make_book(kb, (hit(kb, "LS", 76),))
    question = "网页管理端我点了确认，感觉弄错了，怎么撤回刚才那步？"
    for topic in ("确认", "撤回", None):
        item = draft().model_copy(update={"topic": topic})
        decision, gap = diagnose(kb, book, question, item, multiple=False, as_of=DAY)
        assert decision.reason == "clarify" and decision.gap == "operation" and not gap
