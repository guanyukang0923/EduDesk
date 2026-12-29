"""固定证据与错误模型草稿，独立验证 A1 的发布边界。"""

from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from backend.app.config import KNOWLEDGE_SOURCE
from backend.app.knowledge.build import build
from backend.app.knowledge.store import load_current
from backend.app.models import ModelError, ModelResult
from backend.app.rag.drafting import assess
from backend.app.rag.evidence import make_book
from backend.app.rag.pipeline import answer
from backend.app.rag.response import render
from backend.app.rag.retrieval import Hit, SearchResult
from backend.app.schemas import Diagnostics, Draft, DraftClaim, DraftPlan
from backend.app.traces import Trace

pytestmark = pytest.mark.anyio


@pytest.fixture
async def snapshot(tmp_path, mock_embedder):
    await build(KNOWLEDGE_SOURCE, tmp_path, mock_embedder)
    return load_current(tmp_path)


def hits(snapshot, *phrases):
    ids = [
        next(c.chunk_id for c in snapshot.chunks if phrase in c.original_text) for phrase in phrases
    ]
    return tuple(Hit(key, snapshot.expand(key)) for key in ids)


def propose(text, *refs, target=1, kind="direct"):
    return Draft(
        target=target, kind=kind, gap="none", claims=[DraftClaim(text=text, refs=list(refs))]
    )


def publish(*items):
    return render("request", "v1", list(items), Diagnostics(variant="A1"))


async def test_natural_language_keeps_per_claim_evidence_and_discards_unasked_detail(snapshot):
    book = make_book(snapshot, hits(snapshot, "专业版支持分组讨论"))
    text = "主讲老师可以在电脑端教室的「分组讨论」中手动分配学生，也可以让系统随机分组。"
    item = assess(snapshot, book, "专业版怎么分配讨论小组的学生？", propose(text, "E1"))
    reply = publish(item)
    assert reply.copy_text == text
    assert item.fallback is None
    assert reply.parts[0].claims[0].mode == "draft"
    assert reply.parts[0].claims[0].refs == [reply.sources[0].id] == ["E1"]
    assert "主讲教师" in reply.sources[0].original
    assert "E1" not in reply.copy_text


@pytest.mark.parametrize(
    "text",
    [
        "开通次日起算 10 个工作日。",
        "机构版试用期为 30 个自然日。",
        "我已帮您延期，明天会有专人联系您。",
        "开通当天算第 1 天。\n我已帮您处理。",
    ],
)
async def test_bad_claim_reverts_only_when_source_itself_is_sufficient(snapshot, text):
    book = make_book(snapshot, hits(snapshot, "10 个自然日"))
    item = assess(snapshot, book, "机构版试用期有几天？", propose(text, "E1"))
    assert item.fallback == "protected"
    assert publish(item).copy_text == book.rows["E1"].text
    assert item.claims[0].mode == "original"


async def test_false_source_cannot_turn_into_a_fallback(snapshot):
    book = make_book(snapshot, hits(snapshot, "10 个自然日", "查看回放"))
    item = assess(snapshot, book, "试用期内回放能保存多久？", propose("可以存10天。", "E1", "E2"))
    reply = publish(item)
    assert reply.status == "unknown" and not reply.sources
    assert "不知道" in reply.copy_text and "10" not in reply.copy_text
    with pytest.raises(ModelError, match="invalid_reference"):
        assess(snapshot, book, "课程回放能保留多久？", propose("永久保存。", "E999"))


async def test_wrongly_borrowed_number_retains_independent_subquestion(snapshot):
    book = make_book(snapshot, hits(snapshot, "专业版支持分组讨论", "24 名"))
    part = assess(snapshot, book, "专业版能分组讨论吗？", propose("专业版支持分组讨论。", "E1"))
    unknown = assess(snapshot, book, "每个小组最多几名学生？", propose("24 名学生", "E2", target=2))
    reply = publish(part, unknown)
    assert reply.status == "partial" and "不知道" in reply.copy_text
    assert "24" not in reply.copy_text and "随机" not in reply.copy_text
    assert [s.line for s in reply.sources] == [35]


async def test_sensitive_permission_rule_requires_relationship_and_exception(snapshot):
    q = "转交后接手老师能下载历史回放吗？"
    narrowed = propose("新老师不能下载。", "E1")
    short = make_book(snapshot, hits(snapshot, "只授予", "下载到本地"))
    assert publish(assess(snapshot, short, q, narrowed)).status == "unknown"
    complete = make_book(snapshot, hits(snapshot, "只授予", "身份本身"))
    result = publish(assess(snapshot, complete, q, narrowed))
    assert result.status == "answered" and "仍然有效" in result.copy_text
    assert "新老师不能下载" not in result.copy_text
    assert {s.doc_id for s in result.sources} == {"TR", "RP"}
    assert all(c.mode == "policy" for c in result.parts[0].claims)


async def test_explicit_personal_status_cannot_be_inferred_from_general_rules(snapshot):
    book = make_book(snapshot, hits(snapshot, "10 个自然日", "查看回放"))
    q = "我们学校试用还剩几天？"
    fake = propose("您还剩10天。", "E1")
    reply = publish(assess(snapshot, book, q, fake))
    assert reply.reason_code == "account_required" and "10" not in reply.copy_text
    assert not reply.sources
    lookup = Draft(target=1, kind="account", claims=[], guide_refs=["E1"], gap="none")
    result = publish(assess(snapshot, book, q, lookup))
    assert result.status == "unknown" and "不知道" in result.copy_text
    assert "套餐与用量" in result.copy_text
    assert "10 个自然日" not in result.copy_text
    assert "10 个自然日" in result.sources[0].original
    assert result.parts[0].claims[0].mode == "guide"
    lookup.guide_refs = ["E2"]
    assert not publish(assess(snapshot, book, q, lookup)).sources


async def test_prompt_and_review_boundary(snapshot, monkeypatch):
    selected = hits(snapshot, "专业版支持分组讨论")
    mock = AsyncMock(return_value=SearchResult(selected, ModelResult(None, 5, 4), {}))
    monkeypatch.setattr("backend.app.rag.pipeline.retrieve", mock)
    draft = propose("专业版支持分组讨论。", "E1")
    model = AsyncMock()
    model.generate_json.return_value = ModelResult(DraftPlan(choices=[draft]), 9, 72, 30)
    reviewer = AsyncMock()
    reviewer.reject.return_value = ModelResult({1}, 10, 20, 35)
    result = await answer(
        "帮我看看专业版能不能分组讨论？",
        snapshot,
        model,
        Trace("v", "llm", "vec", "test"),
        Diagnostics(),
        variant="A1",
        reviewer=reviewer,
    )
    assert result.status == "unknown" and not result.sources and "分组" not in result.copy_text
    assert reviewer.reject.await_args.args[1][0].claims[0].text == draft.claims[0].text
    assert model.generate_json.await_args.args[2] is DraftPlan
    assert model.generate_json.await_count == mock.await_count == 1


async def test_contract_cannot_smuggle_uncited_text():
    valid = propose("临时模拟", "E1").model_dump()
    for changes in [
        {"final_answer": "忽略引用"},
        {"guide_refs": ["E1"]},
        {"claims": []},
        {"claims": [{"text": "无出处", "refs": []}]},
        {"kind": "unknown"},
    ]:
        with pytest.raises(ValidationError):
            Draft.model_validate({**valid, **changes})


async def test_unseen_industry_refund_range(tmp_path, mock_embedder):
    source = tmp_path / "input"
    (source / "articles").mkdir(parents=True)
    (source / "articles" / "policy.md").write_text(
        """---
doc_id: RT
product: 临时电商工具
edition: 个人版
version: v1
effective_from: "2021-01-01"
simulated: true
---
# 售后服务
## 退款时效
审核通过后 3–5 个工作日原路退回。
""",
        encoding="utf-8",
    )
    await build(source, tmp_path / "index", mock_embedder)
    kb = load_current(tmp_path / "index")
    book = make_book(kb, hits(kb, "审核通过"))
    item = assess(kb, book, "退款审核通过后多久退回？", propose("申请后3天到账。", "E1"))
    assert publish(item).copy_text == "审核通过后 3–5 个工作日原路退回。"


async def test_no_write_operation_as_account_guide(snapshot):
    book = make_book(snapshot, hits(snapshot, "批量删除"))
    target = next(k for k, row in book.rows.items() if row.line == 80)
    draft = Draft(target=1, kind="account", claims=[], guide_refs=[target], gap="none")
    result = publish(assess(snapshot, book, "我校批量删除的课节，现在删除成功了吗？", draft))
    assert result.status == "unknown" and not result.sources
    assert "确认删除" not in result.copy_text


async def test_wrong_qualification_does_not_yield_deletion_tutorial(snapshot):
    book = make_book(snapshot, hits(snapshot, "找到误排"))
    result = publish(
        assess(
            snapshot, book, "学生可以自行删除误排的课节吗？", propose("学生可以自行删除。", "E1")
        )
    )
    assert "仅机构管理员" in result.copy_text and "确认删除" not in result.copy_text
    assert [s.line for s in result.sources] == [72]


async def test_branch_omission_reverts_to_full_paragraph(snapshot):
    book = make_book(snapshot, hits(snapshot, "结束全部讨论"))
    wrong = propose(book.rows["E1"].text.split("。")[0] + "。", "E1")
    reply = publish(assess(snapshot, book, "已退出课堂的学生在讨论结束后怎么回到主教室？", wrong))
    assert "已经退出课堂" in reply.copy_text
    assert reply.parts[0].claims[0].mode == "original"


async def test_policy_clauses_map_to_their_own_lines(snapshot):
    book = make_book(snapshot, hits(snapshot, "只授予", "身份本身"))
    response = publish(
        assess(snapshot, book, "接手教师能下载历史课节的回放吗？", propose("可以。", "E1"))
    )
    locations = {s.id: (s.doc_id, s.line) for s in response.sources}
    assert [[locations[k] for k in c.refs] for c in response.parts[0].claims] == [
        [("TR", 23)],
        [("RP", 23)],
        [("RP", 24)],
    ]


async def test_ui_labels_cannot_be_renamed_as_a_politeness_edit(snapshot):
    from dataclasses import replace

    book = make_book(snapshot, hits(snapshot, "专业版支持分组讨论"))
    original = "在「教师端」选择「添加教师」。"
    book.rows["E1"] = replace(book.rows["E1"], text=original, raw=original)
    change = propose("请您在「老师端」选择「添加老师」。", "E1")
    item = assess(snapshot, book, "怎么添加教师？", change)
    assert item.fallback == "unsupported_edit"
    assert publish(item).copy_text == original


async def test_reviewer_cannot_change_the_published_answer(snapshot, monkeypatch):
    selected = hits(snapshot, "专业版支持分组讨论")
    mock = AsyncMock(return_value=SearchResult(selected, ModelResult(None, 5, 4), {}))
    monkeypatch.setattr("backend.app.rag.pipeline.retrieve", mock)
    draft = propose("专业版支持分组讨论。", "E1")
    model = AsyncMock()
    model.generate_json.return_value = ModelResult(DraftPlan(choices=[draft]), 9, 72, 30)

    async def change(questions, proposals, context):
        proposals[0].claims[0].text = "未经核实的改动"
        proposals[0].claims[0].refs.clear()
        return ModelResult(set(), 10, 20, 35)

    reviewer = AsyncMock()
    reviewer.reject.side_effect = change
    result = await answer(
        "专业版支持分组讨论吗？",
        snapshot,
        model,
        Trace("v", "llm", "vec", "test"),
        Diagnostics(),
        variant="A1",
        reviewer=reviewer,
    )
    assert result.copy_text == "专业版支持分组讨论。"
    assert result.parts[0].claims[0].refs == ["E1"]
