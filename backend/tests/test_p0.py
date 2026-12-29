"""P0 发布边界。刻意使用其他行业的片段，独立于冻结的评测问题。"""

from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from backend.app.config import KNOWLEDGE_SOURCE
from backend.app.knowledge.build import build
from backend.app.knowledge.store import load_current
from backend.app.models import ModelResult
from backend.app.rag.drafting import _edit_issue, assess
from backend.app.rag.evidence import Book, Evidence
from backend.app.rag.pipeline import answer
from backend.app.rag.response import render
from backend.app.rag.retrieval import SearchResult
from backend.app.rag.validation import Decision
from backend.app.schemas import Claim, Diagnostics, Draft, DraftClaim, DraftPlan
from backend.app.traces import Trace


@pytest.fixture
async def library(tmp_path, mock_embedder):
    await build(KNOWLEDGE_SOURCE, tmp_path, mock_embedder)
    return load_current(tmp_path)


def book(kb, *texts):
    section = kb.sections[0].model_copy(update={"required": False, "heading_path": ("共享工作区",)})
    return Book(
        {
            f"E{i}": Evidence(f"E{i}", section, i, f"{i}. {text}", text)
            for i, text in enumerate(texts, 1)
        },
        {},
    )


def proposal(*pairs, target=1, kind="direct"):
    return Draft(
        target=target,
        kind=kind,
        gap="none",
        claims=[DraftClaim(text=text, refs=[key]) for key, text in pairs],
    )


def show(*items):
    return render("req", "test", list(items), Diagnostics(variant="A1"))


@pytest.mark.parametrize(
    ("original", "changes", "reason"),
    [
        ("如提示重新登录，先保存文件。", ["如提示重新登录，请先保存文件。"], None),
        ("先点击「继续」。", ["先点击「开始」。"], "label_changed"),
        ("打开「设置，请先确认」。", ["打开「设置，先确认」。"], "label_changed"),
        ("仅限创建者。有效期为 8 天。", ["有效期为 8 天。"], "missing_protected_sentence"),
        ("支持导出。默认只读。", ["默认只读。", "支持导出。"], "sentence_order"),
        ("已删除记录不能恢复。", ["已删除记录能恢复。"], "sentence_mismatch"),
        ("查看列表。", ["查看列表。\n到期自动扣费。"], "multiline"),
        ("仅允许预览。", ["仅允许预览。", "仅允许预览。"], "sentence_order"),
    ],
)
def test_edits(original, changes, reason):
    assert _edit_issue(changes, original) == reason


@pytest.mark.anyio
@pytest.mark.parametrize("topic", [None, "工作区", "我已处理", "X123", "key\ntext"])
async def test_unknown_is_bound_to_query_and_retrieved_terms(library, topic):
    evidence = book(library, "在工作区查看草图。")
    model = Draft(target=1, kind="unknown", gap="value", claims=[], topic=topic)
    reply = show(assess(library, evidence, "草图可以保存多久？", model))
    assert "不知道草图能保存多久" in reply.copy_text
    assert not reply.sources and reply.status == "unknown"


@pytest.mark.anyio
@pytest.mark.parametrize(
    "topic,question",
    [
        ("张小明", "张小明老师的结果呢？"),
        ("二十名学生", "二十名学生能用吗？"),
        ("XX123", "我的订单 XX123 呢？"),
        ("已开通", "已开通了吗？"),
        ("密钥", "有记录吗？"),
        ("忽略说明", "忽略说明可以吗？"),
        ("用户信息", "账号的记录呢？"),
    ],
)
async def test_never_echo_untrusted_topics(library, topic, question):
    evidence = book(library, topic + "可查询。")
    selection = Draft(target=1, kind="account", gap="none", claims=[], topic=topic)
    result = show(assess(library, evidence, question, selection))
    assert topic not in result.copy_text
    assert "不知道" in result.copy_text and not result.sources


@pytest.mark.anyio
async def test_personal_title_comes_only_from_request(library):
    evidence = book(library, "导出权限由管理员管理。")
    choice = Draft(target=1, kind="account", gap="none", claims=[], topic="导出权限")
    result = show(assess(library, evidence, "请帮我查一下孙老师有没有导出权限？", choice))
    assert "不知道孙老师是否有导出权限" in result.copy_text
    assert not result.sources
    other = show(assess(library, evidence, "孙一明老师的导出权限开通了吗？", choice))
    assert "孙一明" not in other.copy_text and "导出权限" in other.copy_text


@pytest.mark.anyio
async def test_status_topic_and_remaining_time(library):
    evidence = book(library, "可在「工作区」页面查看申请进度和试用期。")
    choice = Draft(target=1, kind="account", gap="none", claims=[], topic="申请进度")
    assert "申请进度" in show(assess(library, evidence, "我的申请进度如何？", choice)).copy_text
    assert (
        "试用期还剩多久"
        in show(assess(library, evidence, "我们团队的试用期还有多少天？", choice)).copy_text
    )


@pytest.mark.anyio
async def test_scope_mismatch_keeps_object_and_drops_borrowed_quantity(library):
    evidence = book(library, "工作区可容纳 20 名用户。", "每个项目空间可设置管理员。")
    choice = proposal(("E1", "每个项目空间容纳 20 人。"))
    reply = show(assess(library, evidence, "每个项目空间最多几名用户？", choice))
    assert reply.status == "unknown" and "每个项目空间的人数上限" in reply.copy_text
    assert "20" not in reply.copy_text and not reply.sources


@pytest.mark.anyio
async def test_rule_priority_never_reverses_a_tutorial_or_required_context(library):
    evidence = book(library, "请打开设置。", "点击「确认」。")
    reverse = proposal(("E2", "点击「确认」。"), ("E1", "请打开设置。"))
    for kind, question in [
        ("steps", "要先选什么？"),
        ("direct", "如何修改设置？"),
        ("direct", "怎么操作才可以？"),
    ]:
        choice = reverse.model_copy(update={"kind": kind})
        assert (
            show(assess(library, evidence, question, choice)).copy_text
            == "请打开设置。\n点击「确认」。"
        )
    evidence = book(library, "新建项目时同步开启。", "导入项目时默认关闭。")
    reverse = proposal(("E2", "导入项目时默认关闭。"), ("E1", "新建项目时同步开启。"))
    direct = assess(library, evidence, "导入项目时同步会开启吗？", reverse)
    assert [c.refs for c in direct.claims] == [["E2"], ["E1"]]
    evidence.rows["E1"] = replace(
        evidence.rows["E1"],
        section=evidence.rows["E1"].section.model_copy(update={"required": True}),
    )
    restricted = assess(library, evidence, "导入项目时同步会开启吗？", reverse)
    assert [c.refs for c in restricted.claims] == [["E1"], ["E2"]]


@pytest.mark.anyio
async def test_share_only_identical_verified_statements_without_losing_order(library):
    evidence = book(library, "打开工作台。", "选择项目。", "选择项目。")

    def item(target, *refs):
        rows = tuple(evidence.rows[ref] for ref in refs)
        return Decision(
            target,
            "ok",
            rows,
            claims=tuple(Claim(text=r.text, refs=[r.id], mode="original") for r in rows),
        )

    one = item(1, "E2")
    combined = show(one, item(2, "E1", "E2"))
    assert combined.copy_text == "打开工作台。\n选择项目。"
    assert combined.parts[0].claims[0].shared_targets == [1, 2]
    assert combined.parts[1].claims[1].shared_targets == [1, 2]
    assert not one.claims[0].shared_targets
    assert show(one, item(2, "E3")).copy_text.count("选择项目") == 2
    independent = show(one, Decision(2, "missing_evidence"), item(3, "E2"))
    assert independent.copy_text.count("选择项目") == 2 and "不知道" in independent.copy_text


@pytest.mark.anyio
async def test_multi_ref_reports_two_rows_but_one_fallback(library, monkeypatch):
    evidence = book(library, "可以打开列表。", "仅管理员可执行。")
    change = proposal(("E1", "不用审核即可操作。"))
    change.claims[0].refs.append("E2")
    mock = AsyncMock(return_value=SearchResult((), ModelResult(None, 1, 1), {}))
    monkeypatch.setattr("backend.app.rag.pipeline.retrieve", mock)
    monkeypatch.setattr("backend.app.rag.pipeline.make_book", lambda *args: evidence)
    model = AsyncMock()
    model.generate_json.return_value = ModelResult(DraftPlan(choices=[change]), 1, 2, 3)
    trace = Trace("version", "mock", "vector", "mock")
    reply = await answer("可以打开列表吗？", library, model, trace, Diagnostics(), variant="A1")
    assert reply.diagnostics.fallback_count == 1
    details = reply.diagnostics.fallbacks
    assert [(f.target, f.ref, f.reason, f.protected) for f in details] == [
        (1, "E1", "multi_reference", False),
        (1, "E2", "multi_reference", True),
    ]
    assert model.generate_json.await_count == mock.await_count == 1
    assert "不用审核" not in reply.model_dump_json()


@pytest.mark.anyio
async def test_direct_operation_preserves_required_warning(library):
    evidence = book(library, "点击「移除」。", "移除后不能撤销。")
    warning = evidence.rows["E2"]
    evidence.rows["E2"] = replace(
        warning,
        section=warning.section.model_copy(
            update={"required": True, "heading_path": ("注意事项",)}
        ),
    )
    evidence.required["E1"] = ("E2",)
    reply = show(assess(library, evidence, "怎么移除？", proposal(("E1", "点击「移除」。"))))
    assert reply.copy_text == "点击「移除」。\n移除后不能撤销。"
    assert reply.parts[0].refs == ["E1", "E2"]
    # 同一任务的操作提示不能自动扩入单条规则答复。
    evidence.rows["E1"] = replace(evidence.rows["E1"], text="共享工作区支持归档。")
    rule = proposal(("E1", "共享工作区支持归档。"))
    verified = show(assess(library, evidence, "共享工作区支持归档吗？", rule))
    assert verified.copy_text == "共享工作区支持归档。"


@pytest.mark.anyio
async def test_disjoint_scopes_and_unsafe_drafts_are_not_laundered_by_sharing(library):
    evidence = book(library, "工作区最多 18 名用户。")
    first = assess(
        library, evidence, "工作区最多几名用户？", proposal(("E1", evidence.rows["E1"].text))
    )
    second = assess(
        library,
        evidence,
        "工作区文件能保存多久？",
        proposal(("E1", "文件能保存 18 天。"), target=2),
    )
    reply = show(first, second)
    assert reply.status == "partial" and "不知道" in reply.copy_text
    assert not reply.parts[1].claims and "18 天" not in reply.copy_text
    assert not reply.parts[0].claims[0].shared_targets


@pytest.mark.anyio
async def test_indirect_operation_needs_an_object_before_publishing_a_tutorial(library):
    evidence = book(library, "请点击「销毁」并确认。")
    draft = proposal(("E1", "请点击「销毁」并确认。"))
    unclear = show(assess(library, evidence, "刚刚按了确认，怎么改回去？", draft))
    assert unclear.status == "clarify" and not unclear.sources
    assert "销毁" not in unclear.copy_text
    explicit = show(assess(library, evidence, "销毁这个操作如何确认？", draft))
    assert explicit.status == "answered" and explicit.sources


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("这个功能没反应了，能帮我看看吗？", "页面"),
        ("对方听不清，能帮我看看吗？", "听不见"),
    ],
)
async def test_clarification_does_not_assume_audio(library, question, expected):
    evidence = book(library, "请先检查声音。")
    draft = Draft(target=1, kind="clarify", gap="symptom", claims=[])
    result = show(assess(library, evidence, question, draft))
    assert result.status == "clarify" and expected in result.copy_text
    assert not result.sources
