"""定向回读只根据规则和原文坐标，以独立的离线索引验证。"""

from dataclasses import replace
from pathlib import Path

import pytest

from backend.app.knowledge.build import build
from backend.app.knowledge.store import load_current
from backend.app.rag.policies import PolicyDecision, check_policy, diagnose_policy

FUTURE = "转交成功时周五这节课还没开。假如之后没再换老师，等周五的课结束并生成回放，接手老师凭什么身份能下载？"
HISTORY = "转交后，新老师可以下载之前已结束课节的回放吗？"


@pytest.fixture
async def snapshot(tmp_path, mock_embedder, anyio_backend):
    await build(Path(__file__).resolve().parents[2] / "knowledge", tmp_path, mock_embedder)
    return load_current(tmp_path)


def lines(snapshot, *ids):
    sections = {s.section_id: s for s in snapshot.sections}
    facts = {f.fact_id: f for f in snapshot.facts}
    return tuple(
        (f.section_id, sections[f.section_id].source_lines[f.body_line - 1])
        for f in (facts[k] for k in ids)
    )


def test_first_round_wrong_branch_does_not_prove_access(snapshot):
    grant, playback = lines(snapshot, "F01", "F05")
    available = {*lines(snapshot, "F02", "F07", "F08"), playback}
    before = diagnose_policy(snapshot, FUTURE, available)
    assert before.missing == (grant,)
    assert before.decision == PolicyDecision("missing_evidence")
    assert before.terms == ()
    after = diagnose_policy(snapshot, FUTURE, available | {grant})
    assert not after.missing and not after.terms
    assert after.decision.reason == "ok"
    assert after.decision.lines == (grant, playback)
    role, right = after.decision.clauses
    assert role[1] == grant and "主讲教师" in role[0]
    assert right[1] == playback and "没有更换教师" in right[0] and "可以下载" in right[0]
    assert "协作" not in after.decision.text
    assert check_policy(snapshot, FUTURE, available | {grant}).reason == "missing_evidence"


@pytest.mark.parametrize(
    "question",
    [
        "开课前转交给新老师，之后没有更换教师，课后能下载该课节回放吗？",
        "开课之前转交给新老师，之后没有换老师，课后能下载这节课的回放吗？",
        "上课以前交接，之后老师一直没变，等这节课上完新老师能下载回放吗？",
        "转交时这节课还没上，接手老师一直没变，课后能下载回放吗？",
        "这节课未上就转给新老师，之后没换老师，完课后能看回放吗？",
        "这节课在移交时尚未开始，老师不变，上完后接手老师可以下载并在线播放回放吗？",
        "转交时未开课，一直是同一位老师，等下课后新老师可以播放回放吗？",
    ],
)
def test_later_permission_keeps_user_conditions_and_deduplicates_rows(snapshot, question):
    expected = lines(snapshot, "F01", "F05")
    result = diagnose_policy(snapshot, question, set())
    assert result.missing == expected
    complete = diagnose_policy(snapshot, question, set(expected))
    assert complete.decision.reason == "ok"
    assert complete.decision.lines == expected
    assert "如果" in complete.decision.text


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("课程转交后接手老师能下载回放吗？", "clarify"),
        ("转交时还未开课，等课后接手老师能下载回放吗？", "clarify"),
        ("转交后等课节上完新老师能下载这节课的回放吗？", "clarify"),
        ("课前转交给新老师，等这节课上完新老师能下载回放吗？", "clarify"),
        ("转交时还没上完这节课，接手教师能下载回放吗？", "clarify"),
        ("转交时尚未结束的课节，接手教师能下载回放吗？", "clarify"),
        ("新老师接手转交的课程，等这节课上完能下载回放吗？", "clarify"),
        ("这节课下课前转给新老师，之后没换老师，课后能下载回放吗？", "clarify"),
        ("转交时课还没上，接手老师要等上完后才能下载回放吗？", "clarify"),
        ("转交时课未上，等上完后接手老师有下载回放权限吗？", "clarify"),
        ("课程转交时这节课正在上课，接手老师是什么身份？", "missing_evidence"),
        ("交接成功那一刻，有节课已经讲了一半。接手老师是什么角色？", "missing_evidence"),
        ("转交时还没开始，后来换了另一位老师，原接手老师课后能下载回放吗？", "missing_evidence"),
        ("开课前转交，没有换老师，结束前接手老师能下载回放吗？", "missing_evidence"),
        ("开课前转交，之后没有换老师，课后新老师能下载回放并商用吗？", "missing_evidence"),
        ("开课前转交，之后没有换老师，课后能下载另一节课的回放吗？", "missing_evidence"),
        (
            "转交时还未开课，后来没再换老师，等课节结束，新老师能下载别的课节回放吗？",
            "missing_evidence",
        ),
        ("主讲老师可以下载其他课节的回放吗？", "missing_evidence"),
        ("只有这节课的协作老师授权，能下载另外一门课的回放吗？", "missing_evidence"),
        ("开课前转交，老师没变，课后接手老师能下载尚未生成的回放吗？", "missing_evidence"),
    ],
)
def test_missing_conditions_and_non_applicable_rules_do_not_trigger_search(
    snapshot, question, expected
):
    available = set(lines(snapshot, *(f.fact_id for f in snapshot.facts)))
    result = diagnose_policy(snapshot, question, available)
    assert result.decision == PolicyDecision(expected)
    assert not result.missing and not result.terms


def test_history_asks_only_for_missing_rows_including_exception(snapshot):
    grant, rule, exception = lines(snapshot, "F02", "F07", "F08")
    assert diagnose_policy(snapshot, HISTORY, {grant}).missing == (rule, exception)
    assert diagnose_policy(snapshot, HISTORY, {grant, rule}).missing == (exception,)
    result = diagnose_policy(snapshot, HISTORY, {grant, rule, exception})
    assert result.decision.lines == (grant, rule, exception)
    assert "不会获得" in result.decision.text
    assert "仍然有效" in result.decision.text


@pytest.mark.parametrize(
    "question",
    [
        "这节课已结束后才转给新老师，接手老师能下载这节课回放吗？",
        "先上完这节课再转交给新老师，他有下载回放的权限吗？",
        "转交之前已上完的课，新老师能否下载回放？",
        "接手老师能下载转交前的课节回放吗？",
    ],
)
def test_ended_before_transfer_still_uses_history_rules(snapshot, question):
    assert diagnose_policy(snapshot, question, set()).missing == lines(
        snapshot, "F02", "F07", "F08"
    )


@pytest.mark.parametrize(
    "question",
    [
        "有下载权限的主讲老师有没有下载回放的入口？",
        "主讲教师能否找到回放下载按钮？",
        "协作老师下载回放需要点哪个菜单？",
        "主讲老师在什么地方打开下载回放的入口？",
    ],
)
def test_interface_questions_use_unannotated_guide(snapshot, question):
    assert diagnose_policy(snapshot, question, set()) is None


def test_mention_of_button_does_not_bypass_permissions(snapshot):
    question = "能看到下载按钮，协作教师就能不能下载回放？"
    assert diagnose_policy(snapshot, question, set()).missing == lines(snapshot, "F07", "F08")


def test_reversed_rule_follows_new_version_and_new_coordinates(snapshot):
    grant, rule, exception = lines(snapshot, "F02", "F07", "F08")
    new = replace(
        snapshot,
        sections=[
            s.model_copy(update={"lines": ("协作教师可播放和下载回放。",), "source_lines": (71,)})
            if s.section_id == rule[0]
            else s
            for s in snapshot.sections
        ],
        facts=[
            f.model_copy(update={"value": "允许"}) if f.fact_id == "F07" else f
            for f in snapshot.facts
            if f.fact_id != "F08"
        ],
    )
    old = {grant, rule, exception}
    updated = (rule[0], 71)
    assert diagnose_policy(new, HISTORY, old).missing == (updated,)
    answer = diagnose_policy(new, HISTORY, {grant, updated}).decision
    assert answer.lines == (grant, updated)
    assert "可以下载" in answer.text and "不会获得" not in answer.text


def test_missing_fact_allows_only_anchored_search_and_never_approves_playback(snapshot):
    changed = replace(snapshot, facts=[f for f in snapshot.facts if f.fact_id != "F07"])
    assert not diagnose_policy(changed, HISTORY, set()).terms
    result = diagnose_policy(changed, HISTORY, set(lines(changed, "F02", "F06", "F08")))
    assert result.terms == ("协作教师", "回放", "下载")
    assert result.decision == PolicyDecision("missing_evidence")
    assert not result.missing


def test_unmarked_or_unrelated_questions_use_general_pipeline(snapshot):
    assert diagnose_policy(replace(snapshot, facts=[]), FUTURE, set()) is None
    assert diagnose_policy(snapshot, "主讲教师从哪里查看回放？", set()) is None
    assert diagnose_policy(snapshot, "新老师下载回放的文件大小上限是多少？", set()) is None
