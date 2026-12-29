"""额外权限校验的定向回归。离线固定原文候选，不计入真实检索效果。"""

from dataclasses import replace
from pathlib import Path

import pytest

from backend.app.knowledge.build import build
from backend.app.knowledge.store import load_current
from backend.app.rag.policies import PolicyDecision, check_policy

QUESTION = "机构版把课程转给新老师，光靠这次转交，新老师能把之前已经上完的课的回放下载下来吗？"


@pytest.fixture
async def snapshot(tmp_path, mock_embedder, anyio_backend):
    await build(Path(__file__).resolve().parents[2] / "knowledge", tmp_path, mock_embedder)
    return load_current(tmp_path)


def _lines(snapshot, section_id):
    section = next(s for s in snapshot.sections if s.section_id == section_id)
    return [(section_id, n) for n in section.source_lines]


def _available(snapshot):
    return {(s.section_id, n) for s in snapshot.sections for n in s.source_lines}


def _change(snapshot, fact_id, **changes):
    return replace(
        snapshot,
        facts=[f.model_copy(update=changes) if f.fact_id == fact_id else f for f in snapshot.facts],
    )


@pytest.mark.parametrize(
    "question",
    [
        QUESTION,
        "课转给新老师后，原来上完的课的回放能不能下载？",
        "课程移交，接手老师能将以前的录播存到本地吗？",
    ],
)
def test_transfer_matches_role_scope_and_both_permission_lines(snapshot, question):
    grant = _lines(snapshot, "TR-03")[0]
    permission, exception = _lines(snapshot, "RP-03")
    result = check_policy(snapshot, question, _available(snapshot))
    assert result.reason == "ok"
    assert result.lines == (grant, permission, exception)
    assert "协作教师" in result.text and "不会获得" in result.text
    assert "同一课节" in result.text and "仍然有效" in result.text
    assert "主讲教师" not in result.text


def test_role_or_instructions_alone_cannot_prove_download(snapshot):
    needed = [_lines(snapshot, "TR-03")[0], *_lines(snapshot, "RP-03")]
    # 其他原文全部可用，包含下载入口、主讲教师下载权和其他课节状态。
    for omitted in needed:
        result = check_policy(snapshot, QUESTION, _available(snapshot) - {omitted})
        assert result == PolicyDecision("missing_evidence")
    assert check_policy(snapshot, QUESTION, set(needed)).reason == "ok"


def test_rule_withdrawn_or_wrong_action_cannot_be_replaced_by_playback(snapshot):
    for removed in ({"F07"}, {"F07", "F08"}, {"F02"}, {"F02", "F07", "F08"}):
        updated = replace(snapshot, facts=[f for f in snapshot.facts if f.fact_id not in removed])
        assert check_policy(updated, QUESTION, _available(updated)) == PolicyDecision(
            "missing_evidence"
        )


def test_nonexclusive_role_grant_does_not_prove_other_rights_absent(snapshot):
    updated = _change(snapshot, "F02", relation="授予角色")
    assert check_policy(updated, QUESTION, _available(updated)).reason == "missing_evidence"


def test_reversed_permission_and_new_identifiers_change_answer(snapshot):
    # 模拟另一版资料的正文和已复核标注。把旧例外也撤下，不复用旧结论。
    updated = _change(snapshot, "F07", value="允许")
    updated = replace(
        updated,
        facts=[
            f.model_copy(update={"section_id": "NEW", "fact_id": f"NEW-{i}"})
            if f.section_id == "RP-03"
            else f
            for i, f in enumerate(updated.facts)
            if f.fact_id != "F08"
        ],
        sections=[
            s.model_copy(
                update={
                    "section_id": "NEW",
                    "lines": ("协作教师可播放和下载已结束课节的回放。",),
                    "source_lines": (99,),
                }
            )
            if s.section_id == "RP-03"
            else s
            for s in updated.sections
        ],
    )
    result = check_policy(updated, QUESTION, _available(updated))
    assert result.reason == "ok" and result.lines[-1] == ("NEW", 99)
    assert "可以下载" in result.text and "不会获得" not in result.text


def test_conflicts_or_cross_edition_evidence_fail_closed(snapshot):
    original = next(f for f in snapshot.facts if f.fact_id == "F07")
    duplicate = original.model_copy(update={"value": "允许", "fact_id": "conflicting"})
    conflict = replace(snapshot, facts=[*snapshot.facts, duplicate])
    assert check_policy(conflict, QUESTION, _available(conflict)) == PolicyDecision("conflict")
    mismatch = replace(
        snapshot,
        sections=[
            s.model_copy(update={"edition": "其他版本"}) if s.section_id == "RP-03" else s
            for s in snapshot.sections
        ],
    )
    assert check_policy(mismatch, QUESTION, _available(mismatch)).reason == "missing_evidence"


def test_direct_permissions_and_combined_actions_keep_correct_scope(snapshot):
    available = _available(snapshot)
    direct = check_policy(snapshot, "主讲老师能下载回放吗？", available)
    assert direct.lines == tuple(_lines(snapshot, "RP-02"))
    assert "可以下载" in direct.text
    both = check_policy(snapshot, "协作老师能在线播放和下载回放吗？", available)
    assert both.lines == tuple(_lines(snapshot, "RP-03"))
    assert "可以在线播放" in both.text and "不会获得" in both.text
    assert "同一课节" in both.text


@pytest.mark.parametrize(
    "question",
    [
        "主讲老师能下载还未结束的课节回放吗？",
        "主讲教师可以播放进行中的课节回放吗？",
        "协作老师能看上课中的课节回放吗？",
        "主讲教师能下载未开始的课节回放吗？",
        "历史课还没上完，转给新老师能下载回放吗？",
        "之前的课程还在进行中，转交后能下载历史回放吗？",
        "主讲老师能下载回放并转发给校外人员吗？",
        "协作教师可以在线播放回放、剪辑成宣传片吗？",
        "主讲老师能下载回放后商用吗？",
        "主讲老师能下载和播放回放然后上传到网盘吗？",
    ],
)
def test_unsupported_status_or_extra_action_cannot_inherit_permission(snapshot, question):
    result = check_policy(snapshot, question, _available(snapshot))
    assert result.reason in {"missing_evidence", "clarify"}
    assert not result.lines and not result.text


def test_transfer_role_and_authorization_changes_use_distinct_sources(snapshot):
    available = _available(snapshot)
    answer = check_policy(snapshot, "转交时尚未开始的课节，接手教师担任什么角色？", available)
    assert answer.lines == tuple(_lines(snapshot, "TR-02"))
    change = check_policy(snapshot, "转交是否延长之前的单独授权？", available)
    assert change.lines == (_lines(snapshot, "TR-03")[1],)
    unclear = check_policy(snapshot, "转交后能下载课节回放吗？", available)
    assert unclear == PolicyDecision("clarify")


def test_unannotated_snapshot_and_unrelated_intents_retain_general_path(snapshot):
    assert check_policy(replace(snapshot, facts=[]), QUESTION, set()) is None
    for question in (
        "有权限的主讲老师在电脑端怎么下载回放？",
        "主讲老师如何才能下载回放？",
        "协作教师在哪里查看回放？",
        "主讲教师能下载回放多久？",
        "主讲教师能下载的回放文件多大？",
        "协作教师可以下载的回放文件大小上限？",
        "机构管理员如何转交课程？",
        "课程转给新老师后历史回放能保存多久？",
        "专业版的主讲老师可以发起投票吗？",
        "新老师下载教学课件需要什么软件？",
    ):
        assert check_policy(snapshot, question, set()) is None


def test_permissions_cannot_be_bypassed_by_mentioning_instructions(snapshot):
    question = "不问怎么下载，只问协作老师能否下载课节回放？"
    assert check_policy(snapshot, question, set()) == PolicyDecision("missing_evidence")
    assert check_policy(snapshot, question, _available(snapshot)).reason == "ok"
    for question in ("协作老师能下载吗？", "历史课程转给新老师就有下载权限吗？"):
        assert check_policy(snapshot, question, _available(snapshot)) == PolicyDecision("clarify")


def test_policy_joins_on_granted_role_and_applicable_scope(snapshot):
    # 替换角色这一事实时，应按新的身份找规则，不能固定选择历史资料里的某个段落。
    changed = _change(snapshot, "F02", value="主讲教师")
    changed = replace(
        changed,
        sections=[
            s.model_copy(update={"lines": tuple(line.replace("协作", "主讲") for line in s.lines)})
            if s.section_id == "TR-03"
            else s
            for s in changed.sections
        ],
    )
    outcome = check_policy(changed, QUESTION, _available(changed))
    assert outcome.lines == (_lines(changed, "TR-03")[0], *_lines(changed, "RP-02"))
    newer = _change(snapshot, "F07", scope="未开始的课节")
    assert check_policy(newer, QUESTION, _available(newer)) == PolicyDecision("missing_evidence")
    wrong_teacher = _change(snapshot, "F02", subject="原教师")
    assert (
        check_policy(wrong_teacher, QUESTION, _available(wrong_teacher)).reason
        == "missing_evidence"
    )
    unclear = check_policy(
        snapshot, "转交时尚未结束的课节，接手教师能下载回放吗？", _available(snapshot)
    )
    assert unclear.reason == "clarify"
