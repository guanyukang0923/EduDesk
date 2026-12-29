"""单独验证 A1 的拆问、个案保护与外发脱敏，A0 留作对照。"""

import pytest

from backend.app.models import ModelError
from backend.app.rag.questions import (
    account_query,
    clearly_personal,
    redact,
    scoped_question,
    split_questions,
    split_targets,
)


def test_baseline_routing_stays_available():
    assert account_query("帮我看看专业版能分组吗？")
    text = "专业版有没有分组功能，最多多少人？"
    assert split_questions(text) == {1: text}
    assert split_targets(text) == {1: "专业版有没有分组功能，", 2: "最多多少人？"}


def test_mixed_request_keeps_individual_subject_in_one_target():
    first = "帮我查一下周老师现在还有没有下载权限，"
    second = "顺便告诉我怎么查看权限。"
    targets = split_targets(first + second)
    assert targets == {1: first, 2: second}
    assert clearly_personal(targets[1])
    assert not clearly_personal(targets[2])
    assert len(split_targets("帮我查一下试用状态，顺便介绍专业版的功能")) == 2


def test_keep_context_and_number_independent_requests():
    targets = split_targets("课程转交后，新老师是什么角色，能下载历史回放吗？")
    assert scoped_question(targets, 2) == "课程转交后，能下载历史回放吗？"
    assert len(split_targets("帮我看看，专业版有没有分组讨论？")) == 1
    assert len(split_targets("渲染文件存在哪以及到期后可不可以恢复？")) == 2
    assert len(split_targets("有没有试用？" * 32)) == 32
    with pytest.raises(ModelError, match="too_many_targets"):
        split_targets("有没有试用？" * 33)
    with pytest.raises(ModelError, match="empty_question"):
        split_targets("  ")


@pytest.mark.parametrize(
    "text",
    [
        "李老师的回放下载权限开通了吗？",
        "请核实陈同学目前是否已加入班级。",
        "我还有几天试用期？",
        "我现在有权限吗？",
        "我们学校的套餐还剩多久？",
        "我校目前开通的是哪个套餐？",
        "我们机构目前的试用还有多少天？",
        "帮我查一下订单号 XU-19342 的状态。",
    ],
)
def test_specific_status_is_protected(text):
    assert clearly_personal(text)
    assert clearly_personal(redact(text))


@pytest.mark.parametrize(
    "text",
    [
        "帮我看看专业版能分组吗？",
        "帮我查一下专业版能分组吗？",
        "主讲老师现在可以下载已结束课节的回放吗？",
        "请问协作教师有没有播放权限？",
        "假设刘老师目前只有协作教师身份，可以下载吗？",
        "怎么查刘老师现在有没有权限？",
        "我的账号当前的试用状态在哪里查看？",
        "我校如何申请开通专业版？",
        "我校现在用专业版，可以分组吗？",
        "帮我查一下老师现在可以下载吗？",
        "单凭向林老师转交课程，现在就能下载之前课节的回放吗？",
    ],
)
def test_role_rules_hypotheses_and_self_service_are_not_blocked(text):
    assert not clearly_personal(text)


def test_redact_contacts_and_identifiers_only():
    text = (
        "手机号 +86 139-0000-0000，邮箱 guest+demo@example.test，"
        "订单编号：PAY-239_4，账号是 user_205。用户 ID 7654321，工单号：A12345。"
        "Windows 11 上课，试用 10 天，40 人能同时开麦吗？"
    )
    clean = redact(text)
    assert clean == (
        "手机号 [手机号]，邮箱 [邮箱]，"
        "订单编号：[编号]，账号是 [编号]。用户 ID [编号]，工单号：[编号]。"
        "Windows 11 上课，试用 10 天，40 人能同时开麦吗？"
    )
    assert redact(clean) == clean
    assert redact("手机号１３９００００００００") == "手机号[手机号]"
    assert redact("账号ＩＤ：ＥＤＵ６６") == "账号ID：[编号]"
    assert redact("订单ABCD13900000000_X") == "订单[编号]"
    public = "账号 ID 在哪看？用户 Windows 11 端怎么调试？"
    assert redact(public) == public
