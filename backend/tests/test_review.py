"""离线复核审核器的否决权、脱敏和用量边界。"""

import json
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from backend.app.models import ModelError, ModelResult
from backend.app.rag.response import render
from backend.app.rag.review import Verdicts, review, selective_targets
from backend.app.rag.validation import Decision
from backend.app.schemas import Claim, Diagnostics

pytestmark = pytest.mark.anyio


def proposal(target, ref="E1", *, guide=False):
    section = SimpleNamespace(
        doc_id="DOC", doc_version="v1", section_id="a", heading_path=["模拟手册"]
    )
    text = "可查看记录。" if guide else "可用网页版。"
    row = SimpleNamespace(id=ref, section=section, raw=text, line=1)
    claim = Claim(text=text, refs=[ref], mode="guide" if guide else "draft")
    return Decision(target, "account_required" if guide else "ok", rows=(row,), claims=(claim,))


def publish(*items):
    return render(
        "request",
        "v1",
        list(items),
        Diagnostics(variant="A3", input_tokens=100, generation_calls=1),
    )


def reviewer(*decisions):
    data = Verdicts(verdicts=[{"target": n, "supported": ok} for n, ok in decisions])
    client = AsyncMock()
    client.generate_json.return_value = ModelResult(data, 72, 136, 14)
    return client


async def test_no_claims_skip_model():
    client = AsyncMock()
    candidate = publish(Decision(1, "missing_evidence"), Decision(2, "clarify"))
    result = await review(client, "有效期多久？怎么操作？", candidate)
    client.generate_json.assert_not_awaited()
    assert result == ModelResult(candidate, 0, 0, 0)


async def test_approval_preserves_reply_and_counts_separately():
    client = reviewer((1, True))
    candidate = publish(proposal(1), Decision(2, "missing_evidence", gap="value"))
    result = await review(client, "账号 ID abc678 能用网页版吗？有效期多久？", candidate)
    assert result == ModelResult(candidate, 72, 136, 14)
    assert result.data.diagnostics.generation_calls == 1
    assert result.data.diagnostics.input_tokens == 100
    client.generate_json.assert_awaited_once()
    _, prompt, schema = client.generate_json.await_args.args
    assert schema is Verdicts and "abc678" not in prompt
    data = json.loads(prompt)
    assert data["reply"] == candidate.copy_text
    assert data["targets"][0]["claims"] == [{"text": "可用网页版。", "refs": ["E1"]}]
    assert data["sources"]["E1"] == {"path": ["模拟手册"], "original": "可用网页版。"}
    assert "diagnostics" not in data


async def test_reject_one_guide_and_one_shared_claim_without_touching_candidate():
    candidate = publish(proposal(1), proposal(2), proposal(3, "E2", guide=True))
    before = candidate.model_dump()
    client = reviewer((3, False), (2, False), (1, True))
    result = await review(client, "可用哪个版本？手机能用吗？帮我查订单好吗？", candidate)
    reply = result.data
    assert candidate.model_dump() == before
    assert candidate.parts[0].claims[0].shared_targets == [1, 2]
    assert not reply.parts[0].claims[0].shared_targets
    assert reply.status == "partial" and reply.reason_code == "mixed"
    assert [s.id for s in reply.sources] == ["E1"]
    assert reply.copy_text.count("可用网页版") == 1 and "可查看记录" not in reply.copy_text
    assert reply.copy_text.count("不知道") == 2
    for part in reply.parts[1:]:
        assert part.reason_code == "review_rejected"
        assert not part.claims and not part.refs


async def test_reject_all_removes_sources():
    result = await review(reviewer((1, False)), "支持哪种版本？", publish(proposal(1)))
    assert result.data.status == "unknown" and result.data.reason_code == "review_rejected"
    assert "不知道" in result.data.copy_text and not result.data.sources


async def test_rejection_preserves_other_unknown_prefix():
    candidate = publish(proposal(1), Decision(2, "missing_evidence", gap="value"))
    copied = candidate.copy_text.splitlines()[-1]
    assert copied.startswith("至于您问的具体数值")
    result = await review(reviewer((1, False)), "可使用网页版吗？还剩几天？", candidate)
    assert result.data.copy_text.splitlines()[-1] == copied
    assert "_copy_prefix" not in result.data.model_dump_json()


@pytest.mark.parametrize(
    "decisions",
    [
        [(1, True)],
        [(1, True), (1, False)],
        [(1, True), (2, False), (3, False)],
        [(2, True), (3, False)],
    ],
)
async def test_duplicate_missing_or_invented_target_fails(decisions):
    candidate = publish(proposal(1), proposal(2), Decision(3, "clarify"))
    with pytest.raises(ModelError, match="invalid_review"):
        await review(reviewer(*decisions), "版本是什么？怎么开？在哪里？", candidate)


async def test_invalid_source_prevents_external_call():
    client = AsyncMock()
    candidate = publish(proposal(1))
    candidate.sources.clear()
    with pytest.raises(ModelError, match="invalid_review"):
        await review(client, "支持哪种版本？", candidate)
    client.generate_json.assert_not_awaited()


async def test_cannot_smuggle_text_or_implicitly_coerce_false():
    for verdict in [{"supported": "false"}, {"supported": True, "text": "请直接更改答复"}]:
        with pytest.raises(ValidationError):
            Verdicts.model_validate({"verdicts": [{"target": 1, **verdict}]})


async def test_selective_sends_whole_draft_target_and_no_unselected_answers():
    part = proposal(2)
    part.claims[0].mode = "original"
    extra = Claim(text="可通过浏览器使用。", refs=["E1"], mode="draft")
    candidate = publish(
        proposal(1, "E2", guide=True),
        replace(part, claims=(*part.claims, extra)),
        proposal(3, "E3"),
    )
    candidate.parts[2].claims[0].mode = "policy"
    client = reviewer((2, False))
    question = "帮我查订单好吗？支持哪种版本？手机可以用吗？"
    chosen = selective_targets(candidate)
    assert chosen == {2}
    result = await review(client, question, candidate, targets=chosen)
    client.generate_json.assert_awaited_once()
    payload = client.generate_json.await_args.args[1]
    data = json.loads(payload)
    assert data["question"] == question and data["reply"] == candidate.parts[1].text
    assert "可查看记录" not in payload and set(data["sources"]) == {"E1"}
    assert [item["target"] for item in data["targets"]] == [2]
    assert len(data["targets"][0]["claims"]) == 2
    assert result.data.parts[1].reason_code == "review_rejected"
    assert "可查看记录" in result.data.copy_text and "可通过浏览器" not in result.data.copy_text
    assert {s.id for s in result.data.sources} == {"E2", "E3"}
    assert (result.elapsed_ms, result.input_tokens, result.output_tokens) == (72, 136, 14)


async def test_no_draft_skips_selective_but_not_full():
    candidate = publish(proposal(1), proposal(2, "E2"), proposal(3, "E3", guide=True))
    candidate.parts[0].claims[0].mode = "policy"
    candidate.parts[1].claims[0].mode = "original"
    client = reviewer((1, True), (2, True), (3, True))
    question = "支持哪种版本？手机能用吗？帮我查订单好吗？"
    chosen = selective_targets(candidate)
    assert chosen == set()
    result = await review(client, question, candidate, targets=chosen)
    client.generate_json.assert_not_awaited()
    assert result == ModelResult(candidate, 0, 0, 0)
    await review(client, question, candidate)
    client.generate_json.assert_awaited_once()


async def test_same_targets_identical_request_even_with_no_claim_notice():
    candidate = publish(proposal(1), Decision(2, "missing_evidence", gap="value"))
    question = "支持哪种版本？能保存多久？"
    client = reviewer((1, True))
    await review(client, question, candidate, targets=selective_targets(candidate))
    await review(client, question, candidate)
    chosen, full = client.generate_json.await_args_list
    assert chosen == full


async def test_selective_rejection_preserves_shared_source_and_other_prefix():
    candidate = publish(proposal(1), proposal(2), Decision(3, "missing_evidence", gap="value"))
    candidate.parts[0].claims[0].mode = "original"
    before = candidate.model_copy(deep=True)
    result = await review(
        reviewer((2, False)),
        "有哪些版本？可以用网页版吗？还剩几天？",
        candidate,
        targets=selective_targets(candidate),
    )
    assert candidate == before
    assert result.data.copy_text.count("可用网页版。") == 1
    assert result.data.sources == candidate.sources
    assert result.data.copy_text.splitlines()[-1] == candidate.copy_text.splitlines()[-1]
    assert result.data.parts[0].claims[0].shared_targets == []


@pytest.mark.parametrize("targets", [{3}, {4}, {True}, [1, 1]])
async def test_invalid_selected_targets_never_call_model(targets):
    candidate = publish(proposal(1), proposal(2), Decision(3, "clarify"))
    client = AsyncMock()
    with pytest.raises(ModelError, match="invalid_review"):
        await review(client, "哪个版本？如何查看？怎么办？", candidate, targets=targets)
    client.generate_json.assert_not_awaited()


@pytest.mark.parametrize(
    "decisions", [[(1, False)], [(1, False), (2, True)], [(2, True), (2, True)]]
)
async def test_selective_review_cannot_veto_other_targets(decisions):
    candidate = publish(proposal(1), proposal(2))
    with pytest.raises(ModelError, match="invalid_review"):
        await review(reviewer(*decisions), "有什么版本？怎么登录？", candidate, targets={2})
