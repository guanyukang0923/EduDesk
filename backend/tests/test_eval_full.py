"""完整评测的离线回归。用合成选项验证计量、去重和争议分母。"""

from copy import deepcopy
from unittest.mock import AsyncMock

import pytest

from backend import eval_full, eval_report
from backend.app.models import ModelClient, ModelError, ModelResult
from backend.app.rag.review import Verdicts
from backend.app.schemas import Claim, Diagnostics, Part, Reply, Source

pytestmark = pytest.mark.anyio


def candidate(modes=("draft",)):
    claims = [Claim(text="正文", refs=["E1"], mode=mode) for mode in modes]
    return Reply(
        request_id="local",
        kb_version=eval_full.VERSION,
        status="answered",
        reason_code="ok",
        copy_text="正文",
        sources=[
            Source(
                id="E1",
                doc_id="D",
                line=1,
                doc_version="v1",
                section_id="S",
                heading_path=["标题"],
                original="正文",
            )
        ],
        parts=[
            Part(
                target=i, status="answered", reason_code="ok", text=c.text, claims=[c], refs=c.refs
            )
            for i, c in enumerate(claims, 1)
        ],
        diagnostics=Diagnostics(
            variant="A3", elapsed_ms=200, input_tokens=30, output_tokens=15, embedding_tokens=6
        ),
    )


def verdict(*supported):
    return ModelResult(
        Verdicts(verdicts=[{"target": i, "supported": s} for i, s in enumerate(supported, 1)]),
        10,
        8,
        2,
    )


async def test_identical_payload_is_billed_once_and_counted_in_both_strategies():
    client = AsyncMock()
    client.generate_json.return_value = verdict(False)
    answer = candidate()
    record = await eval_full.paired_reviews(client, "怎么做？", answer)
    client.generate_json.assert_awaited_once()
    assert record["selective"] == record["full"]
    record["A3"] = answer.model_dump()
    for arm in ("selective", "full"):
        version = eval_report.expand(record, arm)
        assert version["tokens"] == 55 and version["embedding"] == 6
        assert version["status"] == "unknown" and version["rejected"] == [1]
        assert version["ms"] == 200 + record[arm]["ms"]
    assert answer.copy_text == "正文" and answer.sources


async def test_different_targets_use_separate_requests_and_same_candidate():
    client = AsyncMock()
    client.generate_json.side_effect = [verdict(False), verdict(True, True)]
    record = await eval_full.paired_reviews(
        client, "怎么用？怎么做？", candidate(("draft", "original"))
    )
    assert client.generate_json.await_count == 2
    assert record["selective"]["changed"]["status"] == "partial"
    assert record["full"]["targets"] == [1, 2] and "changed" not in record["full"]


async def test_no_claims_no_generation_and_schema_failure_never_passes():
    answer = candidate()
    client = AsyncMock()
    assert (await eval_full.audit(client, "怎么用？", answer, set()))["ms"] == 0
    client.generate_json.assert_not_awaited()
    client.generate_json.side_effect = ModelError("invalid_generation")
    result = await eval_full.audit(client, "怎么用？", answer, {1})
    assert result["changed"]["status"] == "error" and result["input_tokens"] is None


async def test_over_budget_or_missing_usage_never_starts_another_case(monkeypatch):
    client = object.__new__(eval_full.EvaluationClient)
    embed = AsyncMock(side_effect=[ModelResult(None, 3, 13), ModelResult(None, 2, None)])
    monkeypatch.setattr(ModelClient, "embed", embed)
    await client.embed(["模拟"])
    assert client.used == 13
    with pytest.raises(ModelError, match="unknown_usage"):
        await client.embed(["新问题"])
    client.used = client.limit - 1
    with pytest.raises(ModelError, match="budget_exhausted"):
        await client.embed(["下一题"])
    assert embed.await_count == 2


async def test_generation_failure_keeps_denominator_and_does_not_retry(monkeypatch):
    async def broken(q, kb, client, trace, stats, *, variant):
        stats.input_tokens = 120
        stats.generation_calls = 2
        raise ModelError("invalid_generation")

    fake = AsyncMock(side_effect=broken)
    monkeypatch.setattr(eval_full, "answer", fake)
    response = await eval_full.generate(None, None, "问题", "A2")
    fake.assert_awaited_once()
    assert response.status == "error" and response.diagnostics.input_tokens is None


def entry():
    row = candidate().model_dump()
    version = eval_report.expand({"A3": row}, "A3")
    return dict(
        id="H01",
        split="sealed",
        question="怎么做？",
        rubric="标准",
        forbidden=[],
        must_cite=["D:1"],
        status="answered",
        variants={k: deepcopy(version) for k in eval_report.ARMS},
    )


def rating(case):
    option = eval_report.options(case)["options"][0]
    return dict(id=case["id"], key=option["key"], correct=1, score=3, bad=[], note="模拟评分")


def test_blind_ignores_arms_latency_and_source_ids_but_preserves_claim_bindings():
    case = entry()
    alt = case["variants"]["A3"]
    alt["ms"] = 300
    alt["parts"][0]["claims"][0].update(mode="original", refs=["E7"])
    alt["sources"][0]["id"] = "E7"
    opts = eval_report.options(case)["options"]
    assert len(opts) == 1 and set(opts[0]) == {"key", "text", "claims", "sources"}
    alt["sources"][0]["line"] = 8
    assert len(eval_report.options(case)["options"]) == 2


@pytest.mark.parametrize("bad", [[0], [2], [1, 1], [True]])
def test_reject_invalid_claim_ordinal(bad):
    case = entry()
    with pytest.raises(ValueError):
        eval_report.report([case], [dict(rating(case), bad=bad)])


def test_missing_stale_or_repeated_scores_are_not_counted():
    case = entry()
    grade = rating(case)
    for grades in ([], [grade, grade], [dict(grade, key="old")]):
        with pytest.raises(ValueError):
            eval_report.report([case], grades)


def test_required_lines_alone_do_not_prove_claim_and_empty_refusal_cannot_inflate_rate():
    first = entry()
    second = dict(entry(), id="H02", status="unknown", must_cite=[])
    for v in second["variants"].values():
        v.update(status="unknown", parts=[], sources=[], tokens=None, copy_text="不知道。", ms=100)
    scores = [dict(rating(first), bad=[1]), rating(second)]
    summary = eval_report.report([first, second], scores)["all"]["A2"]
    assert summary["correct"] == 2 and summary["copyable"] == 1 and summary["grounded_correct"] == 1
    assert summary["unknown_ok"] == 1 and summary["complete"] == summary["required"] == 1
    assert summary["supported"] == summary["good_claims"] == 0
    assert summary["citable"] == summary["claims"] == 1
    assert summary["p50"] == 150 and summary["p95"] == 200
    assert summary["missing_tokens"] == 1 and summary["tokens"] == 45
