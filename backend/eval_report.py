"""由固定问答档案离线导出匿名选项、校验评分并汇总四组指标。"""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median

from .app.rag.review import PROMPT_VERSION
from .check_probe import CASES_SHA256, load_suite
from .eval_full import EMBEDDING, MODEL, OUTPUT, VERSION

ARMS = ("A2", "A3", "selective", "full")
ARCHIVE = Path(__file__).resolve().parents[1] / "evals/phase-6/full"


def read(path: Path):
    return [json.loads(line) for line in path.read_text("utf-8").splitlines()]


def combine(*numbers):
    return None if None in numbers else sum(numbers)


def expand(row: dict, arm: str) -> dict:
    base = row["A3" if arm in ("selective", "full") else arm]
    info = base["diagnostics"]
    extra = row[arm] if arm in ("selective", "full") else {}
    result = extra.get("changed", base)
    incoming = combine(info["input_tokens"], extra.get("input_tokens", 0))
    outgoing = combine(info["output_tokens"], extra.get("output_tokens", 0))
    return {
        **{k: result[k] for k in sorted(OUTPUT)},
        "ms": info["elapsed_ms"] + extra.get("ms", 0),
        "review_ms": extra.get("ms", 0),
        "targets": extra.get("targets", []),
        "rejected": extra.get("rejected", []),
        "tokens": combine(incoming, outgoing),
        "input_tokens": incoming,
        "output_tokens": outgoing,
        "embedding": info["embedding_tokens"],
    }


def blind(case_id: str, record: dict) -> dict:
    # 原始 E 编号只表示召回次序，改用真实行号。保留每项自己的引用关系。
    locations = {s["id"]: f"{s['doc_id']}:{s['line']}" for s in record["sources"]}
    claims = [
        {"text": c["text"], "refs": [locations[k] for k in c["refs"]]}
        for p in record["parts"]
        for c in p["claims"]
    ]
    sources = {locations[s["id"]]: s["original"] for s in record["sources"]}
    option = {"text": record["copy_text"], "claims": claims, "sources": sources}
    raw = json.dumps([case_id, option], sort_keys=True, ensure_ascii=False).encode()
    return {"key": hashlib.sha256(raw).hexdigest()[:12], **option}


def load_results(path: Path) -> list[dict]:
    version, cases = load_suite()
    rows = read(path)
    if version != VERSION or len(rows) != len(cases):
        raise ValueError("题量或知识版本不匹配")
    result = []
    for case, row in zip(cases, rows, strict=True):
        if (
            row["id"] != case.id
            or row["cases_sha256"] != CASES_SHA256
            or row["kb_version"] != version
            or row["model"] != MODEL
            or row["embedding_model"] != EMBEDDING
            or row["review_version"] != PROMPT_VERSION
        ):
            raise ValueError("题集顺序、版本或模型不一致")
        result.append({**case.model_dump(), "variants": {v: expand(row, v) for v in ARMS}})
    return result


def options(item):
    choices = {}
    for response in item["variants"].values():
        option = blind(item["id"], response)
        choices[option["key"]] = option
    return {
        **{k: item[k] for k in ("id", "question", "rubric", "forbidden", "must_cite")},
        "options": [choices[k] for k in sorted(choices)],
    }


def write_blind(cases, path):
    with path.open("x", encoding="utf-8") as f:
        for case in cases:
            print(json.dumps(options(case), ensure_ascii=False), file=f)


def score_cases(cases: list[dict], ratings: list[dict]) -> None:
    labels = {(r["id"], r["key"]): r for r in ratings}
    expected = {(c["id"], opt["key"]) for c in cases for opt in options(c)["options"]}
    if len(labels) != len(ratings) or labels.keys() != expected:
        raise ValueError("盲评结果重复、缺项或与当前答复不匹配")
    for case in cases:
        for record in case["variants"].values():
            option = blind(case["id"], record)
            grade = labels[case["id"], option["key"]]
            correct, score, bad = grade["correct"], grade["score"], grade["bad"]
            count = len(option["claims"])
            failed = record["status"] == "error" or not option["text"].strip()
            if (
                type(correct) is not int
                or correct not in (0, 1)
                or type(score) is not int
                or score not in range(4)
                or not isinstance(bad, list)
                or any(type(i) is not int or not 1 <= i <= count for i in bad)
                or len(set(bad)) != len(bad)
                or (failed and (correct or score))
                or not grade["note"].strip()
            ):
                raise ValueError(f"{case['id']} 评分取值错误")
            record.update(
                correct=correct,
                score=score,
                bad=bad,
                note=grade["note"],
                supported=int(not bad and not failed),
                claims=count,
                missing=sorted(set(case["must_cite"]) - option["sources"].keys()),
                copyable=int(correct and score == 3 and not bad and not failed),
            )


def summarize(cases: list[dict], arm: str) -> dict:
    data = [item["variants"][arm] for item in cases]
    times = sorted(v["ms"] for v in data)
    audit_times = [v["review_ms"] for v in data if v["targets"]]

    def total(field):
        return sum(row[field] for row in data if row[field] is not None)

    def matching(status):
        return [c["variants"][arm] for c in cases if c["status"] == status]

    result = {
        "n": len(data),
        "correct": total("correct"),
        "grounded_correct": sum(v["correct"] and v["supported"] for v in data),
        "copyable": total("copyable"),
        "status_ok": sum(c["status"] == c["variants"][arm]["status"] for c in cases),
        "errors": sum(v["status"] == "error" for v in data),
        "claims": total("claims"),
        "good_claims": total("claims") - sum(len(v["bad"]) for v in data),
        "citable": sum(bool(v["claims"]) for v in data),
        "supported": sum(v["supported"] for v in data if v["claims"]),
        "required": sum(bool(c["must_cite"]) for c in cases),
        "complete": sum(not c["variants"][arm]["missing"] for c in cases if c["must_cite"]),
        "p50": median(times),
        "p95": times[math.ceil(len(data) * 0.95) - 1],
        "mean": round(mean(times), 2),
        "review_calls": len(audit_times),
        "review_targets": sum(len(v["targets"]) for v in data),
        "rejected": sum(len(v["rejected"]) for v in data),
        "review_p50": median(audit_times) if audit_times else None,
        "input_tokens": total("input_tokens"),
        "output_tokens": total("output_tokens"),
        "tokens": total("tokens"),
        "embedding": total("embedding"),
        "missing_tokens": sum(v["tokens"] is None for v in data),
        "missing_embedding": sum(v["embedding"] is None for v in data),
        "over_refusal": sum(
            any(p["status"] in {"unknown", "clarify"} for p in v["parts"])
            for v in matching("answered")
        ),
        "direct_on_unclear": sum(v["status"] == "answered" for v in matching("clarify")),
        "characters": sum(len(v["copy_text"]) for v in data),
    }
    for status in ("answered", "unknown", "clarify", "partial"):
        group = matching(status)
        result[status + "_n"] = len(group)
        result[status + "_ok"] = sum(v["correct"] and v["status"] == status for v in group)
    return result


def report(cases, ratings):
    score_cases(cases, ratings)
    groups = {
        "all": cases,
        "probe": [c for c in cases if c["split"] == "probe"],
        "sealed": [c for c in cases if c["split"] == "sealed"],
    }
    return {
        split: {arm: summarize(group, arm) for arm in ARMS}
        for split, group in groups.items()
        if group
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--runs", type=Path, default=ARCHIVE / "runs.jsonl")
    parser.add_argument("--ratings", type=Path, default=ARCHIVE / "ratings.jsonl")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--blind", type=Path, help="生成匿名评分材料，已有文件不会被覆盖")
    modes.add_argument("--view", type=Path, help="另存包含各版完整话术与指标的汇总 JSON")
    args = parser.parse_args()
    cases = load_results(args.runs)
    if args.blind:
        write_blind(cases, args.blind)
        return
    summary = report(cases, read(args.ratings))
    if args.view:
        with args.view.open("x", encoding="utf-8") as file:
            json.dump({"summary": summary, "cases": cases}, file, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
