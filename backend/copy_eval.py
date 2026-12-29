"""离线对照 A0 / A1。只将 blind 输出的 CSV 交给评审，保留原 JSONL 供 report 汇总。

score 填 0（不可用）、1（大改）、2（小改）、3（直接复制）。correct 和 supported
分别核对是否正确、全部业务断言是否有据，填 1 或 0。无业务断言时确认未杜撰即可。
失败或空白回复打 0 分。edit_seconds 可填实际编辑秒数，未计时留空。note 可选。
"""

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path
from statistics import median
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, NonNegativeInt, ValidationError


class Source(BaseModel):
    original: str


class Run(BaseModel):
    model_config = ConfigDict(strict=True)

    case: int = Field(ge=1)
    case_count: int | None = Field(default=None, ge=1)
    kb_version: str = Field(min_length=1)
    question: str = Field(min_length=1)
    variant: Literal["A0", "A1"]
    status: str
    expected_status: str
    copy_text: str
    sources: list[Source] = Field(default_factory=list)
    fallback: bool
    elapsed_ms: NonNegativeInt
    embedding_tokens: NonNegativeInt | None
    input_tokens: NonNegativeInt | None
    output_tokens: NonNegativeInt | None
    embedding_calls: NonNegativeInt
    generation_calls: NonNegativeInt


class Rating(BaseModel):
    score: int | None = Field(ge=0, le=3)
    correct: int | None = Field(ge=0, le=1)
    supported: int | None = Field(ge=0, le=1)
    edit_seconds: float | None = Field(ge=0, allow_inf_nan=False)

    @property
    def complete(self) -> bool:
        return None not in (self.score, self.correct, self.supported)


def read_runs(path: Path, seed: int) -> dict[str, Run]:
    data = path.read_bytes()
    runs = {}
    for n, line in enumerate(data.decode("utf-8-sig").splitlines(), 1):
        try:
            run = Run.model_validate_json(line)
        except ValidationError:
            raise ValueError(f"JSONL 第 {n} 行格式错误") from None
        if (run.case, run.variant) in runs:
            raise ValueError(f"JSONL 第 {n} 行题号与版本重复")
        runs[run.case, run.variant] = run
    if not runs:
        raise ValueError("没有评测记录")
    if len({r.kb_version for r in runs.values()}) != 1:
        raise ValueError("对照记录混用多个知识版本")
    counts = {r.case_count for r in runs.values()}
    if len(counts) != 1 or (None not in counts and len(runs) != 2 * counts.pop()):
        raise ValueError("题量与预定评测范围不一致")
    for run in runs.values():
        if run.case_count is not None and run.case > run.case_count:
            raise ValueError("题号超出预定评测范围")
        other = runs.get((run.case, "A1" if run.variant == "A0" else "A0"))
        if not other or (run.question, run.expected_status) != (
            other.question,
            other.expected_status,
        ):
            raise ValueError(f"第 {run.case} 题版本不齐或问题、预期状态不一致")

    # 标签绑定整个输入文件（含额外字段、来源定位、知识版本）及种子。重跑不可复用旧表。
    tag = hashlib.sha256(f"{seed}:".encode() + data).hexdigest()[:16]
    rows = list(runs.values())
    random.Random(seed).shuffle(rows)
    return {f"R{i:03d}-{tag}": run for i, run in enumerate(rows, 1)}


def _visible(run: Run) -> dict[str, str]:
    fields = {
        "question": run.question,
        "copy_text": run.copy_text,
        "evidence": "\n".join(s.original for s in run.sources),
    }
    # 防止电子表格将输入当作公式执行。
    return {
        k: "'" + v if v.lstrip().startswith(("=", "+", "-", "@")) else v for k, v in fields.items()
    }


def blind(runs: dict[str, Run], path: Path) -> None:
    fields = ["review_id", "question", "copy_text", "evidence", *Rating.model_fields, "note"]
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for key, run in runs.items():
            writer.writerow({"review_id": key, **_visible(run)})


def read_ratings(path: Path, runs: dict[str, Run]) -> dict[str, Rating]:
    ratings = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        required = {
            "review_id",
            "question",
            "copy_text",
            "evidence",
            "score",
            "correct",
            "supported",
        }
        if len(set(fields)) != len(fields) or not required.issubset(fields):
            raise ValueError("CSV 列名重复或缺失")
        for n, row in enumerate(reader, 2):
            if None in row:
                raise ValueError(f"CSV 第 {n} 行存在多余列")
            key = row.get("review_id")
            if key not in runs or key in ratings:
                raise ValueError(f"CSV 第 {n} 行编号重复或输入文件、种子已变")
            if any(row.get(k) != v for k, v in _visible(runs[key]).items()):
                raise ValueError(f"CSV 第 {n} 行问题、回复或依据与原记录不一致")
            try:
                ratings[key] = Rating.model_validate(
                    {k: (row.get(k) or "").strip() or None for k in Rating.model_fields}
                )
            except ValidationError:
                raise ValueError(f"CSV 第 {n} 行评分或编辑时间无效") from None
    return ratings


def _tokens(rows: list[Run], field: str, calls: str) -> dict:
    used = [getattr(r, field) for r in rows if getattr(r, calls)]
    known = [v for v in used if v is not None]
    return {
        "known_sum": sum(known) if known or not used else None,
        "missing": len(used) - len(known),
    }


def report(runs: dict[str, Run], ratings: dict[str, Rating]) -> dict:
    scored = {k: v for k, v in ratings.items() if v.complete}
    complete = runs.keys() == scored.keys()
    result = {"complete": complete}
    for variant in ("A0", "A1"):
        group = {k: r for k, r in runs.items() if r.variant == variant}
        rows = list(group.values())
        reviews = {k: scored[k] for k in group if k in scored}
        seconds = [v.edit_seconds for v in reviews.values() if v.edit_seconds is not None]
        elapsed = sorted(r.elapsed_ms for r in rows)
        direct = sum(
            grade.score == 3
            and grade.correct == 1
            and grade.supported == 1
            and group[k].status != "error"
            and bool(group[k].copy_text.strip())
            for k, grade in reviews.items()
        )
        result[variant] = {
            "n": len(rows),
            "reviewed": len(reviews),
            "unreviewed": len(rows) - len(reviews),
            "direct": direct if complete else None,
            "direct_rate": direct / len(rows) if complete else None,
            "correct": sum(v.correct for v in reviews.values()) if reviews else None,
            "supported": sum(v.supported for v in reviews.values()) if reviews else None,
            "edit_seconds": {"n": len(seconds), "median": median(seconds) if seconds else None},
            "fallback": sum(r.fallback for r in rows),
            "errors": sum(r.status == "error" for r in rows),
            "status_match": sum(r.status == r.expected_status for r in rows),
            "elapsed_ms": {
                "median": median(elapsed),
                "p95": elapsed[math.ceil(0.95 * len(rows)) - 1],
            },
            "embedding_calls": sum(r.embedding_calls for r in rows),
            "generation_calls": sum(r.generation_calls for r in rows),
            "embedding_tokens": _tokens(rows, "embedding_tokens", "embedding_calls"),
            "input_tokens": _tokens(rows, "input_tokens", "generation_calls"),
            "output_tokens": _tokens(rows, "output_tokens", "generation_calls"),
        }
    return result


def main(argv: list[str] | None = None) -> int:
    cli = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    cli.add_argument("action", choices=("blind", "report"))
    cli.add_argument("runs", type=Path, help="每题每版本一行的模拟问答 JSONL")
    cli.add_argument("ratings", type=Path, nargs="?", help="盲评 CSV。report 未传时仅统计运行数据")
    cli.add_argument("--seed", type=int, default=2026, help="两个命令须使用相同种子")
    args = cli.parse_args(argv)
    if args.action == "blind" and not args.ratings:
        cli.error("blind 需要指定新 CSV 路径")
    try:
        runs = read_runs(args.runs, args.seed)
        if args.action == "blind":
            blind(runs, args.ratings)
        else:
            ratings = read_ratings(args.ratings, runs) if args.ratings else {}
            print(json.dumps(report(runs, ratings), ensure_ascii=False, indent=2))
    except (OSError, ValueError, csv.Error) as error:
        cli.error(str(error))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
