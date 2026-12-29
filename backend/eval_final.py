"""离线复算最终交付的冻结题集。读取模拟手册原文，无需 .env 和向量索引。"""

import json
from pathlib import Path

from .app.config import KNOWLEDGE_SOURCE
from .app.knowledge.parser import parse_document
from .app.schemas import Reply
from .check_probe import CASES_SHA256
from .eval_full import EMBEDDING, MODEL, VERSION
from .eval_report import ARCHIVE, expand, load_results, read, score_cases, summarize
from .pilot_a3 import check_sources

FINAL = ARCHIVE.parents[1] / "final"


def add_round(cases, rows, ratings, *, name: str, prompt: str, lines: dict) -> None:
    # 仅在同一题的可见回复和证据映射都相同时复用评分。校验逻辑与前期基线共用。
    batch = []
    for case, row in zip(cases, rows, strict=True):
        if (
            row["id"] != case["id"]
            or row["cases_sha256"] != CASES_SHA256
            or row["kb_version"] != VERSION
            or row["model"] != MODEL
            or row["embedding_model"] != EMBEDDING
            or row["prompt_version"] != prompt
            or row["A4"]["diagnostics"]["variant"] != "A4"
        ):
            raise ValueError(f"{name} 题序、模型、知识库或提示版本不匹配")
        reply = Reply(request_id="archive", kb_version=VERSION, **row["A4"])
        check_sources(reply, lines)
        batch.append({**case, "variants": {name: expand(row, "A4")}})
    score_cases(batch, ratings)
    for case, scored in zip(cases, batch, strict=True):
        case["variants"].update(scored["variants"])


def load_comparison(directory: Path = FINAL) -> list[dict]:
    cases = load_results(ARCHIVE / "runs.jsonl")
    score_cases(cases, read(ARCHIVE / "ratings.jsonl"))
    lines = {
        (section.doc_id, n): text
        for path in (KNOWLEDGE_SOURCE / "articles").glob("*.md")
        for section in parse_document(path)
        for n, text in zip(section.source_lines, section.lines, strict=True)
    }
    for row in read(ARCHIVE / "runs.jsonl"):
        for arm in ("A2", "A3"):
            check_sources(Reply(request_id="archive", kb_version=VERSION, **row[arm]), lines)
    for name, runs, ratings, prompt in (
        ("A4_first", "first.jsonl", "first-ratings.jsonl", "answer_v5"),
        ("A4", "runs.jsonl", "ratings.jsonl", "answer_v5_1"),
    ):
        add_round(
            cases,
            read(directory / runs),
            read(directory / ratings),
            name=name,
            prompt=prompt,
            lines=lines,
        )
    return cases


def compare() -> dict:
    cases = load_comparison()
    return {arm: summarize(cases, arm) for arm in ("A2", "A3", "A4_first", "A4")}


if __name__ == "__main__":
    print(json.dumps(compare(), indent=2, ensure_ascii=False))
