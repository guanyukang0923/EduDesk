"""用固定模拟记录走通匿名打分与复算，全部离线。"""

import csv
import json

import pytest

from backend.copy_eval import main, read_ratings, read_runs


def _save(path, records):
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in records), encoding="utf-8")


@pytest.fixture
def trial(tmp_path):
    data, sheet = tmp_path / "runs.jsonl", tmp_path / "ratings.csv"
    records = []
    for case in range(1, 5):
        for variant in ("A0", "A1"):
            error = case == 4 and variant == "A1"
            records.append(
                {
                    "case": case,
                    "question": f"问题{case}",
                    "variant": variant,
                    "status": "error" if error else "answered",
                    "expected_status": "answered",
                    "copy_text": "" if error else f"答复{case}\n分行",
                    "sources": [{"original": "模拟原文", "doc_version": "v1", "line": 20}],
                    "kb_version": "trial-v1",
                    "fallback": case == 1 and variant == "A1",
                    "elapsed_ms": case * 100,
                    "embedding_calls": int(not error),
                    "generation_calls": 1,
                    "embedding_tokens": None if error else 1,
                    "input_tokens": 5,
                    "output_tokens": None if error else 2,
                }
            )
    _save(data, records)
    assert main(["blind", str(data), str(sheet)]) == 0
    with sheet.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    return data, sheet, rows, records


def _fill(sheet, rows):
    with sheet.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(reversed(rows))


def test_blind_sheet_is_anonymous_repeatable_and_not_overwritten(trial, tmp_path):
    data, sheet, rows, _ = trial
    assert set(rows[0]) == {
        "review_id",
        "question",
        "copy_text",
        "evidence",
        "score",
        "correct",
        "supported",
        "edit_seconds",
        "note",
    }
    assert len({r["review_id"] for r in rows}) == 8
    assert all(r["evidence"] == "模拟原文" and not r["score"] for r in rows)
    another = tmp_path / "another.csv"
    main(["blind", str(data), str(another)])
    assert sheet.read_bytes() == another.read_bytes()
    with pytest.raises(SystemExit):
        main(["blind", str(data), str(sheet)])


def test_report_withholds_both_rates_until_fully_reviewed(trial, capsys):
    data, sheet, rows, _ = trial
    args = ["report", str(data)]
    main(args)
    raw = json.loads(capsys.readouterr().out)
    assert not raw["complete"] and raw["A0"]["unreviewed"] == 4
    assert raw["A0"]["reviewed"] == 0 and raw["A0"]["correct"] is None
    assert raw["A1"]["direct_rate"] is None and raw["A1"]["errors"] == 1
    assert raw["A1"]["elapsed_ms"] == {"median": 250, "p95": 400}
    assert raw["A1"]["embedding_tokens"] == {"known_sum": 3, "missing": 0}
    assert raw["A1"]["output_tokens"] == {"known_sum": 6, "missing": 1}

    # 第一题 A1 回退但文案仍可直接复制。第二题答错，第三题缺依据，第四题 A1 服务失败。
    for row in rows:
        number = row["question"][-1]
        row.update(score="3", correct=int(number != "2"), supported=int(number != "3"))
        if number == "1":
            row["edit_seconds"] = "0"
        if not row["copy_text"]:
            row["score"] = ""
    _fill(sheet, rows)
    main([*args, str(sheet)])
    partial = json.loads(capsys.readouterr().out)
    assert partial["A0"]["unreviewed"] == 0 and partial["A1"]["unreviewed"] == 1
    assert partial["A0"]["direct_rate"] is partial["A1"]["direct_rate"] is None

    next(row for row in rows if not row["copy_text"])["score"] = "0"
    _fill(sheet, rows)
    main([*args, str(sheet)])
    result = json.loads(capsys.readouterr().out)
    assert result["complete"]
    assert result["A0"]["direct_rate"] == 2 / 4
    assert result["A1"]["direct_rate"] == 1 / 4
    assert result["A1"]["status_match"] == 3 and result["A1"]["fallback"] == 1
    assert result["A1"]["edit_seconds"] == {"n": 1, "median": 0}


def test_old_sheet_cannot_be_reused_with_new_runs_or_another_seed(trial):
    data, sheet, _, records = trial
    for field, value in (
        ("kb_version", "v2"),
        ("copy_text", "新答复"),
        ("sources", [{"original": "模拟原文", "line": 21}]),
    ):
        _save(data, [records[0] | {field: value}, *records[1:]])
        with pytest.raises(ValueError):
            read_ratings(sheet, read_runs(data, 2026))
    _save(data, [row | {"question": "新问题"} for row in records])
    with pytest.raises(ValueError):
        read_ratings(sheet, read_runs(data, 2026))
    _save(data, records)
    with pytest.raises(ValueError):
        read_ratings(sheet, read_runs(data, 1))


def test_unpaired_or_repeated_runs_and_invalid_ratings_are_rejected(trial):
    data, sheet, rows, records = trial
    runs = read_runs(data, 2026)
    for broken in (
        records[1:],
        [r | {"case_count": 4} for r in records[:-2]],
        [r | {"case_count": 4, "case": r["case"] + 1} for r in records],
        [records[0] | {"kb_version": "different"}, *records[1:]],
        [*records, records[0]],
        [records[0] | {"question": "其他"}, *records[1:]],
    ):
        _save(data, broken)
        with pytest.raises(ValueError):
            read_runs(data, 2026)
    for change in (
        {"score": "4"},
        {"correct": "-1"},
        {"supported": "2"},
        {"edit_seconds": "NaN"},
        {"edit_seconds": "-1"},
        {"copy_text": "篡改"},
        {"review_id": rows[1]["review_id"]},
    ):
        _fill(sheet, [rows[0] | change, *rows[1:]])
        with pytest.raises(ValueError):
            read_ratings(sheet, runs)
    sheet.write_text("review_id,score,correct,correct\n", encoding="utf-8")
    with pytest.raises(ValueError, match="列名"):
        read_ratings(sheet, runs)
