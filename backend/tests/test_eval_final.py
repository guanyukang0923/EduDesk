"""公开归档须能在未建库、无凭据的环境中复算。"""

import json

import pytest

from backend.eval_final import FINAL, compare, load_comparison, read


def test_archived_summary():
    assert compare() == json.loads((FINAL / "summary.json").read_text("utf-8"))


@pytest.mark.parametrize("field", ["prompt", "source", "rating", "order"])
def test_reject_modified_archive(tmp_path, field):
    for filename in ("first.jsonl", "first-ratings.jsonl", "runs.jsonl", "ratings.jsonl"):
        (tmp_path / filename).write_bytes((FINAL / filename).read_bytes())
    target = tmp_path / ("ratings.jsonl" if field == "rating" else "runs.jsonl")
    rows = read(target)
    if field == "prompt":
        rows[0]["prompt_version"] = "unknown"
    elif field == "source":
        next(s for r in rows for s in r["A4"]["sources"])["original"] = "改写的引文"
    elif field == "rating":
        rows[0]["key"] = "unmatched"
    else:
        rows.reverse()
    target.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    with pytest.raises(ValueError):
        load_comparison(tmp_path)
