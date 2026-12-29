"""基于已复核的两篇样稿做离线回归，改动只写入临时目录。"""

import csv
from pathlib import Path

import pytest

from backend.app.knowledge.facts import approve_facts, load_facts, validate_facts
from backend.app.knowledge.parser import parse_document
from backend.app.knowledge.schemas import Fact, KnowledgeError

KB = Path(__file__).resolve().parents[2] / "knowledge"


@pytest.fixture
def sections():
    return [
        section
        for name in ("transfer.md", "replay.md")
        for section in parse_document(KB / "articles" / name)
    ]


@pytest.fixture
def rows():
    with (KB / "facts.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(tmp_path, rows):
    path = tmp_path / "facts.csv"
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(Fact.model_fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_samples_keep_role_exception_and_point_to_the_original_lines(sections):
    facts = load_facts(KB / "facts.csv", sections)
    assert [f.fact_id for f in facts] == [f"F{i:02}" for i in range(1, 9)]
    by_id = {s.section_id: s for s in sections}
    role, exception = facts[-2:]
    assert role.value == "该身份不授予" and exception.value == "允许"
    assert role.condition != exception.condition
    assert "不包含下载权限" in by_id[role.section_id].lines[role.body_line - 1]
    assert "仍然有效" in by_id[exception.section_id].lines[exception.body_line - 1]


def test_change_to_exception_invalidates_even_unchanged_rule_on_first_line(tmp_path, rows):
    article = (KB / "articles/replay.md").read_text(encoding="utf-8")
    edited = tmp_path / "replay.md"
    edited.write_text(article.replace("仍然有效", "仍在有效期内"), encoding="utf-8")
    changed = parse_document(edited)
    path = write_rows(tmp_path, [rows[-2]])
    with pytest.raises(KnowledgeError, match="F07.*RP-03.*摘要"):
        load_facts(path, changed)


def test_missing_is_optional_but_empty_or_malformed_tables_are_errors(tmp_path, sections):
    path = tmp_path / "facts.csv"
    assert load_facts(path, sections) == []
    header = ",".join(Fact.model_fields).encode() + b"\n"
    for invalid in (
        b"",
        b"\xff",
        header,
        header + b"F01,TR-02\n",
        header.replace(b"value", b"scope"),
    ):
        path.write_bytes(invalid)
        with pytest.raises(KnowledgeError):
            load_facts(path, sections)


@pytest.mark.parametrize(
    "change",
    [
        {"doc_version": "v0"},
        {"source_hash": "0" * 64},
        {"source_hash": ""},
        {"section_id": "TR-99"},
        {"body_line": "0"},
        {"body_line": "1.0"},
        {"body_line": "2"},
        {"condition": " "},
    ],
)
def test_invalid_fact_reports_id_and_never_repairs_itself(tmp_path, sections, rows, change):
    rows[0].update(change)
    path = write_rows(tmp_path, rows)
    before = path.read_bytes()
    with pytest.raises(KnowledgeError, match="F01"):
        load_facts(path, sections)
    assert path.read_bytes() == before


@pytest.mark.parametrize(
    ("index", "change", "reason"),
    [
        (0, {}, "编号重复"),
        (0, {"fact_id": "F99"}, "同条件重复"),
        (1, {"fact_id": "F99", "relation": "授予角色", "value": "主讲教师"}, "冲突"),
        (6, {"fact_id": "F99", "value": "允许"}, "冲突"),
    ],
)
def test_reject_duplicate_ids_rules_and_conflicting_values(
    tmp_path, sections, rows, index, change, reason
):
    path = write_rows(tmp_path, [*rows, {**rows[index], **change}])
    with pytest.raises(KnowledgeError, match=reason):
        load_facts(path, sections)


def test_separate_editions_do_not_conflict_but_same_edition_does(sections):
    rule = load_facts(KB / "facts.csv", sections)[-2]
    original = next(s for s in sections if s.section_id == rule.section_id)
    other = original.model_copy(update={"section_id": "OTHER-01", "edition": "其他版"})
    allowed = rule.model_copy(
        update={"fact_id": "F99", "section_id": other.section_id, "value": "允许"}
    )
    validate_facts([rule, allowed], [original, other])
    with pytest.raises(KnowledgeError, match="F99.*F07.*冲突"):
        validate_facts(
            [rule, allowed], [original, other.model_copy(update={"edition": original.edition})]
        )


def test_review_only_refreshes_selected_sections_and_keeps_build_blocked(tmp_path, sections, rows):
    path = write_rows(tmp_path, rows)
    updated = [
        s.model_copy(update={"doc_version": "v2", "source_hash": "a" * 64})
        if s.doc_id == "RP"
        else s
        for s in sections
    ]
    approve_facts(path, updated, {"RP-03"})
    with path.open(encoding="utf-8", newline="") as stream:
        changed = list(csv.DictReader(stream))
    assert changed[:5] == rows[:5]
    assert changed[5:] == [{**r, "doc_version": "v2", "source_hash": "a" * 64} for r in rows[5:]]
    with pytest.raises(KnowledgeError, match="F04.*RP-02"):
        load_facts(path, updated)
    approve_facts(path, updated, {"RP-02"})
    assert len(load_facts(path, updated)) == 8


@pytest.mark.parametrize("selection", [set(), {"RP-03", "UNKNOWN"}, {"RP-01"}])
def test_invalid_review_selection_never_changes_original(tmp_path, sections, rows, selection):
    rows[-1]["source_hash"] = ""
    path = write_rows(tmp_path, rows)
    before = path.read_bytes()
    with pytest.raises(KnowledgeError):
        approve_facts(path, sections, selection)
    assert path.read_bytes() == before


def test_review_write_failure_preserves_original_and_removes_temporary_file(
    tmp_path, sections, rows, monkeypatch
):
    rows[-1]["source_hash"] = ""
    path = write_rows(tmp_path, rows)
    before = path.read_bytes()

    def fail_replace(self, target):
        raise OSError("simulated write failure")

    monkeypatch.setattr(Path, "replace", fail_replace)
    with pytest.raises(KnowledgeError):
        approve_facts(path, sections, {"RP-03"})
    assert path.read_bytes() == before
    assert list(tmp_path.iterdir()) == [path]


def test_review_aborts_if_editor_saved_another_change(tmp_path, sections, rows, monkeypatch):
    rows[-1]["source_hash"] = ""
    path = write_rows(tmp_path, rows)
    editor_version = path.read_bytes().replace(b"F01", b"F99")
    original_read = Path.read_bytes

    def edit_after_read(self):
        data = original_read(self)
        if self == path and data != editor_version:
            path.write_bytes(editor_version)
        return data

    monkeypatch.setattr(Path, "read_bytes", edit_after_read)
    with pytest.raises(KnowledgeError, match="已变化"):
        approve_facts(path, sections, {"RP-03"})
    assert original_read(path) == editor_version
    assert list(tmp_path.iterdir()) == [path]
