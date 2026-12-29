"""事实表可选。普通加载只核对原文，显式复核才写入版本与章节摘要。"""

import csv
import io
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

from pydantic import ValidationError

from .schemas import Fact, KnowledgeError, Section


def _read_rows(raw: bytes) -> list[dict[str, str]]:
    try:
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(Fact.model_fields) or set(fields) != set(Fact.model_fields):
            raise KnowledgeError("事实表为空或表头不符，应包含 " + ", ".join(Fact.model_fields))
        rows = []
        for row in reader:
            if None in row or None in row.values():
                raise KnowledgeError(f"事实表第 {reader.line_num} 行列数不符")
            rows.append(row)
    except (UnicodeError, csv.Error) as exc:
        raise KnowledgeError("事实表必须是有效的 UTF-8 CSV") from exc
    if not rows:
        raise KnowledgeError("事实表为空。无需标注时应移除该文件")
    return rows


def _parse(row: dict[str, str], number: int) -> Fact:
    label = f"事实表第 {number} 行 {row['fact_id']} / {row['section_id']}"
    if not re.fullmatch(r"[1-9][0-9]*", row["body_line"]):
        raise KnowledgeError(f"{label} 的 body_line 应为从 1 开始的正文行号")
    try:
        return Fact.model_validate(row)
    except ValidationError as exc:
        fields = ", ".join(str(e["loc"][0]) for e in exc.errors(include_input=False))
        raise KnowledgeError(f"{label} 字段无效：{fields}") from None


def _check(facts: list[Fact], sections: list[Section], *, reviewed: set[str] | None = None) -> None:
    by_id = {s.section_id: s for s in sections}
    if len(by_id) != len(sections):
        raise KnowledgeError("原文章节编号重复，无法定位事实")
    seen = set()
    rules: dict[tuple[str, ...], Fact] = {}
    for fact in facts:
        label = f"{fact.fact_id} / {fact.section_id}"
        if fact.fact_id in seen:
            raise KnowledgeError(f"{label} 事实编号重复")
        seen.add(fact.fact_id)
        for field, value in fact:
            if isinstance(value, str) and (value.strip() != value or len(value.splitlines()) != 1):
                raise KnowledgeError(f"{label} 的 {field} 含首尾空白或换行")
        section = by_id.get(fact.section_id)
        if not section:
            raise KnowledgeError(f"{label} 所指章节不存在")
        if (
            section.image_only
            or fact.body_line > len(section.lines)
            or fact.body_line > len(section.source_lines)
            or re.fullmatch(r"\s*!\[.*\]\(.*\)\s*", section.lines[fact.body_line - 1])
        ):
            raise KnowledgeError(f"{label} 无法定位正文第 {fact.body_line} 行")
        # 允许分批复核。构建和快照重载时，所有章节都必须通过校验。
        if reviewed is None or fact.section_id in reviewed:
            if fact.doc_version != section.doc_version:
                raise KnowledgeError(f"{label} 版本不符，请复核")
            if fact.source_hash != section.source_hash:
                raise KnowledgeError(f"{label} 原文摘要不符，请复核")

        key = (
            section.product,
            section.edition,
            fact.scope,
            fact.subject,
            "授予角色" if fact.relation == "仅授予角色" else fact.relation,
            fact.object,
            fact.condition,
        )
        if previous := rules.get(key):
            issue = "重复" if previous.value == fact.value else "冲突"
            raise KnowledgeError(
                f"{label} 与 {previous.fact_id} / {previous.section_id} 同条件{issue}"
            )
        rules[key] = fact


def validate_facts(facts: list[Fact], sections: list[Section]) -> None:
    """在快照加载时复用与原始 CSV 一致的校验。无标注的快照传入空列表。"""
    _check(facts, sections)


def load_facts(path: Path, sections: list[Section]) -> list[Fact]:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        if path.is_symlink():
            raise KnowledgeError("事实表链接失效") from None
        return []
    except OSError as exc:
        raise KnowledgeError("无法读取事实表") from exc
    facts = [_parse(row, i) for i, row in enumerate(_read_rows(raw), 2)]
    validate_facts(facts, sections)
    return facts


def approve_facts(path: Path, sections: list[Section], section_ids: set[str]) -> None:
    """只刷新指定章节。拒绝未知编号、结构错误、并发编辑和不完整写入。"""
    if not section_ids:
        raise KnowledgeError("请显式指定已复核的章节编号")
    if path.is_symlink():
        raise KnowledgeError("复核需直接指定事实表文件")
    try:
        original = path.read_bytes()
        rows = _read_rows(original)
        selected = {s.section_id: s for s in sections if s.section_id in section_ids}
        missing = section_ids - (selected.keys() & {r["section_id"] for r in rows})
        if missing:
            raise KnowledgeError("找不到章节或对应事实：" + ", ".join(sorted(missing)))
        for row in rows:
            if section := selected.get(row["section_id"]):
                row.update(doc_version=section.doc_version, source_hash=section.source_hash)
        facts = [_parse(row, i) for i, row in enumerate(rows, 2)]
        _check(facts, sections, reviewed=section_ids)

        with NamedTemporaryFile(
            mode="w", encoding="utf-8", newline="", dir=path.parent, delete_on_close=False
        ) as temp:
            writer = csv.DictWriter(temp, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
            temp.close()
            if path.read_bytes() != original:
                raise KnowledgeError("复核期间事实表已变化，请重新检查")
            staged = Path(temp.name)
            staged.chmod(path.stat().st_mode & 0o777)
            staged.replace(path)
    except OSError as exc:
        raise KnowledgeError("无法读取或写入事实表") from exc
