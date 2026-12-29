"""A3 实验。先通过与 A2 相同的证据检查，再对改写做可确定的局部检查。"""

import re
from dataclasses import replace
from unicodedata import normalize

from ..schemas import Claim, Draft, EditIssue, FallbackDetail
from .evidence import Evidence
from .validation import Decision

# 不允许引入新数值或将单位换到另一个数上。不能证明同一行内的对象绑定。
_UNIT = r"(?:个?(?:自然日|工作日|月|周)|%|名|人|次|天|分钟|小时|元|秒|日|年|节|GB|MB)"
_QUANTITY = re.compile(
    rf"(?:[+-]?\d+(?:\.\d+)?|[零一二三四五六七八九十百千万两]+(?={_UNIT})){_UNIT}?"
)
_LABEL = re.compile(r"「[^」]+」|【[^】]+】|“[^”]+”")
_PROMISE = re.compile(r"永久|永远|保证|承诺|肯定|一定会|已为您|已帮您|无条件|绝对")
_INTERNAL = re.compile(r"(?<![a-zA-Z])E\d+|https?://|[\r\n]")


def check_wording(text: str, source: str) -> EditIssue | None:
    if _INTERNAL.search(text):
        return "unsupported_wording"
    if any(label not in source for label in _LABEL.findall(text)):
        return "label_changed"

    def quantities(value: str) -> set[str]:
        return set(_QUANTITY.findall(re.sub(r"\s+", "", normalize("NFKC", value))))

    if not quantities(text) <= quantities(source):
        return "number_changed"
    if any(term not in source for term in _PROMISE.findall(text)):
        return "unsupported_wording"
    return None


def _check_claim(text: str, sources: list[Evidence], guarded: dict[str, None]) -> EditIssue | None:
    # 允许同一任务的相邻步骤、表格和说明共同支撑一句话。跨任务推理仍拆开举证。
    if len(sources) > 1:
        tasks = {(s.section.doc_id, s.section.parent_id) for s in sources}
        if len(tasks) != 1 or len(sources) > 3 or any(s.id in guarded for s in sources):
            return "multi_reference"
    return check_wording(text, "。\n".join(s.text for s in sources))


def natural_wording(decision: Decision, draft: Draft, *, required: tuple[str, ...]) -> Decision:
    """仅对本子问选中的证据行精简。失败时放弃整项改写，避免混用两套话术。"""
    rows = {row.id: row for row in decision.rows}
    guarded = dict.fromkeys(required)
    for key, row in rows.items():
        if row.section.heading_path[-1].startswith(("限制", "例外", "适用范围")):
            guarded[key] = None
    claims = []
    issues = []
    for proposal in draft.claims:
        refs = list(dict.fromkeys(proposal.refs))
        ref = refs[0]
        issue = _check_claim(proposal.text, [rows[k] for k in refs], guarded)
        if issue:
            issues.append(
                FallbackDetail(
                    target=draft.target,
                    ref=ref,
                    reason=issue,
                    protected=any(k in guarded for k in refs),
                )
            )
        else:
            claims.append(
                Claim(
                    text=proposal.text,
                    refs=refs,
                    mode="original"
                    if len(refs) == 1 and proposal.text == rows[ref].text
                    else "draft",
                )
            )

    def original(ref: str) -> Claim:
        return Claim(text=rows[ref].text, refs=[ref], mode="original")

    if issues:
        return replace(
            decision,
            claims=tuple(original(k) for k in rows),
            issues=tuple(issues),
            fallback="unsupported_edit",
        )
    # 资格、限制、例外一律保留。若模型完全漏掉一节必要风险提示，追加该节。
    cited_sections = {rows[k].section.section_id for c in claims for k in c.refs}
    warnings = []
    for key, row in rows.items():
        heading = row.section.heading_path[-1]
        if (
            heading.startswith(("注意事项", "风险"))
            and row.section.section_id not in cited_sections
        ):
            warnings.append(key)
    claims = [original(k) for k in guarded] + [c for c in claims if c.refs[0] not in guarded]
    claims.extend(original(k) for k in warnings if k not in guarded)
    selected = dict.fromkeys(k for c in claims for k in c.refs)
    return replace(decision, rows=tuple(rows[k] for k in selected), claims=tuple(claims))
