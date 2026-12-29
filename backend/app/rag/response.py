"""仅发布通过核验的结论和固定话术。"""

from ..schemas import Claim, Diagnostics, Part, Reply, Source
from .validation import Decision

CLARIFY = {
    "device": "请问您使用的是什么设备和操作系统？",
    "role": "请问您要了解的是哪种角色的权限？",
    "operation": "请问您在哪个页面、进行了哪一步操作？",
    "symptom": "请问是您听不见对方，还是对方听不见您？",
}
UNKNOWN = {
    "account_required": "目前不知道实际情况，知识库无法查询具体账号或业务记录。",
    "conflict": "现有资料对这一点的说明有冲突，目前还不知道确切答案，需要进一步核实。",
}


def _part(item: Decision, *, natural: bool) -> Part:
    args = dict(target=item.target, reason_code=item.reason)
    if natural and item.reason == "account_required":
        text = "这里无法直接查询账号记录，目前还不知道实际结果。"
        if item.claims:
            text += "\n" + "\n".join(c.text for c in item.claims)
        return Part(
            **args,
            status="unknown",
            text=text,
            claims=list(item.claims),
            refs=[r.id for r in item.rows],
        )
    if item.reason == "clarify":
        text = CLARIFY.get(item.gap, "请补充一下具体的使用场景和操作条件，以便确认适用的规则。")
        return Part(**args, status="clarify", text=text)
    if item.reason != "ok" or not item.rows:
        text = UNKNOWN.get(item.reason, "目前还不知道确切答案，需要进一步核实。")
        if natural and item.reason == "missing_evidence" and item.gap == "limit":
            text = "具体上限目前还不知道，需要进一步核实。"
        return Part(**args, status="unknown", text=text)
    claims = list(item.claims)
    if not claims:
        if item.template:
            claims = [Claim(text=item.template, refs=[r.id for r in item.rows], mode="policy")]
        else:
            claims = [Claim(text=r.text, refs=[r.id], mode="original") for r in item.rows]
    return Part(
        **args,
        status="answered",
        text=item.template if item.template and not natural else "\n".join(c.text for c in claims),
        refs=list(dict.fromkeys(ref for c in claims for ref in c.refs)),
        claims=claims,
    )


def render(request_id: str, version: str, items: list[Decision], diagnostics: Diagnostics) -> Reply:
    natural = diagnostics.variant == "A1"
    parts = [_part(item, natural=natural) for item in items]
    sources = {}
    lines = {}
    for item, part in zip(items, parts, strict=True):
        for row in item.rows:
            if row.id not in part.refs:
                continue
            section = row.section
            sources[row.id] = Source(
                id=row.id,
                doc_id=section.doc_id,
                doc_version=section.doc_version,
                section_id=section.section_id,
                heading_path=list(section.heading_path),
                line=row.line,
                original=row.raw,
            )
        if part.status == "answered":
            for line in part.text.splitlines():
                lines[line] = None
        else:
            prefix = f"关于第 {part.target} 个问题，" if len(parts) > 1 else ""
            if natural and len(parts) > 1 and item.gap in {"limit", "value"}:
                prefix = "" if item.gap == "limit" else "至于您问的具体数值，"
            # 独立未知项不能因同句去重而丢失。
            if prefix + part.text in lines:
                prefix = f"关于第 {part.target} 个问题，"
            lines[prefix + part.text] = None

    statuses = {p.status for p in parts}
    if len(statuses) == 1:
        status = parts[0].status
    elif "answered" in statuses:
        status = "partial"
    else:
        status = "clarify" if "clarify" in statuses else "unknown"
    reasons = {p.reason_code for p in parts}
    return Reply(
        request_id=request_id,
        kb_version=version,
        status=status,
        reason_code=parts[0].reason_code if len(reasons) == 1 else "mixed",
        parts=parts,
        sources=list(sources.values()),
        copy_text="\n".join(lines),
        diagnostics=diagnostics,
    )
