"""最终输出只有三种来源，原文、已核事实模板、固定的澄清或核实话术。"""

from ..schemas import Diagnostics, Part, Reply, Source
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


def _part(item: Decision) -> Part:
    args = dict(target=item.target, reason_code=item.reason)
    if item.reason == "clarify":
        text = CLARIFY.get(item.gap, "请补充一下具体的使用场景和操作条件，以便确认适用的规则。")
        return Part(**args, status="clarify", text=text)
    if item.reason != "ok" or not item.rows:
        text = UNKNOWN.get(item.reason, "目前还不知道确切答案，需要进一步核实。")
        return Part(**args, status="unknown", text=text)
    return Part(
        **args,
        status="answered",
        text=item.template or "\n".join(row.text for row in item.rows),
        refs=[row.id for row in item.rows],
    )


def render(request_id: str, version: str, items: list[Decision], diagnostics: Diagnostics) -> Reply:
    parts = [_part(item) for item in items]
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
