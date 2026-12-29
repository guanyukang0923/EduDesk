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
        text = item.notice or "这里无法直接查询账号记录，目前还不知道实际结果。"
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
        if natural and item.notice:
            text = item.notice
        elif natural and item.reason == "missing_evidence" and item.gap == "limit":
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


type ClaimKey = tuple[str, tuple[str, ...]]


def _covered(short: list[ClaimKey], long: list[ClaimKey]) -> bool:
    """必须能在同一份回复中依次找到，禁止只按文本集合去重。"""
    cursor = iter(long)
    return all(key in cursor for key in short)


def _prefix(item: Decision, multiple: bool) -> str:
    if not multiple or item.notice or item.reason == "clarify" or item.gap == "limit":
        return ""
    if item.gap == "value":
        return "至于您问的具体数值，"
    return f"关于第 {item.target} 个问题，"


def _copy_a1(parts: list[Part]) -> str:
    """仅合并相邻、同文同源且一方完整覆盖另一方的答复。保留有序操作和独立提示。"""
    lines = []
    start = 0
    while start < len(parts):
        part = parts[start]
        if part.status != "answered":
            text = part._copy_prefix + part.text
            if text in lines:
                text = f"关于第 {part.target} 个问题，" + part.text
            lines.append(text)
            start += 1
            continue

        sequence = [(c.text, tuple(c.refs)) for c in part.claims]
        end = start + 1
        while end < len(parts) and parts[end].status == "answered":
            other = [(c.text, tuple(c.refs)) for c in parts[end].claims]
            if _covered(sequence, other):
                sequence = other
            elif not _covered(other, sequence):
                break
            end += 1
        if end > start + 1:
            _mark_shared(parts[start:end])
        lines.extend(text for text, _ in sequence)
        start = end
    return "\n".join(lines)


def _mark_shared(group: list[Part]) -> None:
    targets: dict[ClaimKey, list[int]] = {}
    for part in group:
        for claim in part.claims:
            ids = targets.setdefault((claim.text, tuple(claim.refs)), [])
            if part.target not in ids:
                ids.append(part.target)
    for part in group:
        published = []
        for claim in part.claims:
            ids = targets[claim.text, tuple(claim.refs)]
            if len(ids) > 1:
                claim = claim.model_copy(update={"shared_targets": ids.copy()})
            published.append(claim)
        part.claims = published


def render(request_id: str, version: str, items: list[Decision], diagnostics: Diagnostics) -> Reply:
    natural = diagnostics.variant != "A0"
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
        if natural:
            if part.status != "answered":
                part._copy_prefix = _prefix(item, len(parts) > 1)
            continue
        if part.status == "answered":
            for line in part.text.splitlines():
                lines[line] = None
        else:
            prefix = f"关于第 {part.target} 个问题，" if len(parts) > 1 else ""
            # 独立未知项不能因同句去重而丢失。
            if prefix + part.text in lines:
                prefix = f"关于第 {part.target} 个问题，"
            lines[prefix + part.text] = None

    copy_text = _copy_a1(parts) if natural else "\n".join(lines)
    status, reason = _summary(parts)
    return Reply(
        request_id=request_id,
        kb_version=version,
        status=status,
        reason_code=reason,
        parts=parts,
        sources=list(sources.values()),
        copy_text=copy_text,
        diagnostics=diagnostics,
    )


def _summary(parts: list[Part]) -> tuple[str, str]:
    statuses = {p.status for p in parts}
    if len(statuses) == 1:
        status = parts[0].status
    elif "answered" in statuses:
        status = "partial"
    else:
        status = "clarify" if "clarify" in statuses else "unknown"
    reasons = {p.reason_code for p in parts}
    return status, parts[0].reason_code if len(reasons) == 1 else "mixed"


def reject_targets(candidate: Reply, rejected: set[int]) -> Reply:
    """离线审核仅能撤回整个子问。复用已核准话术，重新归并共享结论与引用。"""
    result = candidate.model_copy(deep=True)
    if not rejected:
        return result
    for index, part in enumerate(result.parts):
        if part.target in rejected:
            decision = Decision(part.target, "review_rejected")
            result.parts[index] = _part(decision, natural=True)
            result.parts[index]._copy_prefix = _prefix(decision, len(result.parts) > 1)
        else:
            for claim in part.claims:
                claim.shared_targets.clear()
    kept = {ref for part in result.parts for claim in part.claims for ref in claim.refs}
    result.sources = [source for source in result.sources if source.id in kept]
    result.copy_text = _copy_a1(result.parts)
    result.status, result.reason_code = _summary(result.parts)
    return result
