"""普通手册中可识别的身份授予前提。只用于发现缺口，不能单独授予回答资格。"""

import re
from dataclasses import dataclass

from ..knowledge.chunking import tokenize
from ..knowledge.store import Snapshot
from .evidence import Evidence

_ACTION = re.compile(
    r"(?:能不能|能否|可不可以|可以|有权|能)(?:直接|继续|自行)?([\u4e00-\u9fff]{2,})"
)
_ROLE = re.compile(r"(?:授予|获得|分配|担任|成为)([^。，；]{2,32}?)(?:身份|角色|[。，；]|$)")


@dataclass(frozen=True)
class RoleLink:
    anchor: str
    role: str
    action: str

    def covered(self, rows: tuple[Evidence, ...]) -> bool:
        # 一段授予身份的原文和一段角色操作规则可相互补足。单有入口或其他角色不行。
        return any(row.id == self.anchor for row in rows) and any(
            self.role in row.text and self.action in row.text for row in rows
        )


def role_link(snapshot: Snapshot, question: str, rows: tuple[Evidence, ...]) -> RoleLink | None:
    """只识别明确的动作问法与选中的授予语句。拒绝把问题中任意人名变成检索词。"""
    action = _ACTION.search(question)
    if not action:
        return None
    terms = snapshot.manifest.terms
    tokens = tokenize(action[1], terms)
    if not tokens or len(tokens[0]) < 2:
        return None
    for row in rows:
        grant = _ROLE.search(row.text)
        if grant:
            role = grant[1].split("的")[-1]
            if re.fullmatch(r"[\u4e00-\u9fff]{2,10}", role):
                return RoleLink(row.id, role, tokens[0])
    return None
