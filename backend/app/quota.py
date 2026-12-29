"""公开演示请求总量。仅保存计数，不依赖诊断记录或上游返回的用量。"""

import logging
import os
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import Self

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DemoQuota:
    path: Path
    limit: int

    @classmethod
    def from_env(cls, directory: Path) -> Self:
        try:
            limit = int(os.environ.get("EDUDESK_MAX_ASKS", "100"))
            if not 0 <= limit < 2**63:
                raise ValueError
        except ValueError:
            logger.warning("EDUDESK_MAX_ASKS 无效，公开演示已暂停提问")
            limit = 0
        return cls(directory / "demo-quota.sqlite3", limit)

    def initialize(self) -> None:
        """启动前验证持久目录和 SQLite 写权限，不消耗提问名额。"""
        self._access(reserve=False)

    def reserve(self) -> bool:
        """先提交名额，再调用问答链路。失败、超时或断开均不返还。"""
        return self._access(reserve=True)

    def _access(self, *, reserve: bool) -> bool:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path, timeout=2)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(
                "CREATE TABLE IF NOT EXISTS quota (id INTEGER PRIMARY KEY CHECK (id=1), "
                "used INTEGER NOT NULL CHECK (used>=0))"
            )
            db.execute("INSERT OR IGNORE INTO quota VALUES (1, 0)")
            if not reserve:
                return True
            result = db.execute("UPDATE quota SET used=used+1 WHERE used < ?", (self.limit,))
            return result.rowcount == 1
