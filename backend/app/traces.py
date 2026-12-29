"""每次请求独占一个 Trace。只接收诊断元数据，结束时一次写入 SQLite。"""

import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

type JsonValue = (
    str | int | float | bool | None | list[JsonValue] | tuple[JsonValue, ...] | dict[str, JsonValue]
)

_SCHEMA = """
PRAGMA foreign_keys = ON;
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS requests (
    request_id TEXT PRIMARY KEY NOT NULL,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    kb_version TEXT,
    model TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    prompt_version TEXT NOT NULL,
    status TEXT NOT NULL,
    reason_code TEXT NOT NULL,
    elapsed_ms INTEGER NOT NULL CHECK (elapsed_ms >= 0)
);
CREATE TABLE IF NOT EXISTS stages (
    request_id TEXT NOT NULL REFERENCES requests(request_id),
    seq INTEGER NOT NULL,
    name TEXT NOT NULL,
    elapsed_ms INTEGER NOT NULL CHECK (elapsed_ms >= 0),
    details_json TEXT NOT NULL,
    PRIMARY KEY (request_id, seq)
);
"""

# 二次防护。调用方只传编号、排名、用量和错误类别，不能传客户文本或上游响应。
_PRIVATE_FIELDS = (
    "_api_key",
    "_authorization",
    "_headers",
    "_password",
    "_secret",
    "_token",
    "_question",
    "_query",
    "_answer",
    "_text",
    "_content",
    "_prompt",
    "_messages",
    "_reasoning",
    "_exception",
    "_message",
    "_response",
    "_body",
)


def _metadata(value: JsonValue) -> JsonValue:
    if isinstance(value, dict):
        return {
            key: _metadata(item)
            for key, item in value.items()
            if not ("_" + key.casefold().replace("-", "_")).endswith(_PRIVATE_FIELDS)
        }
    if isinstance(value, list | tuple):
        return [_metadata(item) for item in value]
    return value


@dataclass(slots=True)
class Trace:
    kb_version: str | None
    model: str
    embedding_model: str
    prompt_version: str
    request_id: str = field(init=False, default_factory=lambda: uuid4().hex)
    _stages: list[tuple[str, int, str]] = field(init=False, default_factory=list, repr=False)

    def stage(self, name: str, elapsed_ms: int, **details: JsonValue) -> None:
        """立即固定该阶段数据，后续改动同一份候选列表不会改变历史记录。"""
        payload = json.dumps(_metadata(details), ensure_ascii=False, allow_nan=False)
        self._stages.append((name, elapsed_ms, payload))

    def save(self, path: Path, status: str, reason_code: str, elapsed_ms: int) -> None:
        """每次保存独立连接，按请求原子提交。重复请求编号不会覆盖历史。"""
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=5)) as db, db:
            db.executescript(_SCHEMA)
            db.execute(
                """INSERT INTO requests (
                    request_id, kb_version, model, embedding_model, prompt_version,
                    status, reason_code, elapsed_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    self.request_id,
                    self.kb_version,
                    self.model,
                    self.embedding_model,
                    self.prompt_version,
                    status,
                    reason_code,
                    elapsed_ms,
                ),
            )
            db.executemany(
                """INSERT INTO stages (request_id, seq, name, elapsed_ms, details_json)
                   VALUES (?, ?, ?, ?, ?)""",
                ((self.request_id, i, *row) for i, row in enumerate(self._stages, 1)),
            )
