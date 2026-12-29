"""追踪只写 pytest 临时目录，不依赖应用启动或真实模型。"""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing

import pytest

from backend.app.traces import Trace


def test_request_and_ordered_stages_can_be_queried_by_id(tmp_path):
    path = tmp_path / "runtime" / "traces.sqlite3"
    trace = Trace("kb-1", "chat", "embedding", "v1")
    candidates = [{"id": "RP-03", "score": 0.81}]
    trace.stage("retrieve", 10, candidates=candidates)
    candidates.clear()
    trace.stage("generate", 23, input_tokens=210, output_tokens=None)
    trace.stage("retrieve", 5, candidates=[])
    trace.save(path, "partial", "missing_evidence", 42)

    with closing(sqlite3.connect(path)) as db:
        request = db.execute(
            """SELECT kb_version, model, embedding_model, prompt_version, status,
                      reason_code, elapsed_ms FROM requests WHERE request_id = ?""",
            (trace.request_id,),
        ).fetchone()
        stages = db.execute(
            """SELECT name, elapsed_ms, details_json FROM stages
               WHERE request_id = ? ORDER BY seq""",
            (trace.request_id,),
        ).fetchall()
    assert request == ("kb-1", "chat", "embedding", "v1", "partial", "missing_evidence", 42)
    assert [(name, ms, json.loads(data)) for name, ms, data in stages] == [
        ("retrieve", 10, {"candidates": [{"id": "RP-03", "score": 0.81}]}),
        ("generate", 23, {"input_tokens": 210, "output_tokens": None}),
        ("retrieve", 5, {"candidates": []}),
    ]


def test_nested_sensitive_fields_are_not_persisted_or_logged(tmp_path, caplog):
    path = tmp_path / "traces.db"
    trace = Trace(None, "chat", "embedding", "v1")
    private = "private-test-marker"
    trace.stage(
        "error",
        2,
        question=private,
        rewritten_query=private,
        exception=private,
        DASHSCOPE_API_KEY=private,
        headers={"Authorization": private},
        candidates=[{"id": "RP-03", "original_text": private}],
        usage={"input_tokens": None, "reasoning_content": private},
    )
    trace.save(path, "error", "unavailable", 3)
    with closing(sqlite3.connect(path)) as db:
        payload = db.execute("SELECT details_json FROM stages").fetchone()[0]
        assert db.execute("SELECT kb_version FROM requests").fetchone() == (None,)
    assert json.loads(payload) == {"candidates": [{"id": "RP-03"}], "usage": {"input_tokens": None}}
    assert private.encode() not in path.read_bytes()
    assert private not in repr(trace) + caplog.text


def test_failed_stage_rolls_back_request_without_overwriting_old_traces(tmp_path):
    path = tmp_path / "traces.db"
    first = Trace(None, "chat", "embedding", "v1")
    first.save(path, "error", "not_ready", 0)
    with pytest.raises(sqlite3.IntegrityError):
        first.save(path, "answered", "ok", 8)

    other = Trace("kb-1", "chat", "embedding", "v1")
    other.stage("retrieve", 1)
    other.stage("generate", -1)
    with pytest.raises(sqlite3.IntegrityError):
        other.save(path, "answered", "ok", 8)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT request_id, status FROM requests").fetchall() == [
            (first.request_id, "error")
        ]
        assert db.execute("SELECT count(*) FROM stages").fetchone() == (0,)


def test_concurrent_first_writes_keep_stages_with_their_own_request(tmp_path):
    path = tmp_path / "runtime" / "traces.db"

    def save(i):
        trace = Trace("kb-1", "chat", "embedding", "v1")
        trace.stage("retrieve", i, rank=i)
        trace.save(path, "answered", "ok", i + 1)
        return trace.request_id

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(save, range(32)))
    assert len(set(ids)) == 32
    with closing(sqlite3.connect(path)) as db:
        stages = db.execute(
            """SELECT request_id, requests.elapsed_ms, stages.details_json
               FROM requests JOIN stages USING (request_id)"""
        ).fetchall()
    assert len(stages) == 32
    assert {key: (ms, json.loads(payload)["rank"]) for key, ms, payload in stages} == {
        key: (i + 1, i) for i, key in enumerate(ids)
    }
