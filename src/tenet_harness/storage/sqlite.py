"""SQLite run store."""

import json
import re
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from ..events import build_event, event_payload

SCHEMA_VERSION = 3


def timestamp() -> str:
    return datetime.now(UTC).isoformat()


class Store:
    def __init__(self, path: Path, legacy_agent_id: str = "legacy"):
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,80}", legacy_agent_id):
            raise ValueError("Invalid legacy agent id.")
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS harness_schema (version INTEGER NOT NULL)")
            row = db.execute("SELECT version FROM harness_schema").fetchone()
            if row and row[0] > SCHEMA_VERSION:
                raise ValueError("Database schema is newer than this application.")
            db.execute(
                "CREATE TABLE IF NOT EXISTS conversations (thread_id TEXT PRIMARY KEY, "
                "title TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)"
            )
            columns = {r[1] for r in db.execute("PRAGMA table_info(conversations)")}
            if "agent_id" not in columns:
                db.execute(
                    f"ALTER TABLE conversations ADD COLUMN agent_id TEXT NOT NULL DEFAULT '{legacy_agent_id}'"
                )
            db.execute(
                "CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, thread_id TEXT NOT NULL, "
                "agent_id TEXT NOT NULL, user_text TEXT NOT NULL, status TEXT NOT NULL, "
                "started_at TEXT NOT NULL, finished_at TEXT, reply TEXT, error TEXT)"
            )
            run_columns = {r[1] for r in db.execute("PRAGMA table_info(runs)")}
            for column in ("input_tokens", "output_tokens", "model_calls"):
                if column not in run_columns:
                    db.execute(f"ALTER TABLE runs ADD COLUMN {column} INTEGER NOT NULL DEFAULT 0")
            db.execute(
                "CREATE TABLE IF NOT EXISTS approvals (id TEXT PRIMARY KEY, run_id TEXT NOT NULL, "
                "thread_id TEXT NOT NULL, tool TEXT NOT NULL, effect TEXT NOT NULL, args TEXT NOT NULL, "
                "rule_id TEXT, reason TEXT NOT NULL, status TEXT NOT NULL, requested_at TEXT NOT NULL, "
                "decided_at TEXT, decided_by TEXT, note TEXT)"
            )
            approval_columns = {r[1] for r in db.execute("PRAGMA table_info(approvals)")}
            if "tool_call_id" not in approval_columns:
                db.execute("ALTER TABLE approvals ADD COLUMN tool_call_id TEXT NOT NULL DEFAULT ''")
            db.execute(
                "CREATE TABLE IF NOT EXISTS audit_log (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                "ts TEXT NOT NULL, run_id TEXT NOT NULL, thread_id TEXT NOT NULL, kind TEXT NOT NULL, "
                "tool TEXT, data TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS run_events (run_id TEXT NOT NULL, sequence INTEGER NOT NULL, "
                "payload TEXT NOT NULL, PRIMARY KEY(run_id,sequence))"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS memory_jobs (run_id TEXT PRIMARY KEY, agent_id TEXT NOT NULL, "
                "thread_id TEXT NOT NULL, user_text TEXT NOT NULL, previous_reply TEXT NOT NULL, "
                "status TEXT NOT NULL)"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS task_cache (key TEXT PRIMARY KEY, agent_id TEXT NOT NULL, "
                "run_id TEXT NOT NULL, thread_id TEXT NOT NULL, created_at TEXT NOT NULL, data TEXT NOT NULL)"
            )
            db.execute("CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            if row is None:
                db.execute("INSERT INTO harness_schema VALUES (?)", (SCHEMA_VERSION,))
            elif row[0] < SCHEMA_VERSION:
                db.execute("UPDATE harness_schema SET version=?", (SCHEMA_VERSION,))
            # Pending approvals survive a restart: the run is suspended and resumes when someone decides.
            # Only those that cannot be resumed expire: no tool call to answer (written before 0.2) or a
            # run that is not waiting for them.
            db.execute(
                "UPDATE approvals SET status='expired',decided_at=?,decided_by='system' "
                "WHERE status='pending' AND (tool_call_id='' OR run_id NOT IN "
                "(SELECT id FROM runs WHERE status='awaiting_approval'))",
                (timestamp(),),
            )
            db.execute(
                "UPDATE runs SET status='interrupted',finished_at=? WHERE status='awaiting_approval' "
                "AND id NOT IN (SELECT run_id FROM approvals WHERE tool_call_id<>'')",
                (timestamp(),),
            )
            db.execute(
                "UPDATE runs SET status='interrupted',finished_at=? WHERE status IN ('accepted','running')",
                (timestamp(),),
            )
            db.execute("UPDATE memory_jobs SET status='pending' WHERE status='running'")

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def conversations(self) -> list[dict[str, Any]]:
        with self.connect() as db:
            return [
                dict(row)
                for row in db.execute(
                    "SELECT thread_id AS id,title,updated_at,agent_id FROM conversations "
                    "ORDER BY updated_at DESC"
                )
            ]

    def conversation(self, thread_id: str) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM conversations WHERE thread_id=?", (thread_id,)).fetchone()
            return dict(row) if row else None

    def touch(self, thread_id: str, agent_id: str, text: str) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT INTO conversations (thread_id,title,created_at,updated_at,agent_id) "
                "VALUES (?,?,?,?,?) "
                "ON CONFLICT(thread_id) DO UPDATE SET updated_at=excluded.updated_at",
                (
                    thread_id,
                    " ".join(text.split())[:60] or "Conversation",
                    timestamp(),
                    timestamp(),
                    agent_id,
                ),
            )

    def run(self, run_id: str) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
            return dict(row) if row else None

    def recent_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT id,agent_id,thread_id,user_text,status,started_at,finished_at FROM runs "
                "ORDER BY started_at DESC, id DESC LIMIT ?",
                (limit,),
            )
            return [dict(row) for row in rows]

    def new_run(self, run_id: str, agent_id: str, thread_id: str, text: str) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT INTO runs (id,thread_id,agent_id,user_text,status,started_at) VALUES (?,?,?,?,?,?)",
                (run_id, thread_id, agent_id, text, "accepted", timestamp()),
            )

    def set_status(self, run_id: str, status: str) -> None:
        with self.connect() as db:
            db.execute("UPDATE runs SET status=? WHERE id=?", (status, run_id))

    def record_usage(self, run_id: str, input_tokens: int, output_tokens: int, calls: int) -> None:
        with self.connect() as db:
            db.execute(
                "UPDATE runs SET input_tokens=?,output_tokens=?,model_calls=? WHERE id=?",
                (input_tokens, output_tokens, calls, run_id),
            )

    def usage_since(self, since: str) -> dict[str, Any]:
        """Token totals over runs started at or after ``since`` (ISO-8601 UTC)."""
        with self.connect() as db:
            row = db.execute(
                "SELECT COALESCE(SUM(input_tokens),0), COALESCE(SUM(output_tokens),0), "
                "COALESCE(SUM(model_calls),0), COUNT(*) FROM runs WHERE started_at>=?",
                (since,),
            ).fetchone()
            return {"input_tokens": row[0], "output_tokens": row[1], "model_calls": row[2], "runs": row[3]}

    def create_approval(
        self,
        approval_id: str,
        run_id: str,
        thread_id: str,
        tool: str,
        effect: str,
        args: dict[str, Any],
        rule_id: str | None,
        reason: str,
        tool_call_id: str = "",
    ) -> dict[str, Any]:
        with self.connect() as db:
            db.execute(
                "INSERT INTO approvals (id,run_id,thread_id,tool,effect,args,rule_id,reason,status,"
                "requested_at,tool_call_id) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                (
                    approval_id,
                    run_id,
                    thread_id,
                    tool,
                    effect,
                    json.dumps(args, ensure_ascii=False),
                    rule_id,
                    reason,
                    "pending",
                    timestamp(),
                    tool_call_id,
                ),
            )
        record = self.approval(approval_id)
        assert record is not None
        return record

    def decide_approval(
        self, approval_id: str, status: str, actor: str, note: str = ""
    ) -> dict[str, Any] | None:
        """Resolve a pending approval exactly once. Returns None if it was not pending."""
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            changed = db.execute(
                "UPDATE approvals SET status=?,decided_at=?,decided_by=?,note=? "
                "WHERE id=? AND status='pending'",
                (status, timestamp(), actor, note, approval_id),
            ).rowcount
        return self.approval(approval_id) if changed else None

    def approval(self, approval_id: str) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM approvals WHERE id=?", (approval_id,)).fetchone()
        return self._approval(row) if row else None

    def approvals(self, run_id: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM approvals WHERE 1=1"
        params: list[str] = []
        if run_id:
            query, params = query + " AND run_id=?", [*params, run_id]
        if status:
            query, params = query + " AND status=?", [*params, status]
        with self.connect() as db:
            return [self._approval(r) for r in db.execute(query + " ORDER BY requested_at", params)]

    @staticmethod
    def _approval(row: sqlite3.Row) -> dict[str, Any]:
        record = dict(row)
        record["args"] = json.loads(record["args"])
        return record

    def audit(
        self,
        run_id: str,
        thread_id: str,
        kind: str,
        tool: str | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT INTO audit_log (ts,run_id,thread_id,kind,tool,data) VALUES (?,?,?,?,?,?)",
                (timestamp(), run_id, thread_id, kind, tool, json.dumps(data or {}, ensure_ascii=False)),
            )

    def audit_entries(self, run_id: str | None = None, limit: int = 500) -> list[dict[str, Any]]:
        query = "SELECT * FROM audit_log"
        params: list[str] = []
        if run_id:
            query, params = query + " WHERE run_id=?", [run_id]
        with self.connect() as db:
            rows = db.execute(query + " ORDER BY id LIMIT ?", [*params, limit]).fetchall()
        return [{**dict(r), "data": json.loads(r["data"])} for r in rows]

    def delete_thread(self, thread_id: str) -> None:
        """Remove a conversation and everything recorded for it (not the LangGraph checkpoints)."""
        with self.connect() as db:
            db.execute(
                "UPDATE approvals SET status='cancelled',decided_at=?,decided_by='system' "
                "WHERE thread_id=? AND status='pending'",
                (timestamp(), thread_id),
            )
            db.execute("DELETE FROM memory_jobs WHERE thread_id=?", (thread_id,))
            db.execute("DELETE FROM task_cache WHERE thread_id=?", (thread_id,))
            db.execute(
                "DELETE FROM run_events WHERE run_id IN (SELECT id FROM runs WHERE thread_id=?)", (thread_id,)
            )
            db.execute("DELETE FROM runs WHERE thread_id=?", (thread_id,))
            db.execute("DELETE FROM conversations WHERE thread_id=?", (thread_id,))

    def finish(self, run_id: str, status: str, reply: str | None = None, error: str | None = None) -> None:
        with self.connect() as db:
            db.execute(
                "UPDATE runs SET status=?,reply=?,error=?,finished_at=? WHERE id=?",
                (status, reply, error, timestamp(), run_id),
            )

    def event(self, run_id: str, thread_id: str, kind: str, **data: Any) -> dict[str, Any]:
        with self.connect() as db:
            # Immediate transaction serializes model/worker event writers.
            db.execute("BEGIN IMMEDIATE")
            sequence = db.execute(
                "SELECT COALESCE(MAX(sequence),0)+1 FROM run_events WHERE run_id=?", (run_id,)
            ).fetchone()[0]
            # Validated before it is written: a malformed event fails at the emitter, never in a reader.
            event = event_payload(build_event(sequence, run_id, thread_id, kind, data))
            db.execute(
                "INSERT INTO run_events VALUES (?,?,?)",
                (run_id, sequence, json.dumps(event, ensure_ascii=False)),
            )
            return event

    def events(self, run_id: str, after: int = 0) -> list[dict[str, Any]]:
        with self.connect() as db:
            return [
                json.loads(row[0])
                for row in db.execute(
                    "SELECT payload FROM run_events WHERE run_id=? AND sequence>? "
                    "ORDER BY sequence LIMIT 200",
                    (run_id, after),
                )
            ]

    def cache_task(
        self, key: str, agent_id: str, run_id: str, thread_id: str, data: dict[str, Any], since: str
    ) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM task_cache WHERE agent_id=? AND created_at<?", (agent_id, since))
            db.execute(
                "INSERT INTO task_cache (key,agent_id,run_id,thread_id,created_at,data) VALUES (?,?,?,?,?,?) "
                "ON CONFLICT (key) DO UPDATE SET run_id=excluded.run_id,thread_id=excluded.thread_id,"
                "created_at=excluded.created_at,data=excluded.data",
                (key, agent_id, run_id, thread_id, timestamp(), json.dumps(data, ensure_ascii=False)),
            )

    def cached_task(self, key: str, since: str) -> dict[str, Any] | None:
        with self.connect() as db:
            row = db.execute(
                "SELECT run_id,created_at,data FROM task_cache WHERE key=? AND created_at>=?", (key, since)
            ).fetchone()
            return {**dict(row), "data": json.loads(row["data"])} if row else None

    def queue_memory(self, run_id: str, agent_id: str, thread_id: str, text: str, previous: str) -> None:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            count = db.execute(
                "SELECT COUNT(*) FROM memory_jobs WHERE status IN ('pending','running')"
            ).fetchone()[0]
            if count >= 32:
                raise ValueError("Memory queue is full.")
            db.execute(
                "INSERT INTO memory_jobs VALUES (?,?,?,?,?,?)",
                (run_id, agent_id, thread_id, text, previous, "pending"),
            )

    def next_memory(self) -> dict[str, Any] | None:
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT * FROM memory_jobs WHERE status='pending' ORDER BY rowid LIMIT 1"
            ).fetchone()
            if row:
                db.execute("UPDATE memory_jobs SET status='running' WHERE run_id=?", (row["run_id"],))
            return dict(row) if row else None

    def memory_status(self, run_id: str) -> str | None:
        with self.connect() as db:
            row = db.execute("SELECT status FROM memory_jobs WHERE run_id=?", (run_id,)).fetchone()
            return row[0] if row else None

    def finish_memory(self, run_id: str, status: str) -> None:
        with self.connect() as db:
            db.execute("UPDATE memory_jobs SET status=? WHERE run_id=?", (status, run_id))

    def get_settings(self) -> dict[str, Any]:
        with self.connect() as db:
            return {row[0]: row[1] for row in db.execute("SELECT key,value FROM settings")}

    def save_settings(self, settings: dict[str, str]) -> None:
        with self.connect() as db:
            db.executemany("INSERT OR REPLACE INTO settings VALUES (?,?)", settings.items())
