"""PostgreSQL run store (optional ``postgres`` extra): the same contract and behaviour as the SQLite store.

``pip install tenet-harness[postgres]``::

    store = PostgresStore("postgresql://tenet:...@db/tenet")
    runtime = Runtime(registry, provider, store, checkpointer=store.checkpointer())

Records come back exactly as :class:`~tenet_harness.storage.Store` returns them (timestamps are
ISO-8601 text, arguments and events are dicts). Concurrency guarantees hold across connections
and processes: event sequence numbers are allocated under a per-run advisory lock, an approval
is decided by one conditional ``UPDATE``, and memory jobs are claimed with ``SKIP LOCKED``.

``schema`` keeps one installation's tables apart from another's in the same database. On open,
the store recovers from a crash like the SQLite store does (runs left ``running`` become
``interrupted``); pass ``recover=False`` when another process may be using the same schema.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any, LiteralString

try:
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg import Connection, sql
    from psycopg.rows import DictRow, dict_row
    from psycopg.types.json import Jsonb
    from psycopg_pool import ConnectionPool
except ModuleNotFoundError as exc:  # pragma: no cover - exercised by the minimal-install CI job
    raise ModuleNotFoundError(
        "PostgresStore needs the postgres extra: pip install 'tenet-harness[postgres]'", name=exc.name
    ) from exc

from ..events import build_event, event_payload
from .sqlite import SCHEMA_VERSION, timestamp

IDENTIFIER = re.compile(r"[a-z_][a-z0-9_]{0,62}")
MEMORY_QUEUE_LIMIT = 32
_MEMORY_QUEUE_LOCK = 7_310_001  # advisory lock key that serialises queue_memory across processes

TABLES: tuple[LiteralString, ...] = (
    "CREATE TABLE IF NOT EXISTS harness_schema (version INTEGER NOT NULL)",
    "CREATE TABLE IF NOT EXISTS conversations (thread_id TEXT PRIMARY KEY, title TEXT NOT NULL, "
    "created_at TEXT NOT NULL, updated_at TEXT NOT NULL, agent_id TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, thread_id TEXT NOT NULL, agent_id TEXT NOT NULL, "
    "user_text TEXT NOT NULL, status TEXT NOT NULL, started_at TEXT NOT NULL, finished_at TEXT, reply TEXT, "
    "error TEXT, input_tokens BIGINT NOT NULL DEFAULT 0, output_tokens BIGINT NOT NULL DEFAULT 0, "
    "model_calls BIGINT NOT NULL DEFAULT 0)",
    "CREATE INDEX IF NOT EXISTS runs_thread ON runs (thread_id)",
    "CREATE INDEX IF NOT EXISTS runs_started ON runs (started_at)",
    "CREATE TABLE IF NOT EXISTS approvals (id TEXT PRIMARY KEY, run_id TEXT NOT NULL, "
    "thread_id TEXT NOT NULL, tool TEXT NOT NULL, effect TEXT NOT NULL, args JSONB NOT NULL, "
    "rule_id TEXT, reason TEXT NOT NULL, "
    "status TEXT NOT NULL, requested_at TEXT NOT NULL, decided_at TEXT, decided_by TEXT, note TEXT, "
    "tool_call_id TEXT NOT NULL DEFAULT '')",
    "CREATE INDEX IF NOT EXISTS approvals_status ON approvals (status, requested_at)",
    "CREATE TABLE IF NOT EXISTS audit_log (id BIGSERIAL PRIMARY KEY, ts TEXT NOT NULL, run_id TEXT NOT NULL, "
    "thread_id TEXT NOT NULL, kind TEXT NOT NULL, tool TEXT, data JSONB NOT NULL)",
    "CREATE INDEX IF NOT EXISTS audit_log_run ON audit_log (run_id, id)",
    "CREATE TABLE IF NOT EXISTS run_events (run_id TEXT NOT NULL, sequence INTEGER NOT NULL, "
    "payload JSONB NOT NULL, PRIMARY KEY (run_id, sequence))",
    "CREATE TABLE IF NOT EXISTS memory_jobs (seq BIGSERIAL UNIQUE, run_id TEXT PRIMARY KEY, "
    "agent_id TEXT NOT NULL, thread_id TEXT NOT NULL, user_text TEXT NOT NULL, previous_reply TEXT NOT NULL, "
    "status TEXT NOT NULL)",
    "CREATE TABLE IF NOT EXISTS task_cache (key TEXT PRIMARY KEY, agent_id TEXT NOT NULL, "
    "run_id TEXT NOT NULL, thread_id TEXT NOT NULL, created_at TEXT NOT NULL, data JSONB NOT NULL)",
    "CREATE TABLE IF NOT EXISTS settings (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
)
MEMORY_COLUMNS: LiteralString = "run_id,agent_id,thread_id,user_text,previous_reply,status"


class PostgresStore:
    """A :class:`~tenet_harness.storage.RunStore` on PostgreSQL, through a psycopg connection pool."""

    def __init__(
        self,
        conninfo: str,
        *,
        schema: str = "public",
        min_size: int = 1,
        max_size: int = 10,
        recover: bool = True,
    ) -> None:
        if not IDENTIFIER.fullmatch(schema):
            raise ValueError("schema must be a lowercase SQL identifier.")
        self.conninfo, self.schema = conninfo, schema
        self._saver_pool: ConnectionPool[Connection[DictRow]] | None = None
        self.pool: ConnectionPool[Connection[DictRow]] = ConnectionPool(
            conninfo,
            min_size=min_size,
            max_size=max_size,
            kwargs={"row_factory": dict_row},
            configure=self._configure,
            connection_class=Connection[DictRow],
            open=True,
        )
        try:
            self._migrate(recover)
        except BaseException:
            self.pool.close()
            raise

    def _configure(self, connection: Connection[DictRow]) -> None:
        connection.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(self.schema)))
        connection.commit()

    @contextmanager
    def connect(self) -> Iterator[Connection[DictRow]]:
        """A pooled connection inside one transaction (committed on success, rolled back on error)."""
        with self.pool.connection() as db, db.transaction():
            yield db

    def close(self) -> None:
        """Close the store's pools (the store's and, if created, the checkpointer's)."""
        if self._saver_pool is not None:
            self._saver_pool.close()
        self.pool.close()

    def __enter__(self) -> PostgresStore:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def checkpointer(self) -> PostgresSaver:
        """A LangGraph checkpointer in the same database and schema, with its tables created."""
        if self._saver_pool is None:
            self._saver_pool = ConnectionPool(
                self.conninfo,
                min_size=1,
                max_size=self.pool.max_size,
                kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
                configure=self._configure_autocommit,
                connection_class=Connection[DictRow],
                open=True,
            )
        saver = PostgresSaver(self._saver_pool)
        saver.setup()
        return saver

    def _configure_autocommit(self, connection: Connection[DictRow]) -> None:
        connection.execute(sql.SQL("SET search_path TO {}").format(sql.Identifier(self.schema)))

    def _migrate(self, recover: bool) -> None:
        with self.connect() as db:
            encoding = db.execute("SELECT current_setting('server_encoding') AS name").fetchone()
            if encoding is None or encoding["name"] != "UTF8":
                raise ValueError("PostgresStore needs a UTF8 database (CREATE DATABASE ... ENCODING 'UTF8').")
            db.execute("SELECT pg_advisory_xact_lock(7310000)")  # one migrator at a time
            db.execute(sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(self.schema)))
            for statement in TABLES:
                db.execute(statement)
            row = db.execute("SELECT version FROM harness_schema").fetchone()
            if row and row["version"] > SCHEMA_VERSION:
                raise ValueError("Database schema is newer than this application.")
            if row is None:
                db.execute("INSERT INTO harness_schema VALUES (%s)", (SCHEMA_VERSION,))
            elif row["version"] < SCHEMA_VERSION:
                db.execute("UPDATE harness_schema SET version=%s", (SCHEMA_VERSION,))
            if not recover:
                return
            now = timestamp()
            # Same recovery as the SQLite store: pending approvals of runs waiting for them survive.
            db.execute(
                "UPDATE approvals SET status='expired',decided_at=%s,decided_by='system' "
                "WHERE status='pending' AND (tool_call_id='' OR run_id NOT IN "
                "(SELECT id FROM runs WHERE status='awaiting_approval'))",
                (now,),
            )
            db.execute(
                "UPDATE runs SET status='interrupted',finished_at=%s WHERE status='awaiting_approval' "
                "AND id NOT IN (SELECT run_id FROM approvals WHERE tool_call_id<>'')",
                (now,),
            )
            db.execute(
                "UPDATE runs SET status='interrupted',finished_at=%s WHERE status IN ('accepted','running')",
                (now,),
            )
            db.execute("UPDATE memory_jobs SET status='pending' WHERE status='running'")

    # --- conversations -------------------------------------------------------------------------

    def conversations(self) -> list[dict[str, Any]]:
        with self.connect() as db:
            return db.execute(
                "SELECT thread_id AS id,title,updated_at,agent_id FROM conversations ORDER BY updated_at DESC"
            ).fetchall()

    def conversation(self, thread_id: str) -> dict[str, Any] | None:
        with self.connect() as db:
            return db.execute("SELECT * FROM conversations WHERE thread_id=%s", (thread_id,)).fetchone()

    def touch(self, thread_id: str, agent_id: str, text: str) -> None:
        now = timestamp()
        with self.connect() as db:
            db.execute(
                "INSERT INTO conversations (thread_id,title,created_at,updated_at,agent_id) "
                "VALUES (%s,%s,%s,%s,%s) "
                "ON CONFLICT (thread_id) DO UPDATE SET updated_at=excluded.updated_at",
                (thread_id, " ".join(text.split())[:60] or "Conversation", now, now, agent_id),
            )

    def delete_thread(self, thread_id: str) -> None:
        """Remove a conversation and everything recorded for it (not the LangGraph checkpoints)."""
        with self.connect() as db:
            db.execute(
                "UPDATE approvals SET status='cancelled',decided_at=%s,decided_by='system' "
                "WHERE thread_id=%s AND status='pending'",
                (timestamp(), thread_id),
            )
            db.execute("DELETE FROM memory_jobs WHERE thread_id=%s", (thread_id,))
            db.execute("DELETE FROM task_cache WHERE thread_id=%s", (thread_id,))
            db.execute(
                "DELETE FROM run_events WHERE run_id IN (SELECT id FROM runs WHERE thread_id=%s)",
                (thread_id,),
            )
            db.execute("DELETE FROM runs WHERE thread_id=%s", (thread_id,))
            db.execute("DELETE FROM conversations WHERE thread_id=%s", (thread_id,))

    # --- runs ----------------------------------------------------------------------------------

    def run(self, run_id: str) -> dict[str, Any] | None:
        with self.connect() as db:
            return db.execute("SELECT * FROM runs WHERE id=%s", (run_id,)).fetchone()

    def recent_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        with self.connect() as db:
            return db.execute(
                "SELECT id,agent_id,thread_id,user_text,status,started_at,finished_at FROM runs "
                "ORDER BY started_at DESC, id DESC LIMIT %s",
                (limit,),
            ).fetchall()

    def new_run(self, run_id: str, agent_id: str, thread_id: str, text: str) -> None:
        with self.connect() as db:
            db.execute(
                "INSERT INTO runs (id,thread_id,agent_id,user_text,status,started_at) "
                "VALUES (%s,%s,%s,%s,%s,%s)",
                (run_id, thread_id, agent_id, text, "accepted", timestamp()),
            )

    def set_status(self, run_id: str, status: str) -> None:
        with self.connect() as db:
            db.execute("UPDATE runs SET status=%s WHERE id=%s", (status, run_id))

    def finish(self, run_id: str, status: str, reply: str | None = None, error: str | None = None) -> None:
        with self.connect() as db:
            db.execute(
                "UPDATE runs SET status=%s,reply=%s,error=%s,finished_at=%s WHERE id=%s",
                (status, reply, error, timestamp(), run_id),
            )

    def record_usage(self, run_id: str, input_tokens: int, output_tokens: int, calls: int) -> None:
        with self.connect() as db:
            db.execute(
                "UPDATE runs SET input_tokens=%s,output_tokens=%s,model_calls=%s WHERE id=%s",
                (input_tokens, output_tokens, calls, run_id),
            )

    def usage_since(self, since: str) -> dict[str, Any]:
        """Token totals over runs started at or after ``since`` (ISO-8601 UTC)."""
        with self.connect() as db:
            row = db.execute(
                "SELECT COALESCE(SUM(input_tokens),0)::BIGINT AS input_tokens, "
                "COALESCE(SUM(output_tokens),0)::BIGINT AS output_tokens, "
                "COALESCE(SUM(model_calls),0)::BIGINT AS model_calls, COUNT(*) AS runs "
                "FROM runs WHERE started_at>=%s",
                (since,),
            ).fetchone()
        assert row is not None
        return dict(row)

    # --- approvals -----------------------------------------------------------------------------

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
            record = db.execute(
                "INSERT INTO approvals (id,run_id,thread_id,tool,effect,args,rule_id,reason,status,"
                "requested_at,tool_call_id) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,'pending',%s,%s) RETURNING *",
                (
                    approval_id,
                    run_id,
                    thread_id,
                    tool,
                    effect,
                    Jsonb(args),
                    rule_id,
                    reason,
                    timestamp(),
                    tool_call_id,
                ),
            ).fetchone()
        assert record is not None
        return record

    def decide_approval(
        self, approval_id: str, status: str, actor: str, note: str = ""
    ) -> dict[str, Any] | None:
        """Resolve a pending approval exactly once. Returns None if it was not pending."""
        with self.connect() as db:
            return db.execute(
                "UPDATE approvals SET status=%s,decided_at=%s,decided_by=%s,note=%s "
                "WHERE id=%s AND status='pending' RETURNING *",
                (status, timestamp(), actor, note, approval_id),
            ).fetchone()

    def approval(self, approval_id: str) -> dict[str, Any] | None:
        with self.connect() as db:
            return db.execute("SELECT * FROM approvals WHERE id=%s", (approval_id,)).fetchone()

    def approvals(self, run_id: str | None = None, status: str | None = None) -> list[dict[str, Any]]:
        with self.connect() as db:
            return db.execute(
                "SELECT * FROM approvals WHERE (%(run)s::TEXT IS NULL OR run_id=%(run)s) "
                "AND (%(status)s::TEXT IS NULL OR status=%(status)s) ORDER BY requested_at",
                {"run": run_id or None, "status": status or None},
            ).fetchall()

    # --- audit ---------------------------------------------------------------------------------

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
                "INSERT INTO audit_log (ts,run_id,thread_id,kind,tool,data) VALUES (%s,%s,%s,%s,%s,%s)",
                (timestamp(), run_id, thread_id, kind, tool, Jsonb(data or {})),
            )

    def audit_entries(self, run_id: str | None = None, limit: int = 500) -> list[dict[str, Any]]:
        with self.connect() as db:
            return db.execute(
                "SELECT * FROM audit_log WHERE (%(run)s::TEXT IS NULL OR run_id=%(run)s) "
                "ORDER BY id LIMIT %(limit)s",
                {"run": run_id or None, "limit": limit},
            ).fetchall()

    # --- events --------------------------------------------------------------------------------

    def event(self, run_id: str, thread_id: str, kind: str, **data: Any) -> dict[str, Any]:
        with self.connect() as db:
            # Serialise writers of the same run (other runs proceed in parallel).
            db.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (run_id,))
            row = db.execute(
                "SELECT COALESCE(MAX(sequence),0)+1 AS next FROM run_events WHERE run_id=%s", (run_id,)
            ).fetchone()
            assert row is not None
            # Validated before it is written: a malformed event fails at the emitter, never in a reader.
            event = event_payload(build_event(row["next"], run_id, thread_id, kind, data))
            db.execute(
                "INSERT INTO run_events VALUES (%s,%s,%s)",
                (
                    run_id,
                    row["next"],
                    Jsonb(event, dumps=lambda value: json.dumps(value, ensure_ascii=False)),
                ),
            )
            return event

    def events(self, run_id: str, after: int = 0) -> list[dict[str, Any]]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT payload FROM run_events WHERE run_id=%s AND sequence>%s ORDER BY sequence LIMIT 200",
                (run_id, after),
            ).fetchall()
        return [row["payload"] for row in rows]

    # --- memory queue --------------------------------------------------------------------------

    def cache_task(
        self, key: str, agent_id: str, run_id: str, thread_id: str, data: dict[str, Any], since: str
    ) -> None:
        with self.connect() as db:
            db.execute("DELETE FROM task_cache WHERE agent_id=%s AND created_at<%s", (agent_id, since))
            db.execute(
                "INSERT INTO task_cache (key,agent_id,run_id,thread_id,created_at,data) "
                "VALUES (%s,%s,%s,%s,%s,%s) "
                "ON CONFLICT (key) DO UPDATE SET run_id=excluded.run_id,thread_id=excluded.thread_id,"
                "created_at=excluded.created_at,data=excluded.data",
                (key, agent_id, run_id, thread_id, timestamp(), Jsonb(data)),
            )

    def cached_task(self, key: str, since: str) -> dict[str, Any] | None:
        with self.connect() as db:
            return db.execute(
                "SELECT run_id,created_at,data FROM task_cache WHERE key=%s AND created_at>=%s", (key, since)
            ).fetchone()

    def queue_memory(self, run_id: str, agent_id: str, thread_id: str, text: str, previous: str) -> None:
        with self.connect() as db:
            db.execute("SELECT pg_advisory_xact_lock(%s)", (_MEMORY_QUEUE_LOCK,))
            row = db.execute(
                "SELECT COUNT(*) AS n FROM memory_jobs WHERE status IN ('pending','running')"
            ).fetchone()
            if row is not None and row["n"] >= MEMORY_QUEUE_LIMIT:
                raise ValueError("Memory queue is full.")
            db.execute(
                "INSERT INTO memory_jobs (run_id,agent_id,thread_id,user_text,previous_reply,status) "
                "VALUES (%s,%s,%s,%s,%s,'pending')",
                (run_id, agent_id, thread_id, text, previous),
            )

    def next_memory(self) -> dict[str, Any] | None:
        """Claim the oldest pending job. The record is returned as it was before the claim."""
        with self.connect() as db:
            row = db.execute(
                "SELECT " + MEMORY_COLUMNS + " FROM memory_jobs WHERE status='pending' "
                "ORDER BY seq LIMIT 1 FOR UPDATE SKIP LOCKED"
            ).fetchone()
            if row:
                db.execute("UPDATE memory_jobs SET status='running' WHERE run_id=%s", (row["run_id"],))
            return row

    def memory_status(self, run_id: str) -> str | None:
        with self.connect() as db:
            row = db.execute("SELECT status FROM memory_jobs WHERE run_id=%s", (run_id,)).fetchone()
        return row["status"] if row else None

    def finish_memory(self, run_id: str, status: str) -> None:
        with self.connect() as db:
            db.execute("UPDATE memory_jobs SET status=%s WHERE run_id=%s", (status, run_id))

    # --- settings ------------------------------------------------------------------------------

    def get_settings(self) -> dict[str, Any]:
        with self.connect() as db:
            return {row["key"]: row["value"] for row in db.execute("SELECT key,value FROM settings")}

    def save_settings(self, settings: dict[str, str]) -> None:
        with self.connect() as db, db.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO settings VALUES (%s,%s) ON CONFLICT (key) DO UPDATE SET value=excluded.value",
                list(settings.items()),
            )
