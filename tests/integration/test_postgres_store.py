import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import psycopg
import pytest
from langchain_core.messages import AIMessage
from psycopg import sql

from tenet_harness import RunRequest, Runtime, Store
from tenet_harness.cli import load_app
from tenet_harness.storage import RunStore
from tenet_harness.storage.postgres import PostgresStore
from tenet_harness.testing import FakeProvider

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"


@pytest.fixture
def store(postgres_url, postgres_schema):
    with PostgresStore(postgres_url, schema=postgres_schema, max_size=8) as opened:
        yield opened


def fill(store):
    """The same writes on any store; returns what the reads give back."""
    store.touch("t1", "a", "  Close   OPS-42 ")
    store.new_run("r1", "a", "t1", "Close OPS-42")
    store.set_status("r1", "running")
    store.event("r1", "t1", "start")
    store.event("r1", "t1", "tool_start", name="close_ticket")
    store.record_usage("r1", 10, 5, 2)
    store.create_approval(
        "ap1", "r1", "t1", "close_ticket", "write", {"ticket": "OPS-42", "é": [1]}, None, "Why", "c1"
    )
    decided = store.decide_approval("ap1", "approved", "alice", "ok")
    store.audit("r1", "t1", "tool_decision", "close_ticket", {"decision": "allow"})
    store.finish("r1", "completed", reply="Closed.")
    store.queue_memory("r1", "a", "t1", "Close OPS-42", "")
    return {
        "conversation": store.conversation("t1"),
        "conversations": store.conversations(),
        "run": store.run("r1"),
        "events": store.events("r1"),
        "approval": decided,
        "approvals": store.approvals(run_id="r1", status="approved"),
        "audit": store.audit_entries("r1"),
        "usage": store.usage_since("2000-01-01"),
        "memory": store.next_memory(),
    }


def shape(value):
    if isinstance(value, dict):
        return {key: shape(item) for key, item in value.items()}
    if isinstance(value, list):
        return [shape(item) for item in value]
    return type(value).__name__


def test_records_match_the_sqlite_store(store, tmp_path):
    postgres, sqlite = fill(store), fill(Store(tmp_path / "t.sqlite"))
    assert isinstance(store, RunStore)
    assert shape(postgres) == shape(sqlite)
    volatile = {"created_at", "updated_at", "started_at", "finished_at", "requested_at", "decided_at", "ts"}

    def stable(value):
        if isinstance(value, dict):
            return {key: stable(item) for key, item in value.items() if key not in volatile}
        return [stable(item) for item in value] if isinstance(value, list) else value

    assert stable(postgres) == stable(sqlite)


def test_event_sequences_have_no_gaps_or_duplicates_under_contention(store):
    store.new_run("r1", "a", "t1", "x")

    def write(i):
        return store.event("r1", "t1", "token", text=str(i))["sequence"]

    with ThreadPoolExecutor(8) as pool:
        sequences = sorted(pool.map(write, range(80)))
    assert sequences == list(range(1, 81))
    assert [e["sequence"] for e in store.events("r1", after=40)] == list(range(41, 81))


def test_an_approval_is_decided_exactly_once_across_connections(store):
    store.create_approval("ap1", "r1", "t1", "close", "write", {}, None, "Why", "c1")
    barrier = threading.Barrier(6)

    def decide(i):
        barrier.wait()
        return store.decide_approval("ap1", "approved" if i % 2 else "rejected", f"user{i}")

    with ThreadPoolExecutor(6) as pool:
        winners = [r for r in pool.map(decide, range(6)) if r is not None]
    assert len(winners) == 1 and store.approval("ap1")["decided_by"] == winners[0]["decided_by"]


def test_memory_jobs_are_claimed_once_and_in_order(store):
    for i in range(10):
        store.queue_memory(f"r{i}", "a", "t", "x", "")
    with ThreadPoolExecutor(5) as pool:
        claimed = [job["run_id"] for job in pool.map(lambda _: store.next_memory(), range(12)) if job]
    assert sorted(claimed) == sorted(f"r{i}" for i in range(10))
    assert store.next_memory() is None
    for i in range(10, 32):  # claimed (running) jobs still count against the limit of 32
        store.queue_memory(f"r{i}", "a", "t", "x", "")
    with pytest.raises(ValueError, match="Memory queue is full"):
        store.queue_memory("overflow", "a", "t", "x", "")


def test_reopening_recovers_from_a_crash_unless_told_not_to(postgres_url, postgres_schema):
    with PostgresStore(postgres_url, schema=postgres_schema) as first:
        first.new_run("busy", "a", "t1", "x")
        first.set_status("busy", "running")
        first.new_run("waiting", "a", "t2", "x")
        first.set_status("waiting", "awaiting_approval")
        first.create_approval("ap1", "waiting", "t2", "close", "write", {}, None, "Why", "c1")
        first.create_approval("old", "busy", "t1", "close", "write", {}, None, "Why", "")
        first.queue_memory("busy", "a", "t1", "x", "")
        first.next_memory()
    with PostgresStore(postgres_url, schema=postgres_schema, recover=False) as untouched:
        assert untouched.run("busy")["status"] == "running"
    with PostgresStore(postgres_url, schema=postgres_schema) as second:
        assert second.run("busy")["status"] == "interrupted" and second.run("busy")["finished_at"]
        assert second.run("waiting")["status"] == "awaiting_approval"  # resumable: its approval survives
        assert second.approval("ap1")["status"] == "pending"
        assert second.approval("old")["status"] == "expired"
        assert second.memory_status("busy") == "pending"


def test_schemas_isolate_installations(postgres_url, postgres_schema):
    other = postgres_schema + "_b"
    try:
        with (
            PostgresStore(postgres_url, schema=postgres_schema) as a,
            PostgresStore(postgres_url, schema=other) as b,
        ):
            a.touch("t1", "agent", "hello")
            assert a.conversation("t1") is not None and b.conversation("t1") is None
    finally:
        with psycopg.connect(postgres_url, autocommit=True) as db:
            db.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(other)))


def test_invalid_schemas_and_newer_databases_are_refused(postgres_url, postgres_schema):
    with pytest.raises(ValueError, match="lowercase SQL identifier"):
        PostgresStore(postgres_url, schema="Robert'); DROP TABLE runs;--")
    with PostgresStore(postgres_url, schema=postgres_schema) as store, store.connect() as db:
        db.execute("UPDATE harness_schema SET version=99")
    with pytest.raises(ValueError, match="schema is newer"):
        PostgresStore(postgres_url, schema=postgres_schema)


def test_a_database_that_is_not_utf8_is_refused(postgres_url):
    with psycopg.connect(postgres_url, autocommit=True) as db:
        db.execute("DROP DATABASE IF EXISTS tenet_ascii")
        db.execute(
            "CREATE DATABASE tenet_ascii ENCODING 'SQL_ASCII' LC_COLLATE 'C' LC_CTYPE 'C' TEMPLATE template0"
        )
    try:
        ascii_url = postgres_url.rsplit("/", 1)[0] + "/tenet_ascii"
        with pytest.raises(ValueError, match="needs a UTF8 database"):
            PostgresStore(ascii_url)
    finally:
        with psycopg.connect(postgres_url, autocommit=True) as db:
            db.execute("DROP DATABASE IF EXISTS tenet_ascii")


def test_settings_and_thread_deletion(store):
    store.save_settings({"model": "a", "theme": "dark"})
    store.save_settings({"model": "b"})
    assert store.get_settings() == {"model": "b", "theme": "dark"}
    fill(store)
    store.create_approval("ap2", "r1", "t1", "close", "write", {}, None, "Why", "c2")
    store.delete_thread("t1")
    assert store.conversation("t1") is None and store.run("r1") is None and store.events("r1") == []
    assert store.approval("ap2")["status"] == "cancelled" and store.memory_status("r1") is None


def test_the_runtime_runs_on_postgres(store):
    app = load_app(f"{EXAMPLES / 'echo_agent.py'}:app")
    runtime = Runtime(app.registry, app.provider, store, checkpointer=store.checkpointer())
    try:
        runtime.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="echo", text="Say hello"))
        assert runtime.wait("r1", 10)
    finally:
        runtime.close()
    assert store.run("r1")["status"] == "completed" and store.run("r1")["reply"] == "The tool returned: hello"
    assert [e["type"] for e in store.events("r1")][-1] == "done"


def test_an_approval_survives_a_restart_on_postgres(postgres_url, postgres_schema):
    app = load_app(f"{EXAMPLES / 'approval_agent.py'}:app")
    with PostgresStore(postgres_url, schema=postgres_schema) as store:
        first = Runtime(
            app.registry, app.provider, store, checkpointer=store.checkpointer(), **app.runtime_options
        )
        first.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="tickets", text="Close OPS-42"))
        while not first.pending_approvals():
            first.wait("r1", 0.02)
        approval = first.pending_approvals()[0]
        first.close()
    with PostgresStore(postgres_url, schema=postgres_schema) as store:  # a new process, the same database
        model = FakeProvider([AIMessage(content="Ticket OPS-42 is closed.")])
        second = Runtime(app.registry, model, store, checkpointer=store.checkpointer(), **app.runtime_options)
        try:
            second.resolve_approval(approval["id"], True, actor="alice")
            assert second.wait("r1", 10)
        finally:
            second.close()
        assert store.run("r1")["status"] == "completed"
        assert store.run("r1")["reply"] == "Ticket OPS-42 is closed."
