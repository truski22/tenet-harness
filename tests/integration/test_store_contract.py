import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver

from tenet_harness import AgentDefinition, Registry, RunRequest, Runtime, Store
from tenet_harness.storage import RunStore
from tenet_harness.storage.base import RUN_SUMMARY
from tenet_harness.testing import FakeProvider, InMemoryStore

STORES = ["sqlite", "memory", "postgres"]


@pytest.fixture(params=STORES)
def store(request, tmp_path):
    """Every RunStore implementation runs the same contract. Postgres needs a server (see conftest)."""
    if request.param == "sqlite":
        yield Store(tmp_path / "t.sqlite")
    elif request.param == "memory":
        yield InMemoryStore()
    else:
        from tenet_harness.storage.postgres import PostgresStore

        url, schema = request.getfixturevalue("postgres_url"), request.getfixturevalue("postgres_schema")
        with PostgresStore(url, schema=schema, max_size=8) as opened:
            yield opened


def test_every_store_satisfies_the_protocol(store):
    assert isinstance(store, RunStore)


def test_store_contract(store):
    store.touch("t", "a", "  hello   world ")
    assert store.conversation("t")["title"] == "hello world"
    assert store.conversations()[0]["id"] == "t"
    store.new_run("r", "a", "t", "hello")
    assert store.run("r")["status"] == "accepted"
    store.set_status("r", "running")
    assert store.run("r")["status"] == "running"
    first = store.event("r", "t", "start")
    second = store.event("r", "t", "token", text="x")
    assert (first["sequence"], second["sequence"]) == (1, 2)
    assert [e["sequence"] for e in store.events("r", after=1)] == [2]
    store.finish("r", "completed", reply="done")
    assert store.run("r")["reply"] == "done" and store.run("r")["finished_at"]
    store.queue_memory("r", "a", "t", "hello", "")
    assert store.memory_status("r") == "pending"
    job = store.next_memory()
    assert job["run_id"] == "r" and store.next_memory() is None
    store.finish_memory("r", "completed")
    assert store.memory_status("r") == "completed"
    store.delete_thread("t")
    assert store.conversation("t") is None and store.run("r") is None and store.events("r") == []


def test_memory_queue_is_bounded(store):
    for i in range(32):
        store.queue_memory(f"r{i}", "a", "t", "x", "")
    with pytest.raises(ValueError, match="Memory queue is full"):
        store.queue_memory("overflow", "a", "t", "x", "")


def test_runtime_runs_on_the_in_memory_store():
    registry = Registry()
    registry.register(AgentDefinition("a", "A", "", (), lambda ctx: SystemMessage(content="Test.")))
    store = InMemoryStore()
    runtime = Runtime(
        registry, FakeProvider([AIMessage(content="Hi there")]), store, checkpointer=MemorySaver()
    )
    try:
        runtime.submit(RunRequest(run_id="r", thread_id="t", agent_id="a", text="hello"))
        assert runtime.wait("r", 5)
        assert store.run("r")["reply"] == "Hi there"
        assert [m["content"] for m in runtime.history("t")] == ["hello", "Hi there"]
    finally:
        runtime.close()


def test_sqlite_checkpointer_is_required_for_other_stores():
    with pytest.raises(ValueError, match="Pass a checkpointer"):
        Runtime(Registry(), FakeProvider(), InMemoryStore())


def test_approvals_are_resolved_exactly_once(store):
    record = store.create_approval("a1", "r", "t", "close", "write", {"x": 1}, "rule", "why")
    assert record["status"] == "pending" and record["args"] == {"x": 1}
    assert [a["id"] for a in store.approvals(status="pending")] == ["a1"]
    decided = store.decide_approval("a1", "approved", "alice", "ok")
    assert decided["status"] == "approved" and decided["decided_by"] == "alice" and decided["decided_at"]
    assert store.decide_approval("a1", "rejected", "bob") is None  # already resolved
    assert store.approval("a1")["status"] == "approved" and store.approval("missing") is None
    assert store.approvals(run_id="other") == [] and store.approvals(status="pending") == []


def test_audit_log_keeps_order_and_filters_by_run(store):
    store.audit("r1", "t", "tool_decision", "close", {"decision": "allow"})
    store.audit("r2", "t", "tool_outcome", "close", {"status": "success"})
    store.audit("r1", "t", "tool_outcome", "close", {"status": "error"})
    entries = store.audit_entries("r1")
    assert [(e["kind"], e["data"]) for e in entries] == [
        ("tool_decision", {"decision": "allow"}),
        ("tool_outcome", {"status": "error"}),
    ]
    assert len(store.audit_entries()) == 3 and len(store.audit_entries(limit=2)) == 2


def test_usage_is_recorded_per_run_and_summed_by_date(store):
    store.new_run("r1", "a", "t", "hello")
    store.new_run("r2", "a", "t", "hello")
    store.record_usage("r1", 100, 20, 2)
    store.record_usage("r2", 50, 5, 1)
    assert store.run("r1")["input_tokens"] == 100
    total = store.usage_since("1970-01-01T00:00:00+00:00")
    assert total == {"input_tokens": 150, "output_tokens": 25, "model_calls": 3, "runs": 2}
    assert store.usage_since("2999-01-01T00:00:00+00:00")["runs"] == 0


def test_stores_validate_events_before_writing(store):
    from pydantic import ValidationError

    store.new_run("r", "a", "t", "hello")
    with pytest.raises(ValidationError):
        store.event("r", "t", "done", status="running")
    with pytest.raises(ValidationError):
        store.event("r", "t", "no_such_event")
    assert store.events("r") == []
    assert store.event("r", "t", "start")["sequence"] == 1


def test_stored_payloads_are_canonical(store):
    event = store.event("r", "t", "done", status="completed", message=None, data={"input_tokens": 2})
    assert event == {
        "version": 1,
        "sequence": 1,
        "run_id": "r",
        "thread_id": "t",
        "type": "done",
        "status": "completed",
        "data": {"input_tokens": 2, "output_tokens": 0, "model_calls": 0, "estimated_calls": 0},
    }
    assert store.events("r") == [event]


def test_event_sequences_have_no_gaps_or_duplicates_under_contention(store):
    store.new_run("r", "a", "t", "x")
    with ThreadPoolExecutor(8) as pool:
        sequences = sorted(
            pool.map(lambda i: store.event("r", "t", "token", text=str(i))["sequence"], range(60))
        )
    assert sequences == list(range(1, 61))
    assert [e["sequence"] for e in store.events("r", after=55)] == [56, 57, 58, 59, 60]


def test_events_are_read_in_pages_of_200(store):
    for i in range(205):
        store.event("r", "t", "token", text=str(i))
    first = store.events("r")
    assert len(first) == 200 and first[-1]["sequence"] == 200
    assert [e["sequence"] for e in store.events("r", after=first[-1]["sequence"])] == [
        201,
        202,
        203,
        204,
        205,
    ]


def test_events_are_kept_apart_per_run(store):
    store.event("r1", "t", "start")
    store.event("r2", "t", "start")
    store.event("r1", "t", "token", text="x")
    assert [e["sequence"] for e in store.events("r1")] == [1, 2]
    assert [e["run_id"] for e in store.events("r2")] == ["r2"]


def test_concurrent_deciders_have_exactly_one_winner(store):
    store.create_approval("a1", "r", "t", "close", "write", {}, None, "why", "c1")
    barrier = threading.Barrier(6)

    def decide(i):
        barrier.wait()
        return store.decide_approval("a1", "approved" if i % 2 else "rejected", f"user{i}")

    with ThreadPoolExecutor(6) as pool:
        winners = [r for r in pool.map(decide, range(6)) if r is not None]
    assert len(winners) == 1
    assert store.approval("a1")["status"] == winners[0]["status"]
    assert store.approval("a1")["decided_by"] == winners[0]["decided_by"]


def test_approval_records_keep_their_fields(store):
    record = store.create_approval(
        "a1", "r", "t", "close", "destructive", {"ticket": "OPS-42", "tags": ["é", 1]}, None, "why", "call-1"
    )
    assert {k: record[k] for k in ("id", "run_id", "thread_id", "tool", "effect", "rule_id", "reason")} == {
        "id": "a1",
        "run_id": "r",
        "thread_id": "t",
        "tool": "close",
        "effect": "destructive",
        "rule_id": None,
        "reason": "why",
    }
    assert record["args"] == {"ticket": "OPS-42", "tags": ["é", 1]} and record["tool_call_id"] == "call-1"
    assert record["requested_at"] and record["decided_at"] is None and record["decided_by"] is None
    store.create_approval("a2", "r2", "t", "close", "write", {}, None, "why")
    assert [a["id"] for a in store.approvals()] == ["a1", "a2"]
    assert [a["id"] for a in store.approvals(run_id="r2")] == ["a2"]
    assert store.approval("a2")["tool_call_id"] == ""


def test_deleting_a_thread_cancels_its_pending_approvals_and_keeps_others(store):
    for thread in ("t1", "t2"):
        store.touch(thread, "a", "hello")
        store.new_run(f"r-{thread}", "a", thread, "hello")
        store.event(f"r-{thread}", thread, "start")
        store.create_approval(f"a-{thread}", f"r-{thread}", thread, "close", "write", {}, None, "why", "c")
    store.create_approval("done", "r-t1", "t1", "close", "write", {}, None, "why", "c")
    store.decide_approval("done", "approved", "alice")
    store.delete_thread("t1")
    assert (
        store.approval("a-t1")["status"] == "cancelled" and store.approval("a-t1")["decided_by"] == "system"
    )
    assert store.approval("done")["status"] == "approved"  # decisions already made are history, not undone
    assert store.approval("a-t2")["status"] == "pending"
    assert store.run("r-t2") is not None and len(store.events("r-t2")) == 1
    assert [c["id"] for c in store.conversations()] == ["t2"]


def test_touch_keeps_the_first_title_and_moves_the_thread_to_the_top(store):
    store.touch("t1", "a", "first message")
    store.touch("t2", "a", "other")
    store.touch("t1", "a", "second message")
    assert store.conversation("t1")["title"] == "first message"
    assert store.conversation("t1")["agent_id"] == "a"
    assert [c["id"] for c in store.conversations()] == ["t1", "t2"]
    store.touch("t3", "a", "   ")
    assert store.conversation("t3")["title"] == "Conversation"
    assert store.conversation("missing") is None and store.run("missing") is None


def test_runs_finish_with_a_reply_or_an_error(store):
    store.new_run("ok", "a", "t", "hello")
    store.new_run("bad", "a", "t", "hello")
    assert store.run("ok")["started_at"] and store.run("ok")["finished_at"] is None
    store.finish("ok", "completed", reply="done")
    store.finish("bad", "failed", error="boom")
    assert (store.run("ok")["reply"], store.run("ok")["error"]) == ("done", None)
    assert (store.run("bad")["status"], store.run("bad")["error"]) == ("failed", "boom")
    assert store.run("ok")["user_text"] == "hello" and store.run("ok")["agent_id"] == "a"


def test_recent_runs_are_summaries_newest_first(store):
    for i in range(5):
        store.new_run(f"r{i}", "a", f"t{i}", f"question {i}")
    store.finish("r1", "completed", reply="a long reply")
    runs = store.recent_runs(3)
    everything = store.recent_runs()
    assert [r["id"] for r in runs] == [r["id"] for r in everything][:3]
    assert len(everything) == 5
    assert everything == sorted(everything, key=lambda r: (r["started_at"], r["id"]), reverse=True)
    assert all(tuple(r) == RUN_SUMMARY for r in everything)
    finished = next(r for r in everything if r["id"] == "r1")
    assert finished["status"] == "completed" and finished["user_text"] == "question 1"


def test_task_cache_replaces_expires_and_follows_its_thread(store):
    old = "2000-01-01T00:00:00+00:00"
    future = "2999-01-01T00:00:00+00:00"
    assert store.cached_task("k", old) is None
    store.cache_task("k", "a", "r1", "t1", {"result": "first", "sources": [], "tokens": 5}, old)
    store.cache_task("k", "a", "r2", "t2", {"result": "año", "sources": [{"ref": "x"}], "tokens": 7}, old)
    hit = store.cached_task("k", old)
    assert (hit["run_id"], hit["data"]) == ("r2", {"result": "año", "sources": [{"ref": "x"}], "tokens": 7})
    assert set(hit) == {"run_id", "created_at", "data"}
    assert store.cached_task("k", future) is None  # too old for the caller
    store.cache_task("other", "b", "r3", "t1", {"result": "b"}, old)
    store.cache_task("new", "a", "r4", "t1", {"result": "n"}, future)  # drops the expired entries of "a" only
    assert store.cached_task("k", old) is None
    assert store.cached_task("other", old) and store.cached_task("new", old)
    store.delete_thread("t1")
    assert store.cached_task("other", old) is None and store.cached_task("new", old) is None


def test_memory_jobs_are_claimed_once_in_queue_order(store):
    for i in range(6):
        store.queue_memory(f"r{i}", "a", "t", f"text {i}", "prev")
    first = store.next_memory()
    assert first["run_id"] == "r0" and first["user_text"] == "text 0" and first["previous_reply"] == "prev"
    assert store.memory_status("r0") == "running"
    with ThreadPoolExecutor(4) as pool:
        claimed = [job["run_id"] for job in pool.map(lambda _: store.next_memory(), range(8)) if job]
    assert sorted(claimed) == ["r1", "r2", "r3", "r4", "r5"]
    store.finish_memory("r0", "failed")
    assert store.memory_status("r0") == "failed" and store.memory_status("missing") is None


def test_records_have_the_same_shape_on_every_store(store, tmp_path):
    def snapshot(target):
        target.touch("t", "a", "hello")
        target.new_run("r", "a", "t", "hello")
        target.record_usage("r", 3, 2, 1)
        target.finish("r", "completed", reply="hi")
        target.create_approval("ap", "r", "t", "close", "write", {"k": [1]}, "rule", "why", "c")
        target.audit("r", "t", "tool_decision", "close", {"decision": "allow"})
        target.queue_memory("r", "a", "t", "hello", "")
        return {
            "conversation": target.conversation("t"),
            "conversations": target.conversations(),
            "run": target.run("r"),
            "approval": target.approval("ap"),
            "audit": [{k: v for k, v in e.items() if k != "id"} for e in target.audit_entries("r")],
            "usage": target.usage_since("1970-01-01"),
            "memory": target.next_memory(),
        }

    def shape(value):
        if isinstance(value, dict):
            return {key: shape(item) for key, item in value.items()}
        return [shape(item) for item in value] if isinstance(value, list) else type(value).__name__

    reference = Store(tmp_path / "reference.sqlite")  # SQLite is the reference implementation
    assert shape(snapshot(store)) == shape(snapshot(reference))
