"""Research runs that survive bad plans, failing tasks, task budgets, crashes and restarts."""

import json
import secrets
import sqlite3
import threading
import time

import pytest
from langchain_core.messages import AIMessage, SystemMessage
from pydantic import BaseModel
from starlette.testclient import TestClient

from tenet_harness import (
    Effect,
    Policy,
    Registry,
    RunRejected,
    RunRequest,
    Runtime,
    Store,
    Tool,
    ToolResult,
    Toolset,
)
from tenet_harness.dynamic import GraphLimits, ResearchAgent, Worker
from tenet_harness.dynamic.executor import INTERRUPTED
from tenet_harness.events import GraphPlanEvent, GraphTaskEvent
from tenet_harness.server import create_app
from tenet_harness.testing import ScriptedCall, ScriptedProvider

TOKEN = secrets.token_urlsafe(24)
AUTH = {"Authorization": f"Bearer {TOKEN}"}


class Query(BaseModel):
    q: str


def plan(*tasks, retry=(), done=False):
    return json.dumps({"tasks": list(tasks), "retry": list(retry), "done": done})


def task(task_id, question, worker=None, depends_on=()):
    return {"id": task_id, "question": question, "worker": worker, "depends_on": list(depends_on)}


def call_tool(call: ScriptedCall, name: str):
    if not call.tool_results:
        return AIMessage(
            content="", tool_calls=[{"id": f"{call.role}-{name}", "name": name, "args": {"q": "x"}}]
        )
    return "result: " + json.loads(call.tool_results[-1]).get("message", "ok")


def agent_with(read_tool, write_tool=None, limits=None):
    tools = (Tool("read", "Read", Query, read_tool),)
    workers = [Worker("reader", "Reads", ("reading",))]
    toolsets = [Toolset("reading", "Reading", tools)]
    if write_tool:
        toolsets.append(
            Toolset("writing", "Writing", (Tool("write", "Write", Query, write_tool, Effect.WRITE),))
        )
        workers.append(Worker("writer", "Writes", ("writing",)))
    return ResearchAgent(
        "research",
        "Research",
        "",
        tuple(toolsets),
        lambda ctx: SystemMessage(content="Research."),
        workers=tuple(workers),
        limits=limits or GraphLimits(),
    )


def ok(ctx, args):
    return ToolResult(status="success", message="fine")


def registry_of(agent):
    registry = Registry()
    registry.register(agent)
    return registry


def submit_and_wait(runtime, run_id="r1", timeout=20):
    runtime.submit(RunRequest(run_id=run_id, thread_id="t1", agent_id="research", text="Research this"))
    assert runtime.wait(run_id, timeout)
    return runtime.store.run(run_id), runtime.all_events(run_id)


def planner_round(provider):
    return len([c for c in provider.calls if c.role == "planner"])


def test_a_partly_malformed_plan_keeps_its_valid_tasks(tmp_path):
    def responder(call):
        if call.role == "planner":
            if planner_round(provider) == 1:
                return json.dumps(
                    {"tasks": [task("good", "A fine question"), {"id": "Bad Id", "question": "x"}]}
                )
            assert "Refused last round:\n- Bad Id: invalid task: id: String should match pattern" in call.text
            return plan(done=True)
        return "answer"

    provider = ScriptedProvider(responder)
    runtime = Runtime(registry_of(agent_with(ok)), provider, Store(tmp_path / "r.sqlite"))
    try:
        record, events = submit_and_wait(runtime)
    finally:
        runtime.close()
    first = next(e for e in events if isinstance(e, GraphPlanEvent))
    assert [t.id for t in first.data.added] == ["good"] and first.data.rejected[0].id == "Bad Id"
    assert record["status"] == "completed" and planner_round(provider) == 2  # no repair call was needed


def test_the_planner_retries_a_failed_task():
    attempts = []

    def responder(call):
        if call.role == "planner":
            rounds = planner_round(provider)
            if rounds == 1:
                return plan(task("flaky", "Flaky question"))
            if rounds == 2:
                assert "[failed] flaky" in call.text and "retry" in call.messages[0].content
                return plan(retry=["flaky"])
            return plan(done=True)
        if call.role == "worker:flaky":
            attempts.append(1)
            return ValueError("bad luck") if len(attempts) == 1 else "worked the second time"
        return "Final."

    from langgraph.checkpoint.memory import MemorySaver

    from tenet_harness.testing import InMemoryStore

    provider = ScriptedProvider(responder)
    runtime = Runtime(registry_of(agent_with(ok)), provider, InMemoryStore(), checkpointer=MemorySaver())
    try:
        record, events = submit_and_wait(runtime)
        graph = runtime.graph("r1")
    finally:
        runtime.close()
    plans = [e for e in events if isinstance(e, GraphPlanEvent)]
    assert plans[1].data.retried == ["flaky"] and not plans[1].data.done
    statuses = [e.status for e in events if isinstance(e, GraphTaskEvent)]
    assert statuses == ["running", "failed", "running", "done"]
    assert graph is not None and graph.tasks["flaky"].attempts == 2 and graph.tasks["flaky"].status == "done"
    assert record["status"] == "completed"


def test_a_task_over_its_token_budget_fails_alone(tmp_path):
    def responder(call):
        if call.role == "planner":
            return (
                plan(task("big", "Big question"), task("small", "Small question"))
                if planner_round(provider) == 1
                else plan(done=True)
            )
        if call.role == "worker:big":
            return "word " * 500
        return "short"

    provider = ScriptedProvider(responder)
    limits = GraphLimits(task_max_tokens=300)
    runtime = Runtime(registry_of(agent_with(ok, limits=limits)), provider, Store(tmp_path / "r.sqlite"))
    try:
        record, events = submit_and_wait(runtime)
    finally:
        runtime.close()
    outcomes = {
        e.name: (e.status, e.message)
        for e in events
        if isinstance(e, GraphTaskEvent) and e.status != "running"
    }
    assert outcomes == {"big": ("failed", "The task failed (TaskBudgetExceeded)."), "small": ("done", None)}
    assert record["status"] == "completed"


def test_a_crashed_research_run_resumes_from_its_events_without_repeating_writes(tmp_path):
    hold = threading.Event()
    inside = threading.Barrier(3, timeout=10)  # both tools and the test meet: the crash happens mid-task
    writes = []

    def blocking_read(ctx, args):
        inside.wait()
        hold.wait(10)
        return ToolResult(status="success", message="slow read")

    def blocking_write(ctx, args):
        writes.append(1)
        inside.wait()
        hold.wait(10)
        return ToolResult(status="success", message="written")

    def first_life(call):
        if call.role == "planner":
            return plan(
                task("done-early", "Quick question"),
                task("read", "Read it", "reader"),
                task("post", "Post it", "writer"),
            )
        if call.role == "worker:done-early":
            return "quick answer"
        if call.role == "worker:read":
            return call_tool(call, "read")
        return call_tool(call, "write")

    db = tmp_path / "r.sqlite"
    agent = agent_with(blocking_read, blocking_write, GraphLimits(max_parallel=3))
    first = Runtime(registry_of(agent), ScriptedProvider(first_life), Store(db), model_concurrency=3)
    first.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="research", text="Research this"))
    inside.wait()  # both slow tasks are inside their tools, done-early may still be finishing
    deadline = time.monotonic() + 5
    while not any(
        e["type"] == "graph_task" and e.get("name") == "done-early" and e["status"] == "done"
        for e in first.store.events("r1")
    ):
        assert time.monotonic() < deadline
        time.sleep(0.01)
    crashed = tmp_path / "crashed.sqlite"
    with sqlite3.connect(db) as source, sqlite3.connect(crashed) as target:
        source.backup(target)  # the process "dies" here: what is on disk is all the next process gets

    seen = []

    def second_life(call):
        if call.role == "worker:read":
            return call_tool(call, "read")
        if call.role == "planner":
            assert "[failed] post" in call.text and "not repeated" in call.text
            return plan(done=True)
        if call.role == "synthesis":
            seen.append(call.text)
            return "Recovered answer [done-early] [read]."
        raise AssertionError(f"must not run again: {call.role}")

    store = Store(crashed)  # opening it recovers: the run is marked interrupted
    assert store.run("r1")["status"] == "interrupted"
    hold.set()
    agent2 = agent_with(
        ok, lambda ctx, args: writes.append(2) or ToolResult(status="success"), GraphLimits(max_parallel=3)
    )
    provider = ScriptedProvider(second_life)
    second = Runtime(registry_of(agent2), provider, store)
    try:
        second.resume_research("r1")
        assert second.wait("r1", 20)
        record = store.run("r1")
        events = second.all_events("r1")
        graph = second.graph("r1")
        history = second.history("t1")
    finally:
        second.close()
        first.close()
    assert record["status"] == "completed" and record["reply"] == "Recovered answer [done-early] [read]."
    assert "[done] done-early" in seen[0] and "[done] read" in seen[0]
    assert "resumed" in [e.type for e in events]
    assert provider.roles().count("worker:done-early") == 0  # finished work is kept, not redone
    assert provider.roles().count("worker:read") == 2  # the read-only task ran again
    assert writes == [1]  # the write was never repeated
    assert (
        graph is not None
        and graph.tasks["post"].status == "failed"
        and graph.tasks["post"].error == INTERRUPTED
    )
    assert [m["content"] for m in history][-1] == record["reply"]


def test_a_research_run_stopped_on_an_approval_resumes_when_it_is_decided(tmp_path):
    def life(call):
        if call.role == "planner":
            if "No tasks yet." in call.text:
                return plan(task("post", "Post it", "writer"))
            return plan(done=True)
        if call.role == "worker:post":
            return call_tool(call, "write")
        return "Nothing was posted."

    db = tmp_path / "r.sqlite"
    agent = agent_with(ok, lambda ctx, args: ToolResult(status="success"))
    policy = Policy.from_dict({"rules": [{"id": "ask", "tools": ["write"], "decision": "require_approval"}]})
    first = Runtime(registry_of(agent), ScriptedProvider(life), Store(db), approval_timeout=30, policy=policy)
    first.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="research", text="Research this"))
    deadline = time.monotonic() + 5
    while not first.pending_approvals():
        assert time.monotonic() < deadline
        time.sleep(0.01)
    approval = first.pending_approvals()[0]
    first.close()  # stopping while the worker waits: the run is suspended, the request stays pending
    assert Store(db).run("r1")["status"] == "awaiting_approval"

    provider = ScriptedProvider(life)
    second = Runtime(registry_of(agent), provider, Store(db), policy=policy)
    try:
        second.resolve_approval(approval["id"], True, actor="alice")
        assert second.wait("r1", 20)
        record = second.store.run("r1")
        graph = second.graph("r1")
    finally:
        second.close()
    assert record["status"] == "completed" and record["reply"] == "Nothing was posted."
    assert graph is not None and graph.tasks["post"].error == INTERRUPTED  # never replayed, even if approved
    assert "worker:post" not in provider.roles()


def test_only_interrupted_research_runs_can_be_resumed(tmp_path):
    provider = ScriptedProvider(lambda call: plan(done=True) if call.role == "planner" else "Done.")
    runtime = Runtime(registry_of(agent_with(ok)), provider, Store(tmp_path / "r.sqlite"))
    client = TestClient(create_app(runtime, token=TOKEN))
    try:
        submit_and_wait(runtime)
        with pytest.raises(RunRejected) as missing:
            runtime.resume_research("nope")
        assert missing.value.code == "RUN_NOT_FOUND"
        with pytest.raises(RunRejected) as finished:
            runtime.resume_research("r1")
        assert finished.value.code == "NOT_RESUMABLE"
        assert client.post("/v1/runs/r1/resume", headers=AUTH).json()["error"]["code"] == "NOT_RESUMABLE"
        assert client.post("/v1/runs/nope/resume", headers=AUTH).status_code == 404
    finally:
        client.close()
        runtime.close()


def test_the_http_api_resumes_an_interrupted_run(tmp_path):
    db = tmp_path / "r.sqlite"
    provider = ScriptedProvider(lambda call: plan(done=True) if call.role == "planner" else "Done again.")
    with Store(db).connect() as conn:  # a run left interrupted by a crash, before it planned anything
        pass
    store = Store(db)
    store.touch("t1", "research", "Research this")
    store.new_run("r1", "research", "t1", "Research this")
    store.set_status("r1", "interrupted")
    runtime = Runtime(registry_of(agent_with(ok)), provider, store)
    client = TestClient(create_app(runtime, token=TOKEN))
    try:
        response = client.post("/v1/runs/r1/resume", headers=AUTH)
        assert response.status_code == 202 and response.json()["events_url"] == "/v1/runs/r1/events"
        assert runtime.wait("r1", 10) and store.run("r1")["reply"] == "Done again."
    finally:
        client.close()
        runtime.close()
    del conn
