"""Research agents end to end: the model plans a task graph, workers run in parallel, the plan grows."""

import json
import threading
import time

from langchain_core.messages import AIMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel

from tenet_harness import Budget, Effect, Policy, Registry, RunRequest, Runtime, Tool, ToolResult, Toolset
from tenet_harness.dynamic import GraphLimits, ResearchAgent, Worker
from tenet_harness.events import GraphPlanEvent, GraphTaskEvent, ToolResultEvent, parse_events
from tenet_harness.testing import InMemoryStore, ScriptedCall, ScriptedProvider

FACTS = {"eu": "EU price is 10 EUR [source: eu.example]", "us": "US price is 12 USD [source: us.example]"}


class Query(BaseModel):
    q: str


def search(ctx, args):
    return ToolResult(status="success", data={"q": args.q, "hit": FACTS.get(args.q, "nothing found")})


def make_agent(tools=None, limits=None, **extra):
    toolset = Toolset("web", "Web search", tools or (Tool("search", "Search the web", Query, search),))
    return ResearchAgent(
        "research",
        "Research",
        "Researches prices",
        toolsets=(toolset,),
        context=lambda ctx: SystemMessage(content="You research software prices."),
        workers=(
            Worker("search", "Finds facts with web search", ("web",)),
            Worker("analyst", "Compares results"),
        ),
        limits=limits or GraphLimits(),
        **extra,
    )


def plan(*tasks, done=False, note=""):
    return json.dumps({"tasks": list(tasks), "done": done, "note": note})


def task(task_id, question, depends_on=(), worker=None):
    return {"id": task_id, "question": question, "depends_on": list(depends_on), "worker": worker}


def searching_worker(call: ScriptedCall, key: str):
    """First turn: call the search tool; second turn: report what the tool returned."""
    if not call.tool_results:
        return AIMessage(content="", tool_calls=[{"id": f"c-{key}", "name": "search", "args": {"q": key}}])
    return json.loads(call.tool_results[-1])["data"]["hit"]


class Script:
    """The scripted 'model' of a research run: a planner that grows the graph after seeing findings."""

    def __init__(self):
        self.planner_prompts: list[str] = []

    def __call__(self, call: ScriptedCall):
        if call.role == "planner":
            self.planner_prompts.append(call.text)
            rounds = len(self.planner_prompts)
            if rounds == 1:
                return plan(
                    task("eu", "What does it cost in the EU?"),
                    task("us", "What does it cost in the US?"),
                    task("compare", "Compare EU and US prices", ["eu", "us"], "analyst"),
                    note="Split by region, then compare.",
                )
            if rounds == 2:  # the findings disagree on currency: the planner decides to dig further
                assert "EUR" in call.text and "USD" in call.text
                return plan(task("fx", "Convert both prices to one currency", ["compare"], "analyst"))
            return plan(done=True)
        if call.role.startswith("worker:"):
            key = call.role.split(":", 1)[1]
            if key in FACTS:
                return searching_worker(call, key)
            if key == "compare":
                assert "Result of task eu" in call.text and "Result of task us" in call.text
                return "EU 10 EUR vs US 12 USD: different currencies."
            return "10 EUR is about 10.8 USD, so the EU is cheaper."
        if call.role == "synthesis":
            assert "[done] fx" in call.text
            return "The EU is cheaper (10 EUR, about 10.8 USD, vs 12 USD) [eu] [us] [fx]."
        raise AssertionError(f"unexpected call {call.role}")


def runtime_for(agent, provider, **options):
    registry = Registry()
    registry.register(agent)
    return Runtime(registry, provider, InMemoryStore(), checkpointer=MemorySaver(), **options)


def run(runtime, run_id="r1", text="Where is it cheaper, EU or US?", thread="t1"):
    runtime.submit(RunRequest(run_id=run_id, thread_id=thread, agent_id="research", text=text))
    assert runtime.wait(run_id, 20)
    return runtime.store.run(run_id), parse_events(runtime.store.events(run_id))


def test_the_planner_builds_and_grows_a_graph_from_what_workers_find():
    script = Script()
    provider = ScriptedProvider(script)
    runtime = runtime_for(make_agent(), provider)
    try:
        record, events = run(runtime)
        history = runtime.history("t1")
    finally:
        runtime.close()
    assert record["status"] == "completed"
    assert record["reply"] == "The EU is cheaper (10 EUR, about 10.8 USD, vs 12 USD) [eu] [us] [fx]."
    plans = [e for e in events if isinstance(e, GraphPlanEvent)]
    assert [[t.id for t in p.data.added] for p in plans] == [["eu", "us", "compare"], ["fx"], []]
    assert plans[0].message == "Split by region, then compare." and plans[-1].data.done
    assert [t.depth for t in plans[0].data.added] == [1, 1, 2] and plans[1].data.added[0].depth == 3
    finished = {e.name: e for e in events if isinstance(e, GraphTaskEvent) and e.status == "done"}
    assert set(finished) == {"eu", "us", "compare", "fx"} and finished["eu"].text == FACTS["eu"]
    tool_results = [e for e in events if isinstance(e, ToolResultEvent)]
    assert sorted(e.task for e in tool_results) == ["eu", "us"]  # tool events say which task they belong to
    # The planner runs only when the frontier is exhausted: round 2 comes after compare, not after eu/us.
    assert provider.roles().count("planner") == 3 and "[done] compare" in script.planner_prompts[1]
    assert record["model_calls"] == len(provider.calls) == 3 + 2 + 2 + 1 + 1 + 1
    assert [m["content"] for m in history] == ["Where is it cheaper, EU or US?", record["reply"]]
    assert [e.type for e in events][-2:] == ["reply", "done"]


def test_independent_tasks_really_run_in_parallel():
    both_inside = threading.Barrier(2, timeout=5)  # breaks (and fails the tasks) unless two tasks overlap

    def meeting_point(ctx, args):
        both_inside.wait()
        return ToolResult(status="success", data={"hit": f"found {args.q}"})

    def responder(call):
        if call.role == "planner":
            first = len([c for c in provider.calls if c.role == "planner"]) == 1
            return plan(task("a", "Question A"), task("b", "Question B")) if first else plan(done=True)
        if call.role.startswith("worker:"):
            return searching_worker(call, call.role[7:]) if not call.tool_results else "ok"
        return "Both found."

    provider = ScriptedProvider(responder)
    tool = Tool("search", "Search", Query, meeting_point)
    runtime = runtime_for(make_agent(tools=(tool,)), provider, model_concurrency=2)
    try:
        record, events = run(runtime)
    finally:
        runtime.close()
    done = [e.name for e in events if isinstance(e, GraphTaskEvent) and e.status == "done"]
    assert record["status"] == "completed" and sorted(done) == ["a", "b"]


def test_limits_refuse_extra_tasks_and_the_planner_is_told_why():
    seen = []

    def responder(call):
        if call.role == "planner":
            seen.append(call.text)
            if len(seen) == 1:
                return plan(*[task(f"t{i}", f"Question number {i}", worker="analyst") for i in range(5)])
            return plan(done=True)
        return "answer" if call.role != "synthesis" else "Summary."

    limits = GraphLimits(max_new_per_round=2, max_parallel=1)
    runtime = runtime_for(make_agent(limits=limits), ScriptedProvider(responder))
    try:
        record, events = run(runtime)
    finally:
        runtime.close()
    first = next(e for e in events if isinstance(e, GraphPlanEvent))
    assert [t.id for t in first.data.added] == ["t0", "t1"]
    assert (first.data.rejected[0].id, first.data.rejected[0].reason) == (
        "t2",
        "too many new tasks this round (limit 2)",
    )
    assert "Refused last round:\n- t2: too many new tasks this round (limit 2)" in seen[1]
    starts = [e.name for e in events if isinstance(e, GraphTaskEvent) and e.status != "failed"]
    assert starts == ["t0", "t0", "t1", "t1"]  # max_parallel=1: one at a time
    assert record["status"] == "completed"


def test_an_invalid_plan_is_shown_to_the_planner_once_then_the_run_fails_cleanly():
    replies = iter(
        ["Sure! Here is my plan: tasks are A and B.", plan(task("a", "Question A")), plan(done=True)]
    )

    def repaired(call):
        if call.role == "planner":
            return next(replies)
        return "fine" if call.role != "synthesis" else "Done."

    provider = ScriptedProvider(repaired)
    runtime = runtime_for(make_agent(), provider)
    try:
        record, _ = run(runtime)
    finally:
        runtime.close()
    assert record["status"] == "completed"
    retry = [c for c in provider.calls if c.role == "planner"][1]
    assert "not a valid plan" in retry.text and retry.structured

    broken = ScriptedProvider(lambda call: "no plan here" if call.role == "planner" else "x")
    runtime = runtime_for(make_agent(), broken)
    try:
        record, events = run(runtime)
    finally:
        runtime.close()
    assert record["status"] == "failed" and record["error"].startswith("The research could not be planned")
    assert [e.type for e in events][-2:] == ["error", "done"] and broken.roles() == ["planner", "planner"]


def test_a_failing_task_does_not_sink_the_run():
    def responder(call):
        if call.role == "planner":
            first = len([c for c in provider.calls if c.role == "planner"]) == 1
            return (
                plan(task("ok", "Good question"), task("bad", "Bad question")) if first else plan(done=True)
            )
        if call.role == "worker:bad":
            return ValueError("the model refused")
        if call.role == "worker:ok":
            return "fine result"
        assert "[failed] bad" in call.text and "failed: The task failed (ValueError)." in call.text
        return "Partial answer: bad could not be researched."

    provider = ScriptedProvider(responder)
    runtime = runtime_for(make_agent(), provider)
    try:
        record, events = run(runtime)
    finally:
        runtime.close()
    failed = [e for e in events if isinstance(e, GraphTaskEvent) and e.status == "failed"]
    assert record["status"] == "completed" and [(e.name, e.message) for e in failed] == [
        ("bad", "The task failed (ValueError).")
    ]


def test_a_worker_that_never_answers_runs_out_of_steps():
    def responder(call):
        if call.role == "planner":
            first = len([c for c in provider.calls if c.role == "planner"]) == 1
            return plan(task("loop", "Keep searching")) if first else plan(done=True)
        if call.role.startswith("worker:"):
            n = len(call.messages)
            return AIMessage(
                content="", tool_calls=[{"id": f"c{n}", "name": "search", "args": {"q": f"x{n}"}}]
            )
        return "Nothing conclusive."

    provider = ScriptedProvider(responder)
    runtime = runtime_for(make_agent(limits=GraphLimits(worker_max_steps=3)), provider)
    try:
        record, events = run(runtime)
    finally:
        runtime.close()
    failed = [e for e in events if isinstance(e, GraphTaskEvent) and e.status == "failed"]
    assert [e.message for e in failed] == ["The task failed (TaskStepsExhausted)."]
    assert provider.roles().count("worker:loop") == 3 and record["status"] == "completed"


def test_worker_tools_go_through_policy_and_audit():
    def publish(ctx, args):
        raise AssertionError("must not run")

    tools = (
        Tool("search", "Search", Query, search),
        Tool("publish", "Publish", Query, publish, Effect.WRITE),
    )

    def responder(call):
        if call.role == "planner":
            first = len([c for c in provider.calls if c.role == "planner"]) == 1
            return plan(task("post", "Publish the finding")) if first else plan(done=True)
        if call.role.startswith("worker:"):
            if not call.tool_results:
                return AIMessage(content="", tool_calls=[{"id": "p1", "name": "publish", "args": {"q": "x"}}])
            return "Could not publish: " + json.loads(call.tool_results[0])["message"]
        return "Not published."

    provider = ScriptedProvider(responder)
    policy = Policy.from_dict({"rules": [{"id": "no-publish", "tools": ["publish"], "decision": "deny"}]})
    runtime = runtime_for(make_agent(tools=tools), provider, policy=policy)
    try:
        record, events = run(runtime)
        audit = runtime.store.audit_entries("r1")
    finally:
        runtime.close()
    result = next(e for e in events if isinstance(e, ToolResultEvent))
    assert (
        result.task == "post" and result.status == "error" and "Blocked by policy" in result.data["message"]
    )
    assert any(a["kind"] == "tool_decision" and a["data"]["rule_id"] == "no-publish" for a in audit)
    assert record["status"] == "completed"


def test_the_run_token_budget_covers_every_task():
    def responder(call):
        if call.role == "planner":
            return plan(*[task(f"t{i}", f"Question {i}", worker="analyst") for i in range(4)])
        return "word " * 200

    runtime = runtime_for(
        make_agent(limits=GraphLimits(max_parallel=1)), ScriptedProvider(responder), budget=Budget(800)
    )
    try:
        record, events = run(runtime)
    finally:
        runtime.close()
    assert record["status"] == "failed" and any(e.type == "budget_exceeded" for e in events)


def test_cancelling_stops_a_research_run():
    started = threading.Event()

    def slow(ctx, args):
        started.set()
        while not ctx.cancel.is_set():
            time.sleep(0.01)
        return ToolResult(status="success")

    def responder(call):
        if call.role == "planner":
            return plan(task("slow", "Slow question"))
        if not call.tool_results:
            return AIMessage(content="", tool_calls=[{"id": "s", "name": "search", "args": {"q": "x"}}])
        return "late"

    tool = Tool("search", "Search", Query, slow)
    runtime = runtime_for(make_agent(tools=(tool,)), ScriptedProvider(responder))
    try:
        runtime.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="research", text="Research this"))
        assert started.wait(5)
        runtime.cancel("r1")
        assert runtime.wait("r1", 5) and runtime.store.run("r1")["status"] == "cancelled"
    finally:
        runtime.close()


def test_simple_questions_skip_the_graph_and_follow_ups_see_the_previous_answer():
    prompts = []

    def responder(call):
        if call.role == "planner":
            prompts.append(call.text)
            return plan(done=True, note="Answerable directly.")
        return "Paris." if len(prompts) == 1 else "About 2.1 million people."

    provider = ScriptedProvider(responder)
    runtime = runtime_for(make_agent(), provider)
    try:
        first, events = run(runtime, "r1", "Capital of France?")
        second, _ = run(runtime, "r2", "And its population?")
    finally:
        runtime.close()
    assert first["reply"] == "Paris." and second["reply"] == "About 2.1 million people."
    assert provider.roles() == ["planner", "synthesis", "planner", "synthesis"]
    assert "Previous answer in this conversation:\nParis." in prompts[1]
    plan_event = next(e for e in events if isinstance(e, GraphPlanEvent))
    assert plan_event.data.done and plan_event.data.added == []
