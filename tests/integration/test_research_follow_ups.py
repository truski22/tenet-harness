"""Follow-up questions build on the previous research run in the conversation instead of starting afresh."""

import json

from langchain_core.messages import SystemMessage

from tenet_harness import Registry, RunRequest, Runtime, Store
from tenet_harness.dynamic import GraphLimits, ResearchAgent, Worker
from tenet_harness.evaluation import observation_from_events, score
from tenet_harness.events import GraphPlanEvent
from tenet_harness.testing import ScriptedProvider


def plan(*tasks, done=False):
    return json.dumps({"tasks": list(tasks), "done": done})


def respond(call):
    if call.role == "planner":
        if "Request: First question" in call.text:
            if "No tasks yet." in call.text:
                return plan(
                    {"id": "spain", "question": "Market in Spain"},
                    {"id": "norway", "question": "Market in Norway"},
                    {"id": "broken", "question": "Something that fails"},
                )
            return plan(done=True)
        if "Request: Follow-up" in call.text:
            known = "[done] spain (analyst, earlier turn): Market in Spain" in call.text
            if known and "france" not in call.text:
                compare = {
                    "id": "compare",
                    "question": "Compare all three",
                    "depends_on": ["spain", "norway", "france"],
                }
                return plan(
                    {"id": "france", "question": "Market in France"},
                    compare,
                    {"id": "again", "question": "Market in Spain"},  # refused: already known
                )
            return plan(done=True)
    if call.role == "worker:broken":
        return RuntimeError("down")
    if call.role == "worker:compare":
        assert "Result of task spain" in call.text and "Result of task norway" in call.text
        return "France leads, Spain grows, Norway is saturated."
    if call.role.startswith("worker:"):
        return f"{call.role} result"
    return "Answer citing [spain] [norway] [compare]."


def runtime_for(tmp_path, provider, limits=None):
    agent = ResearchAgent(
        "research",
        "Research",
        "",
        (),
        lambda ctx: SystemMessage(content="Research."),
        workers=(Worker("analyst", "Thinks"),),
        limits=limits or GraphLimits(max_tasks=3),
    )
    registry = Registry()
    registry.register(agent)
    return Runtime(registry, provider, Store(tmp_path / "r.sqlite"))


def ask(runtime, run_id, text):
    runtime.submit(RunRequest(run_id=run_id, thread_id="t1", agent_id="research", text=text))
    assert runtime.wait(run_id, 20)
    return runtime.store.run(run_id)


def test_a_follow_up_starts_from_the_finished_tasks_of_the_previous_run(tmp_path):
    provider = ScriptedProvider(respond)
    runtime = runtime_for(tmp_path, provider)
    try:
        ask(runtime, "r1", "First question")
        second = ask(runtime, "r2", "Follow-up question")
        events = runtime.all_events("r2")
        graph = runtime.graph("r2")
    finally:
        runtime.close()
    assert second["status"] == "completed"
    plans = [e for e in events if isinstance(e, GraphPlanEvent)]
    assert plans[0].data.round == 0 and [t.id for t in plans[0].data.added] == ["spain", "norway"]
    assert plans[0].message == "Carried over from the previous run (r1)."
    assert graph is not None
    assert {i: (n.round, n.status) for i, n in graph.tasks.items()} == {
        "spain": (0, "done"),
        "norway": (0, "done"),  # "broken" failed in r1 and is not carried
        "france": (1, "done"),
        "compare": (1, "done"),
    }
    assert graph.tasks["spain"].result == "worker:spain result"
    # carried tasks leave max_tasks=3 to new work, and a known question is refused
    assert [(r.id, r.reason) for r in plans[1].data.rejected] == [("again", "same question as task spain")]
    assert provider.roles().count("worker:spain") == 1  # done once, in r1
    metrics = score({}, observation_from_events(events, seconds=1))["research"]
    assert metrics["carried"] == 2 and metrics["rounds"] == 2 and metrics["tasks"] == 4


def test_carry_over_can_be_turned_off(tmp_path):
    provider = ScriptedProvider(respond)
    runtime = runtime_for(tmp_path, provider, GraphLimits(carry_over=0))
    try:
        ask(runtime, "r1", "First question")
        ask(runtime, "r2", "Follow-up question")
        graph = runtime.graph("r2")
    finally:
        runtime.close()
    assert graph is None or all(node.round > 0 for node in graph.tasks.values())


def test_only_the_most_recent_finished_tasks_are_carried(tmp_path):
    provider = ScriptedProvider(respond)
    runtime = runtime_for(tmp_path, provider, GraphLimits(carry_over=1, max_tasks=3))
    try:
        ask(runtime, "r1", "First question")
        ask(runtime, "r2", "Follow-up question")
        events = runtime.all_events("r2")
    finally:
        runtime.close()
    carried = next(e for e in events if isinstance(e, GraphPlanEvent) and e.data.round == 0)
    assert [t.id for t in carried.data.added] == ["norway"]
