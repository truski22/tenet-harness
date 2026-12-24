"""Budget-aware research: the planner sees what is left; a run near its limits answers instead of failing."""

import json
import time

import pytest
from langchain_core.messages import AIMessage, SystemMessage

from tenet_harness import Registry, RunRequest, Runtime, Store
from tenet_harness.dynamic import GraphLimits, ResearchAgent, Worker
from tenet_harness.events import GraphPlanEvent, GraphTaskEvent
from tenet_harness.runtime import Budget
from tenet_harness.testing import ScriptedProvider

FOUR_TASKS = json.dumps({"tasks": [{"id": f"t{i}", "question": f"Question number {i}"} for i in range(1, 5)]})


def runtime_for(provider, tmp_path, limits, **options):
    agent = ResearchAgent(
        "research",
        "Research",
        "",
        (),
        lambda ctx: SystemMessage(content="Research."),
        workers=(Worker("analyst", "Thinks"),),
        limits=limits,
    )
    registry = Registry()
    registry.register(agent)
    return Runtime(registry, provider, Store(tmp_path / "r.sqlite"), **options)


def run(runtime):
    try:
        runtime.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="research", text="Research it"))
        assert runtime.wait("r1", 20)
        return runtime.store.run("r1"), runtime.all_events("r1"), runtime.graph("r1")
    finally:
        runtime.close()


def costly(tokens):
    return AIMessage(
        content="A finding.",
        usage_metadata={"input_tokens": tokens, "output_tokens": 0, "total_tokens": tokens},
    )


def test_a_run_close_to_its_token_budget_wraps_up_and_answers(tmp_path):
    prompts = []

    def responder(call):
        if call.role == "planner":
            prompts.append(call.text)
            return FOUR_TASKS
        if call.role == "synthesis":
            assert "[failed] t3" in call.text and "wrapping up" in call.text
            return "Partial answer from [t1] and [t2]."
        return costly(1000)

    provider = ScriptedProvider(responder)
    limits = GraphLimits(max_parallel=2, wrap_up_at=0.5)
    record, events, graph = run(
        runtime_for(provider, tmp_path, limits, budget=Budget(max_tokens_per_run=3500))
    )
    assert record["status"] == "completed" and record["reply"] == "Partial answer from [t1] and [t2]."
    assert len(prompts) == 1 and "Budget: 12 of 12 tasks left; about " in prompts[0]
    assert "of 3500 run tokens used" in prompts[0] and "s of run time left." in prompts[0]
    plans = [e for e in events if isinstance(e, GraphPlanEvent)]
    assert [p.data.done for p in plans] == [False, True]
    assert plans[1].message is not None and plans[1].message.startswith("Wrapping up: the run has used ")
    assert provider.roles().count("worker:t3") == 0 and provider.roles().count("worker:t4") == 0
    skipped = {e.name for e in events if isinstance(e, GraphTaskEvent) and e.status == "failed"}
    assert skipped == {"t3", "t4"}
    assert graph is not None and graph.rounds[-1]["note"] == plans[1].message
    assert graph.tasks["t3"].error == "Not started: the run was wrapping up to stay within its budget."


def test_a_run_close_to_its_deadline_wraps_up(tmp_path):
    def responder(call):
        if call.role == "planner":
            return FOUR_TASKS
        if call.role == "synthesis":
            return "Answer from what was found."
        time.sleep(0.7)
        return "A finding."

    provider = ScriptedProvider(responder)
    limits = GraphLimits(max_parallel=2, wrap_up_at=0.2)
    record, events, _ = run(runtime_for(provider, tmp_path, limits, run_timeout=3))
    assert record["status"] == "completed" and record["reply"] == "Answer from what was found."
    notes = [e.message for e in events if isinstance(e, GraphPlanEvent)]
    assert (
        notes[-1] is not None
        and notes[-1].startswith("Wrapping up: ")
        and "s of run time are left" in notes[-1]
    )
    assert len([r for r in provider.roles() if r.startswith("worker:")]) == 2


def test_without_pressure_the_run_does_not_wrap_up(tmp_path):
    plans = iter([FOUR_TASKS, json.dumps({"done": True})])
    provider = ScriptedProvider(lambda c: next(plans) if c.role == "planner" else "Fine [t1].")
    record, events, graph = run(runtime_for(provider, tmp_path, GraphLimits(max_parallel=4)))
    assert record["status"] == "completed" and graph is not None
    assert {n.status for n in graph.tasks.values()} == {"done"}
    assert not any(
        (e.message or "").startswith("Wrapping up") for e in events if isinstance(e, GraphPlanEvent)
    )


def test_wrap_up_share_is_validated():
    with pytest.raises(ValueError, match=r"wrap_up_at must be in \(0, 1\]"):
        GraphLimits(wrap_up_at=0)
    with pytest.raises(ValueError, match=r"wrap_up_at must be in \(0, 1\]"):
        GraphLimits(wrap_up_at=1.5)
