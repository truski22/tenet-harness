"""The answer check: a rule-based critic reads the first draft and can buy one more planning round."""

import json

from langchain_core.messages import SystemMessage

from tenet_harness import Registry, RunRequest, Runtime, Store
from tenet_harness.cli import describe
from tenet_harness.dynamic import GraphLimits, ResearchAgent, Worker
from tenet_harness.dynamic.check import answer_gaps
from tenet_harness.dynamic.plan import PlanStep, TaskGraph, TaskSpec
from tenet_harness.events import GraphCheckEvent
from tenet_harness.testing import ScriptedProvider


def graph_with(*outcomes):
    graph = TaskGraph(GraphLimits(), ("analyst",))
    graph.apply(PlanStep(tasks=[TaskSpec(id=i, question=f"Question {i}") for i, _ in outcomes]), 1)
    for task_id, outcome in outcomes:
        if outcome.startswith("!"):
            graph.finish(task_id, error=outcome[1:])
        else:
            graph.finish(task_id, result=outcome)
    return graph


def test_the_critic_finds_uncited_claims_unsupported_figures_and_open_questions():
    graph = graph_with(
        ("prices", "Prices rose 12% in 2025."), ("demand", "!timeout"), ("veto", "!Rejected in review: no")
    )
    assert answer_gaps("Prices rose 12% in 2025 [prices].", graph) == [
        "These tasks failed, so their questions are still open: demand."
    ]
    assert answer_gaps("Prices rose 15% by 2030.", graph, request="What by 2030?") == [
        "The answer cites no task.",
        "These figures are in no task result: 15.",
        "These tasks failed, so their questions are still open: demand.",
    ]
    assert answer_gaps("See [demand] and [ghost].", graph)[0] == (
        "The answer cites tasks that did not finish: demand, ghost."
    )
    assert answer_gaps("Prices rose 12% [prices].", graph_with(("prices", "Prices rose 12%."))) == []


def agent(check_answer=True, max_rounds=4):
    return ResearchAgent(
        "research",
        "Research",
        "",
        (),
        lambda ctx: SystemMessage(content="Research."),
        workers=(Worker("analyst", "Thinks"),),
        limits=GraphLimits(max_rounds=max_rounds),
        check_answer=check_answer,
    )


def run(tmp_path, responder, **kwargs):
    registry = Registry()
    registry.register(agent(**kwargs))
    provider = ScriptedProvider(responder)
    runtime = Runtime(registry, provider, Store(tmp_path / "r.sqlite"))
    try:
        runtime.submit(
            RunRequest(run_id="r1", thread_id="t1", agent_id="research", text="How did prices move?")
        )
        assert runtime.wait("r1", 20)
        return runtime.store.run("r1"), runtime.all_events("r1"), runtime.graph("r1"), provider
    finally:
        runtime.close()


def responder(call):
    if call.role == "planner":
        if "No tasks yet." in call.text:
            return json.dumps({"tasks": [{"id": "prices", "question": "Price change in 2025"}]})
        if "A draft answer had these gaps" in call.text and "volume" not in call.text:
            assert "These figures are in no task result: 40." in call.text
            return json.dumps({"tasks": [{"id": "volume", "question": "Sales volume in 2025"}]})
        return json.dumps({"done": True})
    if call.role == "worker:prices":
        return "Prices rose 12% in 2025."
    if call.role == "worker:volume":
        return "Volume fell 40% in 2025."
    if "[done] volume" in call.text:
        return "Prices rose 12% while volume fell 40% [prices] [volume]."
    return "Prices rose 12% and volume fell 40% [prices]."  # the 40% is not backed by any task yet


def test_gaps_in_the_draft_lead_to_one_more_round_and_a_new_answer(tmp_path):
    record, events, graph, provider = run(tmp_path, responder)
    assert record["reply"] == "Prices rose 12% while volume fell 40% [prices] [volume]."
    checks = [e for e in events if isinstance(e, GraphCheckEvent)]
    assert len(checks) == 1 and checks[0].data.replan
    assert checks[0].data.gaps == ["These figures are in no task result: 40."]
    assert describe(checks[0]).startswith("◇ answer check: 1 gap(s), another round")
    assert provider.roles().count("synthesis") == 2 and graph is not None and "volume" in graph.tasks
    types = [e.type for e in events]
    assert types.index("graph_check") < types.index("reply")


def test_a_clean_draft_is_answered_as_is(tmp_path):
    def clean(call):
        if call.role == "synthesis":
            return "Prices rose 12% in 2025 [prices]."
        return responder(call)

    record, events, _, provider = run(tmp_path, clean)
    check = next(e for e in events if isinstance(e, GraphCheckEvent))
    assert not check.data.gaps and not check.data.replan and describe(check) == "◇ answer check: no gaps"
    assert provider.roles().count("synthesis") == 1 and record["reply"] == "Prices rose 12% in 2025 [prices]."


def test_no_extra_round_when_none_is_left(tmp_path):
    record, events, _, provider = run(tmp_path, responder, max_rounds=1)
    check = next(e for e in events if isinstance(e, GraphCheckEvent))
    assert check.data.gaps and not check.data.replan
    assert "answering as is" in describe(check) and provider.roles().count("synthesis") == 1
    assert record["status"] == "completed"


def test_without_check_answer_no_check_runs(tmp_path):
    _, events, _, provider = run(tmp_path, responder, check_answer=False)
    assert (
        not [e for e in events if isinstance(e, GraphCheckEvent)] and provider.roles().count("synthesis") == 1
    )
