"""Research runs with a model per role: planner, synthesis and each worker can use their own provider."""

import json

import pytest
from langchain_core.messages import AIMessage, SystemMessage
from pydantic import BaseModel

from tenet_harness import Registry, RunRequest, Runtime, Store, Tool, ToolResult, Toolset
from tenet_harness.dynamic import GraphLimits, ResearchAgent, Worker
from tenet_harness.evaluation import observation_from_events, score
from tenet_harness.events import GraphTaskEvent
from tenet_harness.providers import Capabilities
from tenet_harness.testing import ScriptedProvider


class Query(BaseModel):
    q: str


def lookup(ctx, args):
    return ToolResult(status="success", message=f"found {args.q}")


SEARCH = Toolset("web", "Web", (Tool("lookup", "Look up", Query, lookup),))


def research_agent(**kwargs):
    workers = kwargs.pop("workers", (Worker("search", "Searches", ("web",)), Worker("analyst", "Thinks")))
    return ResearchAgent(
        "research",
        "Research",
        "",
        (SEARCH,),
        lambda ctx: SystemMessage(content="Research."),
        workers=workers,
        limits=GraphLimits(max_parallel=2),
        **kwargs,
    )


def planner_reply(call):
    if "No tasks yet." in call.text:
        return json.dumps(
            {
                "tasks": [
                    {"id": "facts", "question": "Find the facts", "worker": "search"},
                    {
                        "id": "think",
                        "question": "Think about them",
                        "worker": "analyst",
                        "depends_on": ["facts"],
                    },
                ]
            }
        )
    return json.dumps({"tasks": [], "done": True})


def worker_reply(call):
    if call.role == "worker:facts" and not call.tool_results:
        return AIMessage(content="", tool_calls=[{"id": "c1", "name": "lookup", "args": {"q": "prices"}}])
    return f"{call.role} answered " + "word " * 20


def must_not_be_called(call):
    raise AssertionError(f"the default provider got a {call.role} call")


def test_each_role_uses_its_own_provider_and_tokens_are_counted_per_task(tmp_path):
    planner = ScriptedProvider(planner_reply)
    cheap = ScriptedProvider(worker_reply)
    writer = ScriptedProvider(lambda call: "Final answer [facts] [think].")
    default = ScriptedProvider(worker_reply)  # only the analyst worker, which sets no provider, uses it
    agent = research_agent(
        workers=(Worker("search", "Searches", ("web",), provider=cheap), Worker("analyst", "Thinks")),
        planner_provider=planner,
        synthesis_provider=writer,
    )
    registry = Registry()
    registry.register(agent)
    runtime = Runtime(registry, default, Store(tmp_path / "r.sqlite"))
    try:
        runtime.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="research", text="Research prices"))
        assert runtime.wait("r1", 20)
        record = runtime.store.run("r1")
        events = runtime.all_events("r1")
        graph = runtime.graph("r1")
    finally:
        runtime.close()
    assert record["status"] == "completed" and record["reply"] == "Final answer [facts] [think]."
    assert set(planner.roles()) == {"planner"} and set(writer.roles()) == {"synthesis"}
    assert cheap.roles() == ["worker:facts", "worker:facts"] and default.roles() == ["worker:think"]
    assert planner.calls[0].structured and not writer.calls[0].structured
    done = {e.name: e.tokens for e in events if isinstance(e, GraphTaskEvent) and e.status == "done"}
    assert set(done) == {"facts", "think"} and all(tokens and tokens > 20 for tokens in done.values())
    assert graph is not None and {i: n.tokens for i, n in graph.tasks.items()} == done
    total = record["input_tokens"] + record["output_tokens"]
    assert sum(done.values()) < total  # the run also paid for planning and synthesis
    metrics = score({}, observation_from_events(events, seconds=1))["research"]
    assert metrics["task_tokens"] == sum(done.values())


def test_provider_reported_usage_is_used_for_task_tokens(tmp_path):
    def worker(call):
        return AIMessage(
            content="done", usage_metadata={"input_tokens": 70, "output_tokens": 5, "total_tokens": 75}
        )

    agent = research_agent(workers=(Worker("analyst", "Thinks", provider=ScriptedProvider(worker)),))
    registry = Registry()
    registry.register(agent)
    plans = iter(
        [json.dumps({"tasks": [{"id": "one", "question": "Question one"}]}), json.dumps({"done": True})]
    )
    default = ScriptedProvider(lambda call: next(plans) if call.role == "planner" else "Answer [one].")
    runtime = Runtime(registry, default, Store(tmp_path / "r.sqlite"))
    try:
        runtime.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="research", text="Research it"))
        assert runtime.wait("r1", 20)
        graph = runtime.graph("r1")
    finally:
        runtime.close()
    assert graph is not None and graph.tasks["one"].tokens == 75


def test_role_providers_are_validated():
    no_tools = ScriptedProvider(worker_reply, Capabilities(tool_calling=False))
    with pytest.raises(ValueError, match="Worker search has toolsets but its provider cannot call tools"):
        research_agent(workers=(Worker("search", "Searches", ("web",), provider=no_tools),))
    with pytest.raises(TypeError, match="The planner provider must implement chat"):
        research_agent(planner_provider="gpt-x")
    with pytest.raises(TypeError, match="The worker analyst provider must implement chat"):
        research_agent(workers=(Worker("analyst", "Thinks", provider=object()),))
    agent = research_agent(
        workers=(Worker("analyst", "Thinks", provider=no_tools),), synthesis_provider=no_tools
    )
    fallback = ScriptedProvider(worker_reply)
    assert agent.provider_for("worker:analyst", fallback) is no_tools
    assert agent.provider_for("synthesis", fallback) is no_tools
    assert agent.provider_for("planner", fallback) is fallback
    assert agent.workers[0] == Worker("analyst", "Thinks")  # providers do not take part in equality
