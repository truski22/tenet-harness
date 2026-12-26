"""Deep research: a worker hands a sub-question to a nested graph, bounded in depth and size."""

import io
import json
import secrets
from collections.abc import Iterator
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import BaseModel
from starlette.testclient import TestClient

from tenet_harness import Effect, Registry, RunRequest, Runtime, Source, Store, Tool, ToolResult, Toolset
from tenet_harness.cli import describe, main
from tenet_harness.dynamic import GraphLimits, ResearchAgent, Worker
from tenet_harness.dynamic.executor import ResearchRun, nested_limits
from tenet_harness.events import GraphPlanEvent
from tenet_harness.server import create_app
from tenet_harness.testing import ScriptedProvider

TOKEN = secrets.token_urlsafe(24)
SUB = "Heat pumps in the Nordic countries"


class Query(BaseModel):
    q: str


def lookup(ctx, args):
    return ToolResult(status="success", data=f"{args.q}: found", sources=[Source(ref=f"kb/{args.q}")])


KB = Toolset("kb", "Knowledge base", (Tool("lookup", "Look up", Query, lookup),))


def agent(max_nesting=1, extra=()):
    return ResearchAgent(
        "research",
        "Research",
        "",
        (KB, *extra),
        lambda ctx: SystemMessage(content="Research."),
        workers=(
            Worker("explorer", "Explores broad questions", deep=True),
            Worker("search", "Looks things up", ("kb",)),
        ),
        limits=GraphLimits(max_nesting=max_nesting),
        list_sources=True,
    )


def nested_request(call):
    return f"Request: {SUB}" in call.text


def responder(call):
    if call.role == "planner":
        if nested_request(call):
            if "No tasks yet." in call.text:
                tasks = [
                    {"id": c, "question": f"Heat pumps in {c}", "worker": "search"}
                    for c in ("norway", "sweden")
                ]
                tasks += [
                    {"id": f"extra{i}", "question": f"Extra question {i}", "worker": "search"}
                    for i in range(4)
                ]
                return json.dumps({"tasks": tasks})
            return json.dumps({"done": True})
        if "No tasks yet." in call.text:
            return json.dumps(
                {"tasks": [{"id": "overview", "question": "Overview of heat pumps", "worker": "explorer"}]}
            )
        return json.dumps({"done": True})
    if call.role == "worker:overview":
        if not call.tool_results:
            assert "research_deeper" in call.tools
            args = {"question": SUB}
            return AIMessage(content="", tool_calls=[{"id": "d1", "name": "research_deeper", "args": args}])
        return "Overview: " + json.loads(call.tool_results[-1])["data"]["answer"]
    if call.role.startswith("worker:"):
        assert "research_deeper" not in call.tools  # only deep workers get it
        task = call.role.removeprefix("worker:")
        if not call.tool_results:
            return AIMessage(
                content="", tool_calls=[{"id": f"l-{task}", "name": "lookup", "args": {"q": task}}]
            )
        return f"{task} found"
    return "Nordic answer [norway] [sweden]." if nested_request(call) else "Answer [overview]."


class Streaming(BaseChatModel):
    @property
    def _llm_type(self) -> str:
        return "streaming"

    def _text(self, messages) -> str:
        return (
            "Nordic answer [norway] [sweden]."
            if f"Request: {SUB}" in messages[-1].content
            else "Answer [overview]."
        )

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=self._text(messages)))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        for word in self._text(messages).split(" "):
            piece = word + " "
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece))
            if run_manager:
                run_manager.on_llm_new_token(piece, chunk=chunk)
            yield chunk


class StreamingSynthesis(ScriptedProvider):
    def chat(self, structured: bool = False) -> Any:
        return super().chat(structured)

    def synthesis(self) -> Any:
        return Streaming()


def runtime_for(tmp_path, research_agent, provider):
    registry = Registry()
    registry.register(research_agent)
    return Runtime(registry, provider, Store(tmp_path / "r.sqlite"))


def run(runtime):
    runtime.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="research", text="Heat pumps in Europe?"))
    assert runtime.wait("r1", 20)
    return runtime.store.run("r1")


def test_a_deep_worker_researches_a_sub_question_in_a_nested_graph(tmp_path):
    provider = ScriptedProvider(responder)
    runtime = runtime_for(tmp_path, agent(), provider)
    try:
        record = run(runtime)
        events = runtime.all_events("r1")
        top, sub = runtime.graph("r1"), runtime.graph("r1", "overview")
        assert runtime.graph("r1", "search") is None
    finally:
        runtime.close()
    assert record["status"] == "completed"
    assert record["reply"] == "Answer [overview].\n\nSources:\n- [overview] kb/norway\n- [overview] kb/sweden"
    assert top is not None and list(top.tasks) == ["overview"] and top.tasks["overview"].subgraph
    assert top.tasks["overview"].result == "Overview: Nordic answer [norway] [sweden]."  # no sources appendix
    assert sub is not None and list(sub.tasks) == ["norway", "sweden", "extra0", "extra1"]  # nested limits: 4
    assert sub.tasks["norway"].sources == [{"ref": "kb/norway", "title": ""}]
    nested_plan = next(e for e in events if isinstance(e, GraphPlanEvent) and e.task == "overview")
    assert describe(nested_plan).startswith("[overview] ◆ plan round 1: +norway, +sweden")
    assert {r.reason for r in nested_plan.data.rejected} == {"task limit reached (4)"}
    tool_tasks = {e.task for e in events if e.type == "tool_start"}
    assert tool_tasks == {
        "overview",
        "overview/norway",
        "overview/sweden",
        "overview/extra0",
        "overview/extra1",
    }


def test_the_nested_synthesis_does_not_leak_into_the_streamed_answer(tmp_path):
    synthesis = Streaming()
    research_agent = agent()
    research_agent = ResearchAgent(
        research_agent.id,
        research_agent.name,
        "",
        research_agent.toolsets,
        research_agent.context,
        workers=research_agent.workers,
        limits=research_agent.limits,
        synthesis_provider=type("P", (), {"chat": lambda self, structured=False: synthesis})(),
    )
    runtime = runtime_for(tmp_path, research_agent, ScriptedProvider(responder))
    try:
        record = run(runtime)
        events = runtime.all_events("r1")
    finally:
        runtime.close()
    streamed = "".join(e.text for e in events if e.type == "token")
    assert streamed.strip() == record["reply"] == "Answer [overview]."
    assert all(e.task is None for e in events if e.type in ("token", "reset", "reply"))


def test_nesting_is_bounded(tmp_path):
    def no_deeper(call):
        if call.role == "worker:overview":
            assert "research_deeper" not in call.tools
            return "Answered directly."
        return responder(call)

    runtime = runtime_for(tmp_path, agent(max_nesting=0), ScriptedProvider(no_deeper))
    try:
        assert run(runtime)["status"] == "completed"
    finally:
        runtime.close()
    limits = nested_limits(GraphLimits(max_tasks=12, max_rounds=4, max_parallel=4, carry_over=8))
    assert (limits.max_tasks, limits.max_rounds, limits.max_parallel, limits.carry_over) == (4, 2, 2, 0)


def test_a_failing_nested_plan_fails_only_the_tool_call(tmp_path):
    def bad_nested_plan(call):
        if call.role == "planner" and nested_request(call):
            return "not a plan"
        if call.role == "worker:overview" and call.tool_results:
            result = json.loads(call.tool_results[-1])
            assert (
                result["status"] == "error"
                and result["message"] == "The nested research failed (PlanningFailed)."
            )
            return "Could not go deeper."
        return responder(call)

    runtime = runtime_for(tmp_path, agent(), ScriptedProvider(bad_nested_plan))
    try:
        record = run(runtime)
    finally:
        runtime.close()
    assert record["status"] == "completed"


def test_deep_workers_count_as_writers_when_any_tool_writes():
    def write(ctx, args):
        return ToolResult(status="success")

    writes = Toolset("ops", "Ops", (Tool("change", "Change", Query, write, Effect.WRITE),))
    run_ = ResearchRun(
        agent(extra=(writes,)),
        ScriptedProvider(responder),
        None,
        invoke=None,
        add_usage=None,
        check_budget=None,
        bind_tools=None,
    )
    assert not run_._read_only("explorer") and run_._read_only("search")


def test_cli_and_api_show_nested_graphs(tmp_path):
    runtime = runtime_for(tmp_path, agent(), ScriptedProvider(responder))
    client = TestClient(create_app(runtime, token=TOKEN))
    auth = {"Authorization": f"Bearer {TOKEN}"}
    try:
        run(runtime)
        top = client.get("/v1/runs/r1/graph", headers=auth).json()
        assert top["tasks"][0]["subgraph"] is True
        sub = client.get("/v1/runs/r1/graph?task=overview", headers=auth).json()
        assert [t["id"] for t in sub["tasks"]][:2] == ["norway", "sweden"]
        missing = client.get("/v1/runs/r1/graph?task=nope", headers=auth)
        assert missing.status_code == 404 and missing.json()["error"]["code"] == "NO_SUBGRAPH"
        assert "Open nested graph" in client.get("/ui/graph.js").text
    finally:
        client.close()
        runtime.close()
    out = io.StringIO()
    db = tmp_path / "r.sqlite"
    assert main(["graph", "r1", "--db", str(db), "--task", "overview", "--format", "outline"], out=out) == 0
    assert "- [done] norway (search): Heat pumps in norway" in out.getvalue()
    assert main(["graph", "r1", "--db", str(db), "--task", "nope"], out=io.StringIO()) == 2
