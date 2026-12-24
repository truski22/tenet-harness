"""Sources travel from tools to tasks to the answer of a research run."""

import json
from collections.abc import Iterator
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from pydantic import BaseModel

from tenet_harness import Registry, RunRequest, Runtime, Source, Store, Tool, ToolResult, Toolset
from tenet_harness.dynamic import GraphLimits, ResearchAgent, Worker
from tenet_harness.dynamic.executor import MAX_SOURCES
from tenet_harness.events import GraphTaskEvent, ToolResultEvent
from tenet_harness.testing import ScriptedProvider


class Query(BaseModel):
    q: str


def search(ctx, args):
    if args.q == "many":
        refs = [Source(ref=f"https://many.test/{i}") for i in range(MAX_SOURCES + 5)]
        return ToolResult(status="success", data="lots", sources=refs)
    if args.q == "broken":
        return ToolResult(status="error", message="down", sources=[Source(ref="https://broken.test")])
    shared = Source(ref="https://shared.test/report", title="Shared report")
    return ToolResult(
        status="success", data=f"about {args.q}", sources=[Source(ref=f"https://{args.q}.test"), shared]
    )


class StreamingAnswer(BaseChatModel):
    """Streams the synthesis in two pieces."""

    @property
    def _llm_type(self) -> str:
        return "streaming-answer"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs: Any) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Answer [alpha]."))])

    def _stream(self, messages, stop=None, run_manager=None, **kwargs: Any) -> Iterator[ChatGenerationChunk]:
        for piece in ("Answer ", "[alpha]."):
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece))
            if run_manager:
                run_manager.on_llm_new_token(piece, chunk=chunk)
            yield chunk


def run_research(tmp_path, tasks, answer, list_sources=True, synthesis=None):
    def responder(call):
        if call.role == "planner":
            if "No tasks yet." in call.text:
                return json.dumps({"tasks": [{"id": t, "question": f"Look up {t}"} for t in tasks]})
            return json.dumps({"done": True})
        if call.role == "synthesis":
            return answer
        task = call.role.removeprefix("worker:")
        if not call.tool_results:
            return AIMessage(
                content="", tool_calls=[{"id": f"c-{task}", "name": "search", "args": {"q": task}}]
            )
        if task == "broken":
            raise RuntimeError("the worker gives up")
        return f"Findings for {task}."

    agent = ResearchAgent(
        "research",
        "Research",
        "",
        (Toolset("web", "Web", (Tool("search", "Search", Query, search),)),),
        lambda ctx: SystemMessage(content="Research."),
        workers=(Worker("search", "Searches", ("web",)),),
        limits=GraphLimits(max_parallel=4),
        list_sources=list_sources,
        synthesis_provider=synthesis,
    )
    registry = Registry()
    registry.register(agent)
    runtime = Runtime(registry, ScriptedProvider(responder), Store(tmp_path / "r.sqlite"))
    try:
        runtime.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="research", text="Research it"))
        assert runtime.wait("r1", 20)
        return runtime.store.run("r1"), runtime.all_events("r1"), runtime.graph("r1")
    finally:
        runtime.close()


def test_the_answer_lists_the_sources_of_the_tasks_it_cites(tmp_path):
    record, events, graph = run_research(
        tmp_path, ["alpha", "beta", "gamma"], "Answer from [beta] and [alpha]."
    )
    assert record["reply"] == (
        "Answer from [beta] and [alpha].\n\nSources:\n"
        "- [beta] https://beta.test\n"
        "- [beta] https://shared.test/report — Shared report\n"
        "- [alpha] https://alpha.test"
    )  # in citation order, each source once, nothing from the uncited gamma task
    assert not [e for e in events if e.type == "token"]  # this model does not stream: the reply event is all
    done = {e.name: e.sources for e in events if isinstance(e, GraphTaskEvent) and e.status == "done"}
    assert [s.ref for s in done["gamma"] or []] == ["https://gamma.test", "https://shared.test/report"]
    assert graph is not None and graph.tasks["alpha"].sources[1] == {
        "ref": "https://shared.test/report",
        "title": "Shared report",
    }
    assert graph.to_dict()["tasks"][0]["sources"][0]["ref"] == "https://alpha.test"
    assert "  sources: https://alpha.test; https://shared.test/report (Shared report)" in graph.outline()
    tool_data = [e.data for e in events if isinstance(e, ToolResultEvent)]
    assert all("sources" in data for data in tool_data)


def test_streamed_answers_stream_their_sources_too(tmp_path):
    class Streaming:
        def chat(self, structured: bool = False) -> Any:
            return StreamingAnswer()

    record, events, _ = run_research(tmp_path, ["alpha"], "unused", synthesis=Streaming())
    streamed = "".join(e.text for e in events if e.type == "token")
    sources = "- [alpha] https://alpha.test\n- [alpha] https://shared.test/report — Shared report"
    assert record["reply"] == f"Answer [alpha].\n\nSources:\n{sources}"
    assert streamed == record["reply"]  # clients rebuilding the reply from tokens get the sources too


def test_failed_tasks_list_no_sources_and_each_task_keeps_at_most_the_cap(tmp_path):
    record, _, graph = run_research(tmp_path, ["broken", "many"], "See [broken] and [many].")
    assert (
        graph is not None and graph.tasks["broken"].status == "failed" and graph.tasks["broken"].sources == []
    )
    assert len(graph.tasks["many"].sources) == MAX_SOURCES
    assert record["reply"].count("- [many] ") == MAX_SOURCES and "broken.test" not in record["reply"]


def test_without_list_sources_the_answer_is_left_alone(tmp_path):
    record, _, graph = run_research(tmp_path, ["alpha"], "Answer [alpha].", list_sources=False)
    assert record["reply"] == "Answer [alpha]." and graph is not None and graph.tasks["alpha"].sources


def test_an_answer_citing_nothing_gets_no_sources_section(tmp_path):
    record, _, _ = run_research(tmp_path, ["alpha"], "An answer without citations.")
    assert record["reply"] == "An answer without citations."


def test_tool_results_without_sources_serialise_as_before():
    assert ToolResult(status="success", data=1).model_dump() == {
        "status": "success",
        "data": 1,
        "message": "",
    }
    cited = ToolResult(status="success", sources=[Source(ref="doc-1")])
    assert json.loads(cited.model_dump_json())["sources"] == [{"ref": "doc-1", "title": ""}]
