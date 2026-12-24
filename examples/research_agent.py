"""A research agent whose task graph is planned by the model at run time; runs offline with a scripted model.

uv run python examples/research_agent.py
uv run tenet run examples/research_agent.py:app "How are heat pumps doing in Spain and Norway?" --db r.sqlite
uv run tenet graph <run_id> --db r.sqlite          # the graph the run built, as Mermaid

The scripted "model" below plays planner, workers and synthesis so the example needs no network. It still
shows the dynamic part: the second planning round only exists because a finding is disputed. For real research
swap ``scripted_model()`` for ``OpenAICompatibleProvider(...)`` or ``AnthropicProvider(...)`` and the search
tool for a real one; nothing else changes.
"""

import json
import re
import tempfile
import time
from pathlib import Path

from langchain_core.messages import AIMessage, SystemMessage
from pydantic import BaseModel

from tenet_harness import Registry, RunRequest, Source, Tool, ToolResult, Toolset
from tenet_harness.cli import CliApp
from tenet_harness.dynamic import GraphLimits, ResearchAgent, Worker
from tenet_harness.runtime import TERMINAL, Runtime
from tenet_harness.storage import Store
from tenet_harness.testing import ScriptedCall, ScriptedProvider

KNOWLEDGE = {
    "spain": "Spain: heat pump sales grew 12% in 2025 (source: kb/es-2025). Subsidy covers 40% of cost.",
    "norway": "Norway: 2 of 3 homes use heat pumps (source: kb/no-2025). Market growth is disputed: "
    "one survey says flat, another says +8%.",
    "norway-growth": "Norway growth, official statistics: +3% in 2025 (source: kb/ssb-2025).",
}
SOURCES = {
    "spain": Source(ref="kb/es-2025", title="Spanish heat pump market report"),
    "norway": Source(ref="kb/no-2025", title="Norwegian housing survey"),
    "norway-growth": Source(ref="kb/ssb-2025", title="Statistics Norway"),
}


class Search(BaseModel):
    query: str


def search(context, args: Search) -> ToolResult:
    keys = [key for key in KNOWLEDGE if key in args.query.lower()]
    return ToolResult(
        status="success",
        data=[KNOWLEDGE[key] for key in keys] or ["no results"],
        sources=[SOURCES[key] for key in keys],  # research runs list these under the answer
    )


kb = Toolset(
    "kb", "Search the energy knowledge base.", (Tool("kb_search", "Search", Search, search),), external=True
)

agent = ResearchAgent(
    id="research",
    name="Energy research",
    description="Researches energy markets by planning its own task graph.",
    toolsets=(kb,),
    context=lambda context: SystemMessage(content="You research residential energy markets."),
    workers=(
        Worker("search", "Finds facts in the knowledge base", toolsets=("kb",)),
        Worker("analyst", "Compares and reconciles findings; no tools"),
    ),
    limits=GraphLimits(max_tasks=8, max_rounds=3, max_parallel=3),
    list_sources=True,
)


def plan(*tasks: dict, done: bool = False, note: str = "") -> str:
    return json.dumps({"tasks": list(tasks), "done": done, "note": note})


def respond(call: ScriptedCall) -> str | AIMessage:
    """Stands in for a real model. A real planner reads the same prompt and decides the same way."""
    if call.role == "planner":
        if "No tasks yet." in call.text:
            return plan(
                {"id": "spain", "question": "Heat pump market in Spain"},
                {"id": "norway", "question": "Heat pump market in Norway"},
                {
                    "id": "compare",
                    "question": "Compare both markets",
                    "depends_on": ["spain", "norway"],
                    "worker": "analyst",
                },
                note="One task per country in parallel, then a comparison.",
            )
        if "disputed" in call.text and "norway-growth" not in call.text:
            return plan(
                {
                    "id": "norway-growth",
                    "question": "Official Norway heat pump growth figure",
                    "reason": "The Norway result reports conflicting growth figures.",
                },
                note="Resolve the disputed figure before answering.",
            )
        return plan(done=True, note="Enough to answer.")
    if call.role.startswith("worker:"):
        task = call.role.split(":", 1)[1]
        if task == "compare":
            return "Spain is growing fast (+12%) from a low base; Norway is saturated (2 of 3 homes)."
        if not call.tool_results:
            return AIMessage(
                content="", tool_calls=[{"id": f"q-{task}", "name": "kb_search", "args": {"query": task}}]
            )
        hits = json.loads(call.tool_results[-1])["data"]
        return " ".join(hits)
    cited = sorted(set(re.findall(r"\] ([a-z-]+) \(", call.text)))
    return (
        "Spain's heat pump market grew 12% in 2025 with a 40% subsidy, while Norway is saturated "
        "(2 of 3 homes) and grew 3% according to official statistics, settling a disputed figure. "
        + " ".join(f"[{c}]" for c in cited)
    )


def scripted_model() -> ScriptedProvider:
    return ScriptedProvider(respond)


def app() -> CliApp:
    """Entry point for the ``tenet`` CLI."""
    registry = Registry()
    registry.register(agent)
    return CliApp(registry, scripted_model(), "research", label="research-scripted")


if __name__ == "__main__":
    registry = Registry()
    registry.register(agent)
    with tempfile.TemporaryDirectory() as tmp:
        store = Store(Path(tmp) / "research.sqlite")
        runtime = Runtime(registry, scripted_model(), store)
        runtime.submit(
            RunRequest(run_id="r1", thread_id="t1", agent_id="research", text="Heat pumps: Spain vs Norway?")
        )
        while store.run("r1")["status"] not in TERMINAL:
            time.sleep(0.05)
        print(store.run("r1")["reply"])
        graph = runtime.graph("r1")
        assert graph is not None
        print(graph.to_mermaid())
        print([(r["round"], r["added"]) for r in graph.rounds])
        runtime.close()
