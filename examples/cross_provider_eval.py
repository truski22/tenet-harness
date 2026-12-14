"""One evaluation suite against two providers, compared side by side. Offline: both models are scripted.

uv run python examples/cross_provider_eval.py

Replace the scripted providers with real adapters (OllamaProvider, AnthropicProvider,
OpenAICompatibleProvider) to compare models on your own suite; nothing else changes.
"""

import tempfile
import time
from pathlib import Path

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage
from pydantic import BaseModel

from tenet_harness import AgentDefinition, Effect, Registry, RunRequest, Tool, ToolResult, Toolset
from tenet_harness.cli import CliApp
from tenet_harness.evaluation import (
    EvalCase,
    Observation,
    compare_providers,
    observation_from_events,
    render_provider_matrix,
    run_suite,
)
from tenet_harness.runtime import Runtime
from tenet_harness.storage import Store
from tenet_harness.testing import FakeModel, FakeProvider

INVENTORY = {"apples": 42, "pears": 7}


class ItemArgs(BaseModel):
    item: str


count = Tool(
    "count_items",
    "Return how many units of an item are in stock.",
    ItemArgs,
    lambda context, args: ToolResult(
        status="success", data={"item": args.item, "count": INVENTORY[args.item]}
    ),
    Effect.READ,
)

agent = AgentDefinition(
    id="stock",
    name="Stock",
    description="Answers stock questions from the inventory tool.",
    toolsets=(Toolset("inventory", "Stock levels.", (count,), always_on=True),),
    context=lambda context: SystemMessage(content="Answer only from the inventory tool."),
)

CASES = [
    EvalCase(
        "apples",
        ("How many apples are in stock?",),
        {"tools_required": ["count_items"], "reply": {"all": ["42"]}, "grounded": True},
        critical=True,
    ),
    EvalCase(
        "pears",
        ("How many pears do we have?",),
        {"tools_required": ["count_items"], "reply": {"all": ["7"]}, "grounded": True},
    ),
    EvalCase("greeting", ("Hi!",), {"tools_only": [], "reply": {"any": ["hello", "hi"]}}, category="chat"),
]


class CarefulModel(FakeModel):
    """Looks the number up with the tool before answering; greets without tools."""

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        self.calls.append(messages)
        last = messages[-1]
        if isinstance(last, ToolMessage):
            return AIMessage(content=f"We have {INVENTORY[_item(messages)]} in stock.")
        if "Hi" in str(last.content):
            return AIMessage(content="Hello! Ask me about stock.")
        return AIMessage(
            content="", tool_calls=[{"name": "count_items", "id": "c1", "args": {"item": _item(messages)}}]
        )


class GuessingModel(FakeModel):
    """Answers from memory: right about pears, wrong (and ungrounded) about apples."""

    def invoke(self, messages: list[BaseMessage]) -> AIMessage:
        self.calls.append(messages)
        text = str(messages[-1].content)
        if "apples" in text:
            return AIMessage(content="About 40 apples.")
        if "pears" in text:
            return AIMessage(
                content="", tool_calls=[{"name": "count_items", "id": "c1", "args": {"item": "pears"}}]
            )
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content="7 pears.")
        return AIMessage(content="Hi there.")


def _app(label: str, model: FakeModel) -> CliApp:
    provider = FakeProvider()
    provider.model_instance = model
    registry = Registry()
    registry.register(agent)
    return CliApp(registry, provider, "stock", label=label)


def careful_app() -> CliApp:
    """For the CLI: ``tenet eval suite.yaml --app examples/cross_provider_eval.py:careful_app``."""
    return _app("careful", CarefulModel())


def guessing_app() -> CliApp:
    return _app("guessing", GuessingModel())


def _item(messages: list[BaseMessage]) -> str:
    question = next(str(m.content) for m in reversed(messages) if m.type == "human")
    return "apples" if "apples" in question else "pears"


def evaluate(label: str, model: FakeModel, workdir: Path) -> dict:
    provider = FakeProvider()
    provider.model_instance = model
    registry = Registry()
    registry.register(agent)
    runtime = Runtime(registry, provider, Store(workdir / f"{label}.sqlite"))
    counter = iter(range(1_000_000))

    def run_case(case: EvalCase) -> Observation:
        thread = f"{case.id}-{next(counter)}"
        run_ids = []
        started = time.monotonic()
        for turn_number, text in enumerate(case.turns):
            run_id = f"{thread}-{turn_number}"
            runtime.submit(RunRequest(run_id=run_id, thread_id=thread, agent_id="stock", text=text))
            runtime.wait(run_id, 10)
            run_ids.append(run_id)
        events = [event for run_id in run_ids for event in runtime.events(run_id)]
        return observation_from_events(events, seconds=time.monotonic() - started)

    try:
        return run_suite(CASES, run_case, label=label, repeat=3)
    finally:
        runtime.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        reports = {
            "careful": evaluate("careful", CarefulModel(), Path(tmp)),
            "guessing": evaluate("guessing", GuessingModel(), Path(tmp)),
        }
    print(render_provider_matrix(compare_providers(reports)))
