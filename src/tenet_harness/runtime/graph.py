"""The agent loop as a LangGraph graph: model node, tools node, and the edge between them."""

from typing import Any

from langchain_core.messages import AIMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ..agents import AgentDefinition
from ..runs import RunContext
from .binding import ToolsetBinder
from .budget import UsageMeter
from .gate import ModelGate
from .tool_executor import ToolExecutor


class ModelNode:
    """One model call over the trimmed history, limited by the shared model gate."""

    def __init__(
        self,
        context: RunContext,
        binder: ToolsetBinder,
        agent: AgentDefinition,
        gate: ModelGate,
        policy_reply: str | None,
        meter: UsageMeter,
    ):
        self.context, self.binder, self.agent = context, binder, agent
        self.gate, self.policy_reply, self.meter = gate, policy_reply, meter

    def __call__(self, state: MessagesState) -> dict[str, list[AIMessage]]:
        context = self.context
        context.check()
        if self.policy_reply:
            return {"messages": [AIMessage(content=self.policy_reply)]}
        binding = self.binder.binding
        history = trim_messages(
            state["messages"],
            max_tokens=binding.budget,
            token_counter=count_tokens_approximately,
            start_on="human",
            strategy="last",
        )
        if not history or history[-1] != state["messages"][-1]:
            raise ValueError("The latest message exceeds the context budget.")
        self.meter.check()
        prompt = [binding.system, *history]
        model = getattr(self.binder.provider, "model", None) or type(self.binder.provider).__name__
        attributes = {"gen_ai.operation.name": "chat", "gen_ai.request.model": str(model)}
        with context.tracer.span(f"chat {model}", attributes, parent=context.span) as span:
            before = (self.meter.input_tokens, self.meter.output_tokens)
            with self.gate.slot(context.check):
                result = binding.model.invoke(prompt)
            self.meter.add(prompt, result)
            span.set_attribute("gen_ai.usage.input_tokens", self.meter.input_tokens - before[0])
            span.set_attribute("gen_ai.usage.output_tokens", self.meter.output_tokens - before[1])
            span.set_attribute("tenet.model.tool_calls", len(result.tool_calls))
            span.set_attribute(
                "gen_ai.response.finish_reasons", ["tool_calls" if result.tool_calls else "stop"]
            )
        context.check()
        if result.tool_calls:
            self.meter.check()  # a final answer is never discarded for having crossed the limit
        if self.agent.finalize and not result.tool_calls and isinstance(result.content, str):
            checked = self.agent.finalize(context, result.content)
            if checked != result.content:
                context.emit("reset")
                result = result.model_copy(update={"content": checked})
        return {"messages": [result]}


AgentGraph = CompiledStateGraph[MessagesState, None, MessagesState, MessagesState]
"""The compiled agent loop: state, input and output are the message list."""


def build_graph(
    model_node: ModelNode, tools: ToolExecutor, checkpointer: BaseCheckpointSaver[Any] | None
) -> AgentGraph:
    graph = StateGraph(MessagesState)
    graph.add_node("agent", model_node)
    graph.add_node("tools", lambda state: {"messages": tools.run(state["messages"][-1].tool_calls)})
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", lambda s: "tools" if s["messages"][-1].tool_calls else END)
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer)
