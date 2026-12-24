"""The agent loop as a LangGraph graph: model node, tools node, and the edge between them."""

import logging
from collections.abc import Callable
from time import monotonic
from typing import Any, Protocol

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.graph.state import CompiledStateGraph

from ..agents import AgentDefinition
from ..errors import ModelUnavailable
from ..messages import Messages
from ..runs import RunContext
from ..telemetry import Span
from .binding import ToolsetBinder
from .budget import UsageMeter
from .gate import ModelGate
from .retry import NO_RETRY, RetryPolicy

log = logging.getLogger(__name__)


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
        retry: RetryPolicy = NO_RETRY,
        messages: Messages = Messages(),
    ):
        self.context, self.binder, self.agent = context, binder, agent
        self.gate, self.policy_reply, self.meter = gate, policy_reply, meter
        self.retry, self.messages = retry, messages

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
            result = self._invoke(binding.model, prompt, span)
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

    def _invoke(self, model: Any, prompt: list[BaseMessage], span: Span) -> AIMessage:
        return invoke_with_retry(model, prompt, self.context, self.gate, self.retry, self.messages, span)


def invoke_with_retry(
    model: Any,
    prompt: list[BaseMessage],
    context: RunContext,
    gate: ModelGate,
    policy: RetryPolicy,
    messages: Messages,
    span: Span,
) -> AIMessage:
    """Call the model, retrying transient failures within the policy and the run deadline.

    The model slot is released while waiting, so a backoff never blocks other runs. A cancel interrupts the
    wait. Streamed tokens of a failed attempt are discarded by clients: the retry starts a new message, which
    the executor announces with a ``reset`` event.
    """
    attempt = 1
    while True:
        try:
            with gate.slot(context.check):
                result: AIMessage = model.invoke(prompt)
            return result
        except Exception as exc:
            if not policy.retry_on(exc):
                raise
            error_type = type(exc).__name__
            if attempt >= policy.max_attempts:
                raise ModelUnavailable(f"{error_type} after {attempt} attempts") from exc
            delay = policy.delay(attempt, exc)
            if monotonic() + delay >= context.deadline:
                raise ModelUnavailable(f"{error_type}; no time left to retry") from exc
            # The error message may echo the prompt; only its type is logged and emitted.
            log.warning(
                "Model call for run %s failed (%s); retry in %.1fs", context.run_id, error_type, delay
            )
            span.set_attribute("tenet.model.retries", attempt)
            context.emit(
                "model_retry",
                message=messages.model_retry,
                data={"attempt": attempt, "delay": round(delay, 3), "error_type": error_type},
            )
            context.cancel.wait(delay)
            context.check()
            attempt += 1


class AgentNode(Protocol):
    """The model step of the agent loop (``ModelNode``, or a stand-in when only recording a turn)."""

    def __call__(self, state: MessagesState) -> dict[str, list[AIMessage]]: ...


AgentGraph = CompiledStateGraph[MessagesState, None, MessagesState, MessagesState]
"""The compiled agent loop: state, input and output are the message list."""


def build_graph(
    model_node: AgentNode,
    run_tools: Callable[[list[dict[str, Any]]], list[ToolMessage]],
    checkpointer: BaseCheckpointSaver[Any] | None,
) -> AgentGraph:
    """The agent loop. Other kinds of run (research graphs) reuse it to record a turn in the conversation."""
    graph = StateGraph(MessagesState)
    graph.add_node("agent", model_node)
    graph.add_node("tools", lambda state: {"messages": run_tools(state["messages"][-1].tool_calls)})
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", lambda s: "tools" if s["messages"][-1].tool_calls else END)
    graph.add_edge("tools", "agent")
    return graph.compile(checkpointer=checkpointer)
