"""Execution of a single run, from accepted request to a finished, persisted outcome."""

import logging
from collections.abc import Callable
from threading import Event
from time import monotonic
from typing import Any, cast

from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import MessagesState

from ..agents import AgentDefinition, Registry
from ..dynamic.cache import TaskCache
from ..dynamic.executor import REVIEW, ResearchRun
from ..dynamic.replay import graph_from_events
from ..dynamic.spec import ResearchAgent
from ..errors import BudgetExceeded, Cancelled, LoopDetected, ModelUnavailable, PlanningFailed, Suspended
from ..events import StoredEvent, load_events
from ..messages import Messages
from ..providers import Provider
from ..runs import RunContext, RunRequest
from ..storage import RunStore
from ..telemetry import NOOP_TRACER, AttributeValue, Span, Tracer
from ..tools import Toolset
from .binding import ToolsetBinder, select_toolsets
from .budget import UsageMeter
from .events import EventEmitter
from .gate import ModelGate
from .governance import Governance
from .graph import AgentGraph, ModelNode, build_graph, invoke_with_retry
from .history import last_assistant_reply, thread_messages
from .retry import NO_RETRY, RetryPolicy
from .tool_executor import OUTCOME_UNKNOWN, ToolExecutor

log = logging.getLogger(__name__)


REVIEW_REASON = "The research plan needs a person's approval before any work starts."


class RunExecutor:
    """Runs one request to completion. Stateless between runs, so many can execute concurrently."""

    def __init__(
        self,
        registry: Registry,
        provider: Provider,
        store: RunStore,
        checkpointer: BaseCheckpointSaver[Any],
        gate: ModelGate,
        messages: Messages,
        config_for: Callable[[str], RunnableConfig],
        max_tools: int,
        run_timeout: float,
        context_window: int,
        governance: Governance,
        token_limit: int | None = None,
        tracer: Tracer = NOOP_TRACER,
        retry: RetryPolicy = NO_RETRY,
    ):
        self.retry = retry
        self.registry, self.provider, self.store, self.checkpointer = registry, provider, store, checkpointer
        self.gate, self.messages, self.config_for = gate, messages, config_for
        self.max_tools, self.run_timeout, self.context_window = max_tools, run_timeout, context_window
        self.governance, self.token_limit, self.tracer = governance, token_limit, tracer

    def run(self, request: RunRequest, cancel: Event, resume: dict[str, Any] | None = None) -> None:
        """Execute a run. With ``resume`` (a decided approval record) continue a suspended run instead."""
        attributes: dict[str, AttributeValue] = {
            "tenet.run.id": request.run_id,
            "tenet.thread.id": request.thread_id,
            "gen_ai.agent.id": request.agent_id,
            "tenet.run.resumed": resume is not None,
        }
        with self.tracer.span(f"invoke_agent {request.agent_id}", attributes) as span:
            meter = UsageMeter(self.token_limit, self.store.run(request.run_id) if resume else None)
            status = self._run(request, cancel, resume, span, meter)
            span.set_attribute("tenet.run.status", status)
            span.set_attribute("gen_ai.usage.input_tokens", meter.input_tokens)
            span.set_attribute("gen_ai.usage.output_tokens", meter.output_tokens)
            span.set_attribute("tenet.model.calls", meter.calls)
            if status == "failed":
                span.set_error("run failed")

    def _run(
        self, request: RunRequest, cancel: Event, resume: dict[str, Any] | None, span: Span, meter: UsageMeter
    ) -> str:
        """The run itself; returns its final status (``suspended`` when it waits for a restart)."""
        run_id, thread_id = request.run_id, request.thread_id
        emit = EventEmitter(self.store, run_id, thread_id)
        context = RunContext(
            run_id,
            thread_id,
            request.text,
            emit,
            cancel,
            monotonic() + self.run_timeout,
            tracer=self.tracer,
            span=span,
        )
        status = "failed"
        try:
            self.store.set_status(run_id, "running")
            emit("resumed" if resume else "start")
            reply, previous = self._execute(request, context, meter, resume)
            emit("reply", text=reply)
            agent = self.registry.get(request.agent_id)
            if agent.memorize:
                self._queue_memory(agent, request, previous, emit)
            emit("done", status="completed", data=meter.summary())
            self.store.finish(run_id, "completed", reply=reply)
            status = "completed"
        except Suspended:
            emit("suspended")  # the run stays awaiting_approval; resolving the approval resumes it
            status = "suspended"
        except Cancelled:
            emit("done", status="cancelled", message=self.messages.cancelled, data=meter.summary())
            self.store.finish(run_id, "cancelled")
            status = "cancelled"
        except (LoopDetected, BudgetExceeded) as exc:
            kind, text = (
                ("loop_detected", self.messages.loop_detected)
                if isinstance(exc, LoopDetected)
                else ("budget_exceeded", self.messages.budget_exceeded)
            )
            log.warning("Run %s stopped: %s (%s)", run_id, exc.code, exc)
            span.set_attribute("tenet.run.stop_reason", kind)
            self.store.audit(run_id, thread_id, kind, None, {"detail": str(exc)})
            emit(kind, message=text)
            emit("error", message=text)
            emit("done", status="failed", data=meter.summary())
            self.store.finish(run_id, "failed", error=text)
        except (ModelUnavailable, PlanningFailed) as exc:
            log.warning("Run %s failed: %s (%s)", run_id, exc.code, exc)
            text = (
                self.messages.model_unavailable
                if isinstance(exc, ModelUnavailable)
                else self.messages.planning_failed
            )
            span.set_attribute("tenet.run.stop_reason", exc.code.lower())
            span.set_attribute("error.type", exc.code)
            emit("error", message=text)
            emit("done", status="failed", data=meter.summary())
            self.store.finish(run_id, "failed", error=text)
        except Exception as exc:
            # Exception messages may contain prompt fragments; retain type and correlation ID only.
            log.error("Run %s failed (%s)", run_id, type(exc).__name__)
            span.set_attribute("error.type", type(exc).__name__)
            emit("error", message=self.messages.run_failed)
            emit("done", status="failed", data=meter.summary())
            self.store.finish(run_id, "failed", error=self.messages.run_failed)
        finally:
            self.store.record_usage(run_id, meter.input_tokens, meter.output_tokens, meter.calls)
        return status

    def _execute(
        self,
        request: RunRequest,
        context: RunContext,
        meter: UsageMeter,
        resume: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        """Prepare the turn, run the agent graph; returns (final reply, previous assistant reply)."""
        agent = self.registry.get(request.agent_id)
        config = self.config_for(request.thread_id)
        history = thread_messages(self.checkpointer, config)
        turn = next((i for i, m in enumerate(history) if m.id == request.run_id), len(history))
        previous = last_assistant_reply(history[:turn])
        context.check()
        policy_reply = agent.preflight(context) if agent.preflight and not resume else None
        base_prompt = "Runtime policy response."
        if not policy_reply:
            prompt = agent.context(context).content
            if not isinstance(prompt, str):
                raise TypeError("Agent context must be plain text.")
            base_prompt = prompt
        if isinstance(agent, ResearchAgent) and not policy_reply:
            # Any resumption (crash, shutdown, approval decided after a restart) continues from the events.
            prior = next(
                (m.id for m in reversed(history[:turn]) if isinstance(m, HumanMessage) and m.id), None
            )
            reply = self._research(agent, request, context, meter, previous, resumed=resume, prior_run=prior)
            self._record_turn(config, request, reply)
            return reply, previous
        toolsets = {ts.id: ts for ts in agent.toolsets if ts.always_on or ts.available()}
        binder = ToolsetBinder(
            self.provider, toolsets, base_prompt, self.context_window, expose_meta_tool=not policy_reply
        )
        active = [] if policy_reply else select_toolsets(agent, toolsets, request.text, history)
        binder.fit(active)
        log.info("Run %s toolsets: %s", request.run_id, ",".join(binder.binding.active) or "-")

        executor = ToolExecutor(context, binder, toolsets, self.max_tools, self.governance)
        graph = build_graph(
            ModelNode(context, binder, agent, self.gate, policy_reply, meter, self.retry, self.messages),
            executor.run,
            self.checkpointer,
        )
        if resume:
            self._answer_open_calls(graph, config, executor, resume, context)
            return self._stream(graph, config, None, context), previous
        self._repair_interrupted(graph, config)
        return self._stream(
            graph, config, {"messages": [HumanMessage(content=request.text, id=request.run_id)]}, context
        ), previous

    @staticmethod
    def _outstanding(graph: AgentGraph, config: RunnableConfig) -> dict[Any, Any]:
        """Tool calls in the checkpoint that no tool message has answered, in call order."""
        outstanding: dict[Any, Any] = {}
        for message in graph.get_state(config).values.get("messages", []):
            if isinstance(message, AIMessage):
                outstanding.update({c["id"]: c for c in message.tool_calls})
            elif isinstance(message, ToolMessage):
                outstanding.pop(message.tool_call_id, None)
        return outstanding

    def _research(
        self,
        agent: ResearchAgent,
        request: RunRequest,
        context: RunContext,
        meter: UsageMeter,
        previous: str,
        resumed: dict[str, Any] | None = None,
        prior_run: str | None = None,
    ) -> str:
        """Run a research agent: the model builds a task graph and works through it (see ``dynamic``)."""

        def invoke(model: Any, prompt: list[BaseMessage], ctx: RunContext, span: Span) -> AIMessage:
            return invoke_with_retry(model, prompt, ctx, self.gate, self.retry, self.messages, span)

        def bind_tools(
            ctx: RunContext, toolsets: dict[str, Toolset], base: str, provider: Provider
        ) -> tuple[Any, Callable[..., list[ToolMessage]], str]:
            binder = ToolsetBinder(provider, toolsets, base, self.context_window, expose_meta_tool=False)
            binder.fit(list(toolsets))
            tools = ToolExecutor(ctx, binder, toolsets, self.max_tools, self.governance)
            system = binder.binding.system.content
            return binder.binding.model, tools.run, system if isinstance(system, str) else base

        run = ResearchRun(
            agent,
            self.provider,
            context,
            invoke=invoke,
            add_usage=meter.add,
            check_budget=meter.check,
            bind_tools=bind_tools,
            previous=previous,
            usage=lambda: (meter.total, meter.limit),
            review=lambda ctx, plan: self.governance.approvals.review(ctx, REVIEW, plan, REVIEW_REASON),
        )
        if agent.reuse_hours:
            run.cache = TaskCache(self.store, agent.id, agent.reuse_hours)
        if resumed is not None:
            run.restore(self._all_events(request.run_id))
            if resumed.get("tool") == REVIEW and resumed.get("status") not in (None, "pending"):
                run.settle_review(str(resumed["status"]), str(resumed.get("note") or ""))
        elif (
            prior_run
            and agent.limits.carry_over
            and (earlier := graph_from_events(self._all_events(prior_run)))
        ):
            run.carry(earlier, prior_run)
        return run.execute(request.text)

    def _all_events(self, run_id: str) -> list[StoredEvent]:
        events: list[StoredEvent] = []
        while page := load_events(self.store.events(run_id, events[-1].sequence if events else 0)):
            events += page
        return events

    def _record_turn(self, config: RunnableConfig, request: RunRequest, reply: str) -> None:
        """Add a research turn to the conversation, so follow-up messages see the question and the answer."""

        def no_model(state: MessagesState) -> dict[str, list[AIMessage]]:
            return {"messages": []}

        graph = build_graph(no_model, lambda calls: [], self.checkpointer)
        self._repair_interrupted(graph, config)
        turn = [HumanMessage(content=request.text, id=request.run_id), AIMessage(content=reply)]
        graph.update_state(config, {"messages": turn}, as_node="agent")

    @classmethod
    def _repair_interrupted(cls, graph: AgentGraph, config: RunnableConfig) -> None:
        """Close tool calls left open by a crashed run so the model never replays a side effect."""
        outstanding = cls._outstanding(graph, config)
        if outstanding:
            graph.update_state(
                config,
                {
                    "messages": [
                        ToolMessage(content=OUTCOME_UNKNOWN, tool_call_id=key, status="error")
                        for key in outstanding
                    ]
                },
                as_node="tools",
            )

    @classmethod
    def _answer_open_calls(
        cls,
        graph: AgentGraph,
        config: RunnableConfig,
        executor: ToolExecutor,
        approval: dict[str, Any],
        context: RunContext,
    ) -> None:
        """Apply a decided approval to the suspended turn so the graph can continue from its checkpoint."""
        outstanding = cls._outstanding(graph, config)
        if approval["tool_call_id"] not in outstanding:
            raise ValueError("The suspended tool call is no longer in the conversation.")
        context.emit(
            "approval_resolved",
            name=approval["tool"],
            status=approval["status"],
            data={"approval_id": approval["id"], "decided_by": approval["decided_by"]},
        )
        graph.update_state(
            config, {"messages": executor.resume(list(outstanding.values()), approval)}, as_node="tools"
        )

    @staticmethod
    def _stream(
        graph: AgentGraph, config: RunnableConfig, payload: MessagesState | None, context: RunContext
    ) -> str:
        current = None
        for item in graph.stream(payload, config, stream_mode="messages"):
            # stream_mode="messages" yields (message chunk, metadata) pairs; the stubs do not narrow on it.
            chunk, meta = cast(tuple[BaseMessage, dict[str, Any]], item)
            context.check()
            if meta.get("langgraph_node") != "agent" or not isinstance(chunk, AIMessageChunk):
                continue
            if chunk.id != current:
                current = chunk.id
                context.emit("reset")
            if isinstance(chunk.content, str) and chunk.content:
                context.emit("token", text=chunk.content)
        final = graph.get_state(config).values["messages"][-1]
        if (
            not isinstance(final, AIMessage)
            or final.tool_calls
            or not isinstance(final.content, str)
            or not final.content.strip()
        ):
            raise ValueError("No final text answer returned.")
        context.check()
        return final.content.strip()

    def _queue_memory(
        self, agent: AgentDefinition, request: RunRequest, previous: str, emit: Callable[..., None]
    ) -> None:
        try:
            self.store.queue_memory(request.run_id, agent.id, request.thread_id, request.text, previous)
            emit("memory_queued")
        except ValueError:
            log.warning("Memory queue full for run %s", request.run_id)
            emit("memory_failed", message=self.messages.memory_queue_full)
