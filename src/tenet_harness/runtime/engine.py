"""Runtime: accepts runs, tracks the active ones and exposes control operations."""

import logging
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from threading import Event, Lock, Thread
from typing import Any

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite import SqliteSaver

from ..agents import Registry
from ..dynamic.plan import TaskGraph
from ..dynamic.replay import graph_from_events
from ..dynamic.spec import ResearchAgent
from ..errors import BusyError, RunRejected
from ..events import StoredEvent, load_events
from ..messages import Messages
from ..policy import Policy
from ..providers import Provider, capabilities_of
from ..redaction import Redactor, default_redact
from ..runs import RunRequest
from ..storage import RunStore, Store
from ..telemetry import NOOP_TRACER, Tracer
from .approvals import EXPIRED, ApprovalBroker
from .budget import Budget, start_of_day_utc
from .executor import RunExecutor
from .gate import ModelGate
from .governance import Governance
from .history import thread_messages, visible_history
from .loops import LoopPolicy
from .memory import MemoryWorker
from .retry import NO_RETRY, RetryPolicy

log = logging.getLogger(__name__)


@dataclass
class RunHandle:
    """A run that has been accepted and has not finished yet."""

    run_id: str
    thread_id: str
    cancel: Event = field(default_factory=Event)
    thread: Thread | None = None


class Runtime:
    """Facade over the run machinery.

    ``max_concurrent_runs`` bounds simultaneous runs (one per conversation at a time);
    ``model_concurrency`` bounds simultaneous model calls across runs and background jobs.
    The defaults (1 and 1) keep the original single-user behaviour.

    Governance: ``policy`` decides per tool call (allow / deny / require approval; the default policy
    allows everything except writes to external toolsets, which need approval). ``loop_policy`` stops
    agents that repeat themselves (``None`` disables it). ``budget`` limits model tokens. ``redact``
    masks arguments before they are stored or shown to an approver.

    ``tracer`` receives one span per run, model call and tool call (see :mod:`tenet_harness.telemetry`;
    ``tenet_harness.otel.OpenTelemetryTracer`` for OpenTelemetry). The default records nothing.

    ``context_window`` (tokens for prompt plus history) defaults to the provider's declared
    ``Capabilities.context_window``, then to 8192.

    Approvals are durable. If the runtime stops (or the process dies) while a run waits for a person,
    the run is suspended with its approval still pending. After a restart, ``resolve_approval`` resumes it
    from its checkpoint: an approved call runs exactly once, a rejected one is reported to the model.
    Requests older than ``approval_ttl`` seconds can no longer be approved after a restart. Resumed runs
    do not count against ``max_concurrent_runs`` (they finish work that was already accepted).
    """

    def __init__(
        self,
        registry: Registry,
        provider: Provider,
        store: RunStore,
        max_tools: int = 20,
        run_timeout: float = 300,
        context_window: int | None = None,
        messages: Messages = Messages(),
        recursion_limit: int = 45,
        max_concurrent_runs: int = 1,
        model_concurrency: int = 1,
        checkpointer: BaseCheckpointSaver[Any] | None = None,
        policy: Policy | None = None,
        approval_timeout: float = 600.0,
        loop_policy: LoopPolicy | None = LoopPolicy(),
        budget: Budget = Budget(),
        redact: Redactor = default_redact,
        approval_ttl: float = 86400.0,
        tracer: Tracer | None = None,
        retry: RetryPolicy | None = RetryPolicy(),
    ):
        if max_concurrent_runs < 1:
            raise ValueError("max_concurrent_runs must be at least 1.")
        self.registry, self.provider, self.store = registry, provider, store
        self.messages, self.recursion_limit = messages, recursion_limit
        self.max_concurrent_runs, self.budget = max_concurrent_runs, budget
        self.policy = policy or Policy()
        self.approval_ttl = approval_ttl
        self.stopping = Event()
        self.approvals = ApprovalBroker(store, messages, approval_timeout, self.stopping)
        self.gate = ModelGate(model_concurrency)
        self._lock = Lock()
        self._runs: dict[str, RunHandle] = {}
        self._exclusive = False
        self.connection: sqlite3.Connection | None = None
        if checkpointer is None:
            if not isinstance(store, Store):
                raise ValueError("Pass a checkpointer when the run store is not the SQLite Store.")
            self.connection = sqlite3.connect(store.path, check_same_thread=False, timeout=30)
            saver = SqliteSaver(self.connection)
            saver.setup()  # create tables now: lazy setup races when runs start together
            checkpointer = saver
        self.checkpointer = checkpointer
        self._executor = RunExecutor(
            registry,
            provider,
            store,
            self.checkpointer,
            self.gate,
            messages,
            self.config,
            max_tools,
            run_timeout,
            context_window or capabilities_of(provider).context_window or 8192,
            Governance(self.policy, self.approvals, store, redact, loop_policy),
            budget.max_tokens_per_run,
            tracer or NOOP_TRACER,
            retry or NO_RETRY,
        )
        self._memory = MemoryWorker(store, registry, self.gate, messages, lambda: bool(self._runs))
        self._memory.start()
        self._resume_decided()

    # --- conversations -------------------------------------------------------------------------

    def config(self, thread_id: str) -> RunnableConfig:
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": self.recursion_limit}

    def history(self, thread_id: str) -> list[dict[str, Any]]:
        return visible_history(thread_messages(self.checkpointer, self.config(thread_id)))

    def adopt_thread(self, thread_id: str, agent_id: str, title: str) -> bool:
        """Register a checkpointed thread that predates conversation metadata. Returns True if adopted."""
        if self.store.conversation(thread_id) or not self.checkpointer.get(self.config(thread_id)):
            return False
        self.store.touch(thread_id, agent_id, title)
        return True

    def delete_conversation(self, thread_id: str) -> None:
        with self.exclusive():
            self.checkpointer.delete_thread(thread_id)
            self.store.delete_thread(thread_id)

    # --- runs ----------------------------------------------------------------------------------

    @property
    def active_run_ids(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._runs)

    def submit(self, request: RunRequest) -> dict[str, Any]:
        if not request.text.strip():
            raise RunRejected("EMPTY_MESSAGE", self.messages.empty_message)
        existing = self.store.run(request.run_id)
        if existing:
            if (
                any(existing[key] != getattr(request, key) for key in ("agent_id", "thread_id"))
                or existing["user_text"] != request.text
            ):
                raise RunRejected("IDEMPOTENCY_CONFLICT", self.messages.idempotency_conflict)
            return existing
        self.registry.get(request.agent_id)
        self._check_daily_budget()
        conversation = self.store.conversation(request.thread_id)
        if conversation and conversation["agent_id"] != request.agent_id:
            raise RunRejected("OTHER_AGENT", self.messages.other_agent)
        with self._lock:
            if (
                self._exclusive
                or self.stopping.is_set()
                or len(self._runs) >= self.max_concurrent_runs
                or any(h.thread_id == request.thread_id for h in self._runs.values())
            ):
                raise BusyError(self.messages.busy)
            if any(a["thread_id"] == request.thread_id for a in self.store.approvals(status="pending")):
                raise RunRejected("APPROVAL_PENDING", self.messages.approval_pending)
            handle = RunHandle(request.run_id, request.thread_id)
            try:
                self.store.touch(request.thread_id, request.agent_id, request.text)
                self.store.new_run(request.run_id, request.agent_id, request.thread_id, request.text)
                self._runs[request.run_id] = handle
                handle.thread = Thread(
                    target=self._run, args=(request, handle), name=f"run-{request.run_id}", daemon=True
                )
                handle.thread.start()
            except Exception:
                self._runs.pop(request.run_id, None)
                raise
        created = self.store.run(request.run_id)
        if created is None:
            raise RuntimeError("Run record missing after creation.")
        return created

    def _check_daily_budget(self) -> None:
        limit = self.budget.max_tokens_per_day
        if limit is None:
            return
        used = self.store.usage_since(start_of_day_utc())
        if used["input_tokens"] + used["output_tokens"] >= limit:
            raise RunRejected("DAILY_BUDGET_EXCEEDED", self.messages.daily_budget_exceeded)

    # --- governance ----------------------------------------------------------------------------

    def pending_approvals(self) -> list[dict[str, Any]]:
        """Approval requests waiting for a decision, oldest first."""
        return self.store.approvals(status="pending")

    def resolve_approval(
        self, approval_id: str, approve: bool, actor: str = "human", note: str = ""
    ) -> dict[str, Any]:
        """Approve or reject a pending request. A waiting run continues immediately; a run suspended by a
        restart is resumed from its checkpoint. Raises ``RunRejected`` if the request is unknown, already
        resolved or (after a restart) older than ``approval_ttl``."""
        record = self.store.approval(approval_id)
        suspended = record is not None and not self._is_live(record["run_id"])
        if record and suspended and record["status"] == "pending" and self._age(record) > self.approval_ttl:
            expired = self.store.decide_approval(approval_id, EXPIRED, "system", "Too old to act on.")
            if expired:
                self._resume(expired)
            raise RunRejected("APPROVAL_STALE", self.messages.approval_stale)
        decided = self.approvals.resolve(approval_id, approve, actor, note)
        if suspended:
            self._resume(decided)
        return decided

    def _is_live(self, run_id: str) -> bool:
        with self._lock:
            return run_id in self._runs

    @staticmethod
    def _age(record: dict[str, Any]) -> float:
        return (datetime.now(UTC) - datetime.fromisoformat(record["requested_at"])).total_seconds()

    def _resume_decided(self) -> None:
        """Resume runs whose approval was decided but whose process died before they could continue."""
        for status in ("approved", "rejected", "expired", "cancelled"):
            for record in self.store.approvals(status=status):
                self._resume(record)

    def resume_research(self, run_id: str) -> dict[str, Any]:
        """Continue an interrupted research run (a crash or a stop left it ``interrupted``) from its events.

        Finished tasks keep their results; tasks that were running are run again when their worker only reads,
        and are marked failed otherwise. Raises ``RunRejected`` (``RUN_NOT_FOUND``, ``NOT_RESUMABLE``) or
        ``BusyError``.
        """
        run = self.store.run(run_id)
        if run is None:
            raise RunRejected("RUN_NOT_FOUND", self.messages.run_not_found)
        agent = self.registry.agents.get(run["agent_id"])
        if not isinstance(agent, ResearchAgent) or run["status"] != "interrupted":
            raise RunRejected("NOT_RESUMABLE", self.messages.not_resumable)
        request = RunRequest(
            run_id=run["id"], thread_id=run["thread_id"], agent_id=run["agent_id"], text=run["user_text"]
        )
        with self._lock:
            if (
                self._exclusive
                or self.stopping.is_set()
                or len(self._runs) >= self.max_concurrent_runs
                or any(h.thread_id == request.thread_id for h in self._runs.values())
            ):
                raise BusyError(self.messages.busy)
            handle = RunHandle(request.run_id, request.thread_id)
            self._runs[request.run_id] = handle
            handle.thread = Thread(
                target=self._run,
                args=(request, handle, {"resume": "research"}),
                name=f"resume-{request.run_id}",
                daemon=True,
            )
            handle.thread.start()
        resumed = self.store.run(run_id)
        assert resumed is not None
        return resumed

    def _resume(self, approval: dict[str, Any]) -> bool:
        """Continue a suspended run after its approval was decided. False if it cannot start now."""
        run = self.store.run(approval["run_id"])
        if run is None or run["status"] != "awaiting_approval":
            return False
        request = RunRequest(
            run_id=run["id"], thread_id=run["thread_id"], agent_id=run["agent_id"], text=run["user_text"]
        )
        with self._lock:
            if (
                self._exclusive
                or self.stopping.is_set()
                or any(h.thread_id == request.thread_id for h in self._runs.values())
            ):
                return False
            handle = RunHandle(request.run_id, request.thread_id)
            self._runs[request.run_id] = handle
            handle.thread = Thread(
                target=self._run,
                args=(request, handle, approval),
                name=f"resume-{request.run_id}",
                daemon=True,
            )
            handle.thread.start()
        return True

    def events(self, run_id: str, after: int = 0) -> list[StoredEvent]:
        """The run's typed events after sequence ``after`` (one page, as returned by the store).

        Events written by older versions are upgraded where possible; anything else comes back as an
        ``UnknownEvent`` rather than raising.
        """
        return load_events(self.store.events(run_id, after))

    def all_events(self, run_id: str) -> list[StoredEvent]:
        """Every event of the run, reading the store page by page."""
        events: list[StoredEvent] = []
        while page := self.events(run_id, events[-1].sequence if events else 0):
            events += page
        return events

    def graph(self, run_id: str, task: str | None = None) -> TaskGraph | None:
        """The task graph of a research run, rebuilt from its events (``None`` for other runs); with ``task``,
        the nested graph that deep task researched."""
        return graph_from_events(self.all_events(run_id), task)

    def audit_log(self, run_id: str | None = None) -> list[dict[str, Any]]:
        return self.store.audit_entries(run_id)

    def cancel(self, run_id: str) -> None:
        with self._lock:
            handle = self._runs.get(run_id)
        if handle:
            handle.cancel.set()

    def wait(self, run_id: str, timeout: float | None = None) -> bool:
        """Block until the run's worker thread ends. Returns True if the run is no longer active."""
        with self._lock:
            handle = self._runs.get(run_id)
        if handle is None or handle.thread is None:
            return True
        handle.thread.join(timeout)
        return not handle.thread.is_alive()

    def _run(self, request: RunRequest, handle: RunHandle, resume: dict[str, Any] | None = None) -> None:
        try:
            self._executor.run(request, handle.cancel, resume)
        finally:
            with self._lock:
                self._runs.pop(request.run_id, None)

    @contextmanager
    def exclusive(self) -> Iterator[None]:
        """Exclusive use of the runtime: no run active, none accepted and no model call in flight.

        Raises BusyError if a run is active. Use it to switch models or delete state safely.
        """
        with self._lock:
            if self._runs or self._exclusive:
                raise BusyError(self.messages.wait_for_run)
            self._exclusive = True
        try:
            with self.gate.drain():
                yield
        finally:
            with self._lock:
                self._exclusive = False

    def close(self) -> None:
        self.stopping.set()
        with self._lock:
            handles = list(self._runs.values())
        for handle in handles:
            handle.cancel.set()
        for handle in handles:
            if handle.thread:
                handle.thread.join()
        self._memory.stop()
        if self.connection:
            self.connection.close()
