"""Declaring a research agent: who does the work (workers) and how far the graph may grow (limits)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..agents import AgentDefinition
from ..providers.base import Provider, capabilities_of

SLUG = re.compile(r"[a-z0-9][a-z0-9_-]{0,39}")


@dataclass(frozen=True)
class GraphLimits:
    """Hard bounds on a dynamic graph. The planner proposes; these decide what is accepted.

    ``max_tasks`` counts every task over the whole run, ``max_depth`` the longest chain of dependencies
    (a task with no dependencies has depth 1), ``max_rounds`` the planning rounds (each round adds tasks after
    seeing the results so far), ``max_new_per_round`` the tasks one round may add, ``max_parallel`` the tasks
    worked on at the same time, ``worker_max_steps`` the model turns one task may take, and ``result_chars``
    how much of each result the planner and the synthesis see. ``task_max_tokens`` caps the model tokens of
    one task (the run budget still caps them all), and ``max_retries`` is how many times the planner may run a
    failed task again. Once the run has used ``wrap_up_at`` of its token budget or of its time, it stops
    planning and starting tasks and answers from what it has, instead of failing at the hard limit. A
    follow-up in the same conversation starts from up to ``carry_over`` finished tasks of the previous
    research run (0 starts afresh); they do not count against ``max_tasks``.
    """

    max_tasks: int = 12
    max_depth: int = 3
    max_rounds: int = 4
    max_new_per_round: int = 6
    max_parallel: int = 4
    worker_max_steps: int = 6
    result_chars: int = 4000
    task_max_tokens: int | None = None
    max_retries: int = 1
    wrap_up_at: float = 0.8
    carry_over: int = 8
    max_nesting: int = 1

    def __post_init__(self) -> None:
        for name in (
            "max_tasks",
            "max_depth",
            "max_rounds",
            "max_new_per_round",
            "max_parallel",
            "worker_max_steps",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1.")
        if self.task_max_tokens is not None and self.task_max_tokens < 1:
            raise ValueError("task_max_tokens must be at least 1.")
        if not 0 < self.wrap_up_at <= 1:
            raise ValueError("wrap_up_at must be in (0, 1].")
        if self.max_nesting < 0:
            raise ValueError("max_nesting must not be negative.")
        if self.carry_over < 0:
            raise ValueError("carry_over must not be negative.")
        if self.max_retries < 0:
            raise ValueError("max_retries must not be negative.")
        if self.result_chars < 200:
            raise ValueError("result_chars must be at least 200.")


def _check_provider(provider: object, role: str) -> None:
    if not isinstance(provider, Provider):
        raise TypeError(f"The {role} provider must implement chat(); got {type(provider).__name__}.")


@dataclass(frozen=True)
class Worker:
    """A kind of task the planner can hand out: what it is for, which toolsets it uses and how to work.

    ``toolsets`` are ids of the agent's toolsets. A worker with none answers from the model alone (to compare,
    summarise or reason over the results of the tasks it depends on). ``provider`` gives the worker its own
    model (a cheap one for searches, say); by default it uses the runtime's. A ``deep`` worker can hand a
    sub-question to a nested research graph (``research_deeper``), at most ``limits.max_nesting`` levels down.
    """

    id: str
    description: str
    toolsets: tuple[str, ...] = ()
    instructions: str = ""
    deep: bool = False
    provider: Provider | None = field(default=None, compare=False, repr=False)


@dataclass(frozen=True)
class ResearchAgent(AgentDefinition):
    """An agent that answers by building a task graph at run time instead of following a fixed loop.

    A planner model breaks the request into tasks with dependencies, workers carry them out in parallel (with
    their tools, under the same policy, approvals and budgets as any run), the planner sees the results and
    may add tasks, and a synthesis step writes the answer from what was found. The shape of the graph is
    decided by the model on every run; ``limits`` bound it. ``context`` gives the domain framing shared by
    every step. With ``list_sources`` the answer ends with the sources (``ToolResult.sources``) of the tasks
    it cites, listed by the harness rather than written by the model. With ``review_plan`` no work starts
    until a person approves the plan through the approvals API; a rejection (and its note) sends the planner
    back. With ``check_answer`` a rule-based critic reads the first draft against the task results; gaps
    (uncited claims, figures in no result, open questions) buy one more planning round before the answer.
    With ``reuse_hours`` a task takes the result of an identical task finished within that time by any run of
    this agent, in any conversation; only tasks of workers that just read are reused (0, the default: never).
    """

    workers: tuple[Worker, ...] = ()
    limits: GraphLimits = field(default_factory=GraphLimits)
    planner_instructions: str = ""
    synthesis_instructions: str = ""
    list_sources: bool = False
    review_plan: bool = False
    check_answer: bool = False
    reuse_hours: float = 0
    planner_provider: Provider | None = field(default=None, compare=False, repr=False)
    synthesis_provider: Provider | None = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        if not self.workers:
            raise ValueError("A ResearchAgent needs at least one worker.")
        if not 0 <= self.reuse_hours <= 24 * 365:
            raise ValueError("reuse_hours must be between 0 and 8760 (a year).")
        ids = [worker.id for worker in self.workers]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate worker ids.")
        if bad := [i for i in ids if not SLUG.fullmatch(i)]:
            raise ValueError(f"Worker ids must be lowercase slugs: {', '.join(bad)}")
        known = {toolset.id for toolset in self.toolsets}
        for worker in self.workers:
            if missing := [t for t in worker.toolsets if t not in known]:
                raise ValueError(f"Worker {worker.id} uses unknown toolsets: {', '.join(missing)}")
            if worker.provider is not None:
                _check_provider(worker.provider, f"worker {worker.id}")
                if worker.toolsets and not capabilities_of(worker.provider).tool_calling:
                    raise ValueError(f"Worker {worker.id} has toolsets but its provider cannot call tools.")
        for role, provider in (("planner", self.planner_provider), ("synthesis", self.synthesis_provider)):
            if provider is not None:
                _check_provider(provider, role)

    def provider_for(self, role: str, default: Provider) -> Provider:
        """The provider of ``planner``, ``synthesis`` or ``worker:<id>``; ``default`` when none is set."""
        if role == "planner":
            chosen = self.planner_provider
        elif role == "synthesis":
            chosen = self.synthesis_provider
        else:
            chosen = self.worker(role.removeprefix("worker:")).provider
        return chosen or default

    def worker(self, worker_id: str | None) -> Worker:
        """The worker with this id; the first worker when ``None``."""
        if worker_id is None:
            return self.workers[0]
        for worker in self.workers:
            if worker.id == worker_id:
                return worker
        raise KeyError(worker_id)
