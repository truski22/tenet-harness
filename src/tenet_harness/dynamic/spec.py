"""Declaring a research agent: who does the work (workers) and how far the graph may grow (limits)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from ..agents import AgentDefinition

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
    failed task again.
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
        if self.max_retries < 0:
            raise ValueError("max_retries must not be negative.")
        if self.result_chars < 200:
            raise ValueError("result_chars must be at least 200.")


@dataclass(frozen=True)
class Worker:
    """A kind of task the planner can hand out: what it is for, which toolsets it uses and how to work.

    ``toolsets`` are ids of the agent's toolsets. A worker with none answers from the model alone (to compare,
    summarise or reason over the results of the tasks it depends on).
    """

    id: str
    description: str
    toolsets: tuple[str, ...] = ()
    instructions: str = ""


@dataclass(frozen=True)
class ResearchAgent(AgentDefinition):
    """An agent that answers by building a task graph at run time instead of following a fixed loop.

    A planner model breaks the request into tasks with dependencies, workers carry them out in parallel (with
    their tools, under the same policy, approvals and budgets as any run), the planner sees the results and
    may add tasks, and a synthesis step writes the answer from what was found. The shape of the graph is
    decided by the model on every run; ``limits`` bound it. ``context`` gives the domain framing shared by
    every step.
    """

    workers: tuple[Worker, ...] = ()
    limits: GraphLimits = field(default_factory=GraphLimits)
    planner_instructions: str = ""
    synthesis_instructions: str = ""

    def __post_init__(self) -> None:
        if not self.workers:
            raise ValueError("A ResearchAgent needs at least one worker.")
        ids = [worker.id for worker in self.workers]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate worker ids.")
        if bad := [i for i in ids if not SLUG.fullmatch(i)]:
            raise ValueError(f"Worker ids must be lowercase slugs: {', '.join(bad)}")
        known = {toolset.id for toolset in self.toolsets}
        for worker in self.workers:
            if missing := [t for t in worker.toolsets if t not in known]:
                raise ValueError(f"Worker {worker.id} uses unknown toolsets: {', '.join(missing)}")

    def worker(self, worker_id: str | None) -> Worker:
        """The worker with this id; the first worker when ``None``."""
        if worker_id is None:
            return self.workers[0]
        for worker in self.workers:
            if worker.id == worker_id:
                return worker
        raise KeyError(worker_id)
