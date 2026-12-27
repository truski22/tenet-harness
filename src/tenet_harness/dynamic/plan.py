"""The task graph a research run builds: what the planner may propose, and the rules for accepting it.

The planner answers each round with a :class:`PlanStep`. :meth:`TaskGraph.apply` accepts what fits and rejects
the rest with a reason the planner sees next round. Acceptance keeps the graph a DAG by construction: a task
may only depend on tasks that already exist, or that come earlier in the same step.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .spec import GraphLimits

TaskStatus = Literal["pending", "running", "done", "failed"]
TERMINAL: frozenset[str] = frozenset({"done", "failed"})


class TaskSpec(BaseModel):
    """One task as the planner proposes it."""

    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)

    id: str = Field(
        pattern=r"^[a-z0-9][a-z0-9_-]{0,39}$", description="Short unique slug, e.g. 'pricing-eu'."
    )
    question: str = Field(
        min_length=3, max_length=600, description="What this task must find out or produce."
    )
    depends_on: list[str] = Field(
        default_factory=list, max_length=8, description="Ids of tasks it needs first."
    )
    worker: str | None = Field(default=None, description="Worker id; the first worker when omitted.")
    reason: str = Field(default="", max_length=400, description="Why this task helps answer the request.")


class PlanStep(BaseModel):
    """The planner's answer for one round: tasks to add, and whether the research is complete."""

    model_config = ConfigDict(extra="ignore")

    tasks: list[TaskSpec] = Field(default_factory=list, max_length=20)
    retry: list[str] = Field(default_factory=list, max_length=20, description="Failed task ids to run again.")
    done: bool = False
    note: str = Field(default="", max_length=1000)


@dataclass
class TaskNode:
    spec: TaskSpec
    worker: str
    round: int
    depth: int
    status: TaskStatus = "pending"
    result: str = ""
    error: str = ""
    attempts: int = 1
    tokens: int = 0  # model tokens over every attempt
    sources: list[dict[str, str]] = field(default_factory=list)  # {"ref", "title"} cited by the task's tools
    subgraph: bool = False  # the task's worker researched a sub-question in a nested graph
    reused: dict[str, Any] | None = None  # {"run_id", "finished_at", "tokens"} of the run that did the work

    @property
    def id(self) -> str:
        return self.spec.id

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "question": self.spec.question,
            "depends_on": list(self.spec.depends_on),
            "worker": self.worker,
            "reason": self.spec.reason,
            "round": self.round,
            "depth": self.depth,
            "status": self.status,
            "result": self.result,
            "error": self.error,
            "attempts": self.attempts,
            "tokens": self.tokens,
            "sources": list(self.sources),
            "subgraph": self.subgraph,
            "reused": self.reused,
        }


@dataclass(frozen=True)
class Rejection:
    task_id: str
    reason: str


def _normalise(text: str) -> str:
    return re.sub(r"[\W_]+", " ", text.lower()).strip()


def _cite(source: dict[str, str]) -> str:
    return f"{source['ref']} ({source['title']})" if source.get("title") else source["ref"]


@dataclass
class TaskGraph:
    """Tasks keyed by id, in the order they were accepted."""

    limits: GraphLimits = field(default_factory=GraphLimits)
    workers: tuple[str, ...] = ("default",)
    tasks: dict[str, TaskNode] = field(default_factory=dict)
    rounds: list[dict[str, Any]] = field(default_factory=list)
    """Planning rounds as recorded in ``graph_plan`` events: round, note, refused tasks, done."""

    def apply(self, step: PlanStep, round_number: int) -> tuple[list[TaskNode], list[Rejection]]:
        """Accept the tasks of ``step`` that fit the rules and limits; reject the others with a reason."""
        accepted: list[TaskNode] = []
        rejected: list[Rejection] = []
        questions = {_normalise(t.spec.question): t.id for t in self.tasks.values()}
        for spec in step.tasks:
            reason = self._refusal(spec, len(accepted), questions)
            if reason:
                rejected.append(Rejection(spec.id, reason))
                continue
            depth = 1 + max((self.tasks[d].depth for d in spec.depends_on), default=0)
            if depth > self.limits.max_depth:
                rejected.append(
                    Rejection(spec.id, f"too deep (depth {depth}, limit {self.limits.max_depth})")
                )
                continue
            node = TaskNode(spec, spec.worker or self.workers[0], round_number, depth)
            self.tasks[node.id] = node
            questions[_normalise(spec.question)] = node.id
            accepted.append(node)
        return accepted, rejected

    def retry(self, task_ids: list[str]) -> tuple[list[TaskNode], list[Rejection]]:
        """Put failed tasks back in the queue, each at most ``limits.max_retries`` times."""
        retried: list[TaskNode] = []
        refused: list[Rejection] = []
        for task_id in dict.fromkeys(task_ids):
            node = self.tasks.get(task_id)
            if node is None:
                refused.append(Rejection(task_id, "cannot retry: unknown task"))
            elif node.status != "failed":
                refused.append(Rejection(task_id, f"cannot retry: the task is {node.status}"))
            elif node.attempts > self.limits.max_retries:
                refused.append(Rejection(task_id, f"cannot retry: retried {self.limits.max_retries} time(s)"))
            else:
                node.status, node.error, node.result = "pending", "", ""
                node.attempts += 1
                retried.append(node)
        return retried, refused

    def _refusal(self, spec: TaskSpec, accepted_now: int, questions: dict[str, str]) -> str | None:
        if spec.id in self.tasks:
            return "duplicate id"
        if self.counted >= self.limits.max_tasks:
            return f"task limit reached ({self.limits.max_tasks})"
        if accepted_now >= self.limits.max_new_per_round:
            return f"too many new tasks this round (limit {self.limits.max_new_per_round})"
        if spec.worker is not None and spec.worker not in self.workers:
            return f"unknown worker {spec.worker!r} (available: {', '.join(self.workers)})"
        if unknown := [d for d in spec.depends_on if d not in self.tasks]:
            return f"unknown dependencies: {', '.join(unknown)}"
        if spec.id in spec.depends_on:
            return "depends on itself"
        if (same := questions.get(_normalise(spec.question))) is not None:
            return f"same question as task {same}"
        return None

    def ready(self) -> list[TaskNode]:
        """Pending tasks whose dependencies have all finished (done or failed), oldest first."""
        return [
            node
            for node in self.tasks.values()
            if node.status == "pending"
            and all(self.tasks[d].status in TERMINAL for d in node.spec.depends_on)
        ]

    def finish(self, task_id: str, result: str = "", error: str = "") -> TaskNode:
        node = self.tasks[task_id]
        node.status = "failed" if error else "done"
        node.result = result[: self.limits.result_chars]
        node.error = error
        return node

    @property
    def settled(self) -> bool:
        """No task is pending or running."""
        return all(node.status in TERMINAL for node in self.tasks.values())

    def dependency_results(self, node: TaskNode) -> list[TaskNode]:
        return [self.tasks[d] for d in node.spec.depends_on]

    @property
    def counted(self) -> int:
        """Tasks that count against ``max_tasks``: those planned in this run, not those carried over."""
        return sum(node.round > 0 for node in self.tasks.values())

    def outline(self) -> str:
        """The graph so far as the planner and the synthesis read it."""
        if not self.tasks:
            return "No tasks yet."
        lines = []
        for node in self.tasks.values():
            after = f" (after {', '.join(node.spec.depends_on)})" if node.spec.depends_on else ""
            origin = ", earlier turn" if node.round == 0 else ""
            lines.append(f"- [{node.status}] {node.id} ({node.worker}{origin}){after}: {node.spec.question}")
            if node.status == "done":
                lines.append("  result: " + node.result.replace("\n", "\n  "))
                if node.sources:
                    lines.append("  sources: " + "; ".join(_cite(source) for source in node.sources))
            elif node.status == "failed":
                lines.append(f"  failed: {node.error}")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {"tasks": [node.to_dict() for node in self.tasks.values()], "rounds": list(self.rounds)}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def to_mermaid(self) -> str:
        """A Mermaid flowchart: one node per task (styled by status), one edge per dependency."""
        lines = ["flowchart TD"]
        for node in self.tasks.values():
            label = node.spec.question if len(node.spec.question) <= 60 else node.spec.question[:57] + "..."
            safe = label.replace('"', "'").replace("<", "&lt;").replace(">", "&gt;")
            lines.append(f'  {_mermaid_id(node.id)}["{node.id}<br/>{safe}"]:::{node.status}')
        for node in self.tasks.values():
            lines.extend(f"  {_mermaid_id(d)} --> {_mermaid_id(node.id)}" for d in node.spec.depends_on)
        lines += [
            "  classDef pending fill:#eee,stroke:#999",
            "  classDef running fill:#fff3c4,stroke:#c9a400",
            "  classDef done fill:#d9f2d9,stroke:#3a7d3a",
            "  classDef failed fill:#f8d7da,stroke:#a33",
        ]
        return "\n".join(lines)


def _mermaid_id(task_id: str) -> str:
    return "t_" + task_id.replace("-", "_")
