"""Rebuilding a research run's task graph from its events, for the CLI, the HTTP API and dashboards.

The events are the record: ``graph_plan`` adds tasks (and says which were refused), ``graph_task`` moves a
task to ``running``, ``done`` (with its result) or ``failed``. Replaying them gives the same graph the run
built, whether the run is still going, finished long ago or ran in another process.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from ..events import GraphPlanEvent, GraphTaskEvent, StoredEvent, load_events
from .plan import TaskGraph, TaskNode, TaskSpec
from .spec import GraphLimits


def graph_from_events(events: Iterable[StoredEvent | dict[str, Any]]) -> TaskGraph | None:
    """The task graph recorded in ``events``, or ``None`` if they contain no planning (not a research run)."""
    items = list(events)
    stream = [e if not isinstance(e, dict) else load_events([e])[0] for e in items]
    graph: TaskGraph | None = None
    for event in stream:
        if isinstance(event, GraphPlanEvent):
            if graph is None:
                graph = TaskGraph(GraphLimits(), workers=())
            plan = event.data
            for task in plan.added:
                spec = TaskSpec.model_construct(
                    id=task.id,
                    question=task.question,
                    depends_on=list(task.depends_on),
                    worker=task.worker,
                    reason=task.reason,
                )
                graph.tasks[task.id] = TaskNode(spec, task.worker, plan.round, task.depth)
            for task_id in plan.retried:
                if task_id in graph.tasks:
                    retried = graph.tasks[task_id]
                    retried.status, retried.error, retried.result = "pending", "", ""
                    retried.attempts += 1
            graph.rounds.append(
                {
                    "round": plan.round,
                    "note": event.message or "",
                    "added": [task.id for task in plan.added],
                    "rejected": [{"id": r.id, "reason": r.reason} for r in plan.rejected],
                    "done": plan.done,
                }
            )
        elif isinstance(event, GraphTaskEvent) and graph is not None and event.name in graph.tasks:
            node = graph.tasks[event.name]
            node.status = event.status
            node.tokens += event.tokens or 0
            if event.status == "done":
                node.result = event.text or ""
                node.sources = [source.model_dump() for source in event.sources or []]
            elif event.status == "failed":
                node.error = event.message or ""
    return graph
