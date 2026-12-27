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


def graph_from_events(
    events: Iterable[StoredEvent | dict[str, Any]], task: str | None = None
) -> TaskGraph | None:
    """The task graph recorded in ``events``, or ``None`` if they contain no planning (not a research run).

    ``task`` selects the nested graph a deep task researched (``"a"``, or ``"a/b"`` one level further down);
    by default the run's own graph. Tasks with a nested graph have ``subgraph`` set.
    """
    items = list(events)
    stream = [e if not isinstance(e, dict) else load_events([e])[0] for e in items]
    nested = {e.task for e in stream if isinstance(e, GraphPlanEvent) and e.task}
    stream = [e for e in stream if not isinstance(e, (GraphPlanEvent, GraphTaskEvent)) or e.task == task]
    graph: TaskGraph | None = None
    for event in stream:
        if isinstance(event, GraphPlanEvent):
            if graph is None:
                graph = TaskGraph(GraphLimits(), workers=())
            plan = event.data
            for item in plan.added:
                spec = TaskSpec.model_construct(
                    id=item.id,
                    question=item.question,
                    depends_on=list(item.depends_on),
                    worker=item.worker,
                    reason=item.reason,
                )
                graph.tasks[item.id] = TaskNode(spec, item.worker, plan.round, item.depth)
            for task_id in plan.retried:
                if task_id in graph.tasks:
                    retried = graph.tasks[task_id]
                    retried.status, retried.error, retried.result = "pending", "", ""
                    retried.attempts += 1
            graph.rounds.append(
                {
                    "round": plan.round,
                    "note": event.message or "",
                    "added": [item.id for item in plan.added],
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
                node.reused = event.reused.model_dump() if event.reused else None
            elif event.status == "failed":
                node.error = event.message or ""
    if graph is not None:
        prefix = f"{task}/" if task else ""
        for node in graph.tasks.values():
            node.subgraph = f"{prefix}{node.id}" in nested
    return graph
