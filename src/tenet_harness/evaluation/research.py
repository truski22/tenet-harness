"""Rule-based checks for research runs: did the dynamic graph cover the question, and is the answer grounded?

A research run leaves a task graph behind (rebuilt from its events). These checks read that graph and the
final reply, so a suite can hold a planner to account the same way it holds a chat agent to its tools:

- ``covers``: regular expressions for the sub-questions that must be investigated. Each must match the id or
  question of at least one task that finished. The share found is the *coverage*.
- ``min_tasks`` / ``max_tasks`` / ``max_rounds``: the size of the investigation.
- ``no_failed``: no task may end failed.
- ``cites``: the reply cites tasks as ``[task-id]``, cites at least one, and every citation names a task that
  finished. ``cites: all`` also requires every finished task to be cited.
- ``grounded``: every number of two or more digits in the reply appears in a finished task's result.
- ``sourced``: every task the reply cites is backed by sources: its own (``ToolResult.sources``), or, for a
  task that reasons over others without tools, those of every finished task it depends on.
"""

from __future__ import annotations

import re
from typing import Any

CITATION = re.compile(r"\[([a-z0-9][a-z0-9_-]{0,39})\]")
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
KNOWN_RULES = frozenset(
    {"covers", "min_tasks", "max_tasks", "max_rounds", "no_failed", "cites", "grounded", "sourced"}
)


def research_metrics(graph: dict[str, Any], reply: str, covers: list[str] | None = None) -> dict[str, Any]:
    """Numbers that describe one research run, whatever the case requires."""
    tasks = graph.get("tasks", [])
    done = [task for task in tasks if task["status"] == "done"]
    cited = set(CITATION.findall(reply))
    done_ids = {task["id"] for task in done}
    by_id = {task["id"]: task for task in tasks}
    metrics: dict[str, Any] = {
        "tasks": len(tasks),
        "rounds": sum(entry.get("round", 1) > 0 for entry in graph.get("rounds", [])),
        "carried": sum(task.get("round", 1) == 0 for task in tasks),
        "failed": sum(task["status"] == "failed" for task in tasks),
        "retried": sum(task.get("attempts", 1) > 1 for task in tasks),
        "max_depth": max((task["depth"] for task in tasks), default=0),
        "reused": sum(bool(task.get("reused")) for task in tasks),
        "saved_tokens": sum((task.get("reused") or {}).get("tokens", 0) for task in tasks),
        "task_tokens": sum(task.get("tokens", 0) for task in tasks),
        "citations": sorted(cited),
        "cited_share": round(len(cited & done_ids) / len(done_ids), 3) if done_ids else None,
        "sourced_share": round(sum(_backed(task, by_id) for task in done) / len(done), 3) if done else None,
        "sources": len({source["ref"] for task in done for source in task.get("sources", [])}),
    }
    if covers:
        found = [pattern for pattern in covers if _covered(pattern, done)]
        metrics["covered"] = len(found)
        metrics["coverage"] = round(len(found) / len(covers), 3)
        metrics["uncovered"] = [pattern for pattern in covers if pattern not in found]
    return metrics


def _backed(task: dict[str, Any], by_id: dict[str, dict[str, Any]], depth: int = 0) -> bool:
    """Whether a finished task rests on sources: its own, or all of its finished dependencies'."""
    if task.get("sources"):
        return True
    deps = [by_id[d] for d in task.get("depends_on", []) if d in by_id and by_id[d]["status"] == "done"]
    return bool(deps) and depth < 50 and all(_backed(dep, by_id, depth + 1) for dep in deps)


def _covered(pattern: str, tasks: list[dict[str, Any]]) -> bool:
    return any(re.search(pattern, f"{task['id']} {task['question']}", re.I) for task in tasks)


def research_problems(rules: dict[str, Any], graph: dict[str, Any] | None, reply: str) -> list[str]:
    """What the run got wrong against ``rules`` (an ``expect.research`` mapping). Empty when it passes."""
    unknown = sorted(set(rules) - KNOWN_RULES)
    if unknown:
        return [f"unknown research rule(s) {unknown}"]
    if graph is None:
        return ["the run built no task graph"]
    metrics = research_metrics(graph, reply, rules.get("covers"))
    tasks = graph.get("tasks", [])
    done = {task["id"]: task for task in tasks if task["status"] == "done"}
    problems = []
    if metrics.get("uncovered"):
        problems.append(f"no finished task covers {metrics['uncovered']}")
    if "min_tasks" in rules and metrics["tasks"] < rules["min_tasks"]:
        problems.append(f"{metrics['tasks']} task(s), expected at least {rules['min_tasks']}")
    if "max_tasks" in rules and metrics["tasks"] > rules["max_tasks"]:
        problems.append(f"{metrics['tasks']} task(s), expected at most {rules['max_tasks']}")
    if "max_rounds" in rules and metrics["rounds"] > rules["max_rounds"]:
        problems.append(f"{metrics['rounds']} planning round(s), expected at most {rules['max_rounds']}")
    if rules.get("no_failed") and metrics["failed"]:
        failed = [task["id"] for task in tasks if task["status"] == "failed"]
        problems.append(f"failed task(s) {failed}")
    if rules.get("cites"):
        cited = set(metrics["citations"])
        if not cited:
            problems.append("the reply cites no task")
        if unknown_cited := sorted(cited - done.keys()):
            problems.append(f"the reply cites unknown or unfinished task(s) {unknown_cited}")
        if rules["cites"] == "all" and (uncited := sorted(done.keys() - cited)):
            problems.append(f"the reply does not cite {uncited}")
    if rules.get("sourced"):
        cited = set(metrics["citations"]) & done.keys()
        by_id = {task["id"]: task for task in tasks}
        if unsourced := sorted(task_id for task_id in cited if not _backed(done[task_id], by_id)):
            problems.append(f"cited task(s) without sources {unsourced}")
    if rules.get("grounded"):
        evidence = "\n".join(task["result"] for task in done.values())
        ungrounded = sorted({n for n in NUMBER.findall(reply) if len(n) >= 2 and n not in evidence})
        if ungrounded:
            problems.append(f"numbers not found in any task result: {ungrounded}")
    return problems
