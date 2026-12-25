"""A rule-based critic for research answers: what a draft claims that the task results do not support.

No model judges the draft. The rules read the draft and the task graph:

- the draft cites no task although tasks finished, or cites tasks that did not finish;
- figures (numbers of two or more digits) appear in no finished task's result nor in the request;
- tasks failed, so their questions remain open (tasks rejected in review do not count).

A research run with ``check_answer`` runs this on its first draft; if it finds gaps and rounds remain, the
planner gets the gaps as feedback for one more round, and the answer is written again.
"""

from __future__ import annotations

import re

from .plan import TaskGraph

CITATION = re.compile(r"\[([a-z0-9][a-z0-9_-]{0,39})\]")
NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
REVIEW_REJECTION = "Rejected in review"


def answer_gaps(answer: str, graph: TaskGraph, request: str = "") -> list[str]:
    """The gaps in ``answer`` given what the tasks in ``graph`` found; empty when it holds up."""
    done = {node.id: node for node in graph.tasks.values() if node.status == "done"}
    cited = set(CITATION.findall(answer))
    gaps = []
    if done and not cited:
        gaps.append("The answer cites no task.")
    if unfinished := sorted(cited - done.keys()):
        gaps.append(f"The answer cites tasks that did not finish: {', '.join(unfinished)}.")
    evidence = request + "\n" + "\n".join(node.result for node in done.values())
    figures = sorted({n for n in NUMBER.findall(answer) if len(n) >= 2 and n not in evidence})
    if figures:
        gaps.append(f"These figures are in no task result: {', '.join(figures)}.")
    failed = [
        node.id
        for node in graph.tasks.values()
        if node.status == "failed" and node.round > 0 and not node.error.startswith(REVIEW_REJECTION)
    ]
    if failed:
        gaps.append(f"These tasks failed, so their questions are still open: {', '.join(failed)}.")
    return gaps


__all__ = ["answer_gaps"]
