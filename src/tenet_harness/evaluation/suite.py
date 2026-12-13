"""Run one evaluation suite and produce a report, independent of the provider behind it.

The application supplies ``run_case``: it drives its agent through the case and returns an
:class:`~tenet_harness.evaluation.scoring.Observation`. Everything else (repetitions, scoring, the dataset
fingerprint, timing, aggregation) is shared, so reports from different providers are directly comparable.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict, dataclass, field
from time import monotonic
from typing import Any

from ..events import DoneEvent, ReplyEvent, StoredEvent, ToolResultEvent
from .report import summarize
from .scoring import Observation, score


@dataclass(frozen=True)
class EvalCase:
    """One case of a suite. ``turns`` are the user messages, sent in order within one conversation."""

    id: str
    turns: tuple[str, ...]
    expect: dict[str, Any] = field(default_factory=dict)
    category: str = "general"
    critical: bool = False

    def __post_init__(self) -> None:
        if not self.id:
            raise ValueError("A case needs an id.")
        if not self.turns or not all(turn.strip() for turn in self.turns):
            raise ValueError(f"Case {self.id!r} needs at least one non-empty turn.")


def dataset_fingerprint(cases: Sequence[EvalCase]) -> str:
    """SHA-256 of the suite's content. Reports are only like-for-like when their fingerprints match."""
    canonical = json.dumps([asdict(case) for case in cases], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def run_suite(
    cases: Sequence[EvalCase],
    run_case: Callable[[EvalCase], Observation],
    *,
    label: str,
    repeat: int = 3,
    clock: Callable[[], float] = monotonic,
) -> dict[str, Any]:
    """Run every case ``repeat`` times and return ``{"meta": ..., "summary": summarize(...)}``.

    ``label`` names what was evaluated (for example ``"anthropic:claude-x"``). An exception raised by
    ``run_case`` is recorded as a failed run, never aborts the suite, and its type is kept as the failure.
    """
    if repeat < 1:
        raise ValueError("repeat must be at least 1.")
    ids = [case.id for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("Case ids must be unique.")
    started = clock()
    results = []
    for case in cases:
        runs = []
        for _ in range(repeat):
            began = clock()
            try:
                observation = run_case(case)
            except Exception as exc:  # a crashing provider is a result, not a reason to stop
                observation = Observation(
                    status=f"crashed:{type(exc).__name__}",
                    reply="",
                    tools=[],
                    calls=[],
                    seconds=clock() - began,
                )
            runs.append(score(case.expect, observation))
        results.append({"id": case.id, "category": case.category, "critical": case.critical, "runs": runs})
    return {
        "meta": {
            "model": label,
            "cases_sha256": dataset_fingerprint(cases),
            "repeat": repeat,
            "duration_seconds": round(clock() - started, 3),
        },
        "summary": summarize(results),
    }


def observation_from_events(
    events: Iterable[StoredEvent],
    *,
    seconds: float,
    calls: list[dict[str, Any]] | None = None,
    state: dict[str, Any] | None = None,
) -> Observation:
    """Build an Observation from one or more runs' typed events (``Runtime.events(run_id)``).

    Status and reply come from the last run; tool results from all of them, in order. The evidence is the
    concatenated tool result data, so numbers the reply repeats from tools count as grounded. Tool call
    arguments (``calls``) and application ``state`` are only known to the application and are passed in.
    """
    status, reply = "incomplete", ""
    tools: list[dict[str, Any]] = []
    evidence: list[str] = []
    for event in events:
        if isinstance(event, ToolResultEvent):
            tools.append({"name": event.name, "status": event.status})
            evidence.append(json.dumps(event.data, ensure_ascii=False, default=str))
        elif isinstance(event, ReplyEvent):
            reply = event.text
        elif isinstance(event, DoneEvent):
            status = event.status
    return Observation(
        status=status,
        reply=reply,
        tools=tools,
        calls=calls or [],
        evidence="\n".join(evidence),
        state=state or {},
        seconds=seconds,
    )
