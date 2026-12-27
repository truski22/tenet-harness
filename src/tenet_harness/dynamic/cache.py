"""Reusing the results of finished research tasks across runs (``ResearchAgent.reuse_hours``).

The key is a digest of everything the worker would have been given: the agent, the worker, its full system
prompt, its toolsets, the question and the results of the tasks it depends on. A change to any of them is a
miss, so an agent whose ``context`` depends on the user or on the day never shares results across those.
Only case and spacing of the question are ignored: "C" and "C++", or "+3%" and "-3%", stay different.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime, timedelta
from typing import Any

from ..storage import RunStore


def task_key(agent: str, worker: str, system: str, toolsets: list[str], question: str, inputs: str) -> str:
    asked = " ".join(question.casefold().split())
    parts = [agent, worker, system, sorted(toolsets), asked, inputs]
    return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()


class TaskCache:
    """One research agent's finished tasks of the last ``hours``, kept in the run store."""

    def __init__(self, store: RunStore, agent_id: str, hours: float):
        self.store, self.agent_id, self.hours = store, agent_id, hours

    def _since(self) -> str:
        return (datetime.now(UTC) - timedelta(hours=self.hours)).isoformat()

    def get(self, key: str) -> dict[str, Any] | None:
        return self.store.cached_task(key, self._since())

    def put(self, key: str, run_id: str, thread_id: str, data: dict[str, Any]) -> None:
        """Keep a result, dropping this agent's expired ones."""
        self.store.cache_task(key, self.agent_id, run_id, thread_id, data, self._since())


__all__ = ["TaskCache", "task_key"]
