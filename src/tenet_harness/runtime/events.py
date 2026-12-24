"""Emission for one run, with token coalescing. The event models live in :mod:`tenet_harness.events`."""

from threading import Lock
from time import monotonic
from typing import Any

from ..events import *  # noqa: F403  # re-exported for code written against 0.1 (tenet_harness.runtime.events)
from ..events import __all__ as _model_names
from ..storage import RunStore

__all__ = [*_model_names, "EventEmitter"]


class EventEmitter:
    """Persists run events; consecutive tokens are merged to keep the event log small."""

    def __init__(self, store: RunStore, run_id: str, thread_id: str):
        self.store, self.run_id, self.thread_id = store, run_id, thread_id
        self._pending = ""
        self._last_token = monotonic()
        self._lock = Lock()  # research runs emit from parallel workers

    def __call__(self, kind: str, **kwargs: Any) -> None:
        with self._lock:
            self._emit(kind, kwargs)

    def _emit(self, kind: str, kwargs: dict[str, Any]) -> None:
        if kind == "token":
            self._pending += kwargs["text"]
            if len(self._pending) < 64 and monotonic() - self._last_token < 0.05:
                return
        if self._pending:
            self.store.event(self.run_id, self.thread_id, "token", text=self._pending)
            self._pending = ""
            self._last_token = monotonic()
        if kind == "token":
            return
        self.store.event(self.run_id, self.thread_id, kind, **kwargs)
