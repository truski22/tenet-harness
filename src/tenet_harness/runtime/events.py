"""Run events: a closed set of typed event models, and emission for one run with token coalescing.

Every event a run can produce has its own pydantic model, discriminated by ``type``. Consumers parse stored
or streamed events with :func:`parse_event` and get a precise type back instead of a loose dictionary.
"""

from __future__ import annotations

from time import monotonic
from typing import Annotated, Any, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from ..storage import RunStore

ToolStatus = Literal["success", "clarification_required", "error"]
FinalStatus = Literal["completed", "failed", "cancelled"]
ApprovalOutcome = Literal["approved", "rejected", "expired", "cancelled"]


class Usage(BaseModel):
    """TokenEvent and call usage of a run, attached to its ``done`` event."""

    model_config = ConfigDict(frozen=True)

    input_tokens: int = 0
    output_tokens: int = 0
    model_calls: int = 0
    estimated_calls: int = 0


class ApprovalRequest(BaseModel):
    model_config = ConfigDict(frozen=True)

    approval_id: str
    effect: Literal["read", "write", "destructive"]
    args: dict[str, Any] = Field(default_factory=dict)
    rule_id: str | None = None


class ApprovalDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    approval_id: str
    decided_by: str | None = None


class BaseEvent(BaseModel):
    """Fields every run event carries."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = 1
    sequence: int = Field(ge=1)
    run_id: str
    thread_id: str


class StartEvent(BaseEvent):
    type: Literal["start"] = "start"


class ResumedEvent(BaseEvent):
    """A suspended run continued after its approval was decided."""

    type: Literal["resumed"] = "resumed"


class SuspendedEvent(BaseEvent):
    """The runtime stopped while the run awaited approval; the run continues once it is decided."""

    type: Literal["suspended"] = "suspended"


class ResetEvent(BaseEvent):
    """Tokens streamed so far belong to a turn that ended in tool calls; clients discard them."""

    type: Literal["reset"] = "reset"


class TokenEvent(BaseEvent):
    type: Literal["token"] = "token"
    text: str


class ToolStartEvent(BaseEvent):
    type: Literal["tool_start"] = "tool_start"
    name: str


class ToolResultEvent(BaseEvent):
    type: Literal["tool_result"] = "tool_result"
    name: str
    status: ToolStatus
    data: dict[str, Any] = Field(default_factory=dict)


class ReplyEvent(BaseEvent):
    type: Literal["reply"] = "reply"
    text: str


class MemoryQueuedEvent(BaseEvent):
    type: Literal["memory_queued"] = "memory_queued"


class MemorySavedEvent(BaseEvent):
    type: Literal["memory_saved"] = "memory_saved"
    data: Any = None


class MemoryFailedEvent(BaseEvent):
    type: Literal["memory_failed"] = "memory_failed"
    message: str


class WarningEvent(BaseEvent):
    type: Literal["warning"] = "warning"
    message: str


class ErrorEvent(BaseEvent):
    type: Literal["error"] = "error"
    message: str


class LoopDetectedEvent(BaseEvent):
    type: Literal["loop_detected"] = "loop_detected"
    message: str
    name: str | None = None


class BudgetExceededEvent(BaseEvent):
    type: Literal["budget_exceeded"] = "budget_exceeded"
    message: str


class ApprovalRequiredEvent(BaseEvent):
    type: Literal["approval_required"] = "approval_required"
    name: str
    message: str
    data: ApprovalRequest


class ApprovalResolvedEvent(BaseEvent):
    type: Literal["approval_resolved"] = "approval_resolved"
    name: str
    status: ApprovalOutcome
    data: ApprovalDecision


class DoneEvent(BaseEvent):
    """Always the last event of a run attempt."""

    type: Literal["done"] = "done"
    status: FinalStatus
    message: str | None = None
    data: Usage | None = None


EVENT_MODELS: tuple[type[BaseEvent], ...] = (
    StartEvent,
    ResumedEvent,
    SuspendedEvent,
    ResetEvent,
    TokenEvent,
    ToolStartEvent,
    ToolResultEvent,
    ReplyEvent,
    MemoryQueuedEvent,
    MemorySavedEvent,
    MemoryFailedEvent,
    WarningEvent,
    ErrorEvent,
    LoopDetectedEvent,
    BudgetExceededEvent,
    ApprovalRequiredEvent,
    ApprovalResolvedEvent,
    DoneEvent,
)
"""Every run event model, in no particular order."""

TypedRunEvent = Annotated[
    Union[
        StartEvent,
        ResumedEvent,
        SuspendedEvent,
        ResetEvent,
        TokenEvent,
        ToolStartEvent,
        ToolResultEvent,
        ReplyEvent,
        MemoryQueuedEvent,
        MemorySavedEvent,
        MemoryFailedEvent,
        WarningEvent,
        ErrorEvent,
        LoopDetectedEvent,
        BudgetExceededEvent,
        ApprovalRequiredEvent,
        ApprovalResolvedEvent,
        DoneEvent,
    ],
    Field(discriminator="type"),
]
"""Any run event. Narrow it with ``isinstance`` or ``match`` on the concrete classes."""

_ADAPTER: TypeAdapter[TypedRunEvent] = TypeAdapter(TypedRunEvent)

EVENT_TYPES: dict[str, type[BaseEvent]] = {
    model.model_fields["type"].default: model for model in EVENT_MODELS
}
"""Event ``type`` value to its model."""

TERMINAL_EVENT_TYPES = frozenset({"done", "suspended"})
"""Event types after which a run attempt produces no further events (memory events excepted)."""


def parse_event(payload: dict[str, Any]) -> TypedRunEvent:
    """Validate one stored or streamed event and return its typed model.

    Raises ``pydantic.ValidationError`` for an unknown ``type`` or a payload that does not match its model.
    """
    return _ADAPTER.validate_python(payload)


def parse_events(payloads: list[dict[str, Any]]) -> list[TypedRunEvent]:
    return [parse_event(payload) for payload in payloads]


def event_json_schema() -> dict[str, Any]:
    """JSON Schema of the event union, for clients in other languages."""
    return _ADAPTER.json_schema()


class EventEmitter:
    """Persists run events; consecutive tokens are merged to keep the event log small."""

    def __init__(self, store: RunStore, run_id: str, thread_id: str):
        self.store, self.run_id, self.thread_id = store, run_id, thread_id
        self._pending = ""
        self._last_token = monotonic()

    def __call__(self, kind: str, **kwargs) -> None:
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
