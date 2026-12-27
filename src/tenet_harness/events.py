"""Run events: a closed set of typed event models, discriminated by ``type``.

Stores validate every event against these models before persisting it, and consumers parse stored or streamed
events with :func:`parse_event` (strict) or :func:`load_event` (tolerant of events written by older versions).
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

__all__ = [
    "EVENT_MODELS",
    "EVENT_TYPES",
    "TERMINAL_EVENT_TYPES",
    "ApprovalDecision",
    "ApprovalOutcome",
    "ApprovalRequest",
    "ApprovalRequiredEvent",
    "ApprovalResolvedEvent",
    "BaseEvent",
    "BudgetExceededEvent",
    "DoneEvent",
    "ErrorEvent",
    "FinalStatus",
    "GraphCheck",
    "GraphCheckEvent",
    "GraphPlan",
    "GraphPlanEvent",
    "GraphRejection",
    "GraphReuse",
    "GraphTask",
    "GraphTaskEvent",
    "LoopDetectedEvent",
    "MemoryFailedEvent",
    "MemoryQueuedEvent",
    "MemorySavedEvent",
    "ModelRetryEvent",
    "ReplyEvent",
    "ResetEvent",
    "ResumedEvent",
    "RetryInfo",
    "Source",
    "StartEvent",
    "StoredEvent",
    "SuspendedEvent",
    "TokenEvent",
    "ToolResultEvent",
    "ToolStartEvent",
    "ToolStatus",
    "TypedRunEvent",
    "UnknownEvent",
    "Usage",
    "WarningEvent",
    "build_event",
    "event_json_schema",
    "event_payload",
    "load_event",
    "load_events",
    "parse_event",
    "parse_events",
]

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
    effect: Literal["read", "write", "destructive", "review"]  # review: a research plan, not a tool call
    args: dict[str, Any] = Field(default_factory=dict)
    rule_id: str | None = None


class ApprovalDecision(BaseModel):
    model_config = ConfigDict(frozen=True)

    approval_id: str
    decided_by: str | None = None


class RetryInfo(BaseModel):
    """Why and when a model call is retried: the attempt that failed, the wait and the error's type name."""

    model_config = ConfigDict(frozen=True)

    attempt: int = Field(ge=1)
    delay: float = Field(ge=0)
    error_type: str


class BaseEvent(BaseModel):
    """Fields every run event carries."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Literal[1] = 1
    sequence: int = Field(ge=1)
    run_id: str
    thread_id: str
    task: str | None = None  # in research runs: the graph task the event belongs to (tool calls of a worker)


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


class ModelRetryEvent(BaseEvent):
    """A model call failed transiently and will be retried after ``data.delay`` seconds."""

    type: Literal["model_retry"] = "model_retry"
    message: str
    data: RetryInfo


class Source(BaseModel):
    """Where a finding comes from: a URL or a document reference, with an optional title."""

    ref: str = Field(min_length=1, max_length=500)
    title: str = Field(default="", max_length=300)


class GraphTask(BaseModel):
    """A task the planner added to a research graph."""

    model_config = ConfigDict(frozen=True)

    id: str
    question: str
    depends_on: list[str] = Field(default_factory=list)
    worker: str
    depth: int = Field(ge=1)
    reason: str = ""


class GraphRejection(BaseModel):
    model_config = ConfigDict(frozen=True)

    id: str
    reason: str


class GraphPlan(BaseModel):
    """One planning round: the tasks accepted, those refused and why, and whether planning is complete."""

    model_config = ConfigDict(frozen=True)

    round: int = Field(ge=0)  # 0: tasks carried over from the previous research run in the thread
    added: list[GraphTask] = Field(default_factory=list)
    retried: list[str] = Field(default_factory=list)
    rejected: list[GraphRejection] = Field(default_factory=list)
    done: bool = False


class GraphPlanEvent(BaseEvent):
    """The planner of a research run added tasks to its graph (or decided it has enough)."""

    type: Literal["graph_plan"] = "graph_plan"
    message: str | None = None
    data: GraphPlan


class GraphCheck(BaseModel):
    model_config = ConfigDict(frozen=True)

    gaps: list[str] = Field(default_factory=list)
    replan: bool = False


class GraphCheckEvent(BaseEvent):
    """The answer check of a research run: the gaps found in the draft and whether another round follows."""

    type: Literal["graph_check"] = "graph_check"
    message: str | None = None
    data: GraphCheck


class GraphReuse(BaseModel):
    """The earlier run a research task's result was taken from, instead of doing the work again."""

    model_config = ConfigDict(frozen=True)

    run_id: str
    finished_at: str
    tokens: int = 0  # what the work cost then, and was saved now


class GraphTaskEvent(BaseEvent):
    """A research task started (``running``) or finished: ``done`` (result in ``text``) or ``failed``."""

    type: Literal["graph_task"] = "graph_task"
    name: str
    status: Literal["running", "done", "failed"]
    text: str | None = None
    message: str | None = None
    tokens: int | None = None  # model tokens the attempt used (reported by the provider, else estimated)
    sources: list[Source] | None = None  # what the task's tools cited, for a finished task
    reused: GraphReuse | None = None  # the result comes from an earlier run (``reuse_hours``)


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
    ModelRetryEvent,
    GraphPlanEvent,
    GraphTaskEvent,
    GraphCheckEvent,
    ApprovalRequiredEvent,
    ApprovalResolvedEvent,
    DoneEvent,
)
"""Every run event model, in no particular order."""

TypedRunEvent = Annotated[
    StartEvent
    | ResumedEvent
    | SuspendedEvent
    | ResetEvent
    | TokenEvent
    | ToolStartEvent
    | ToolResultEvent
    | ReplyEvent
    | MemoryQueuedEvent
    | MemorySavedEvent
    | MemoryFailedEvent
    | WarningEvent
    | ErrorEvent
    | LoopDetectedEvent
    | BudgetExceededEvent
    | ModelRetryEvent
    | GraphPlanEvent
    | GraphTaskEvent
    | GraphCheckEvent
    | ApprovalRequiredEvent
    | ApprovalResolvedEvent
    | DoneEvent,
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


class UnknownEvent(BaseModel):
    """An event this version cannot describe (written by a newer or much older version). Kept, not dropped."""

    model_config = ConfigDict(frozen=True)

    type: str
    sequence: int = 0
    run_id: str = ""
    thread_id: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)


StoredEvent = TypedRunEvent | UnknownEvent
"""What :func:`load_event` returns: a typed event, or an :class:`UnknownEvent` that could not be upgraded."""


def build_event(sequence: int, run_id: str, thread_id: str, kind: str, data: dict[str, Any]) -> TypedRunEvent:
    """Validate a new event before it is persisted. Raises ``ValidationError`` if it matches no model."""
    return parse_event(
        {"version": 1, "sequence": sequence, "run_id": run_id, "thread_id": thread_id, "type": kind, **data}
    )


def event_payload(event: BaseEvent) -> dict[str, Any]:
    """The JSON-compatible dictionary stores persist and return. Unset optional fields are omitted."""
    return event.model_dump(mode="json", exclude_none=True)


def load_event(payload: dict[str, Any]) -> StoredEvent:
    """Parse a stored event, tolerating events written by older versions.

    Fields a model does not know are dropped and a missing ``version`` is assumed to be 1. If the event still
    does not validate, or its type is unknown, an :class:`UnknownEvent` holding the raw payload is returned
    instead of raising, so one odd row never makes a whole run's history unreadable.
    """
    try:
        return parse_event(payload)
    except ValidationError:
        pass
    model = EVENT_TYPES.get(str(payload.get("type")))
    if model is not None:
        known = {
            key: value for key, value in payload.items() if key in model.model_fields and value is not None
        }
        known.setdefault("version", 1)
        try:
            return model.model_validate(known)  # type: ignore[return-value]  # model is a member of the union
        except ValidationError:
            pass
    return UnknownEvent(
        type=str(payload.get("type", "")),
        sequence=payload.get("sequence", 0) if isinstance(payload.get("sequence"), int) else 0,
        run_id=str(payload.get("run_id", "")),
        thread_id=str(payload.get("thread_id", "")),
        payload=dict(payload),
    )


def load_events(payloads: list[dict[str, Any]]) -> list[StoredEvent]:
    return [load_event(payload) for payload in payloads]
