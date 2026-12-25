import typing

import pytest
from pydantic import ValidationError

from tenet_harness import RunEvent, parse_event, parse_events
from tenet_harness.runtime.events import (
    EVENT_MODELS,
    EVENT_TYPES,
    ApprovalRequiredEvent,
    ApprovalResolvedEvent,
    DoneEvent,
    StartEvent,
    TokenEvent,
    ToolResultEvent,
    Usage,
    event_json_schema,
)

HEADER = {"version": 1, "sequence": 1, "run_id": "r1", "thread_id": "t1"}


def test_every_event_type_has_exactly_one_model():
    declared = set(typing.get_args(RunEvent.model_fields["type"].annotation))
    assert set(EVENT_TYPES) == declared
    assert len(EVENT_MODELS) == len(declared)


@pytest.mark.parametrize("kind", sorted(EVENT_TYPES))
def test_each_model_round_trips_through_json(kind):
    model = EVENT_TYPES[kind]
    required = {
        name: {"text": "x", "name": "tool", "message": "m", "status": None}.get(name)
        for name, field in model.model_fields.items()
        if field.is_required() and name not in HEADER
    }
    samples = {
        "tool_result": {"status": "success", "name": "echo"},
        "done": {"status": "completed"},
        "approval_required": {
            "name": "close",
            "message": "needs a human",
            "data": {"approval_id": "a1", "effect": "write"},
        },
        "approval_resolved": {"name": "close", "status": "approved", "data": {"approval_id": "a1"}},
        "graph_plan": {
            "data": {
                "round": 1,
                "added": [{"id": "a", "question": "Why?", "worker": "w", "depth": 1}],
                "done": False,
            }
        },
        "graph_task": {"name": "a", "status": "done", "text": "found it"},
        "graph_check": {
            "message": "Another round.",
            "data": {"gaps": ["The answer cites no task."], "replan": True},
        },
        "model_retry": {
            "message": "retrying",
            "data": {"attempt": 1, "delay": 0.5, "error_type": "Overloaded"},
        },
    }
    payload = {**HEADER, "type": kind, **required, **samples.get(kind, {})}
    event = parse_event(payload)
    assert isinstance(event, model)
    assert parse_event(event.model_dump(mode="json")) == event


def test_parse_returns_the_precise_model():
    event = parse_event({**HEADER, "type": "token", "text": "hel"})
    assert isinstance(event, TokenEvent) and event.text == "hel"
    tool = parse_event(
        {**HEADER, "type": "tool_result", "name": "echo", "status": "error", "data": {"status": "error"}}
    )
    assert isinstance(tool, ToolResultEvent) and tool.status == "error"


def test_done_carries_typed_usage():
    done = parse_event(
        {
            **HEADER,
            "type": "done",
            "status": "completed",
            "data": {"input_tokens": 3, "output_tokens": 5, "model_calls": 1, "estimated_calls": 0},
        }
    )
    assert isinstance(done, DoneEvent) and done.data == Usage(input_tokens=3, output_tokens=5, model_calls=1)


def test_approval_payloads_are_typed():
    required = parse_event(
        {
            **HEADER,
            "type": "approval_required",
            "name": "close_ticket",
            "message": "External write",
            "data": {"approval_id": "a1", "effect": "write", "args": {"ticket": "OPS-1"}, "rule_id": None},
        }
    )
    assert isinstance(required, ApprovalRequiredEvent) and required.data.args == {"ticket": "OPS-1"}
    resolved = parse_event(
        {
            **HEADER,
            "type": "approval_resolved",
            "name": "close_ticket",
            "status": "expired",
            "data": {"approval_id": "a1", "decided_by": "system"},
        }
    )
    assert isinstance(resolved, ApprovalResolvedEvent) and resolved.data.decided_by == "system"


@pytest.mark.parametrize(
    "payload",
    [
        {**HEADER, "type": "nope"},
        {**HEADER, "type": "token"},
        {**HEADER, "type": "done", "status": "running"},
        {**HEADER, "type": "start", "unexpected": 1},
        {**HEADER, "type": "start", "sequence": 0},
        {**HEADER, "type": "approval_resolved", "name": "x", "status": "maybe", "data": {"approval_id": "a"}},
    ],
)
def test_invalid_events_are_rejected(payload):
    with pytest.raises(ValidationError):
        parse_event(payload)


def test_events_are_immutable():
    event = parse_event({**HEADER, "type": "start"})
    with pytest.raises(ValidationError):
        event.sequence = 2  # type: ignore[misc]


def test_parse_events_keeps_order():
    events = parse_events(
        [{**HEADER, "type": "start"}, {**HEADER, "sequence": 2, "type": "done", "status": "failed"}]
    )
    assert [type(e) for e in events] == [StartEvent, DoneEvent]


def test_json_schema_lists_every_type():
    schema = event_json_schema()
    assert schema["discriminator"]["propertyName"] == "type"
    assert set(schema["discriminator"]["mapping"]) == set(EVENT_TYPES)
