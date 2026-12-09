import json
import sqlite3
from contextlib import closing

from langchain_core.messages import AIMessage, SystemMessage
from pydantic import BaseModel

from tenet_harness import (
    AgentDefinition,
    Registry,
    RunRequest,
    Runtime,
    Store,
    Tool,
    ToolResult,
    Toolset,
    UnknownEvent,
    load_events,
)
from tenet_harness.events import DoneEvent, StartEvent, TokenEvent, ToolResultEvent, ToolStartEvent, Usage
from tenet_harness.testing import FakeProvider


class EchoArgs(BaseModel):
    text: str


def test_runtime_events_are_typed_end_to_end(tmp_path):
    echo = Tool("echo", "Echo.", EchoArgs, lambda ctx, args: ToolResult(status="success", data=args.text))
    registry = Registry()
    registry.register(
        AgentDefinition(
            "a",
            "A",
            "",
            (Toolset("echo", "Echo text.", (echo,), always_on=True),),
            lambda ctx: SystemMessage(content="Use tools."),
        )
    )
    provider = FakeProvider(
        [
            AIMessage(content="", tool_calls=[{"name": "echo", "id": "c1", "args": {"text": "hi"}}]),
            AIMessage(content="said hi"),
        ]
    )
    runtime = Runtime(registry, provider, Store(tmp_path / "s.sqlite"))
    try:
        runtime.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="a", text="say hi"))
        assert runtime.wait("r1", 10)
        events = runtime.events("r1")
    finally:
        runtime.close()
    assert isinstance(events[0], StartEvent)
    assert [e.name for e in events if isinstance(e, ToolStartEvent)] == ["echo"]
    result = next(e for e in events if isinstance(e, ToolResultEvent))
    assert result.status == "success" and result.data["data"] == "hi"
    done = events[-1]
    assert isinstance(done, DoneEvent) and done.status == "completed" and isinstance(done.data, Usage)
    assert [e.sequence for e in events] == list(range(1, len(events) + 1))
    assert runtime.events("r1", after=len(events) - 1) == [done]


def _legacy_store(path, payloads):
    """A store whose run_events rows were written by an older version, bypassing validation."""
    store = Store(path)
    with closing(sqlite3.connect(path)) as db, db:
        for sequence, payload in enumerate(payloads, 1):
            db.execute("INSERT INTO run_events VALUES (?,?,?)", ("old", sequence, json.dumps(payload)))
    return store


def test_events_written_by_older_versions_still_load(tmp_path):
    header = {"run_id": "old", "thread_id": "t"}
    store = _legacy_store(
        tmp_path / "legacy.sqlite",
        [
            {**header, "sequence": 1, "type": "start"},  # no version field
            {**header, "version": 1, "sequence": 2, "type": "token", "text": "he", "message": None},
            {**header, "version": 1, "sequence": 3, "type": "tool_start", "name": "x", "debug": {"ms": 3}},
            {**header, "version": 1, "sequence": 4, "type": "trace", "span": "abc"},  # type no longer exists
            {**header, "version": 1, "sequence": 5, "type": "done", "status": "exploded"},  # not upgradable
            {**header, "version": 1, "sequence": 6, "type": "done", "status": "completed", "data": None},
        ],
    )
    events = load_events(store.events("old"))
    assert events[0] == StartEvent(sequence=1, **header)
    assert events[1] == TokenEvent(sequence=2, text="he", **header)
    assert isinstance(events[2], ToolStartEvent) and events[2].name == "x"
    assert isinstance(events[3], UnknownEvent) and events[3].type == "trace"
    assert events[3].payload["span"] == "abc" and events[3].sequence == 4
    assert isinstance(events[4], UnknownEvent) and events[4].payload["status"] == "exploded"
    assert events[5] == DoneEvent(sequence=6, status="completed", **header)


def test_unknown_event_never_raises_on_garbage():
    (event,) = load_events([{"type": None, "sequence": "x"}])
    assert isinstance(event, UnknownEvent) and event.sequence == 0 and event.type == "None"
