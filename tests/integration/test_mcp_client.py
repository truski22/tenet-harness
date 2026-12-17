import sys
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from langchain_core.messages import AIMessage, SystemMessage
from mcp import types
from pydantic import ValidationError

from tenet_harness import AgentDefinition, Effect, Registry, RunRequest, Runtime, Store
from tenet_harness.errors import Cancelled, ToolError
from tenet_harness.events import ToolResultEvent
from tenet_harness.mcp import McpClient, McpError, memory_transport, schema_model
from tenet_harness.mcp.client import to_result
from tenet_harness.runs import RunContext
from tenet_harness.testing import FakeProvider

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
sys.path.insert(0, str(FIXTURES))
import mcp_notes_server  # noqa: E402  # the fixture directory is only importable after the path insert above


def context(seconds=5.0, cancelled=False):
    ctx = RunContext("r1", "t1", "", lambda *a, **k: None, threading.Event(), time.monotonic() + seconds)
    if cancelled:
        ctx.cancel.set()
    return ctx


@pytest.fixture
def client():
    with McpClient(memory_transport(mcp_notes_server.build()), name="notes", timeout=5) as connected:
        yield connected


def by_name(toolset):
    return {t.name: t for t in toolset.tools}


def test_every_server_tool_becomes_a_tool(client):
    toolset = client.toolset("notes", "Personal notes.")
    tools = by_name(toolset)
    assert set(tools) == {"add_note", "list_notes", "search_notes", "explode", "snapshot", "slow"}
    assert all(t.effect is Effect.WRITE for t in toolset.tools)  # unknown side effects: the cautious default
    assert tools["add_note"].description == "Store a note and return it."
    assert toolset.available() and client.server_info is not None and client.server_info.name == "notes"


def test_the_model_sees_the_server_schema_unchanged(client):
    spec = {t.name: t for t in client.list_tools()}["add_note"]
    tool = by_name(client.toolset("notes", "Notes."))["add_note"]
    schema = tool.schema.model_json_schema()
    assert schema["properties"] == spec.inputSchema["properties"] and schema["required"] == ["text"]


def test_calls_return_structured_data_and_text(client):
    tools = by_name(client.toolset("notes", "Notes."))
    add = tools["add_note"]
    result = add.execute(context(), add.schema.model_validate({"text": "buy milk"}))
    assert result.status == "success" and result.data == {"id": 1, "text": "buy milk"}
    search = tools["search_notes"]
    found = search.execute(context(), search.schema.model_validate({"word": "milk"}))
    assert found.message == "buy milk"
    listed = tools["list_notes"].execute(context(), tools["list_notes"].schema.model_validate({}))
    assert listed.data == {"result": [{"id": 1, "text": "buy milk"}]}


def test_errors_and_mixed_content(client):
    tools = by_name(client.toolset("notes", "Notes."))
    with pytest.raises(ToolError, match="the notes service is down"):
        tools["explode"].execute(context(), tools["explode"].schema.model_validate({}))
    mixed = tools["snapshot"].execute(context(), tools["snapshot"].schema.model_validate({}))
    assert mixed.message == "two items\n[image: image/png]"


def test_a_call_never_outlives_the_run_deadline(client):
    slow = by_name(client.toolset("notes", "Notes."))["slow"]
    started = time.monotonic()
    with pytest.raises(TimeoutError, match="did not answer within"):
        slow.execute(context(seconds=0.3), slow.schema.model_validate({"seconds": 30}))
    assert time.monotonic() - started < 3
    with pytest.raises(Cancelled, match="cancelled"):
        slow.execute(context(cancelled=True), slow.schema.model_validate({"seconds": 0}))


def test_filters_and_prefix(client):
    picked = client.toolset("notes", "Notes.", include=["add_note", "search.notes"], prefix="notes_")
    assert set(by_name(picked)) == {"notes_add_note", "notes_search_notes"}
    rest = client.toolset("notes", "Notes.", exclude=["explode", "slow", "snapshot"], effect=Effect.READ)
    assert set(by_name(rest)) == {"add_note", "list_notes", "search_notes"}
    assert {t.effect for t in rest.tools} == {Effect.READ}
    with pytest.raises(McpError, match=r"no tool\(s\) \['missing'\]"):
        client.toolset("notes", "Notes.", include=["missing"])


def test_name_collisions_are_refused():
    server = mcp_notes_server.build()

    @server.tool(name="search_notes", description="Clashes with search.notes once sanitised.")
    def clash() -> str:
        return ""

    with (
        McpClient(memory_transport(server), timeout=5) as client,
        pytest.raises(McpError, match="map to the name"),
    ):
        client.toolset("notes", "Notes.")


@pytest.mark.parametrize(
    ("schema", "good", "bad", "error"),
    [
        (
            {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]},
            {"n": 3},
            {},
            "Field required",
        ),
        ({"type": "object", "properties": {"n": {"type": "integer"}}}, {}, {"n": "x"}, "valid integer"),
        ({"type": "object", "properties": {"n": {"type": ["integer", "null"]}}}, {"n": None}, {"n": []}, "n"),
        ({"type": "object", "additionalProperties": False}, {}, {"other": 1}, "Extra inputs"),
        (
            {"type": "object", "properties": {"deep": {"type": "object"}}},
            {"deep": {"a": [1]}},
            {"deep": 1},
            "dict",
        ),
    ],
)
def test_schema_model_validation(schema, good, bad, error):
    model = schema_model("t", schema)
    assert model.model_validate(good).model_dump(exclude_unset=True) == good
    with pytest.raises(ValidationError, match=error):
        model.model_validate(bad)
    assert model.model_json_schema() == {"properties": {}, **schema}


def test_schema_model_keeps_unknown_keys_by_default():
    model = schema_model("t", {"type": "object", "properties": {"a": {"type": "string"}, "b": {}}})
    assert model.model_validate({"a": "x", "b": [1], "c": True}).model_dump(exclude_unset=True) == {
        "a": "x",
        "b": [1],
        "c": True,
    }


def test_to_result_maps_resources():
    result = types.CallToolResult(
        content=[
            types.ResourceLink(type="resource_link", uri="file:///a.txt", name="a"),
            types.EmbeddedResource(
                type="resource", resource=types.TextResourceContents(uri="file:///b.txt", text="hello")
            ),
            types.EmbeddedResource(
                type="resource", resource=types.BlobResourceContents(uri="file:///c.bin", blob="aGk=")
            ),
        ]
    )
    assert to_result(result).message == (
        "[resource: file:///a.txt]\n[resource file:///b.txt]\nhello\n[resource file:///c.bin]\n[binary]"
    )
    with pytest.raises(ToolError, match="reported an error"):
        to_result(types.CallToolResult(content=[], isError=True))


def test_an_agent_uses_mcp_tools_in_a_run(tmp_path):
    with McpClient(memory_transport(mcp_notes_server.build()), name="notes", timeout=5) as client:
        registry = Registry()
        registry.register(
            AgentDefinition(
                "notes",
                "Notes",
                "Keeps notes.",
                (client.toolset("notes", "Personal notes.", always_on=True, effect=Effect.READ),),
                lambda ctx: SystemMessage(content="Use your tools."),
            )
        )
        model = FakeProvider(
            [
                AIMessage(
                    content="", tool_calls=[{"name": "add_note", "id": "c1", "args": {"text": "call mum"}}]
                ),
                AIMessage(content="Saved note 1."),
            ]
        )
        runtime = Runtime(registry, model, Store(tmp_path / "t.sqlite"))
        try:
            runtime.submit(
                RunRequest(run_id="r1", thread_id="t1", agent_id="notes", text="Remember to call mum")
            )
            assert runtime.wait("r1", 10)
            results = [e for e in runtime.events("r1") if isinstance(e, ToolResultEvent)]
            assert [(e.name, e.status) for e in results] == [("add_note", "success")]
            assert runtime.store.run("r1")["reply"] == "Saved note 1."
        finally:
            runtime.close()


def test_stdio_server():
    client = McpClient.stdio(sys.executable, [str(FIXTURES / "mcp_notes_server.py")], timeout=20)
    with client:
        assert client.name == sys.executable
        add = by_name(client.toolset("notes", "Notes.", include=["add_note"]))["add_note"]
        assert add.execute(context(10), add.schema.model_validate({"text": "x"})).data == {
            "id": 1,
            "text": "x",
        }


def test_streamable_http_server():
    app = mcp_notes_server.build().streamable_http_app()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    try:
        deadline = time.monotonic() + 10
        while not server.started and time.monotonic() < deadline:
            time.sleep(0.02)
        port = server.servers[0].sockets[0].getsockname()[1]
        with McpClient.http(f"http://127.0.0.1:{port}/mcp", timeout=10) as client:
            assert {t.name for t in client.list_tools()} >= {"add_note", "list_notes"}
    finally:
        server.should_exit = True
        thread.join(10)


def test_unreachable_servers_fail_fast():
    with pytest.raises(McpError, match="Could not connect"):
        McpClient.stdio(sys.executable, ["-c", "import sys; sys.exit(3)"], timeout=10).connect()

    @__import__("contextlib").asynccontextmanager
    async def never():
        import anyio

        await anyio.sleep(30)
        yield None, None  # pragma: no cover - never reached

    started = time.monotonic()
    with pytest.raises(McpError, match="did not answer within"):
        McpClient(never, name="hung", timeout=0.3).connect()
    assert time.monotonic() - started < 3


def test_close_is_idempotent_and_reports_disconnection():
    client = McpClient(memory_transport(mcp_notes_server.build()), timeout=5).connect()
    toolset = client.toolset("notes", "Notes.")
    client.close()
    client.close()
    assert not toolset.available()
