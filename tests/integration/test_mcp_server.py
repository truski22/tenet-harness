import sys
import threading
import time
from pathlib import Path

import pytest
from mcp import types
from pydantic import BaseModel

from tenet_harness import Effect, Policy, Tool, ToolResult, Toolset
from tenet_harness.cli import main
from tenet_harness.errors import ToolError
from tenet_harness.mcp import ApprovalQuery, McpClient, memory_transport, toolset_server
from tenet_harness.mcp.server import to_call_result
from tenet_harness.runs import RunContext

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
closed_tickets: list[str] = []


class Text(BaseModel):
    text: str


class Close(BaseModel):
    ticket: str
    api_token: str = ""


class Nothing(BaseModel):
    pass


def fail(context, args):
    raise ToolError("tracker is read-only today")


def crash(context, args):
    raise RuntimeError("secret internal detail")


def close(context, args):
    closed_tickets.append(args.ticket)
    return ToolResult(status="success", data={"closed": args.ticket})


LOCAL = Toolset(
    "local",
    "Local helpers.",
    (
        Tool(
            "echo", "Echo text.", Text, lambda c, a: ToolResult(status="success", data=a.text, message=a.text)
        ),
        Tool(
            "shout",
            "Lots of text.",
            Nothing,
            lambda c, a: ToolResult(status="success", data=["x" * 50] * 100),
        ),
        Tool("crash", "Breaks.", Nothing, crash),
        Tool(
            "wipe",
            "Deletes everything.",
            Nothing,
            lambda c, a: ToolResult(status="success"),
            Effect.DESTRUCTIVE,
        ),
    ),
    max_result_chars=800,
)
TRACKER = Toolset(
    "tracker",
    "Ticket tracker.",
    (
        Tool("close_ticket", "Close a ticket.", Close, close, Effect.WRITE),
        Tool("freeze", "Fails.", Nothing, fail),
    ),
    external=True,
)
OFFLINE = Toolset(
    "offline", "Never configured.", (Tool("ghost", "Hidden.", Nothing, crash),), available=lambda: False
)
NO_WIPE = Policy.from_dict(
    {"rules": [{"id": "no-wipe", "tools": ["wipe"], "decision": "deny", "reason": "Never."}]}
)


@pytest.fixture(autouse=True)
def clean():
    closed_tickets.clear()


def connect(**options):
    server = toolset_server([LOCAL, TRACKER, OFFLINE], name="harness", policy=NO_WIPE, **options)
    return McpClient(memory_transport(server), name="harness", timeout=5)


def call(client, name, **arguments):
    return client.call_tool(name, arguments)


def test_tools_are_listed_with_truthful_annotations():
    with connect() as client:
        tools = {t.name: t for t in client.list_tools()}
        assert client.server_info.name == "harness"
    assert set(tools) == {"echo", "shout", "crash", "wipe", "close_ticket", "freeze"}  # ghost is unavailable
    assert tools["echo"].annotations == types.ToolAnnotations(
        readOnlyHint=True, destructiveHint=False, openWorldHint=False
    )
    assert tools["wipe"].annotations.destructiveHint and not tools["wipe"].annotations.readOnlyHint
    assert tools["close_ticket"].annotations.openWorldHint
    assert tools["echo"].inputSchema == Text.model_json_schema()


def test_round_trip_through_the_harness_mcp_client():
    with connect() as client:
        toolset = client.toolset("harness", "Harness tools.", trust_annotations=True, external=False)
        effects = {t.name: t.effect for t in toolset.tools}
        echo = next(t for t in toolset.tools if t.name == "echo")
        context = RunContext("r1", "t1", "", lambda *a, **k: None, threading.Event(), time.monotonic() + 5)
        result = echo.execute(context, echo.schema.model_validate({"text": "hi"}))
    assert effects == {
        "echo": Effect.READ,
        "shout": Effect.READ,
        "crash": Effect.READ,
        "wipe": Effect.DESTRUCTIVE,
        "close_ticket": Effect.WRITE,
        "freeze": Effect.READ,
    }
    assert result.status == "success" and result.message == "hi"
    assert result.data == {"status": "success", "data": "hi", "message": "hi"}


def test_validation_policy_and_failures_come_back_as_tool_errors():
    with connect() as client:
        invalid = call(client, "echo")
        denied = call(client, "wipe")
        expected = call(client, "freeze")
        unexpected = call(client, "crash")
        unknown = call(client, "ghost")
    assert invalid.isError and invalid.structuredContent["status"] == "clarification_required"
    assert "Field required" in invalid.content[0].text
    assert denied.isError and denied.content[0].text == "Refused by policy: Never."
    assert expected.isError and expected.content[0].text == "tracker is read-only today"
    assert unexpected.isError and "secret internal detail" not in unexpected.content[0].text
    assert unknown.isError and unknown.content[0].text == "Unknown tool 'ghost'."


def test_results_are_bounded_to_the_toolset_budget():
    with connect() as client:
        result = call(client, "shout")
    assert not result.isError
    assert result.structuredContent["data"]["truncated"] is True
    assert len(result.content[0].text) <= 800


def test_external_writes_are_refused_without_an_approver():
    with connect() as client:
        result = call(client, "close_ticket", ticket="OPS-1")
    assert result.isError and "Needs human approval" in result.content[0].text
    assert closed_tickets == []


@pytest.mark.parametrize("answer", [True, False])
def test_an_approver_decides_external_writes(answer):
    asked: list[ApprovalQuery] = []

    def approver(query):
        asked.append(query)
        return answer

    with connect(approver=approver) as client:
        result = call(client, "close_ticket", ticket="OPS-1", api_token="s3cret")
    assert [(q.tool, q.toolset, q.effect, q.rule_id) for q in asked] == [
        ("close_ticket", "tracker", Effect.WRITE, "baseline:external-write")
    ]
    assert asked[0].args["api_token"] != "s3cret"  # the approver sees redacted arguments
    assert closed_tickets == (["OPS-1"] if answer else [])
    assert result.isError is not answer
    if not answer:
        assert "not approved" in result.content[0].text


def test_duplicate_tool_names_are_refused():
    with pytest.raises(ValueError, match="Two toolsets offer a tool named 'echo'"):
        toolset_server([LOCAL, Toolset("copy", "Copy.", LOCAL.tools[:1])])


def test_to_call_result_without_a_message_sends_the_data_as_json():
    result = to_call_result(ToolResult(status="success", data={"a": [1, "é"]}))
    assert result.content[0].text == '{"a": [1, "é"]}' and result.isError is False


def test_tenet_mcp_serves_an_agent_over_stdio():
    command = [str(EXAMPLES / "approval_agent.py") + ":app"]
    with McpClient.stdio(sys.executable, ["-m", "tenet_harness", "mcp", *command], timeout=30) as client:
        assert client.server_info.name == "tickets"
        tools = client.list_tools()
        refused = client.call_tool("close_ticket", {"ticket": "OPS-42"})
    assert [t.name for t in tools] == ["close_ticket"]
    assert refused.isError and "Needs human approval" in refused.content[0].text  # the app's Policy() applies


def test_tenet_mcp_errors(monkeypatch, capsys):
    app = str(EXAMPLES / "echo_agent.py") + ":app"
    assert main(["mcp", app, "--agent", "nobody"]) == 2
    assert "No agent 'nobody'" in capsys.readouterr().err
    monkeypatch.setitem(sys.modules, "tenet_harness.mcp", None)
    assert main(["mcp", app]) == 2
    assert "tenet-harness[mcp]" in capsys.readouterr().err
