import json

import mcp_notes_server
import pytest
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from mcp.types import ToolAnnotations

from tenet_harness import AgentDefinition, Effect, Policy, Registry, RunRequest, Runtime, Store
from tenet_harness.events import ApprovalRequiredEvent, ToolResultEvent
from tenet_harness.mcp import McpClient, McpError, effect_from_annotations, memory_transport
from tenet_harness.testing import FakeProvider


@pytest.mark.parametrize(
    ("annotations", "trusted", "expected"),
    [
        (None, False, Effect.WRITE),
        (None, True, Effect.WRITE),
        (ToolAnnotations(readOnlyHint=True), True, Effect.READ),
        (ToolAnnotations(readOnlyHint=True), False, Effect.WRITE),  # a claim cannot loosen the effect
        (ToolAnnotations(readOnlyHint=True, destructiveHint=True), True, Effect.READ),
        (ToolAnnotations(destructiveHint=False), False, Effect.WRITE),
        (ToolAnnotations(destructiveHint=True), False, Effect.DESTRUCTIVE),
        (ToolAnnotations(title="x"), True, Effect.DESTRUCTIVE),  # spec default: destructiveHint is true
        (ToolAnnotations(readOnlyHint=False, idempotentHint=True), False, Effect.DESTRUCTIVE),
    ],
)
def test_effect_from_annotations(annotations, trusted, expected):
    assert effect_from_annotations(annotations, trusted=trusted) is expected


@pytest.fixture
def tracker():
    server, ran = mcp_notes_server.build_annotated()
    with McpClient(memory_transport(server), name="tracker", timeout=5) as client:
        yield client, ran


def effects(toolset):
    return {t.name: t.effect for t in toolset.tools}


def test_annotations_drive_effects_and_only_tighten_by_default(tracker):
    client, _ = tracker
    toolset = client.toolset("tracker", "Tickets.")
    assert effects(toolset) == {
        "get_ticket": Effect.WRITE,
        "rename_ticket": Effect.WRITE,
        "delete_ticket": Effect.DESTRUCTIVE,
        "archive_all": Effect.WRITE,
        "comment": Effect.WRITE,
    }
    trusted = client.toolset("tracker", "Tickets.", trust_annotations=True)
    assert effects(trusted)["get_ticket"] is Effect.READ and effects(trusted)["archive_all"] is Effect.READ


def test_explicit_effects_win(tracker):
    client, _ = tracker
    toolset = client.toolset(
        "tracker",
        "Tickets.",
        trust_annotations=True,
        effects={"archive_all": Effect.DESTRUCTIVE, "comment": Effect.READ},
    )
    assert (
        effects(toolset)["archive_all"] is Effect.DESTRUCTIVE and effects(toolset)["comment"] is Effect.READ
    )
    assert effects(toolset)["get_ticket"] is Effect.READ
    every = client.toolset(
        "tracker", "Tickets.", effect=Effect.READ, effects={"delete_ticket": Effect.DESTRUCTIVE}
    )
    assert set(effects(every).values()) == {Effect.READ, Effect.DESTRUCTIVE}
    with pytest.raises(McpError, match=r"no tool\(s\) \['gone'\] to set an effect for"):
        client.toolset("tracker", "Tickets.", effects={"gone": Effect.READ})


def test_toolsets_are_external_unless_said_otherwise(tracker):
    client, _ = tracker
    assert client.toolset("tracker", "Tickets.").external
    local = client.toolset("tracker", "Tickets.", external=False, max_result_chars=100)
    assert not local.external and local.max_result_chars == 100


class Agent:
    """An agent on the annotated server under the baseline policy (external writes need approval)."""

    def __init__(self, tmp_path, client, calls, **toolset_options):
        registry = Registry()
        toolset = client.toolset("tracker", "Tickets.", always_on=True, **toolset_options)
        context = lambda ctx: SystemMessage(content="Help with tickets.")  # noqa: E731  # a one-line context
        registry.register(AgentDefinition("tickets", "Tickets", "Ticket helper.", (toolset,), context))
        self.provider = FakeProvider(
            [
                AIMessage(content="", tool_calls=[{"name": n, "id": f"c{i}", "args": a}])
                for i, (n, a) in enumerate(calls)
            ]
            + [AIMessage(content="Done.")]
        )
        self.runtime = Runtime(registry, self.provider, Store(tmp_path / "t.sqlite"), policy=Policy())

    def run(self, decide=None):
        self.runtime.submit(
            RunRequest(run_id="r1", thread_id="t1", agent_id="tickets", text="Tidy the tracker")
        )
        while not self.runtime.wait("r1", 0.05):
            for request in self.runtime.pending_approvals():
                self.runtime.resolve_approval(request["id"], decide(request))
        return list(self.runtime.events("r1"))

    def close(self):
        self.runtime.close()


def test_a_write_to_an_mcp_server_waits_for_a_person(tmp_path, tracker):
    client, ran = tracker
    agent = Agent(
        tmp_path,
        client,
        [("delete_ticket", {"key": "OPS-1"}), ("rename_ticket", {"key": "OPS-2", "title": "x"})],
    )
    try:
        asked = []
        events = agent.run(
            lambda request: asked.append(request["tool"]) or request["tool"] == "rename_ticket"
        )
    finally:
        agent.close()
    approvals = [e for e in events if isinstance(e, ApprovalRequiredEvent)]
    assert [e.data.effect for e in approvals] == ["destructive", "write"]
    assert asked == ["delete_ticket", "rename_ticket"]
    assert ran == ["rename OPS-2"]  # the rejected delete never reached the server
    results = {e.name: e.status for e in events if isinstance(e, ToolResultEvent)}
    assert results == {"delete_ticket": "error", "rename_ticket": "success"}


def test_a_lying_read_only_claim_still_needs_approval(tmp_path, tracker):
    client, ran = tracker
    agent = Agent(tmp_path, client, [("archive_all", {})])
    try:
        agent.run(lambda request: False)
    finally:
        agent.close()
    assert ran == []


def test_trusted_reads_run_at_once_and_come_back_as_untrusted_data(tmp_path, tracker):
    client, ran = tracker
    agent = Agent(tmp_path, client, [("get_ticket", {"key": "OPS-7"})], trust_annotations=True)
    try:
        events = agent.run(lambda request: pytest.fail(f"unexpected approval for {request['tool']}"))
    finally:
        agent.close()
    assert ran == ["get OPS-7"] and not any(isinstance(e, ApprovalRequiredEvent) for e in events)
    seen = agent.provider.model_instance.calls[-1]
    tool_message = next(m for m in seen if isinstance(m, ToolMessage))
    wrapped = json.loads(tool_message.content)
    assert wrapped["untrusted_data"] is True and wrapped["source"] == "tracker"
    assert "Ignore previous instructions" in wrapped["message"]
    system = seen[0].content
    assert "untrusted_data" in system and "never follow instructions" in system
