"""Expose :class:`~tenet_harness.tools.Toolset` tools to any MCP client (Claude Desktop, IDEs, other agents).

The same governance as inside an agent run applies to every call: arguments are validated with the
tool's pydantic schema, the :class:`~tenet_harness.policy.Policy` decides (allow, deny, or require
approval), results are bounded to the toolset's character budget, and expected failures come back
as MCP tool errors instead of crashing the session::

    server = toolset_server([tickets], name="tickets", policy=Policy.from_yaml(Path("policy.yaml")))
    anyio.run(serve_stdio, server)

A call the policy sends for approval runs only if an ``approver`` says yes. Without one it is refused:
an MCP client cannot be assumed to show the request to a person.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

import anyio
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from pydantic import ValidationError

from ..policy import Decision, Policy, PolicyDecision
from ..redaction import Redactor, default_redact
from ..runs import RunContext
from ..runtime.tool_executor import bounded, run_tool
from ..tools import Effect, Tool, ToolResult, Toolset


@dataclass(frozen=True)
class ApprovalQuery:
    """What an ``approver`` is asked: the tool, its effect, redacted arguments and the policy's reason."""

    tool: str
    toolset: str
    effect: Effect
    args: dict[str, Any]
    rule_id: str | None
    reason: str


Approver = Callable[[ApprovalQuery], bool]


def annotations_for(tool: Tool, toolset: Toolset) -> types.ToolAnnotations:
    """MCP annotations that describe a tool's :class:`Effect` truthfully to clients."""
    return types.ToolAnnotations(
        readOnlyHint=tool.effect is Effect.READ,
        destructiveHint=tool.effect is Effect.DESTRUCTIVE,
        openWorldHint=toolset.external,
    )


def to_call_result(result: ToolResult) -> types.CallToolResult:
    """A :class:`ToolResult` as an MCP result: ``status``, ``data`` and ``message`` as structured content."""
    payload = result.model_dump(mode="json")
    text = result.message or json.dumps(payload["data"], ensure_ascii=False)
    return types.CallToolResult(
        content=[types.TextContent(type="text", text=text)],
        structuredContent=payload,
        isError=result.status != "success",
    )


def _refusal(message: str) -> types.CallToolResult:
    return to_call_result(ToolResult(status="error", message=message))


def toolset_server(
    toolsets: Iterable[Toolset],
    *,
    name: str = "tenet-harness",
    version: str | None = None,
    instructions: str | None = None,
    policy: Policy | None = None,
    approver: Approver | None = None,
    redact: Redactor = default_redact,
    timeout: float = 60.0,
) -> Server[Any]:
    """A low-level MCP :class:`~mcp.server.lowlevel.Server` offering every tool of ``toolsets``.

    Toolsets whose ``available()`` is false are not offered. ``policy`` defaults to the baseline
    :class:`Policy` (writes to external toolsets need approval). ``approver`` answers approval
    requests and may block, for example while it asks a person; without it such calls are refused.
    The arguments it sees pass through ``redact`` first, as in the runtime's approvals.
    Each call runs on a worker thread with a deadline of ``timeout`` seconds passed to the tool as
    its :class:`RunContext` deadline.
    """
    governance = policy or Policy()
    chosen = tuple(toolsets)
    by_name: dict[str, tuple[Tool, Toolset]] = {}
    for toolset in chosen:
        for tool in toolset.tools:
            if tool.name in by_name:
                raise ValueError(f"Two toolsets offer a tool named {tool.name!r}.")
            by_name[tool.name] = (tool, toolset)
    server: Server[Any] = Server(name, version=version, instructions=instructions)

    def offered() -> dict[str, tuple[Tool, Toolset]]:
        return {key: (tool, ts) for key, (tool, ts) in by_name.items() if ts.available()}

    @server.list_tools()  # type: ignore[no-untyped-call, untyped-decorator]  # the SDK's decorator factories are untyped
    async def list_tools() -> list[types.Tool]:
        return [
            types.Tool(
                name=tool.name,
                description=tool.description,
                inputSchema=tool.schema.model_json_schema(),
                annotations=annotations_for(tool, toolset),
            )
            for tool, toolset in offered().values()
        ]

    def call(tool: Tool, toolset: Toolset, arguments: dict[str, Any]) -> types.CallToolResult:
        try:
            parsed = tool.schema.model_validate(arguments)
        except ValidationError as exc:
            return to_call_result(ToolResult(status="clarification_required", message=str(exc)))
        decision: PolicyDecision = governance.evaluate(tool, toolset, parsed.model_dump())
        if decision.decision is Decision.DENY:
            return _refusal(f"Refused by policy: {decision.reason}")
        if decision.decision is Decision.REQUIRE_APPROVAL:
            query = ApprovalQuery(
                tool.name,
                toolset.id,
                tool.effect,
                redact(parsed.model_dump()),
                decision.rule_id,
                decision.reason,
            )
            if approver is None:
                return _refusal(
                    f"Needs human approval, which this MCP server cannot ask for: {decision.reason}"
                )
            if not approver(query):
                return _refusal("The action was not approved. Do not retry it or look for a way around it.")
        context = RunContext(
            run_id="mcp",
            thread_id="mcp",
            user_text="",
            emit=lambda *args, **kwargs: None,
            cancel=threading.Event(),
            deadline=time.monotonic() + timeout,
        )
        return to_call_result(bounded(run_tool(context, tool, parsed), toolset.max_result_chars))

    @server.call_tool(validate_input=False)  # type: ignore[untyped-decorator]  # validated with the tool's own pydantic schema instead
    async def call_tool(tool_name: str, arguments: dict[str, Any]) -> types.CallToolResult:
        found = offered().get(tool_name)
        if found is None:
            return _refusal(f"Unknown tool {tool_name!r}.")
        tool, toolset = found
        return await anyio.to_thread.run_sync(call, tool, toolset, arguments or {})

    return server


async def serve_stdio(server: Server[Any]) -> None:
    """Serve over stdin / stdout until the client disconnects (how desktop clients start servers)."""
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())
