"""Load the tools of an MCP server as a :class:`~tenet_harness.tools.Toolset`.

The runtime calls tools synchronously from run threads; the MCP SDK is asynchronous. An
:class:`McpClient` owns one background thread with its own event loop that keeps the session open.
Every tool call is handed to that loop and waited on with a deadline, so a slow or hung server can
never block a run past its budget::

    with McpClient.stdio("uvx", ["mcp-server-time"], name="time") as client:
        toolset = client.toolset("time", "Current time in any timezone.")
        registry.register(AgentDefinition(..., toolsets=(toolset,)))
        ...

Every tool of the server becomes one :class:`~tenet_harness.tools.Tool`. Its arguments are checked
against the server's JSON schema before the call (top-level properties, types and required keys)
and the model is shown the server's schema unchanged. Results become
:class:`~tenet_harness.tools.ToolResult` objects: structured content as ``data``, text content as
``message``, ``isError`` results as tool errors.
"""

from __future__ import annotations

import asyncio
import re
import threading
import time
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from datetime import timedelta
from types import TracebackType
from typing import Any, ClassVar, Literal, Self

import anyio
from anyio.streams.memory import MemoryObjectReceiveStream, MemoryObjectSendStream
from mcp import ClientSession, StdioServerParameters, types
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.server.fastmcp import FastMCP
from mcp.server.lowlevel import Server
from mcp.shared.memory import create_client_server_memory_streams
from mcp.shared.message import SessionMessage
from pydantic import BaseModel, ConfigDict, create_model

from ..errors import ToolError
from ..runs import RunContext
from ..tools import Effect, Tool, ToolResult, Toolset

ReadStream = MemoryObjectReceiveStream[SessionMessage | Exception]
WriteStream = MemoryObjectSendStream[SessionMessage]
Transport = Callable[[], AbstractAsyncContextManager[tuple[ReadStream, WriteStream]]]
"""Opens the byte streams to one server; :class:`McpClient` keeps them open while connected."""

TOOL_NAME = re.compile(r"[^a-zA-Z0-9_-]")
_JSON_TYPES: dict[str, Any] = {
    "string": str,
    "integer": int,
    "number": float,
    "boolean": bool,
    "array": list[Any],
    "object": dict[str, Any],
    "null": type(None),
}


class McpError(RuntimeError):
    """The MCP server could not be reached, or the session failed."""


class _SchemaModel(BaseModel):
    """Base of generated argument models: shows the model the server's own JSON schema."""

    mcp_schema: ClassVar[dict[str, Any]] = {}

    @classmethod
    def model_json_schema(cls, *args: Any, **kwargs: Any) -> dict[str, Any]:
        return dict(cls.mcp_schema)


def _python_type(schema: dict[str, Any]) -> Any:
    kind = schema.get("type")
    if isinstance(kind, list):
        members = [_JSON_TYPES.get(k, Any) for k in kind]
        return Any if Any in members or not members else _union(members)
    return _JSON_TYPES.get(kind, Any) if isinstance(kind, str) else Any


def _union(members: list[Any]) -> Any:
    result = members[0]
    for member in members[1:]:
        result = result | member
    return result


def schema_model(name: str, schema: dict[str, Any]) -> type[BaseModel]:
    """A pydantic model for an MCP ``inputSchema``.

    Top-level properties are typed (``string`` -> ``str``, ``integer`` -> ``int`` ...; anything
    nested is passed through), required keys are enforced, and unknown keys are refused when
    ``additionalProperties`` is false. ``model_json_schema()`` returns ``schema`` itself, so the
    model sees exactly what the server published.
    """
    properties: dict[str, Any] = schema.get("properties") or {}
    required = set(schema.get("required") or ())
    fields: dict[str, Any] = {}
    for key, spec in properties.items():
        kind = _python_type(spec if isinstance(spec, dict) else {})
        fields[key] = (kind, ...) if key in required else (kind | None, None)
    extra: Literal["allow", "forbid"] = "forbid" if schema.get("additionalProperties") is False else "allow"
    model: type[_SchemaModel] = create_model(
        f"{TOOL_NAME.sub('_', name)}_args",
        __base__=_SchemaModel,
        __config__=None,
        **fields,
    )
    model.model_config = ConfigDict(extra=extra, strict=False)
    model.model_rebuild(force=True)
    model.mcp_schema = {"type": "object", "properties": {}, **schema}
    return model


def effect_from_annotations(annotations: types.ToolAnnotations | None, *, trusted: bool = False) -> Effect:
    """The :class:`Effect` an MCP tool's annotations imply, read the way the MCP specification defines them.

    No annotations: ``WRITE`` (unknown side effects). ``readOnlyHint``: ``READ``, but only when the server
    is ``trusted``; annotations are claims made by the server, so by default they may make an effect
    stricter, never looser. Otherwise ``destructiveHint`` (``true`` unless the server says ``false``)
    gives ``DESTRUCTIVE`` or ``WRITE``.
    """
    if annotations is None:
        return Effect.WRITE
    if annotations.readOnlyHint:
        return Effect.READ if trusted else Effect.WRITE
    return Effect.WRITE if annotations.destructiveHint is False else Effect.DESTRUCTIVE


def _arguments(args: BaseModel) -> dict[str, Any]:
    """What to send: only what the model actually passed (no ``None`` defaults filled in by validation)."""
    return args.model_dump(exclude_unset=True)


def _describe(block: types.ContentBlock) -> str:
    if isinstance(block, types.TextContent):
        return block.text
    if isinstance(block, types.ImageContent | types.AudioContent):
        return f"[{block.type}: {block.mimeType}]"
    if isinstance(block, types.ResourceLink):
        return f"[resource: {block.uri}]"
    resource = block.resource  # EmbeddedResource, the last kind of content block
    text = resource.text if isinstance(resource, types.TextResourceContents) else "[binary]"
    return f"[resource {resource.uri}]\n{text}"


def to_result(result: types.CallToolResult) -> ToolResult:
    """Map an MCP call result to a :class:`ToolResult`; ``isError`` results raise :class:`ToolError`."""
    text = "\n".join(_describe(block) for block in result.content)
    if result.isError:
        raise ToolError(text or "The MCP tool reported an error.")
    data: Any = result.structuredContent
    return ToolResult(status="success", data=data, message=text)


@asynccontextmanager
async def _two_streams(
    opened: AbstractAsyncContextManager[tuple[ReadStream, WriteStream, Callable[[], str | None]]],
) -> AsyncIterator[tuple[ReadStream, WriteStream]]:
    async with opened as (read, write, _session_id):
        yield read, write


def memory_transport(server: Server[Any] | FastMCP) -> Transport:
    """Run ``server`` in-process, connected through memory streams: for tests and embedded servers."""
    lowlevel: Server[Any] = server._mcp_server if isinstance(server, FastMCP) else server

    @asynccontextmanager
    async def open_streams() -> AsyncIterator[tuple[ReadStream, WriteStream]]:
        async with (
            create_client_server_memory_streams() as (client, served),
            anyio.create_task_group() as tasks,
        ):
            options = lowlevel.create_initialization_options()
            tasks.start_soon(lambda: lowlevel.run(served[0], served[1], options))
            try:
                yield client
            finally:
                tasks.cancel_scope.cancel()

    return open_streams


class McpClient:
    """A connection to one MCP server, usable from synchronous code and any thread.

    ``timeout`` bounds connecting and every request; a tool call is also bounded by the run's own deadline.
    Use it as a context manager, or call :meth:`connect` and :meth:`close` yourself.
    """

    def __init__(self, transport: Transport, *, name: str = "mcp", timeout: float = 30.0) -> None:
        self.name, self.timeout = name, timeout
        self._transport = transport
        self._loop: asyncio.AbstractEventLoop | None = None
        self._session: ClientSession | None = None
        self._stop: asyncio.Event | None = None
        self._thread: threading.Thread | None = None
        self._ready: Future[None] = Future()
        self._lock = threading.Lock()
        self.server_info: types.Implementation | None = None

    @classmethod
    def stdio(
        cls,
        command: str,
        args: Sequence[str] = (),
        *,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        name: str | None = None,
        timeout: float = 30.0,
    ) -> McpClient:
        """A server started as a subprocess speaking MCP over stdin / stdout."""
        params = StdioServerParameters(command=command, args=list(args), env=env, cwd=cwd)
        return cls(lambda: stdio_client(params), name=name or command, timeout=timeout)

    @classmethod
    def http(cls, url: str, *, name: str | None = None, timeout: float = 30.0) -> McpClient:
        """A remote server speaking MCP over streamable HTTP."""
        return cls(lambda: _two_streams(streamable_http_client(url)), name=name or url, timeout=timeout)

    # --- lifecycle -----------------------------------------------------------------------------

    def connect(self) -> Self:
        """Open the session (idempotent). Raises :class:`McpError` if the server cannot be reached in time."""
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(target=self._serve, name=f"mcp-{self.name}", daemon=True)
                self._thread.start()
        try:
            self._ready.result(self.timeout)
        except FutureTimeout as exc:
            self.close()
            raise McpError(f"MCP server {self.name!r} did not answer within {self.timeout:g}s.") from exc
        except Exception as exc:
            self.close()
            raise McpError(f"Could not connect to MCP server {self.name!r}: {exc}") from exc
        return self

    def close(self) -> None:
        """End the session and stop the background thread. Safe to call more than once."""
        loop, stop, thread = self._loop, self._stop, self._thread
        if loop is not None and stop is not None and not loop.is_closed():
            loop.call_soon_threadsafe(stop.set)
        if thread is not None and thread is not threading.current_thread():
            thread.join(self.timeout)

    def __enter__(self) -> Self:
        return self.connect()

    def __exit__(
        self, kind: type[BaseException] | None, value: BaseException | None, trace: TracebackType | None
    ) -> None:
        self.close()

    def _serve(self) -> None:
        try:
            asyncio.run(self._main())
        except BaseException as exc:  # reported to connect(); the thread just ends
            if not self._ready.done():
                self._ready.set_exception(exc if isinstance(exc, Exception) else McpError(repr(exc)))

    async def _main(self) -> None:
        self._loop, self._stop = asyncio.get_running_loop(), asyncio.Event()
        read_timeout = timedelta(seconds=self.timeout)
        async with self._transport() as (read, write), ClientSession(read, write, read_timeout) as session:
            initialized = await session.initialize()
            self.server_info, self._session = initialized.serverInfo, session
            self._ready.set_result(None)
            await self._stop.wait()
        self._session = None

    # --- requests ------------------------------------------------------------------------------

    def _call(self, make: Callable[[ClientSession], Any], timeout: float | None = None) -> Any:
        self.connect()
        session, loop = self._session, self._loop
        if session is None or loop is None:
            raise McpError(f"MCP server {self.name!r} is not connected.")
        future = asyncio.run_coroutine_threadsafe(make(session), loop)
        limit = self.timeout if timeout is None else timeout
        try:
            return future.result(limit)
        except FutureTimeout:
            future.cancel()
            raise TimeoutError(f"MCP server {self.name!r} did not answer within {limit:g}s.") from None

    def list_tools(self) -> list[types.Tool]:
        """Every tool the server offers, following pagination."""

        async def all_tools(session: ClientSession) -> list[types.Tool]:
            tools: list[types.Tool] = []
            cursor: str | None = None
            while True:
                page = await session.list_tools(params=types.PaginatedRequestParams(cursor=cursor))
                tools.extend(page.tools)
                cursor = page.nextCursor
                if not cursor:
                    return tools

        result: list[types.Tool] = self._call(all_tools)
        return result

    def call_tool(
        self, name: str, arguments: dict[str, Any], timeout: float | None = None
    ) -> types.CallToolResult:
        result: types.CallToolResult = self._call(lambda session: session.call_tool(name, arguments), timeout)
        return result

    # --- toolset -------------------------------------------------------------------------------

    def tool(self, spec: types.Tool, *, prefix: str = "", effect: Effect = Effect.WRITE) -> Tool:
        """Wrap one MCP tool, named ``prefix + name`` with unsupported characters replaced."""
        remote = spec.name

        def execute(context: RunContext, args: BaseModel) -> ToolResult:
            context.check()
            remaining = context.deadline - time.monotonic()
            return to_result(self.call_tool(remote, _arguments(args), min(self.timeout, max(remaining, 0.0))))

        name = TOOL_NAME.sub("_", prefix + remote)[:64]
        description = spec.description or spec.title or f"MCP tool {remote} from {self.name}."
        return Tool(name, description, schema_model(name, spec.inputSchema), execute, effect)

    def toolset(
        self,
        id: str,
        summary: str,
        *,
        include: Iterable[str] | None = None,
        exclude: Iterable[str] = (),
        prefix: str = "",
        effect: Effect | None = None,
        effects: Mapping[str, Effect] | None = None,
        trust_annotations: bool = False,
        external: bool = True,
        always_on: bool = False,
        instructions: str = "",
        keywords: tuple[str, ...] = (),
        examples: tuple[str, ...] = (),
        max_result_chars: int = 4000,
    ) -> Toolset:
        """The server's tools as a :class:`Toolset` (connects if needed).

        ``include`` / ``exclude`` filter by the server's tool names; an unknown name in ``include``
        or ``effects`` is an error, so a renamed tool fails at start-up rather than silently
        disappearing or losing its override.

        Each tool's effect is, in order: ``effects[name]``, else ``effect`` for every tool, else what
        its annotations imply (:func:`effect_from_annotations`, with ``trust_annotations``).

        ``external`` (the default) marks the server as outside this process: results reach the model
        wrapped as untrusted data, and the baseline policy asks a person before any non-read tool
        runs. Pass ``external=False`` only for a server you run and trust like your own code.
        """
        offered = self.list_tools()
        names = {t.name for t in offered}
        wanted = set(include) if include is not None else names
        if missing := wanted - names:
            raise McpError(f"MCP server {self.name!r} has no tool(s) {sorted(missing)}.")
        overrides = dict(effects or {})
        if unknown := set(overrides) - names:
            raise McpError(f"MCP server {self.name!r} has no tool(s) {sorted(unknown)} to set an effect for.")
        skipped = set(exclude)

        def effect_of(spec: types.Tool) -> Effect:
            if spec.name in overrides:
                return overrides[spec.name]
            if effect is not None:
                return effect
            return effect_from_annotations(spec.annotations, trusted=trust_annotations)

        tools = tuple(
            self.tool(t, prefix=prefix, effect=effect_of(t))
            for t in offered
            if t.name in wanted and t.name not in skipped
        )
        seen: set[str] = set()
        for t in tools:
            if t.name in seen:
                raise McpError(
                    f"Two tools of {self.name!r} map to the name {t.name!r}; use a prefix or exclude one."
                )
            seen.add(t.name)
        return Toolset(
            id,
            summary,
            tools,
            always_on=always_on,
            external=external,
            instructions=instructions,
            keywords=keywords,
            examples=examples,
            max_result_chars=max_result_chars,
            available=lambda: self._session is not None,
        )
