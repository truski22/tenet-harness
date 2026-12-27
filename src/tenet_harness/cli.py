"""The ``tenet`` command: run an agent, read a run's events, evaluate a suite across providers.

An *app* tells the CLI which agents and model to use. Point at it with ``module:attribute`` or
``path/to/file.py:attribute``; the attribute is a :class:`CliApp` or a zero-argument callable returning one::

    tenet run examples/echo_agent.py:app "Say hello"
    tenet events --db tenet.sqlite r-1a2b3c
    tenet eval suite.yaml --app ollama.py:app --app claude.py:app --markdown report.md
    TENET_API_TOKEN=... tenet serve examples/approval_agent.py:app --port 8080
    tenet mcp examples/echo_agent.py:app            # the agent's tools for MCP clients, over stdio
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import sys
import tempfile
import time
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, TextIO

import yaml
from langgraph.checkpoint.base import BaseCheckpointSaver

from . import __version__
from .agents import Registry
from .dynamic.replay import graph_from_events
from .errors import HarnessError
from .evaluation import (
    EvalCase,
    Observation,
    compare_providers,
    observation_from_events,
    render_markdown,
    render_provider_matrix,
    run_suite,
)
from .events import (
    ApprovalRequiredEvent,
    ApprovalResolvedEvent,
    BudgetExceededEvent,
    DoneEvent,
    ErrorEvent,
    GraphCheckEvent,
    GraphPlanEvent,
    GraphTaskEvent,
    LoopDetectedEvent,
    ReplyEvent,
    ResetEvent,
    StoredEvent,
    SuspendedEvent,
    TokenEvent,
    ToolResultEvent,
    ToolStartEvent,
    UnknownEvent,
    WarningEvent,
    event_payload,
    load_events,
)
from .providers import Provider
from .runs import RunRequest
from .runtime import Runtime
from .storage import RunStore, Store

EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_INCOMPLETE = 0, 1, 2, 3


@dataclass
class CliApp:
    """What the CLI needs to run agents: a registry, a provider and the agent to use by default."""

    registry: Registry
    provider: Provider
    agent_id: str
    label: str = ""
    runtime_options: dict[str, Any] = field(default_factory=dict)
    """Extra keyword arguments for :class:`~tenet_harness.runtime.Runtime` (policy, budget, ...)."""

    def runtime(self, store: RunStore, checkpointer: BaseCheckpointSaver[Any] | None = None) -> Runtime:
        options = dict(self.runtime_options)
        if checkpointer is not None:
            options["checkpointer"] = checkpointer
        return Runtime(self.registry, self.provider, store, **options)


class CliError(Exception):
    """A usage problem reported to the user without a traceback."""


def load_app(spec: str) -> CliApp:
    """Resolve ``module:attr`` or ``file.py:attr`` to a :class:`CliApp`."""
    target, _, attribute = spec.rpartition(":")
    if not target or not attribute:
        raise CliError(f"App {spec!r} must look like module:attribute or path/to/file.py:attribute.")
    if target.endswith(".py"):
        path = Path(target)
        if not path.is_file():
            raise CliError(f"App file not found: {path}")
        module_spec = importlib.util.spec_from_file_location(f"tenet_app_{path.stem}", path)
        if module_spec is None or module_spec.loader is None:
            raise CliError(f"Cannot load {path}")
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
    else:
        try:
            module = importlib.import_module(target)
        except ImportError as exc:
            raise CliError(f"Cannot import {target!r}: {exc}") from exc
    try:
        value = getattr(module, attribute)
    except AttributeError as exc:
        raise CliError(f"{target!r} has no attribute {attribute!r}.") from exc
    app = value() if callable(value) and not isinstance(value, CliApp) else value
    if not isinstance(app, CliApp):
        raise CliError(f"{spec} must be a CliApp or return one, got {type(app).__name__}.")
    return app


def describe(event: StoredEvent) -> str | None:
    """One human-readable line per event; ``None`` for events that only matter to streaming clients."""
    line = _describe(event)
    if line and isinstance(event, (GraphPlanEvent, GraphTaskEvent, GraphCheckEvent)) and event.task:
        # a nested graph's events: say whose sub-graph they belong to
        return "\n".join(f"[{event.task}] {part}" for part in line.split("\n"))
    return line


def _describe(event: StoredEvent) -> str | None:
    match event:
        case TokenEvent() | ResetEvent():
            return None
        case ToolStartEvent(name=name):
            return f"{_task(event)}→ {name}"
        case ToolResultEvent(name=name, status=status):
            return f"{_task(event)}← {name}: {status}"
        case GraphPlanEvent(data=plan, message=note):
            added = ", ".join(
                f"+{t.id}" + (f" (after {', '.join(t.depends_on)})" if t.depends_on else "")
                for t in plan.added
            )
            line = f"◆ plan round {plan.round}: {added or 'no new tasks'}"
            if plan.rejected:
                line += " · refused: " + ", ".join(f"{r.id} ({r.reason})" for r in plan.rejected)
            if plan.done:
                line += " · planning done"
            return line + (f"\n  {note}" if note else "")
        case GraphCheckEvent(data=check):
            if not check.gaps:
                return "◇ answer check: no gaps"
            action = "another round" if check.replan else "answering as is"
            return f"◇ answer check: {len(check.gaps)} gap(s), {action}\n  " + "\n  ".join(check.gaps)
        case GraphTaskEvent(name=name, status="running"):
            return f"  ▶ {name}"
        case GraphTaskEvent(name=name, status="done", reused=reused):
            return f"  ✓ {name}" + (f" (reused from run {reused.run_id})" if reused else "")
        case GraphTaskEvent(name=name, message=message):
            return f"  ✗ {name}: {message}"
        case ReplyEvent(text=text):
            return text
        case ApprovalRequiredEvent(name=name, message=message, data=data):
            return f"? approval needed for {name} ({data.effect}): {message}"
        case ApprovalResolvedEvent(name=name, status=status):
            return f"  approval for {name}: {status}"
        case LoopDetectedEvent(message=message) | BudgetExceededEvent(message=message):
            return f"! {event.type}: {message}"
        case WarningEvent(message=message) | ErrorEvent(message=message):
            return f"! {event.type}: {message}"
        case DoneEvent(status=status, data=usage):
            tokens = f", {usage.input_tokens}+{usage.output_tokens} tokens" if usage else ""
            return f"[{status}{tokens}]"
        case SuspendedEvent():
            return "[suspended: waiting for an approval]"
        case UnknownEvent(type=kind):
            return f"[unknown event {kind!r}]"
        case _:
            return None


def _task(event: StoredEvent) -> str:
    """``[task-id] `` for the tool events of a research worker, empty otherwise."""
    task = getattr(event, "task", None)
    return f"[{task}] " if task else ""


def _emit(event: StoredEvent, as_json: bool, out: TextIO) -> None:
    if as_json:
        payload = event.payload if isinstance(event, UnknownEvent) else event_payload(event)
        out.write(json.dumps(payload, ensure_ascii=False) + "\n")
    elif (line := describe(event)) is not None:
        out.write(line + "\n")
    out.flush()


def _all_events(read: Callable[[int], list[StoredEvent]]) -> list[StoredEvent]:
    events: list[StoredEvent] = []
    while page := read(events[-1].sequence if events else 0):
        events += page
    return events


def _ask(question: str, stdin: TextIO, out: TextIO) -> bool:
    out.write(f"{question} [y/N] ")
    out.flush()
    answer = stdin.readline().strip().lower()
    if not stdin.isatty():
        out.write(f"{answer or 'n'}\n")  # piped input is not echoed by the terminal
    return answer in {"y", "yes"}


def _final_status(events: Sequence[StoredEvent]) -> str:
    for event in reversed(events):
        if isinstance(event, DoneEvent):
            return event.status
        if isinstance(event, SuspendedEvent):
            return "suspended"
    return "incomplete"


def command_run(args: argparse.Namespace, out: TextIO, stdin: TextIO) -> int:
    app = load_app(args.app)
    store = Store(Path(args.db))
    runtime = app.runtime(store)
    run_id = args.run_id or f"r-{uuid.uuid4().hex[:12]}"
    thread_id = args.thread or f"t-{uuid.uuid4().hex[:12]}"
    seen: list[StoredEvent] = []
    try:
        runtime.submit(
            RunRequest(
                run_id=run_id, thread_id=thread_id, agent_id=args.agent or app.agent_id, text=args.text
            )
        )
        deadline = time.monotonic() + args.timeout
        while time.monotonic() < deadline:
            page = runtime.events(run_id, seen[-1].sequence if seen else 0)
            for event in page:
                seen.append(event)
                _emit(event, args.json, out)
                if isinstance(event, ApprovalRequiredEvent):
                    approve = args.approvals == "approve" or (
                        args.approvals == "ask" and _ask(f"Allow {event.name}?", stdin, out)
                    )
                    runtime.resolve_approval(event.data.approval_id, approve, actor="cli")
            if seen and isinstance(seen[-1], DoneEvent | SuspendedEvent):
                break
            if not page:
                time.sleep(0.02)
        else:
            runtime.cancel(run_id)
            out.write(f"[timed out after {args.timeout:g}s; run {run_id} cancelled]\n")
    finally:
        runtime.close()
    if not args.json:
        out.write(f"run {run_id} · thread {thread_id}\n")
    status = _final_status(seen)
    return {"completed": EXIT_OK, "failed": EXIT_FAILED}.get(status, EXIT_INCOMPLETE)


def command_events(args: argparse.Namespace, out: TextIO, stdin: TextIO) -> int:
    path = Path(args.db)
    if not path.is_file():
        raise CliError(f"Database not found: {path}")
    store = Store(path)
    if store.run(args.run_id) is None:
        raise CliError(f"No run {args.run_id!r} in {path}.")
    events = _all_events(lambda after: load_events(store.events(args.run_id, max(after, args.after))))
    for event in events:
        _emit(event, args.json, out)
    return EXIT_OK


def command_graph(args: argparse.Namespace, out: TextIO, stdin: TextIO) -> int:
    path = Path(args.db)
    if not path.is_file():
        raise CliError(f"Database not found: {path}")
    store = Store(path)
    if store.run(args.run_id) is None:
        raise CliError(f"No run {args.run_id!r} in {path}.")
    events = _all_events(lambda after: load_events(store.events(args.run_id, after)))
    graph = graph_from_events(events, args.task)
    if graph is None and args.task:
        raise CliError(f"Task {args.task!r} of run {args.run_id!r} researched no nested graph.")
    if graph is None:
        raise CliError(f"Run {args.run_id!r} is not a research run: it built no task graph.")
    rendered = {"mermaid": graph.to_mermaid, "json": graph.to_json, "outline": graph.outline}[args.format]()
    out.write(rendered + "\n")
    return EXIT_OK


def load_suite(path: Path) -> list[EvalCase]:
    """Read a YAML suite: a list of cases, each with ``id``, ``text`` or ``turns`` and ``expect``."""
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise CliError(f"Cannot read suite {path}: {exc}") from exc
    entries = raw.get("cases") if isinstance(raw, dict) else raw
    if not isinstance(entries, list) or not entries:
        raise CliError(f"{path} must contain a non-empty list of cases (or a mapping with 'cases').")
    cases = []
    for index, entry in enumerate(entries):
        if not isinstance(entry, dict):
            raise CliError(f"Case #{index + 1} in {path} is not a mapping.")
        turns = entry.get("turns") or ([entry["text"]] if "text" in entry else [])
        try:
            cases.append(
                EvalCase(
                    id=str(entry.get("id", "")),
                    turns=tuple(str(turn) for turn in turns),
                    expect=dict(entry.get("expect") or {}),
                    category=str(entry.get("category", "general")),
                    critical=bool(entry.get("critical", False)),
                )
            )
        except ValueError as exc:
            raise CliError(f"Case #{index + 1} in {path}: {exc}") from exc
    return cases


def _page(runtime: Runtime, run_id: str, after: int) -> list[StoredEvent]:
    return runtime.events(run_id, after)


def _runner(app: CliApp, runtime: Runtime, timeout: float) -> Callable[[EvalCase], Observation]:
    counter = iter(range(1, 1_000_000))

    def run_case(case: EvalCase) -> Observation:
        thread = f"eval-{case.id}-{next(counter)}"[:80]
        started = time.monotonic()
        events: list[StoredEvent] = []
        for turn, text in enumerate(case.turns):
            run_id = f"{thread}-{turn}"[:80]
            runtime.submit(RunRequest(run_id=run_id, thread_id=thread, agent_id=app.agent_id, text=text))
            if not runtime.wait(run_id, timeout):
                runtime.cancel(run_id)
                runtime.wait(run_id, 5)
            events += _all_events(partial(_page, runtime, run_id))
        return observation_from_events(events, seconds=time.monotonic() - started)

    return run_case


def command_eval(args: argparse.Namespace, out: TextIO, stdin: TextIO) -> int:
    cases = load_suite(Path(args.suite))
    apps = [load_app(spec) for spec in args.app]
    reports: dict[str, dict[str, Any]] = {}
    with tempfile.TemporaryDirectory(prefix="tenet-eval-") as workdir:
        for index, app in enumerate(apps):
            label = app.label or args.app[index]
            if label in reports:
                label = f"{label}#{index + 1}"
            runtime = app.runtime(Store(Path(workdir) / f"app{index}.sqlite"))
            try:
                reports[label] = run_suite(
                    cases, _runner(app, runtime, args.timeout), label=label, repeat=args.repeat
                )
            finally:
                runtime.close()
    if len(reports) == 1:
        (report,) = reports.values()
        markdown = render_markdown(report)
        ok = report["summary"]["critical_failures"] == 0
    else:
        comparison = compare_providers(reports)
        markdown = render_provider_matrix(comparison)
        ok = all(gate["ok"] for gate in comparison["gate"].values())
    out.write(markdown)
    if args.markdown:
        Path(args.markdown).write_text(markdown, encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
    return EXIT_OK if ok else EXIT_FAILED


TOKEN_ENV = "TENET_API_TOKEN"


def _serve_forever(app: Any, host: str, port: int) -> None:  # pragma: no cover - blocks until interrupted
    import uvicorn

    uvicorn.run(app, host=host, port=port, log_level="info")


def command_serve(args: argparse.Namespace, out: TextIO, stdin: TextIO) -> int:
    try:
        from .server import create_app
    except ImportError as exc:
        raise CliError(
            "The HTTP server needs the server extra: pip install 'tenet-harness[server]'."
        ) from exc
    token = os.environ.get(TOKEN_ENV) or None
    if token is None and not args.insecure_no_auth:
        raise CliError(f"Set {TOKEN_ENV} (16+ characters) or pass --insecure-no-auth for local development.")
    app = load_app(args.app)
    runtime = app.runtime(Store(Path(args.db)))
    try:
        asgi = create_app(
            runtime, token=token, allow_unauthenticated=args.insecure_no_auth, agent_id=app.agent_id
        )
        out.write(f"serving {args.db} on http://{args.host}:{args.port}\n")
        out.flush()
        _serve_forever(asgi, args.host, args.port)
    except ValueError as exc:
        raise CliError(str(exc)) from exc
    finally:
        runtime.close()
    return EXIT_OK


def command_mcp(args: argparse.Namespace, out: TextIO, stdin: TextIO) -> int:
    try:
        import anyio

        from .mcp import serve_stdio, toolset_server
    except ImportError as exc:
        raise CliError("Serving MCP needs the mcp extra: pip install 'tenet-harness[mcp]'.") from exc
    app = load_app(args.app)
    agent_id = args.agent or app.agent_id
    if agent_id not in app.registry.agents:
        raise CliError(f"No agent {agent_id!r} in {args.app}.")
    agent = app.registry.get(agent_id)
    server = toolset_server(
        agent.toolsets,
        name=args.name or agent.id,
        instructions=agent.description,
        policy=app.runtime_options.get("policy"),
    )
    anyio.run(serve_stdio, server)
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tenet", description="Run, inspect and evaluate tenet-harness agents."
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="run an agent once and stream its events")
    run.add_argument("app", help="module:attribute or file.py:attribute of a CliApp")
    run.add_argument("text", help="the user message")
    run.add_argument("--agent", help="agent id (default: the app's agent)")
    run.add_argument("--db", default="tenet.sqlite", help="SQLite database (default: %(default)s)")
    run.add_argument("--thread", help="continue this thread instead of starting a new one")
    run.add_argument("--run-id", help="explicit run id (default: random)")
    run.add_argument(
        "--approvals",
        choices=("ask", "approve", "reject"),
        default="ask",
        help="what to do when a tool needs approval (default: %(default)s)",
    )
    run.add_argument("--timeout", type=float, default=300.0, help="seconds before cancelling the run")
    run.add_argument("--json", action="store_true", help="print events as JSON lines")
    run.set_defaults(handler=command_run)

    events = commands.add_parser("events", help="print the stored events of a run")
    events.add_argument("run_id")
    events.add_argument("--db", default="tenet.sqlite", help="SQLite database (default: %(default)s)")
    events.add_argument("--after", type=int, default=0, help="only events after this sequence number")
    events.add_argument("--json", action="store_true", help="print events as JSON lines")
    events.set_defaults(handler=command_events)

    graph = commands.add_parser("graph", help="print the task graph a research run built")
    graph.add_argument("run_id")
    graph.add_argument("--db", default="tenet.sqlite", help="SQLite database (default: %(default)s)")
    graph.add_argument(
        "--format", choices=["mermaid", "json", "outline"], default="mermaid", help="(default: %(default)s)"
    )
    graph.add_argument("--task", help="the nested graph of this deep task (parent/child for deeper levels)")
    graph.set_defaults(handler=command_graph)

    evaluate = commands.add_parser("eval", help="run a YAML suite against one or more apps")
    evaluate.add_argument("suite", help="YAML file with the cases")
    evaluate.add_argument("--app", action="append", required=True, help="app to evaluate (repeatable)")
    evaluate.add_argument("--repeat", type=int, default=3, help="runs per case (default: %(default)s)")
    evaluate.add_argument("--timeout", type=float, default=120.0, help="seconds per turn")
    evaluate.add_argument("--markdown", help="also write the report to this file")
    evaluate.add_argument("--json", help="write the raw reports as JSON to this file")
    evaluate.set_defaults(handler=command_eval)

    serve = commands.add_parser("serve", help="serve runs and approvals over HTTP (needs the server extra)")
    serve.add_argument("app", help="module:attribute or file.py:attribute of a CliApp")
    serve.add_argument("--db", default="tenet.sqlite", help="SQLite database (default: %(default)s)")
    serve.add_argument("--host", default="127.0.0.1", help="interface to bind (default: %(default)s)")
    serve.add_argument("--port", type=int, default=8080, help="port to bind (default: %(default)s)")
    serve.add_argument(
        "--insecure-no-auth",
        action="store_true",
        help=f"serve without a bearer token when {TOKEN_ENV} is unset (local development only)",
    )
    serve.set_defaults(handler=command_serve)

    mcp = commands.add_parser(
        "mcp", help="offer an agent's tools to MCP clients over stdio (needs the mcp extra)"
    )
    mcp.add_argument("app", help="module:attribute or file.py:attribute of a CliApp")
    mcp.add_argument("--agent", help="agent whose toolsets to offer (default: the app's agent)")
    mcp.add_argument("--name", help="server name shown to clients (default: the agent id)")
    mcp.set_defaults(handler=command_mcp)
    return parser


def main(argv: Sequence[str] | None = None, out: TextIO | None = None, stdin: TextIO | None = None) -> int:
    """Entry point of the ``tenet`` command. Returns the exit code."""
    args = build_parser().parse_args(argv)
    output, source = out or sys.stdout, stdin or sys.stdin
    handler: Callable[[argparse.Namespace, TextIO, TextIO], int] = args.handler
    try:
        return handler(args, output, source)
    except (CliError, HarnessError) as exc:
        sys.stderr.write(f"tenet: {exc}\n")
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())
