"""HTTP API for a running :class:`~tenet_harness.runtime.Runtime` (optional ``server`` extra).

``pip install tenet-harness[server]``. Every route except ``/healthz`` requires
``Authorization: Bearer <token>``; creating an app without a token is refused unless
``allow_unauthenticated=True`` is passed explicitly (local development only). Errors are JSON
``{"error": {"code": ..., "message": ...}}`` with stable codes.

Routes::

    GET  /healthz                         liveness and number of active runs (no auth)
    POST /v1/runs                         {"text": ..., "agent_id"?, "thread_id"?, "run_id"?} -> 202
    GET  /v1/runs/{id}                    the run record (status, usage)
    GET  /v1/runs/{id}/events?after=      the run's events as Server-Sent Events (honours Last-Event-ID)
    POST /v1/runs/{id}/cancel             ask an active run to stop
    GET  /v1/approvals?status=&run_id=    approval requests, oldest first (arguments already redacted)
    GET  /v1/approvals/{id}               one approval request
    POST /v1/approvals/{id}/approve       {"actor": "alice", "note": "..."} (both optional)
    POST /v1/approvals/{id}/reject        same body
"""

from __future__ import annotations

import asyncio
import hmac
import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any, TypeVar

from pydantic import BaseModel, Field, ValidationError
from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse, PlainTextResponse, RedirectResponse, Response, StreamingResponse
from starlette.routing import Route
from starlette.types import ASGIApp, Receive, Scope, Send

from .dynamic import ResearchAgent
from .errors import BusyError, RunRejected
from .events import StoredEvent, UnknownEvent, event_payload
from .runs import RunRequest
from .runtime import Runtime
from .ui import ASSETS, CONTENT_SECURITY_POLICY, PAGES

APPROVAL_STATUSES = frozenset({"pending", "approved", "rejected", "expired", "cancelled"})
PUBLIC_PATHS = frozenset(
    {"/", "/healthz", "/ui/", *PAGES, *ASSETS}
)  # the UI holds no data; it asks for the token
_STATUS_FOR_CODE = {
    "APPROVAL_NOT_FOUND": 404,
    "APPROVAL_NOT_PENDING": 409,
    "APPROVAL_STALE": 410,
    "EMPTY_MESSAGE": 422,
    "IDEMPOTENCY_CONFLICT": 409,
    "OTHER_AGENT": 409,
    "APPROVAL_PENDING": 409,
    "DAILY_BUDGET_EXCEEDED": 429,
    "RUN_NOT_FOUND": 404,
    "NOT_RESUMABLE": 409,
}
MAX_BODY_BYTES = 65_536
ID_PATTERN = r"^[a-zA-Z0-9_-]{1,80}$"

Body = TypeVar("Body", bound=BaseModel)


class Decision(BaseModel):
    """Body of an approve / reject request."""

    actor: str = Field(default="api", min_length=1, max_length=80, pattern=r"^[\w.@+-]+$")
    note: str = Field(default="", max_length=1000)


class Submission(BaseModel):
    """Body of ``POST /v1/runs``. Missing ids are generated; ``agent_id`` defaults to the app's agent."""

    text: str = Field(min_length=1, max_length=16000)
    agent_id: str | None = Field(default=None, pattern=ID_PATTERN)
    thread_id: str | None = Field(default=None, pattern=ID_PATTERN)
    run_id: str | None = Field(default=None, pattern=ID_PATTERN)


class HttpError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code = status, code


def error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


class BearerAuth:
    """Constant-time bearer token check for every non-public path (plain ASGI, safe for streaming)."""

    def __init__(self, app: ASGIApp, token: str) -> None:
        self.app = app
        self._expected = f"Bearer {token}".encode()

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http" and scope["path"] not in PUBLIC_PATHS:
            supplied = dict(scope["headers"]).get(b"authorization", b"")
            if not hmac.compare_digest(supplied, self._expected):
                await error(401, "UNAUTHORIZED", "Missing or invalid bearer token.")(scope, receive, send)
                return
        await self.app(scope, receive, send)


async def read_body(request: Request, model: type[Body]) -> Body:
    body = await request.body()
    if len(body) > MAX_BODY_BYTES:
        raise HttpError(413, "BODY_TOO_LARGE", "Request body is too large.")
    try:
        return model.model_validate(json.loads(body) if body.strip() else {})
    except (json.JSONDecodeError, ValidationError) as exc:
        raise HttpError(422, "INVALID_BODY", str(exc).splitlines()[0]) from exc


def sse(event: StoredEvent) -> str:
    """One Server-Sent Events frame; the sequence number is the event id, so clients can resume."""
    payload = event.payload if isinstance(event, UnknownEvent) else event_payload(event)
    return f"id: {event.sequence}\nevent: {event.type}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def create_app(
    runtime: Runtime,
    *,
    token: str | None,
    allow_unauthenticated: bool = False,
    agent_id: str | None = None,
    poll_interval: float = 0.1,
    heartbeat: float = 15.0,
) -> Starlette:
    """Build the ASGI app. Serve it with any ASGI server, for example ``uvicorn.run(app)``.

    ``agent_id`` is used for submitted runs that name none. An event stream polls the store every
    ``poll_interval`` seconds, sends a comment line every ``heartbeat`` seconds so proxies keep it open, and
    closes once the run is no longer active and every event has been sent.
    """
    if not token and not allow_unauthenticated:
        raise ValueError(
            "An API token is required; pass allow_unauthenticated=True only for local development."
        )
    if token is not None and len(token) < 16:
        raise ValueError("The API token must be at least 16 characters.")

    def run_record(run_id: str) -> dict[str, Any]:
        record = runtime.store.run(run_id)
        if record is None:
            raise HttpError(404, "RUN_NOT_FOUND", "No such run.")
        return record

    def page(request: Request) -> Response:
        headers = {"Content-Security-Policy": CONTENT_SECURITY_POLICY, "Cache-Control": "no-store"}
        path = request.url.path.rstrip("/") or "/ui"
        return Response(PAGES[path], media_type="text/html; charset=utf-8", headers=headers)

    def asset(request: Request) -> Response:
        body, media_type = ASSETS[request.url.path]
        return Response(
            body, media_type=f"{media_type}; charset=utf-8", headers={"Cache-Control": "no-cache"}
        )

    def home(request: Request) -> Response:
        return RedirectResponse("/ui", status_code=307)

    def healthz(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "active_runs": len(runtime.active_run_ids)})

    async def submit_run(request: Request) -> JSONResponse:
        body = await read_body(request, Submission)
        agent = body.agent_id or agent_id
        if agent is None:
            raise HttpError(422, "INVALID_BODY", "agent_id is required: this server has no default agent.")
        if agent not in runtime.registry.agents:
            raise HttpError(404, "UNKNOWN_AGENT", f"No agent {agent!r}.")
        run = RunRequest(
            run_id=body.run_id or f"r-{uuid.uuid4().hex[:12]}",
            thread_id=body.thread_id or f"t-{uuid.uuid4().hex[:12]}",
            agent_id=agent,
            text=body.text,
        )
        existed = runtime.store.run(run.run_id) is not None
        try:
            record = await run_in_threadpool(runtime.submit, run)
        except BusyError as exc:
            raise HttpError(429, exc.code, str(exc)) from exc
        record["events_url"] = f"/v1/runs/{run.run_id}/events"
        return JSONResponse(record, status_code=200 if existed else 202)

    def list_runs(request: Request) -> JSONResponse:
        """The latest runs, newest first (``?limit=`` between 1 and 200, default 50)."""
        raw = request.query_params.get("limit", "50")
        if not raw.isdigit() or not 1 <= int(raw) <= 200:
            raise HttpError(400, "INVALID_LIMIT", "limit must be an integer between 1 and 200.")
        return JSONResponse({"runs": runtime.store.recent_runs(int(raw))})

    def list_agents(request: Request) -> JSONResponse:
        """The agents this server runs; research agents also list their workers."""
        agents = []
        for entry in runtime.registry.list():
            agent = runtime.registry.get(entry["id"])
            entry["kind"] = "chat"
            if isinstance(agent, ResearchAgent):
                entry["kind"] = "research"
                entry["workers"] = [
                    {"id": w.id, "description": w.description, "deep": w.deep} for w in agent.workers
                ]
            entry["default"] = entry["id"] == agent_id
            agents.append(entry)
        return JSONResponse({"agents": agents})

    def get_run(request: Request) -> JSONResponse:
        return JSONResponse(run_record(request.path_params["run_id"]))

    def get_graph(request: Request) -> Response:
        """The task graph of a research run, rebuilt from its events (JSON; Mermaid with ?format=mermaid)."""
        run_id = request.path_params["run_id"]
        run_record(run_id)
        form = request.query_params.get("format", "json")
        if form not in {"json", "mermaid"}:
            raise HttpError(400, "INVALID_FORMAT", "format must be json or mermaid.")
        task = request.query_params.get("task") or None
        graph = runtime.graph(run_id, task)
        if graph is None and task:
            raise HttpError(404, "NO_SUBGRAPH", "This task researched no nested graph.")
        if graph is None:
            raise HttpError(404, "NOT_A_RESEARCH_RUN", "This run built no task graph.")
        if form == "mermaid":
            return PlainTextResponse(graph.to_mermaid() + "\n", media_type="text/vnd.mermaid")
        return JSONResponse({"run_id": run_id, **graph.to_dict(), "mermaid": graph.to_mermaid()})

    async def resume_run(request: Request) -> JSONResponse:
        """Continue an interrupted research run from its events."""
        try:
            record = await run_in_threadpool(runtime.resume_research, request.path_params["run_id"])
        except BusyError as exc:
            raise HttpError(429, exc.code, str(exc)) from exc
        return JSONResponse({**record, "events_url": f"/v1/runs/{record['id']}/events"}, status_code=202)

    def cancel_run(request: Request) -> JSONResponse:
        run_id = request.path_params["run_id"]
        run_record(run_id)
        active = run_id in runtime.active_run_ids
        runtime.cancel(run_id)
        return JSONResponse({"run_id": run_id, "cancelling": active}, status_code=202 if active else 200)

    async def stream_events(request: Request) -> StreamingResponse:
        run_id = request.path_params["run_id"]
        await run_in_threadpool(run_record, run_id)
        cursor = request.headers.get("last-event-id") or request.query_params.get("after") or "0"
        if not cursor.isdigit():
            raise HttpError(400, "INVALID_CURSOR", "after / Last-Event-ID must be a sequence number.")

        async def frames() -> AsyncIterator[str]:
            after, quiet_since = int(cursor), time.monotonic()
            yield "retry: 2000\n\n"
            while not await request.is_disconnected():
                active = run_id in runtime.active_run_ids
                page = await run_in_threadpool(runtime.events, run_id, after)
                for event in page:
                    after = event.sequence
                    yield sse(event)
                if page:
                    quiet_since = time.monotonic()
                    continue
                if not active:
                    return  # the run was already inactive before this empty read: nothing more will come
                if time.monotonic() - quiet_since >= heartbeat:
                    quiet_since = time.monotonic()
                    yield ": keep-alive\n\n"
                await asyncio.sleep(poll_interval)

        headers = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
        return StreamingResponse(frames(), media_type="text/event-stream", headers=headers)

    def list_approvals(request: Request) -> JSONResponse:
        status = request.query_params.get("status") or None
        if status is not None and status not in APPROVAL_STATUSES:
            return error(400, "INVALID_STATUS", f"status must be one of {sorted(APPROVAL_STATUSES)}.")
        run_id = request.query_params.get("run_id") or None
        return JSONResponse({"approvals": runtime.store.approvals(run_id=run_id, status=status)})

    def get_approval(request: Request) -> JSONResponse:
        record = runtime.store.approval(request.path_params["approval_id"])
        if record is None:
            return error(404, "APPROVAL_NOT_FOUND", "No such approval request.")
        return JSONResponse(record)

    async def decide(request: Request) -> JSONResponse:
        action = request.path_params["action"]
        if action not in ("approve", "reject"):
            return error(404, "NOT_FOUND", "Unknown action; use approve or reject.")
        decision = await read_body(request, Decision)
        record = await run_in_threadpool(
            runtime.resolve_approval,
            request.path_params["approval_id"],
            action == "approve",
            decision.actor,
            decision.note,
        )
        return JSONResponse(record)

    async def http_error(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, HttpError)
        return error(exc.status, exc.code, str(exc))

    async def rejected(request: Request, exc: Exception) -> JSONResponse:
        assert isinstance(exc, RunRejected)
        return error(_STATUS_FOR_CODE.get(exc.code, 409), exc.code, str(exc))

    middleware = [Middleware(BearerAuth, token=token)] if token else []
    return Starlette(
        routes=[
            Route("/healthz", healthz, methods=["GET"]),
            Route("/", home, methods=["GET"]),
            *(Route(path, page, methods=["GET"]) for path in (*PAGES, "/ui/")),
            *(Route(path, asset, methods=["GET"]) for path in ASSETS),
            Route("/v1/runs", submit_run, methods=["POST"]),
            Route("/v1/runs", list_runs, methods=["GET"]),
            Route("/v1/agents", list_agents, methods=["GET"]),
            Route("/v1/runs/{run_id}", get_run, methods=["GET"]),
            Route("/v1/runs/{run_id}/events", stream_events, methods=["GET"]),
            Route("/v1/runs/{run_id}/graph", get_graph, methods=["GET"]),
            Route("/v1/runs/{run_id}/cancel", cancel_run, methods=["POST"]),
            Route("/v1/runs/{run_id}/resume", resume_run, methods=["POST"]),
            Route("/v1/approvals", list_approvals, methods=["GET"]),
            Route("/v1/approvals/{approval_id}", get_approval, methods=["GET"]),
            Route("/v1/approvals/{approval_id}/{action:str}", decide, methods=["POST"]),
        ],
        middleware=middleware,
        exception_handlers={HttpError: http_error, RunRejected: rejected},
    )
