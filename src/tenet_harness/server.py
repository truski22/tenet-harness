"""HTTP API for a running :class:`~tenet_harness.runtime.Runtime` (optional ``server`` extra).

``pip install tenet-harness[server]``. Every route except ``/healthz`` requires
``Authorization: Bearer <token>``; creating an app without a token is refused unless
``allow_unauthenticated=True`` is passed explicitly (local development only). Errors are JSON
``{"error": {"code": ..., "message": ...}}`` with stable codes.

Routes::

    GET  /healthz                         liveness and number of active runs (no auth)
    GET  /v1/approvals?status=&run_id=    approval requests, oldest first (arguments already redacted)
    GET  /v1/approvals/{id}               one approval request
    POST /v1/approvals/{id}/approve       {"actor": "alice", "note": "..."} (both optional)
    POST /v1/approvals/{id}/reject        same body
"""

from __future__ import annotations

import hmac
import json
from collections.abc import Awaitable, Callable
from typing import Any

from pydantic import BaseModel, Field, ValidationError
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response
from starlette.routing import Route

from .errors import RunRejected
from .runtime import Runtime

APPROVAL_STATUSES = frozenset({"pending", "approved", "rejected", "expired", "cancelled"})
PUBLIC_PATHS = frozenset({"/healthz"})
_STATUS_FOR_CODE = {
    "APPROVAL_NOT_FOUND": 404,
    "APPROVAL_NOT_PENDING": 409,
    "APPROVAL_STALE": 410,
}
MAX_BODY_BYTES = 16_384


class Decision(BaseModel):
    """Body of an approve / reject request."""

    actor: str = Field(default="api", min_length=1, max_length=80, pattern=r"^[\w.@+-]+$")
    note: str = Field(default="", max_length=1000)


def error(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message}}, status_code=status)


class BearerAuth(BaseHTTPMiddleware):
    """Constant-time bearer token check for every non-public path."""

    def __init__(self, app: Any, token: str) -> None:
        super().__init__(app)
        self._expected = f"Bearer {token}".encode()

    async def dispatch(
        self, request: Request, call_next: Callable[[Request], Awaitable[Response]]
    ) -> Response:
        if request.url.path in PUBLIC_PATHS:
            return await call_next(request)
        supplied = request.headers.get("authorization", "").encode()
        if not hmac.compare_digest(supplied, self._expected):
            return error(401, "UNAUTHORIZED", "Missing or invalid bearer token.")
        return await call_next(request)


def create_app(runtime: Runtime, *, token: str | None, allow_unauthenticated: bool = False) -> Starlette:
    """Build the ASGI app. Serve it with any ASGI server, for example ``uvicorn.run(app)``."""
    if not token and not allow_unauthenticated:
        raise ValueError(
            "An API token is required; pass allow_unauthenticated=True only for local development."
        )
    if token is not None and len(token) < 16:
        raise ValueError("The API token must be at least 16 characters.")

    def healthz(request: Request) -> JSONResponse:
        return JSONResponse({"status": "ok", "active_runs": len(runtime.active_run_ids)})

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
        body = await request.body()
        if len(body) > MAX_BODY_BYTES:
            return error(413, "BODY_TOO_LARGE", "Request body is too large.")
        try:
            decision = Decision.model_validate(json.loads(body) if body.strip() else {})
        except (json.JSONDecodeError, ValidationError) as exc:
            return error(422, "INVALID_BODY", str(exc).splitlines()[0])
        approve = action == "approve"
        try:
            record = runtime.resolve_approval(
                request.path_params["approval_id"], approve, actor=decision.actor, note=decision.note
            )
        except RunRejected as exc:
            return error(_STATUS_FOR_CODE.get(exc.code, 409), exc.code, str(exc))
        return JSONResponse(record)

    middleware = [Middleware(BearerAuth, token=token)] if token else []
    return Starlette(
        routes=[
            Route("/healthz", healthz, methods=["GET"]),
            Route("/v1/approvals", list_approvals, methods=["GET"]),
            Route("/v1/approvals/{approval_id}", get_approval, methods=["GET"]),
            Route("/v1/approvals/{approval_id}/{action:str}", decide, methods=["POST"]),
        ],
        middleware=middleware,
    )
