import json
import secrets
import threading
import time
from pathlib import Path

import httpx
import pytest
import uvicorn

from tenet_harness import Store
from tenet_harness.cli import load_app
from tenet_harness.server import create_app

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
ECHO = f"{EXAMPLES / 'echo_agent.py'}:app"
TICKETS = f"{EXAMPLES / 'approval_agent.py'}:app"
TOKEN = secrets.token_urlsafe(24)  # generated: no credential-shaped literal in the repository
AUTH = {"Authorization": f"Bearer {TOKEN}"}


class Server:
    """The app served by a real uvicorn on a free localhost port: TestClient buffers whole responses, which
    cannot exercise an open event stream, heartbeats or a client disconnecting."""

    def __init__(self, tmp_path, spec, **options):
        app = load_app(spec)
        self.agent_id = app.agent_id
        self.runtime = app.runtime(Store(tmp_path / "t.sqlite"))
        options.setdefault("agent_id", app.agent_id)
        self.asgi = create_app(self.runtime, token=TOKEN, poll_interval=0.01, **options)
        self.server = uvicorn.Server(uvicorn.Config(self.asgi, host="127.0.0.1", port=0, log_level="warning"))
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        assert wait_for(lambda: self.server.started), "uvicorn did not start"
        port = self.server.servers[0].sockets[0].getsockname()[1]
        self.client = httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False)

    def submit(self, **body):
        return self.client.post("/v1/runs", json={"text": "Close OPS-42", **body}, headers=AUTH)

    def frames(self, run_id, headers=None, params=None, until=None):
        """Read the SSE stream until it ends or ``until(frame)`` is true. Comments come back as ``None``."""
        frames, block = [], []
        with self.client.stream(
            "GET", f"/v1/runs/{run_id}/events", headers={**AUTH, **(headers or {})}, params=params
        ) as response:
            assert response.status_code == 200
            assert response.headers["content-type"].startswith("text/event-stream")
            for line in response.iter_lines():
                if line:
                    block.append(line)
                    continue
                frame = parse(block)
                block = []
                frames.append(frame)
                if until and until(frame):
                    break
        return frames

    def close(self):
        self.client.close()
        self.server.should_exit = True
        self.thread.join(10)
        self.runtime.close()


def parse(block):
    if all(line.startswith(":") for line in block):
        return None
    fields = dict(line.split(": ", 1) for line in block if not line.startswith(":"))
    if "data" not in fields:
        return fields
    return {"id": int(fields["id"]), "event": fields["event"], "data": json.loads(fields["data"])}


def events_of(frames):
    return [f for f in frames if f and "data" in f]


@pytest.fixture
def echo(tmp_path):
    server = Server(tmp_path, ECHO)
    yield server
    server.close()


@pytest.fixture
def tickets(tmp_path):
    server = Server(tmp_path, TICKETS, heartbeat=0.05)
    yield server
    server.close()


def test_submit_then_stream_every_event_until_done(echo):
    response = echo.submit(text="Say hello", run_id="r1", thread_id="t1")
    assert response.status_code == 202
    body = response.json()
    assert (body["id"], body["thread_id"], body["agent_id"]) == ("r1", "t1", echo.agent_id)
    assert body["events_url"] == "/v1/runs/r1/events"
    frames = echo.frames("r1")
    assert frames[0] == {"retry": "2000"}
    events = events_of(frames)
    assert [e["id"] for e in events] == list(range(1, len(events) + 1))
    assert events[0]["event"] == "start" and events[-1]["event"] == "done"
    assert events[-1]["data"]["status"] == "completed" and events[-1]["data"]["run_id"] == "r1"
    assert echo.client.get("/v1/runs/r1", headers=AUTH).json()["status"] == "completed"


def test_a_reconnect_resumes_after_the_last_event_id(echo):
    run_id = echo.submit(text="Say hello").json()["id"]
    every = events_of(echo.frames(run_id))
    resumed = events_of(echo.frames(run_id, headers={"Last-Event-ID": str(every[1]["id"])}))
    assert resumed == every[2:]
    assert events_of(echo.frames(run_id, params={"after": every[-1]["id"]})) == []


def test_generated_ids_and_idempotent_resubmission(echo):
    first = echo.submit(text="Say hello").json()
    assert first["id"].startswith("r-") and first["thread_id"].startswith("t-")
    echo.frames(first["id"])
    again = echo.submit(text="Say hello", run_id=first["id"], thread_id=first["thread_id"])
    assert again.status_code == 200 and again.json()["id"] == first["id"]
    conflict = echo.submit(text="Something else", run_id=first["id"], thread_id=first["thread_id"])
    assert conflict.status_code == 409 and conflict.json()["error"]["code"] == "IDEMPOTENCY_CONFLICT"


def test_the_stream_shows_the_approval_and_the_decision_resumes_the_run(tickets):
    run_id = tickets.submit().json()["id"]

    def approve_when_asked(frame):
        if frame and frame.get("event") == "approval_required":
            approval_id = frame["data"]["data"]["approval_id"]
            decided = tickets.client.post(
                f"/v1/approvals/{approval_id}/approve", json={"actor": "alice"}, headers=AUTH
            )
            assert decided.status_code == 200
        return False

    events = events_of(tickets.frames(run_id, until=approve_when_asked))
    kinds = [e["event"] for e in events]
    assert kinds.index("approval_required") < kinds.index("approval_resolved") < kinds.index("done")
    assert events[-1]["data"]["status"] == "completed"


def test_heartbeats_while_a_run_waits(tickets):
    run_id = tickets.submit().json()["id"]
    frames = tickets.frames(run_id, until=lambda frame: frame is None)
    assert frames[-1] is None  # a ": keep-alive" comment arrived while the run waited for approval
    tickets.client.post(f"/v1/runs/{run_id}/cancel", headers=AUTH)


def test_cancel_stops_a_waiting_run(tickets):
    run_id = tickets.submit().json()["id"]
    assert wait_for(lambda: tickets.runtime.pending_approvals())
    response = tickets.client.post(f"/v1/runs/{run_id}/cancel", headers=AUTH)
    assert response.status_code == 202 and response.json() == {"run_id": run_id, "cancelling": True}
    last = events_of(tickets.frames(run_id))[-1]
    assert last["event"] == "done" and last["data"]["status"] == "cancelled"
    again = tickets.client.post(f"/v1/runs/{run_id}/cancel", headers=AUTH)
    assert again.status_code == 200 and again.json()["cancelling"] is False


def test_a_busy_conversation_is_429(tickets):
    first = tickets.submit().json()
    second = tickets.submit(thread_id=first["thread_id"])
    assert second.status_code == 429 and second.json()["error"]["code"] == "BUSY"
    tickets.client.post(f"/v1/runs/{first['id']}/cancel", headers=AUTH)


def wait_for(condition, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if result := condition():
            return result
        time.sleep(0.02)
    return None


@pytest.mark.parametrize(
    ("method", "path", "kwargs", "status", "code"),
    [
        ("POST", "/v1/runs", {"json": {"text": "hi", "agent_id": "nope"}}, 404, "UNKNOWN_AGENT"),
        ("POST", "/v1/runs", {"json": {"text": ""}}, 422, "INVALID_BODY"),
        ("POST", "/v1/runs", {"json": {"text": "hi", "run_id": "../etc"}}, 422, "INVALID_BODY"),
        ("POST", "/v1/runs", {"json": {"text": "   "}}, 422, "EMPTY_MESSAGE"),
        ("GET", "/v1/runs/missing", {}, 404, "RUN_NOT_FOUND"),
        ("GET", "/v1/runs/missing/events", {}, 404, "RUN_NOT_FOUND"),
        ("POST", "/v1/runs/missing/cancel", {}, 404, "RUN_NOT_FOUND"),
        ("GET", "/v1/runs/missing/events", {"headers": {"Last-Event-ID": "x"}}, 404, "RUN_NOT_FOUND"),
    ],
)
def test_run_errors(echo, method, path, kwargs, status, code):
    headers = {**AUTH, **kwargs.pop("headers", {})}
    response = echo.client.request(method, path, headers=headers, **kwargs)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code


def test_an_invalid_cursor_is_400(echo):
    run_id = echo.submit(text="Say hello").json()["id"]
    response = echo.client.get(f"/v1/runs/{run_id}/events", params={"after": "-1"}, headers=AUTH)
    assert response.status_code == 400 and response.json()["error"]["code"] == "INVALID_CURSOR"


def test_without_a_default_agent_the_body_must_name_one(tmp_path):
    server = Server(tmp_path, ECHO, agent_id=None)
    try:
        response = server.submit(text="Say hello")
        assert response.status_code == 422 and "agent_id is required" in response.json()["error"]["message"]
        named = server.submit(text="Say hello", agent_id=server.agent_id)
        assert named.status_code == 202
        server.frames(named.json()["id"])
    finally:
        server.close()


def test_streams_are_authenticated(echo):
    run_id = echo.submit(text="Say hello").json()["id"]
    assert echo.client.get(f"/v1/runs/{run_id}/events").status_code == 401


def test_several_readers_of_one_run_see_the_same_events(echo):
    run_id = echo.submit(text="Say hello").json()["id"]
    results = []
    readers = [
        threading.Thread(target=lambda: results.append(events_of(echo.frames(run_id)))) for _ in range(3)
    ]
    for reader in readers:
        reader.start()
    for reader in readers:
        reader.join(10)
    assert len(results) == 3 and results[0] == results[1] == results[2]
    assert results[0][-1]["data"]["status"] == "completed"


def test_a_client_that_disconnects_does_not_stop_the_run(tickets):
    run_id = tickets.submit().json()["id"]
    tickets.frames(run_id, until=lambda frame: frame is not None and "data" in frame)  # read one event, leave
    pending = wait_for(tickets.runtime.pending_approvals)
    assert pending and run_id in tickets.runtime.active_run_ids
    tickets.runtime.resolve_approval(pending[0]["id"], True)
    assert events_of(tickets.frames(run_id))[-1]["data"]["status"] == "completed"
