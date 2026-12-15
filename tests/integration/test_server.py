import os
import secrets
import time
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from tenet_harness import RunRequest, Store
from tenet_harness.cli import load_app, main
from tenet_harness.events import ToolResultEvent
from tenet_harness.server import create_app

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
TICKETS = f"{EXAMPLES / 'approval_agent.py'}:app"
TOKEN = secrets.token_urlsafe(24)  # generated: no credential-shaped literal in the repository
AUTH = {"Authorization": f"Bearer {TOKEN}"}


def wait_for(condition, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if result := condition():
            return result
        time.sleep(0.02)
    return None


@pytest.fixture
def site(tmp_path):
    runtime = load_app(TICKETS).runtime(Store(tmp_path / "t.sqlite"))
    client = TestClient(create_app(runtime, token=TOKEN))
    yield runtime, client
    client.close()
    runtime.close()


def pending_request(runtime, run_id="r1"):
    runtime.submit(
        RunRequest(run_id=run_id, thread_id=f"t-{run_id}", agent_id="tickets", text="Close OPS-42")
    )
    pending = wait_for(runtime.pending_approvals)
    assert pending, "the run never asked for approval"
    return pending[0]


def final_status(runtime, run_id="r1"):
    return wait_for(
        lambda: (
            (runtime.store.run(run_id) or {}).get("status") in ("completed", "failed")
            and runtime.store.run(run_id)["status"]
        )
    )


def test_health_needs_no_token(site):
    _, client = site
    response = client.get("/healthz")
    assert response.status_code == 200 and response.json() == {"status": "ok", "active_runs": 0}


@pytest.mark.parametrize("header", [None, f"Bearer {TOKEN[::-1]}", TOKEN, f"bearer {TOKEN}x"])
def test_every_other_route_needs_the_exact_bearer_token(site, header):
    _, client = site
    headers = {"Authorization": header} if header else {}
    for method, path in [
        ("GET", "/v1/approvals"),
        ("GET", "/v1/approvals/a1"),
        ("POST", "/v1/approvals/a1/approve"),
    ]:
        response = client.request(method, path, headers=headers)
        assert response.status_code == 401
        assert response.json()["error"]["code"] == "UNAUTHORIZED"


def test_list_and_get_show_the_redacted_request(site):
    runtime, client = site
    request = pending_request(runtime)
    listed = client.get("/v1/approvals", params={"status": "pending"}, headers=AUTH).json()["approvals"]
    assert [a["id"] for a in listed] == [request["id"]]
    one = client.get(f"/v1/approvals/{request['id']}", headers=AUTH).json()
    assert one["tool"] == "close_ticket" and one["status"] == "pending"
    assert one["args"]["ticket"] == "OPS-42" and "s3cret" not in str(one)
    assert client.get("/v1/approvals", params={"run_id": "other"}, headers=AUTH).json() == {"approvals": []}
    runtime.resolve_approval(request["id"], False)


@pytest.mark.parametrize(
    ("action", "status", "outcome"),
    [("approve", "approved", ["success"]), ("reject", "rejected", ["error"])],
)
def test_a_decision_resumes_the_waiting_run(site, action, status, outcome):
    runtime, client = site
    request = pending_request(runtime)
    response = client.post(
        f"/v1/approvals/{request['id']}/{action}", json={"actor": "alice", "note": "checked"}, headers=AUTH
    )
    assert response.status_code == 200
    body = response.json()
    assert (body["status"], body["decided_by"], body["note"]) == (status, "alice", "checked")
    assert final_status(runtime) == "completed"
    results = [e for e in runtime.events("r1", 0) if isinstance(e, ToolResultEvent)]
    assert [e.status for e in results] == outcome
    again = client.post(f"/v1/approvals/{request['id']}/approve", headers=AUTH)
    assert again.status_code == 409 and again.json()["error"]["code"] == "APPROVAL_NOT_PENDING"


def test_an_empty_body_uses_the_default_actor(site):
    runtime, client = site
    request = pending_request(runtime)
    response = client.post(f"/v1/approvals/{request['id']}/approve", headers=AUTH)
    assert response.status_code == 200 and response.json()["decided_by"] == "api"


@pytest.mark.parametrize(
    ("path", "kwargs", "status", "code"),
    [
        ("/v1/approvals/missing", {}, 404, "APPROVAL_NOT_FOUND"),
        ("/v1/approvals?status=bogus", {}, 400, "INVALID_STATUS"),
        ("/v1/approvals/missing/approve", {"json": {}}, 404, "APPROVAL_NOT_FOUND"),
        ("/v1/approvals/missing/delete", {"json": {}}, 404, "NOT_FOUND"),
        ("/v1/approvals/missing/approve", {"content": b"{not json"}, 422, "INVALID_BODY"),
        ("/v1/approvals/missing/approve", {"json": {"actor": "a b"}}, 422, "INVALID_BODY"),
        ("/v1/approvals/missing/approve", {"json": {"note": "x" * 1001}}, 422, "INVALID_BODY"),
        ("/v1/approvals/missing/approve", {"content": b" " * 20_000}, 413, "BODY_TOO_LARGE"),
    ],
)
def test_errors_are_json_with_stable_codes(site, path, kwargs, status, code):
    _, client = site
    method = "POST" if kwargs else "GET"
    response = client.request(method, path, headers=AUTH, **kwargs)
    assert response.status_code == status
    assert response.json()["error"]["code"] == code


def test_stale_requests_are_gone(tmp_path):
    first = load_app(TICKETS).runtime(Store(tmp_path / "t.sqlite"))
    request = pending_request(first)
    first.close()  # the process stops; the request outlives it
    app = load_app(TICKETS)
    app.runtime_options["approval_ttl"] = 0.0
    second = app.runtime(Store(tmp_path / "t.sqlite"))
    with TestClient(create_app(second, token=TOKEN)) as client:
        response = client.post(f"/v1/approvals/{request['id']}/approve", headers=AUTH)
    second.close()
    assert response.status_code == 410 and response.json()["error"]["code"] == "APPROVAL_STALE"


def test_create_app_refuses_weak_or_missing_tokens(site):
    runtime, _ = site
    with pytest.raises(ValueError, match="token is required"):
        create_app(runtime, token=None)
    with pytest.raises(ValueError, match="at least 16"):
        create_app(runtime, token="short")
    client = TestClient(create_app(runtime, token=None, allow_unauthenticated=True))
    assert client.get("/v1/approvals").status_code == 200


def test_serve_command(tmp_path, monkeypatch, capsys):
    served = []
    monkeypatch.setattr(
        "tenet_harness.cli._serve_forever", lambda app, host, port: served.append((host, port))
    )
    monkeypatch.delenv("TENET_API_TOKEN", raising=False)
    db = str(tmp_path / "t.sqlite")
    assert main(["serve", TICKETS, "--db", db]) == 2
    assert "TENET_API_TOKEN" in capsys.readouterr().err
    assert main(["serve", TICKETS, "--db", db, "--insecure-no-auth", "--port", "9000"]) == 0
    monkeypatch.setenv("TENET_API_TOKEN", "short")
    assert main(["serve", TICKETS, "--db", db]) == 2
    assert "at least 16" in capsys.readouterr().err
    monkeypatch.setenv("TENET_API_TOKEN", TOKEN)
    assert main(["serve", TICKETS, "--db", db]) == 0
    assert served == [("127.0.0.1", 9000), ("127.0.0.1", 8080)]
    assert os.environ["TENET_API_TOKEN"] == TOKEN


def test_serve_without_the_extra_gives_an_install_hint(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(__import__("sys").modules, "tenet_harness.server", None)
    monkeypatch.setenv("TENET_API_TOKEN", TOKEN)
    assert main(["serve", TICKETS, "--db", str(tmp_path / "t.sqlite")]) == 2
    assert "tenet-harness[server]" in capsys.readouterr().err
