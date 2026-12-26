"""The task graph of a research run, seen from outside: replay, CLI, HTTP API, example, streaming."""

import io
import json
import runpy
import secrets
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from starlette.testclient import TestClient

from tenet_harness import RunRequest, Store
from tenet_harness.cli import describe, load_app, main
from tenet_harness.dynamic import graph_from_events
from tenet_harness.events import parse_events
from tenet_harness.server import create_app
from tenet_harness.testing import ScriptedProvider

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
RESEARCH = f"{EXAMPLES / 'research_agent.py'}:app"
ECHO = f"{EXAMPLES / 'echo_agent.py'}:app"
TOKEN = secrets.token_urlsafe(24)
AUTH = {"Authorization": f"Bearer {TOKEN}"}
QUESTION = "Heat pumps: Spain vs Norway?"


def code_of(response):
    return response.json()["error"]["code"]


def cli(*argv):
    out = io.StringIO()
    return main([str(a) for a in argv], out=out, stdin=io.StringIO("")), out.getvalue()


def test_the_example_plans_a_second_round_because_a_finding_is_disputed(capsys):
    runpy.run_path(str(EXAMPLES / "research_agent.py"), run_name="__main__")
    out = capsys.readouterr().out
    assert "grew 3% according to official statistics" in out
    assert "[compare] [norway] [norway-growth] [spain]" in out
    assert "t_spain --> t_compare" in out and ":::done" in out
    assert "[(1, ['spain', 'norway', 'compare']), (2, ['norway-growth']), (3, [])]" in out
    assert "Sources:\n- [norway] kb/no-2025 — Norwegian housing survey" in out


def test_cli_streams_the_graph_as_it_grows_and_prints_it_afterwards(tmp_path):
    db = tmp_path / "r.sqlite"
    code, out = cli("run", RESEARCH, QUESTION, "--db", db, "--run-id", "r1", "--thread", "t1")
    lines = out.splitlines()
    assert code == 0
    assert lines[0] == "◆ plan round 1: +spain, +norway, +compare (after spain, norway)"
    assert lines[1] == "  One task per country in parallel, then a comparison."
    assert "[spain] → kb_search" in lines and "[norway] ← kb_search: success" in lines
    assert "  ✓ compare" in lines and "◆ plan round 2: +norway-growth" in lines
    assert "◆ plan round 3: no new tasks · planning done" in lines
    code, mermaid = cli("graph", "r1", "--db", db)
    assert code == 0 and mermaid.startswith("flowchart TD") and "t_norway --> t_compare" in mermaid
    code, raw = cli("graph", "r1", "--db", db, "--format", "json")
    data = json.loads(raw)
    assert [t["id"] for t in data["tasks"]] == ["spain", "norway", "compare", "norway-growth"]
    assert data["tasks"][0]["result"].startswith("Spain: heat pump sales grew 12%")
    assert data["rounds"][1]["note"] == "Resolve the disputed figure before answering."
    code, outline = cli("graph", "r1", "--db", db, "--format", "outline")
    assert code == 0 and "- [done] compare (analyst) (after spain, norway)" in outline


def test_cli_graph_errors(tmp_path, capsys):
    db = tmp_path / "r.sqlite"
    assert cli("graph", "r1", "--db", db)[0] == 2
    assert "Database not found" in capsys.readouterr().err
    cli("run", ECHO, "Say hello", "--db", db, "--run-id", "echo1")
    assert cli("graph", "missing", "--db", db)[0] == 2
    assert "No run 'missing'" in capsys.readouterr().err
    assert cli("graph", "echo1", "--db", db)[0] == 2
    assert "is not a research run" in capsys.readouterr().err


def test_http_api_serves_the_graph_as_json_or_mermaid(tmp_path):
    runtime = load_app(RESEARCH).runtime(Store(tmp_path / "r.sqlite"))
    client = TestClient(create_app(runtime, token=TOKEN))
    try:
        runtime.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="research", text=QUESTION))
        assert runtime.wait("r1", 20)
        response = client.get("/v1/runs/r1/graph", headers=AUTH)
        assert response.status_code == 200
        body = response.json()
        assert (
            body["run_id"] == "r1" and len(body["tasks"]) == 4 and body["mermaid"].startswith("flowchart TD")
        )
        assert {t["status"] for t in body["tasks"]} == {"done"}
        text = client.get("/v1/runs/r1/graph?format=mermaid", headers=AUTH)
        assert text.headers["content-type"].startswith("text/vnd.mermaid") and "t_spain" in text.text
        assert code_of(client.get("/v1/runs/r1/graph?format=png", headers=AUTH)) == "INVALID_FORMAT"
        assert code_of(client.get("/v1/runs/nope/graph", headers=AUTH)) == "RUN_NOT_FOUND"
        assert client.get("/v1/runs/r1/graph").status_code == 401
    finally:
        client.close()
        runtime.close()


def test_a_chat_run_has_no_graph(tmp_path):
    runtime = load_app(ECHO).runtime(Store(tmp_path / "e.sqlite"))
    client = TestClient(create_app(runtime, token=TOKEN))
    try:
        runtime.submit(RunRequest(run_id="e1", thread_id="t1", agent_id="echo", text="Say hello"))
        assert runtime.wait("e1", 10)
        assert runtime.graph("e1") is None
        assert code_of(client.get("/v1/runs/e1/graph", headers=AUTH)) == "NOT_A_RESEARCH_RUN"
    finally:
        client.close()
        runtime.close()


def test_replay_rebuilds_the_same_graph_from_raw_or_typed_events(tmp_path):
    runtime = load_app(RESEARCH).runtime(Store(tmp_path / "r.sqlite"))
    try:
        runtime.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="research", text=QUESTION))
        assert runtime.wait("r1", 20)
        raw = runtime.store.events("r1")
        typed = runtime.all_events("r1")
    finally:
        runtime.close()
    from_raw, from_typed = graph_from_events(raw), graph_from_events(typed)
    assert from_raw is not None and from_typed is not None
    assert from_raw.to_dict() == from_typed.to_dict()
    assert from_typed.tasks["compare"].depth == 2 and from_typed.tasks["norway-growth"].round == 2
    partial = graph_from_events(raw[: next(i for i, e in enumerate(raw) if e["type"] == "graph_task") + 1])
    assert partial is not None and partial.tasks["spain"].status == "running"
    assert partial.tasks["compare"].status == "pending"
    assert graph_from_events([]) is None


def test_failed_tasks_are_replayed_with_their_error():
    header = {"version": 1, "run_id": "r", "thread_id": "t"}
    events = parse_events(
        [
            {
                **header,
                "sequence": 1,
                "type": "graph_plan",
                "data": {"round": 1, "added": [{"id": "a", "question": "Q?", "worker": "w", "depth": 1}]},
            },
            {
                **header,
                "sequence": 2,
                "type": "graph_task",
                "name": "a",
                "status": "failed",
                "message": "boom",
            },
            {**header, "sequence": 3, "type": "graph_task", "name": "ghost", "status": "done"},
        ]
    )
    graph = graph_from_events(events)
    assert graph is not None and graph.tasks["a"].error == "boom" and list(graph.tasks) == ["a"]
    assert describe(events[1]) == "  ✗ a: boom"


class StreamingSynthesis(BaseChatModel):
    """Streams the final answer in pieces, so research runs can be checked to stream their synthesis."""

    @property
    def _llm_type(self) -> str:
        return "streaming-synthesis"

    def _generate(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content="Streamed answer."))])

    def _stream(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs: Any
    ) -> Iterator[ChatGenerationChunk]:
        for piece in ("Streamed ", "answer."):
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece))
            if run_manager:
                run_manager.on_llm_new_token(piece, chunk=chunk)
            yield chunk


class StreamingProvider(ScriptedProvider):
    def chat(self, structured: bool = False) -> Any:
        return super().chat(structured) if structured else StreamingSynthesis()


def test_the_synthesis_streams_its_tokens(tmp_path):
    from langchain_core.messages import SystemMessage
    from langgraph.checkpoint.memory import MemorySaver

    from tenet_harness import Registry, Runtime
    from tenet_harness.dynamic import ResearchAgent, Worker
    from tenet_harness.testing import InMemoryStore

    agent = ResearchAgent(
        "research",
        "R",
        "",
        (),
        lambda ctx: SystemMessage(content="Research."),
        workers=(Worker("analyst", "Thinks"),),
    )
    registry = Registry()
    registry.register(agent)
    provider = StreamingProvider(lambda call: json.dumps({"tasks": [], "done": True}))
    runtime = Runtime(registry, provider, InMemoryStore(), checkpointer=MemorySaver())
    try:
        runtime.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="research", text="Quick question"))
        assert runtime.wait("r1", 10)
        events = runtime.all_events("r1")
    finally:
        runtime.close()
    tokens = "".join(e.text for e in events if e.type == "token")
    assert tokens == "Streamed answer." and runtime.store.run("r1")["reply"] == "Streamed answer."
    assert [e.type for e in events].index("reset") < [e.type for e in events].index("token")


SUITE = EXAMPLES / "research_suite.yaml"


def test_tenet_eval_scores_research_runs(tmp_path):
    code, out = cli("eval", SUITE, "--app", RESEARCH, "--repeat", "2", "--json", tmp_path / "r.json")
    assert code == 0, out
    assert "| pass@1 (average run) | 100.0%" in out
    assert "| Research coverage (required sub-questions investigated) | 100.0% |" in out
    assert "| Finished tasks cited in the reply | 100.0% |" in out
    assert "| Finished tasks backed by sources | 100.0% |" in out  # compare is backed by what it depends on
    report = json.loads((tmp_path / "r.json").read_text())["research-scripted"]
    assert (
        report["summary"]["research"]["mean_tasks"] == 4 and report["summary"]["research"]["mean_rounds"] == 3
    )


def test_observations_take_the_graph_of_the_last_research_run(tmp_path):
    from tenet_harness.evaluation import observation_from_events

    runtime = load_app(RESEARCH).runtime(Store(tmp_path / "r.sqlite"))
    try:
        for run_id, text in (("r1", QUESTION), ("r2", "And Norway's growth?")):
            runtime.submit(RunRequest(run_id=run_id, thread_id="t1", agent_id="research", text=text))
            assert runtime.wait(run_id, 20)
        events = runtime.all_events("r1") + runtime.all_events("r2")
        last = runtime.graph("r2")
    finally:
        runtime.close()
    obs = observation_from_events(events, seconds=1.0)
    assert last is not None and obs.graph == last.to_dict()
    assert {e.run_id for e in events} == {"r1", "r2"}
    assert "official statistics: +3%" in obs.evidence  # task results are evidence
    assert observation_from_events([], seconds=0).graph is None


def test_the_console_is_public_static_and_locked_down(tmp_path):
    runtime = load_app(RESEARCH).runtime(Store(tmp_path / "r.sqlite"))
    client = TestClient(create_app(runtime, token=TOKEN), follow_redirects=False)
    try:
        assert client.get("/").headers["location"] == "/ui"  # the root opens the console
        for path, script in (("/ui", "/ui/home.js"), ("/ui/", "/ui/home.js"), ("/ui/graph", "/ui/graph.js")):
            page = client.get(path)  # no token: the pages hold no data and ask for the token themselves
            assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
            policy = page.headers["content-security-policy"]
            assert (
                "default-src 'none'" in policy
                and "script-src 'self'" in policy
                and "style-src 'self'" in policy
            )
            assert "unsafe" not in policy  # no inline scripts, no inline styles, no eval
            assert f'<script src="{script}"></script>' in page.text and "<script>" not in page.text
            assert ' style="' not in page.text and "<style" not in page.text
            assert '<link rel="stylesheet" href="/ui/app.css">' in page.text
        for path, media_type in (("/ui/app.css", "text/css"), ("/ui/common.js", "text/javascript")):
            assert client.get(path).headers["content-type"].startswith(media_type)
        scripts = "".join(client.get(f"/ui/{name}.js").text for name in ("common", "home", "graph"))
        for unsafe in (
            "innerHTML",
            "outerHTML",
            "insertAdjacentHTML",
            "eval(",
            "document.write",
            "new Function",
        ):
            assert unsafe not in scripts  # run text comes from models: only textContent is used
        assert 'Authorization: "Bearer " + token' in scripts and "?token=" not in scripts
        assert "sessionStorage" in scripts and "localStorage" not in scripts
        assert client.get("/v1/runs/r1/graph").status_code == 401  # the data still needs the token
        assert client.get("/v1/runs").status_code == 401 and client.get("/v1/agents").status_code == 401
        assert client.get("/ui/other").status_code == 401
    finally:
        client.close()
        runtime.close()


def test_the_console_lists_agents_and_recent_runs(tmp_path):
    runtime = load_app(RESEARCH).runtime(Store(tmp_path / "r.sqlite"))
    client = TestClient(create_app(runtime, token=TOKEN, agent_id="research"))
    auth = {"Authorization": f"Bearer {TOKEN}"}
    try:
        (agent,) = client.get("/v1/agents", headers=auth).json()["agents"]
        assert agent["id"] == "research" and agent["kind"] == "research" and agent["default"] is True
        assert [w["id"] for w in agent["workers"]] == ["search", "analyst"]
        assert agent["workers"][0] == {
            "id": "search",
            "description": "Finds facts in the knowledge base",
            "deep": False,
        }
        assert client.get("/v1/runs", headers=auth).json() == {"runs": []}
        for n in range(3):
            body = {"text": f"Heat pumps in Spain and Norway? ({n})", "run_id": f"r{n}"}
            assert client.post("/v1/runs", json=body, headers=auth).status_code == 202
            assert runtime.wait(f"r{n}", 20)
        runs = client.get("/v1/runs?limit=2", headers=auth).json()["runs"]
        assert len(runs) == 2 and {r["id"] for r in runs} <= {"r0", "r1", "r2"}
        assert runs[0]["status"] == "completed" and "reply" not in runs[0]  # summaries only
        for bad in ("0", "201", "x"):
            response = client.get(f"/v1/runs?limit={bad}", headers=auth)
            assert response.status_code == 400 and response.json()["error"]["code"] == "INVALID_LIMIT"
    finally:
        client.close()
        runtime.close()
