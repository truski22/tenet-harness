import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from tenet_harness.cli import CliError, describe, load_app, load_suite, main
from tenet_harness.events import ToolStartEvent, UnknownEvent

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
ECHO = f"{EXAMPLES / 'echo_agent.py'}:app"
TICKETS = f"{EXAMPLES / 'approval_agent.py'}:app"
CAREFUL = f"{EXAMPLES / 'cross_provider_eval.py'}:careful_app"
GUESSING = f"{EXAMPLES / 'cross_provider_eval.py'}:guessing_app"


def cli(*argv, stdin=""):
    out = io.StringIO()
    code = main([str(a) for a in argv], out=out, stdin=io.StringIO(stdin))
    return code, out.getvalue()


def test_run_streams_events_and_exits_zero(tmp_path):
    db = tmp_path / "t.sqlite"
    code, out = cli("run", ECHO, "Say hello", "--db", db, "--run-id", "r1", "--thread", "t1")
    assert code == 0
    assert out.splitlines()[:3] == ["→ echo", "← echo: success", "The tool returned: hello"]
    assert "[completed," in out and "run r1 · thread t1" in out


def test_run_json_and_events_replay(tmp_path):
    db = tmp_path / "t.sqlite"
    code, out = cli("run", ECHO, "Say hello", "--db", db, "--run-id", "r1", "--json")
    lines = [json.loads(line) for line in out.splitlines()]
    assert code == 0 and lines[0]["type"] == "start" and lines[-1]["type"] == "done"
    code, replay = cli("events", "r1", "--db", db, "--json")
    assert code == 0 and [json.loads(line) for line in replay.splitlines()] == lines
    code, tail = cli("events", "r1", "--db", db, "--after", str(len(lines) - 1))
    assert code == 0 and tail.startswith("[completed")


@pytest.mark.parametrize(("answer", "approved"), [("y\n", True), ("n\n", False), ("", False)])
def test_run_asks_before_an_external_write(tmp_path, answer, approved):
    code, out = cli("run", TICKETS, "Close OPS-42", "--db", tmp_path / "t.sqlite", stdin=answer)
    assert "? approval needed for close_ticket (write)" in out and "Allow close_ticket? [y/N]" in out
    assert f"approval for close_ticket: {'approved' if approved else 'rejected'}" in out
    assert ("← close_ticket: success" in out) is approved
    assert code == 0  # the run itself completes either way; a rejection is reported to the model


@pytest.mark.parametrize(("mode", "approved"), [("approve", True), ("reject", False)])
def test_run_approval_flags_never_prompt(tmp_path, mode, approved):
    code, out = cli("run", TICKETS, "Close OPS-42", "--db", tmp_path / "t.sqlite", "--approvals", mode)
    assert code == 0 and "[y/N]" not in out
    assert ("← close_ticket: success" in out) is approved


def test_events_errors(tmp_path, capsys):
    assert cli("events", "r1", "--db", tmp_path / "missing.sqlite")[0] == 2
    assert "Database not found" in capsys.readouterr().err
    cli("run", ECHO, "Say hello", "--db", tmp_path / "t.sqlite", "--run-id", "r1")
    assert cli("events", "nope", "--db", tmp_path / "t.sqlite")[0] == 2
    assert "No run 'nope'" in capsys.readouterr().err


def test_load_app_errors(tmp_path):
    with pytest.raises(CliError, match="must look like"):
        load_app("no-colon")
    with pytest.raises(CliError, match="App file not found"):
        load_app(f"{tmp_path / 'missing.py'}:app")
    with pytest.raises(CliError, match="has no attribute 'nope'"):
        load_app(f"{EXAMPLES / 'echo_agent.py'}:nope")
    with pytest.raises(CliError, match="must be a CliApp or return one, got AgentDefinition"):
        load_app(f"{EXAMPLES / 'echo_agent.py'}:agent")
    with pytest.raises(CliError, match="Cannot import 'no_such_module_xyz'"):
        load_app("no_such_module_xyz:app")


SUITE = """
cases:
  - id: apples
    text: How many apples are in stock?
    critical: true
    expect: {tools_required: [count_items], reply: {all: ["42"]}, grounded: true}
  - id: greeting
    turns: ["Hi!"]
    category: chat
    expect: {tools_only: [], reply: {any: [hello, hi]}}
"""


def test_eval_single_app_passes_gate(tmp_path):
    suite = tmp_path / "suite.yaml"
    suite.write_text(SUITE)
    code, out = cli("eval", suite, "--app", CAREFUL, "--repeat", "2", "--markdown", tmp_path / "r.md")
    assert code == 0
    assert out.startswith("# Evaluation: careful") and "| pass@1 (average run) | 100.0%" in out
    assert (tmp_path / "r.md").read_text() == out


def test_eval_compares_apps_and_fails_on_critical_failures(tmp_path):
    suite = tmp_path / "suite.yaml"
    suite.write_text(SUITE)
    code, out = cli(
        "eval", suite, "--app", CAREFUL, "--app", GUESSING, "--repeat", "2", "--json", tmp_path / "r.json"
    )
    assert code == 1
    assert "| pass@1 | **100.0%** | 50.0% |" in out
    assert "- `guessing`: FAILED - 2 critical run(s) failed" in out
    reports = json.loads((tmp_path / "r.json").read_text())
    assert set(reports) == {"careful", "guessing"} and reports["careful"]["meta"]["repeat"] == 2


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("{}", "non-empty list of cases"),
        ("- just a string", "Case #1 .* is not a mapping"),
        ("- {id: a}", "Case #1 .*: Case 'a' needs at least one non-empty turn"),
        (": : :", "Cannot read suite"),
    ],
)
def test_load_suite_errors(tmp_path, content, message):
    path = tmp_path / "suite.yaml"
    path.write_text(content)
    with pytest.raises(CliError, match=message):
        load_suite(path)


def test_describe_hides_stream_noise_and_flags_unknown_events():
    header = {"sequence": 1, "run_id": "r", "thread_id": "t"}
    assert describe(ToolStartEvent(name="x", **header)) == "→ x"
    assert describe(UnknownEvent(type="trace", **header)) == "[unknown event 'trace']"


def test_module_entry_point_prints_version():
    result = subprocess.run(
        [sys.executable, "-m", "tenet_harness", "--version"], capture_output=True, text=True, check=True
    )
    assert result.stdout.startswith("tenet ")
