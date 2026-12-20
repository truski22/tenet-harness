from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from tenet_harness import Budget, RunRequest, Store
from tenet_harness.cli import load_app
from tenet_harness.errors import Cancelled, Suspended
from tenet_harness.otel import OpenTelemetryTracer
from tenet_harness.telemetry import NOOP_TRACER
from tenet_harness.testing import FakeProvider

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
ECHO = f"{EXAMPLES / 'echo_agent.py'}:app"
TICKETS = f"{EXAMPLES / 'approval_agent.py'}:app"


@pytest.fixture
def exporter():
    return InMemorySpanExporter()


@pytest.fixture
def tracer(exporter):
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return OpenTelemetryTracer(tracer_provider=provider)


def runtime_for(spec, path, tracer, **options):
    app = load_app(spec)
    app.runtime_options.update(options, tracer=tracer)
    return app.runtime(Store(path / "t.sqlite"))


def run(runtime, decide=None, run_id="r1", agent="echo", text="Say hello"):
    runtime.submit(RunRequest(run_id=run_id, thread_id="t1", agent_id=agent, text=text))
    while not runtime.wait(run_id, 0.05):
        for request in runtime.pending_approvals():
            runtime.resolve_approval(request["id"], decide(request))


def spans(exporter):
    return {span.name: span for span in exporter.get_finished_spans()}


def test_a_run_is_one_trace_with_model_and_tool_spans(tmp_path, tracer, exporter):
    runtime = runtime_for(ECHO, tmp_path, tracer)
    try:
        run(runtime)
    finally:
        runtime.close()
    finished = exporter.get_finished_spans()
    names = [s.name for s in finished]
    assert names == ["chat fake", "execute_tool echo", "chat fake", "invoke_agent echo"]
    root = finished[-1]
    assert root.parent is None and root.status.status_code is StatusCode.UNSET
    assert all(s.parent.span_id == root.context.span_id for s in finished[:-1])
    assert {s.context.trace_id for s in finished} == {root.context.trace_id}
    assert root.attributes["tenet.run.id"] == "r1" and root.attributes["gen_ai.agent.id"] == "echo"
    assert (
        root.attributes["tenet.run.status"] == "completed" and root.attributes["tenet.run.resumed"] is False
    )
    assert root.attributes["tenet.model.calls"] == 2 and root.attributes["gen_ai.usage.input_tokens"] > 0
    chat = finished[0]
    assert (
        chat.attributes["gen_ai.operation.name"] == "chat"
        and chat.attributes["gen_ai.request.model"] == "fake"
    )
    assert chat.attributes["tenet.model.tool_calls"] == 1
    assert chat.attributes["gen_ai.response.finish_reasons"] == ("tool_calls",)
    assert finished[2].attributes["gen_ai.response.finish_reasons"] == ("stop",)
    tool = finished[1]
    assert dict(tool.attributes) == {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": "echo",
        "gen_ai.tool.call.id": "c1",
        "tenet.toolset.id": "echo",
        "tenet.toolset.external": False,
        "tenet.tool.effect": "read",
        "tenet.policy.decision": "allow",
        "tenet.tool.status": "success",
    }


def test_spans_never_carry_prompts_replies_or_arguments(tmp_path, tracer, exporter):
    runtime = runtime_for(TICKETS, tmp_path, tracer)
    try:
        run(runtime, decide=lambda request: True, agent="tickets", text="Close OPS-42 now")
    finally:
        runtime.close()
    values = [str(v) for s in exporter.get_finished_spans() for v in s.attributes.values()]
    assert not any(secret in v for v in values for secret in ("OPS-42", "s3cret", "Close", "closed"))
    assert all(not s.events for s in exporter.get_finished_spans())


@pytest.mark.parametrize(("approve", "status"), [(True, "success"), (False, "error")])
def test_approval_decisions_are_on_the_tool_span(tmp_path, tracer, exporter, approve, status):
    runtime = runtime_for(TICKETS, tmp_path, tracer)
    try:
        run(runtime, decide=lambda request: approve, agent="tickets", text="Close OPS-42")
    finally:
        runtime.close()
    tool = spans(exporter)["execute_tool close_ticket"]
    assert tool.attributes["tenet.policy.decision"] == "require_approval"
    assert tool.attributes["tenet.policy.rule_id"] == "baseline:external-write"
    assert tool.attributes["tenet.approval.status"] == ("approved" if approve else "rejected")
    assert (
        tool.attributes["tenet.toolset.external"] is True and tool.attributes["tenet.tool.status"] == status
    )
    assert (tool.status.status_code is StatusCode.ERROR) is not approve


def test_a_failed_run_is_an_error_span(tmp_path, tracer, exporter):
    runtime = runtime_for(ECHO, tmp_path, tracer, budget=Budget(max_tokens_per_run=1))
    try:
        run(runtime)
    finally:
        runtime.close()
    root = spans(exporter)["invoke_agent echo"]
    assert root.attributes["tenet.run.status"] == "failed"
    assert root.attributes["tenet.run.stop_reason"] == "budget_exceeded"
    assert root.status.status_code is StatusCode.ERROR


def test_unknown_tools_and_crashes_are_traced(tmp_path, tracer, exporter):
    app = load_app(ECHO)
    app.provider = FakeProvider(
        [
            AIMessage(content="", tool_calls=[{"name": "rm_rf", "id": "c1", "args": {}}]),
            AIMessage(content="", tool_calls=[{"name": "echo", "id": "c2", "args": {"text": 3}}]),
            AIMessage(content="Gave up."),
        ]
    )
    app.runtime_options["tracer"] = tracer
    runtime = app.runtime(Store(tmp_path / "t.sqlite"))
    try:
        run(runtime)
    finally:
        runtime.close()
    finished = spans(exporter)
    refused = finished["execute_tool rm_rf"]
    assert refused.attributes["tenet.policy.decision"] == "not_permitted"
    assert "tenet.toolset.id" not in refused.attributes and refused.status.status_code is StatusCode.ERROR
    invalid = finished["execute_tool echo"]
    assert invalid.attributes["tenet.tool.status"] == "clarification_required"
    assert invalid.status.status_code is StatusCode.UNSET


def test_a_suspended_run_and_its_resumption(tmp_path, tracer, exporter):
    first = runtime_for(TICKETS, tmp_path, tracer)
    first.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="tickets", text="Close OPS-42"))
    while not first.pending_approvals():
        first.wait("r1", 0.02)
    approval = first.pending_approvals()[0]
    first.close()  # the process stops while the run waits for a person
    suspended = spans(exporter)
    assert suspended["invoke_agent tickets"].attributes["tenet.run.status"] == "suspended"
    waiting = suspended["execute_tool close_ticket"]
    assert waiting.attributes["tenet.interrupted"] == "Suspended"
    assert waiting.status.status_code is StatusCode.UNSET  # interrupted, not failed
    exporter.clear()
    app = load_app(TICKETS)
    app.provider = FakeProvider([AIMessage(content="Ticket OPS-42 is closed.")])  # the model's next turn
    app.runtime_options["tracer"] = tracer
    second = app.runtime(Store(tmp_path / "t.sqlite"))
    try:
        second.resolve_approval(approval["id"], True)
        assert second.wait("r1", 10)
    finally:
        second.close()
    resumed = spans(exporter)
    assert resumed["invoke_agent tickets"].attributes["tenet.run.resumed"] is True
    assert resumed["invoke_agent tickets"].attributes["tenet.run.status"] == "completed"
    tool = resumed["execute_tool close_ticket"]
    assert (
        tool.attributes["tenet.tool.resumed"] is True
        and tool.attributes["tenet.approval.status"] == "approved"
    )
    assert tool.attributes["tenet.tool.status"] == "success"


def test_adapter_records_exception_types_only(tracer, exporter):
    with pytest.raises(RuntimeError, match="prompt text"), tracer.span("work", {"a": 1}):
        raise RuntimeError("prompt text that must not be exported")
    with pytest.raises(Cancelled, match="stop"), tracer.span("cancelled"):
        raise Cancelled("stop")
    with pytest.raises(Suspended, match="later"), tracer.span("suspended"):
        raise Suspended("later")
    with tracer.span("parent") as parent, tracer.span("child", parent=parent) as child:
        child.set_error("bad")
    finished = spans(exporter)
    work = finished["work"]
    assert work.attributes["error.type"] == "RuntimeError" and work.status.status_code is StatusCode.ERROR
    assert work.status.description == "RuntimeError" and not work.events
    assert finished["cancelled"].status.status_code is StatusCode.UNSET
    assert finished["suspended"].attributes["tenet.interrupted"] == "Suspended"
    assert finished["child"].parent.span_id == finished["parent"].context.span_id
    assert finished["child"].status.description == "bad"


def test_the_noop_tracer_accepts_everything():
    with NOOP_TRACER.span("x", {"k": "v"}) as span:
        span.set_attribute("k", 1)
        span.set_error("ignored")
