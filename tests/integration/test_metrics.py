from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader
from opentelemetry.sdk.trace import TracerProvider

from tenet_harness import Budget, RunRequest, Store
from tenet_harness.cli import load_app
from tenet_harness.errors import Suspended
from tenet_harness.otel import OpenTelemetryTracer
from tenet_harness.testing import FakeProvider

EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
ECHO = f"{EXAMPLES / 'echo_agent.py'}:app"
TICKETS = f"{EXAMPLES / 'approval_agent.py'}:app"
HIGH_CARDINALITY = {"tenet.run.id", "tenet.thread.id", "gen_ai.tool.call.id"}


@pytest.fixture
def reader():
    return InMemoryMetricReader()


@pytest.fixture
def tracer(reader):
    return OpenTelemetryTracer(TracerProvider(), MeterProvider(metric_readers=[reader]))


def collect(reader):
    """{metric name: [(attributes, value)]}; histogram values are (count, sum)."""
    data = reader.get_metrics_data()
    found = {}
    for resource in data.resource_metrics if data else ():
        for scope in resource.scope_metrics:
            for metric in scope.metrics:
                points = found.setdefault(metric.name, [])
                for point in metric.data.data_points:
                    value = (point.count, point.sum) if hasattr(point, "count") else point.value
                    points.append((dict(point.attributes), value))
    return found


def run(app, tmp_path, tracer, decide=None, text="Say hello", agent=None, **options):
    app.runtime_options.update(options, tracer=tracer)
    runtime = app.runtime(Store(tmp_path / "t.sqlite"))
    try:
        runtime.submit(RunRequest(run_id="r1", thread_id="t1", agent_id=agent or app.agent_id, text=text))
        while not runtime.wait("r1", 0.05):
            for request in runtime.pending_approvals():
                runtime.resolve_approval(request["id"], decide(request))
    finally:
        runtime.close()


def test_a_run_records_tokens_latency_and_tool_outcomes(tmp_path, tracer, reader):
    run(load_app(ECHO), tmp_path, tracer)
    metrics = collect(reader)
    assert set(metrics) == {
        "gen_ai.client.token.usage",
        "gen_ai.client.operation.duration",
        "tenet.run.duration",
        "tenet.runs",
        "tenet.tool.duration",
        "tenet.tool.calls",
    }
    tokens = {attrs["gen_ai.token.type"]: value for attrs, value in metrics["gen_ai.client.token.usage"]}
    assert tokens["input"][0] == 2 and tokens["output"][0] == 2  # two model calls, one point each
    assert tokens["input"][1] > 0
    [(chat, (calls, seconds))] = metrics["gen_ai.client.operation.duration"]
    assert chat == {"gen_ai.operation.name": "chat", "gen_ai.request.model": "fake"} and calls == 2
    assert seconds >= 0
    assert metrics["tenet.runs"] == [
        ({"gen_ai.agent.id": "echo", "tenet.run.resumed": False, "tenet.run.status": "completed"}, 1)
    ]
    assert metrics["tenet.tool.calls"] == [
        (
            {
                "gen_ai.tool.name": "echo",
                "tenet.toolset.id": "echo",
                "tenet.tool.effect": "read",
                "tenet.tool.status": "success",
                "tenet.policy.decision": "allow",
                "tenet.toolset.external": False,
            },
            1,
        )
    ]
    [(tool, (count, _))] = metrics["tenet.tool.duration"]
    assert tool["tenet.tool.status"] == "success" and count == 1


def test_metric_attributes_stay_low_cardinality(tmp_path, tracer, reader):
    run(load_app(TICKETS), tmp_path, tracer, decide=lambda request: True, text="Close OPS-42")
    for name, points in collect(reader).items():
        for attrs, _ in points:
            assert not HIGH_CARDINALITY & set(attrs), name
            assert not any("OPS-42" in str(value) for value in attrs.values()), name


@pytest.mark.parametrize(
    ("approve", "status", "approval"), [(True, "success", "approved"), (False, "error", "rejected")]
)
def test_tool_outcomes_by_approval(tmp_path, tracer, reader, approve, status, approval):
    run(load_app(TICKETS), tmp_path, tracer, decide=lambda request: approve, text="Close OPS-42")
    [(attrs, count)] = collect(reader)["tenet.tool.calls"]
    assert count == 1
    assert attrs["tenet.tool.status"] == status and attrs["tenet.approval.status"] == approval
    assert attrs["tenet.policy.decision"] == "require_approval" and attrs["tenet.toolset.external"] is True


def test_failed_runs_are_counted(tmp_path, tracer, reader):
    app = load_app(ECHO)
    app.provider = FakeProvider(
        [AIMessage(content="", tool_calls=[{"name": "nope", "id": "c1", "args": {}}])]
    )
    run(app, tmp_path, tracer, budget=Budget(max_tokens_per_run=1))
    runs = collect(reader)["tenet.runs"]
    assert runs == [
        ({"gen_ai.agent.id": "echo", "tenet.run.resumed": False, "tenet.run.status": "failed"}, 1)
    ]


def test_errors_and_interruptions_are_labelled(tracer, reader):
    with (
        pytest.raises(RuntimeError, match="boom"),
        tracer.span("chat local", {"gen_ai.request.model": "local"}),
    ):
        raise RuntimeError("boom")
    with (
        pytest.raises(Suspended, match="later"),
        tracer.span("execute_tool close", {"gen_ai.tool.name": "close"}),
    ):
        raise Suspended("later")
    with pytest.raises(ValueError, match="bad"), tracer.span("invoke_agent a", {"gen_ai.agent.id": "a"}):
        raise ValueError("bad")
    with tracer.span("other work"):
        pass
    metrics = collect(reader)
    assert metrics["gen_ai.client.operation.duration"][0][0] == {
        "gen_ai.request.model": "local",
        "error.type": "RuntimeError",
    }
    assert "gen_ai.client.token.usage" not in metrics  # no usage was reported
    assert metrics["tenet.tool.calls"][0][0]["tenet.tool.status"] == "interrupted"
    assert metrics["tenet.runs"][0][0]["tenet.run.status"] == "ValueError"


def test_metrics_can_be_turned_off(tmp_path, reader):
    tracer = OpenTelemetryTracer(
        TracerProvider(), MeterProvider(metric_readers=[reader]), record_metrics=False
    )
    run(load_app(ECHO), tmp_path, tracer)
    assert collect(reader) == {}
