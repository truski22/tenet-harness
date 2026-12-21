"""OpenTelemetry adapter for :mod:`tenet_harness.telemetry` (optional ``otel`` extra): traces and metrics.

``pip install tenet-harness[otel]`` installs only the OpenTelemetry API. Configure the SDK and
exporters in your application as usual; without them, spans and measurements are discarded at no
cost::

    from opentelemetry import metrics, trace
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.trace import TracerProvider
    from tenet_harness.otel import OpenTelemetryTracer

    trace.set_tracer_provider(TracerProvider())          # plus a span processor and exporter
    metrics.set_meter_provider(MeterProvider())          # plus a metric reader and exporter
    runtime = Runtime(registry, provider, store, tracer=OpenTelemetryTracer())

Metrics are recorded when a run, model or tool span ends, from the same attributes, so they always
agree with the traces. Their attributes are low-cardinality only: agent, model, tool, status,
decision, effect; never run, thread or call ids.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

try:
    from opentelemetry import context as otel_context
    from opentelemetry import metrics, trace
except ModuleNotFoundError as exc:  # pragma: no cover - exercised by the minimal-install CI job
    raise ModuleNotFoundError(
        "tenet_harness.otel needs the otel extra: pip install 'tenet-harness[otel]'", name=exc.name
    ) from exc

from . import __version__
from .errors import Cancelled, Suspended
from .telemetry import Attributes, AttributeValue, Span

SCOPE = "tenet_harness"


class OpenTelemetrySpan:
    """A :class:`~tenet_harness.telemetry.Span` backed by an OpenTelemetry span.

    Keeps a copy of its attributes so metrics can be recorded from them when the span ends.
    """

    def __init__(self, span: trace.Span, attributes: Attributes | None = None) -> None:
        self.otel = span
        self.attributes: dict[str, AttributeValue] = dict(attributes or {})

    def set_attribute(self, key: str, value: AttributeValue) -> None:
        self.attributes[key] = value
        self.otel.set_attribute(key, value)

    def set_error(self, description: str) -> None:
        self.otel.set_status(trace.Status(trace.StatusCode.ERROR, description))


# Seconds; the GenAI semantic conventions' advice for operation durations.
DURATION_BUCKETS = [0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48, 40.96, 81.92]
TOKEN_BUCKETS = [1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216, 67108864]


def _pick(attributes: dict[str, AttributeValue], *keys: str) -> dict[str, Any]:
    return {key: attributes[key] for key in keys if key in attributes}


class SpanMetrics:
    """Records the harness metrics from finished spans.

    ``gen_ai.client.token.usage`` / ``gen_ai.client.operation.duration`` follow the GenAI semantic
    conventions; ``tenet.run.duration``, ``tenet.runs``, ``tenet.tool.duration`` and
    ``tenet.tool.calls`` cover runs and tool outcomes.
    """

    def __init__(self, meter_provider: metrics.MeterProvider | None = None) -> None:
        meter = metrics.get_meter(SCOPE, __version__, meter_provider=meter_provider)
        self.tokens = meter.create_histogram(
            "gen_ai.client.token.usage",
            unit="{token}",
            description="Tokens used per model call, by token type.",
            explicit_bucket_boundaries_advisory=TOKEN_BUCKETS,
        )
        self.model_duration = meter.create_histogram(
            "gen_ai.client.operation.duration",
            unit="s",
            description="Duration of model calls.",
            explicit_bucket_boundaries_advisory=DURATION_BUCKETS,
        )
        self.run_duration = meter.create_histogram(
            "tenet.run.duration",
            unit="s",
            description="Duration of run attempts, including time spent waiting for approvals.",
            explicit_bucket_boundaries_advisory=DURATION_BUCKETS,
        )
        self.runs = meter.create_counter(
            "tenet.runs", unit="{run}", description="Run attempts, by final status."
        )
        self.tool_duration = meter.create_histogram(
            "tenet.tool.duration",
            unit="s",
            description="Duration of tool calls, including time spent waiting for approval.",
            explicit_bucket_boundaries_advisory=DURATION_BUCKETS,
        )
        self.tool_calls = meter.create_counter(
            "tenet.tool.calls", unit="{call}", description="Tool calls, by outcome and policy decision."
        )

    def record(self, name: str, span: OpenTelemetrySpan, seconds: float, error: str | None) -> None:
        attributes = span.attributes
        if name.startswith("chat"):
            common = _pick(attributes, "gen_ai.operation.name", "gen_ai.request.model")
            for kind in ("input", "output"):
                count = attributes.get(f"gen_ai.usage.{kind}_tokens")
                if isinstance(count, int):
                    self.tokens.record(count, {**common, "gen_ai.token.type": kind})
            self.model_duration.record(seconds, {**common, **({"error.type": error} if error else {})})
        elif name.startswith("invoke_agent"):
            labels = _pick(attributes, "gen_ai.agent.id", "tenet.run.resumed")
            labels["tenet.run.status"] = attributes.get("tenet.run.status", error or "interrupted")
            self.run_duration.record(seconds, labels)
            self.runs.add(1, labels)
        elif name.startswith("execute_tool"):
            labels = _pick(attributes, "gen_ai.tool.name", "tenet.toolset.id", "tenet.tool.effect")
            labels["tenet.tool.status"] = attributes.get("tenet.tool.status", error or "interrupted")
            self.tool_duration.record(seconds, labels)
            outcome = _pick(
                attributes, "tenet.policy.decision", "tenet.approval.status", "tenet.toolset.external"
            )
            self.tool_calls.add(1, {**labels, **outcome})


class OpenTelemetryTracer:
    """Creates OpenTelemetry spans and, unless ``record_metrics=False``, the matching metrics.

    ``tracer_provider`` and ``meter_provider`` default to the global providers.
    """

    def __init__(
        self,
        tracer_provider: trace.TracerProvider | None = None,
        meter_provider: metrics.MeterProvider | None = None,
        *,
        record_metrics: bool = True,
    ) -> None:
        self._tracer = trace.get_tracer(SCOPE, __version__, tracer_provider=tracer_provider)
        self._metrics = SpanMetrics(meter_provider) if record_metrics else None

    @contextmanager
    def span(
        self, name: str, attributes: Attributes | None = None, parent: Span | None = None
    ) -> Iterator[Span]:
        parent_context = (
            trace.set_span_in_context(parent.otel, otel_context.Context())
            if isinstance(parent, OpenTelemetrySpan)
            else None
        )
        kind = trace.SpanKind.CLIENT if name.startswith("chat") else trace.SpanKind.INTERNAL
        # Exception messages can quote prompts or tool output, so only the exception type is recorded.
        with self._tracer.start_as_current_span(
            name,
            context=parent_context,
            kind=kind,
            attributes=dict(attributes or {}),
            record_exception=False,
            set_status_on_exception=False,
        ) as span:
            wrapped = OpenTelemetrySpan(span, attributes)
            started, error = time.perf_counter(), None
            try:
                yield wrapped
            except (Cancelled, Suspended) as exc:  # control flow, not failures
                span.set_attribute("tenet.interrupted", type(exc).__name__)
                raise
            except BaseException as exc:
                error = type(exc).__name__
                span.set_attribute("error.type", error)
                span.set_status(trace.Status(trace.StatusCode.ERROR, error))
                raise
            finally:
                if self._metrics is not None:
                    self._metrics.record(name, wrapped, time.perf_counter() - started, error)
