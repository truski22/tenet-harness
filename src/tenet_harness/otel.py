"""OpenTelemetry adapter for :mod:`tenet_harness.telemetry` (optional ``otel`` extra).

``pip install tenet-harness[otel]`` installs only the OpenTelemetry API. Configure the SDK and an
exporter in your application as usual; without one, spans are discarded at no cost::

    from opentelemetry import trace
    from opentelemetry.sdk.trace import TracerProvider
    from tenet_harness.otel import OpenTelemetryTracer

    trace.set_tracer_provider(TracerProvider())          # plus a span processor and exporter
    runtime = Runtime(registry, provider, store, tracer=OpenTelemetryTracer())
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

try:
    from opentelemetry import context as otel_context
    from opentelemetry import trace
except ModuleNotFoundError as exc:  # pragma: no cover - exercised by the minimal-install CI job
    raise ModuleNotFoundError(
        "tenet_harness.otel needs the otel extra: pip install 'tenet-harness[otel]'", name=exc.name
    ) from exc

from . import __version__
from .errors import Cancelled, Suspended
from .telemetry import Attributes, AttributeValue, Span

SCOPE = "tenet_harness"


class OpenTelemetrySpan:
    """A :class:`~tenet_harness.telemetry.Span` backed by an OpenTelemetry span."""

    def __init__(self, span: trace.Span) -> None:
        self.otel = span

    def set_attribute(self, key: str, value: AttributeValue) -> None:
        self.otel.set_attribute(key, value)

    def set_error(self, description: str) -> None:
        self.otel.set_status(trace.Status(trace.StatusCode.ERROR, description))


class OpenTelemetryTracer:
    """Creates OpenTelemetry spans; ``tracer_provider`` defaults to the global provider."""

    def __init__(self, tracer_provider: trace.TracerProvider | None = None) -> None:
        self._tracer = trace.get_tracer(SCOPE, __version__, tracer_provider=tracer_provider)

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
            try:
                yield OpenTelemetrySpan(span)
            except (Cancelled, Suspended) as exc:  # control flow, not failures
                span.set_attribute("tenet.interrupted", type(exc).__name__)
                raise
            except BaseException as exc:
                span.set_attribute("error.type", type(exc).__name__)
                span.set_status(trace.Status(trace.StatusCode.ERROR, type(exc).__name__))
                raise
