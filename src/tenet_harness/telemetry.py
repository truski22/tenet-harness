"""Tracing hooks. The core has no telemetry dependency: it talks to this small :class:`Tracer` protocol.

The runtime opens one span per run, one per model call and one per tool call, nested under the
run. :class:`NoopTracer` (the default) does nothing; ``tenet_harness.otel.OpenTelemetryTracer``
(``pip install tenet-harness[otel]``) sends the spans to OpenTelemetry. Any other backend can
implement the protocol in a few lines.

Span names and attributes follow the OpenTelemetry GenAI semantic conventions where one exists
(``gen_ai.*``) and use ``tenet.*`` otherwise. Spans never carry prompts, replies or tool arguments:
only identifiers, effects, decisions, statuses and token counts.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from typing import Protocol

AttributeValue = str | bool | int | float | Sequence[str]
Attributes = Mapping[str, AttributeValue]


class Span(Protocol):
    def set_attribute(self, key: str, value: AttributeValue) -> None: ...

    def set_error(self, description: str) -> None:
        """Mark the operation as failed. ``description`` is a stable, non-sensitive summary."""
        ...


SpanContext = AbstractContextManager[Span]
"""What :meth:`Tracer.span` returns: entering it starts the span, leaving it ends the span."""


class Tracer(Protocol):
    def span(
        self, name: str, attributes: Attributes | None = None, parent: Span | None = None
    ) -> SpanContext:
        """Start a span as a child of ``parent`` (or of the current context) and end it on exit."""
        ...


class NoopSpan:
    def set_attribute(self, key: str, value: AttributeValue) -> None:
        return None

    def set_error(self, description: str) -> None:
        return None


NOOP_SPAN = NoopSpan()


class NoopTracer:
    """Records nothing; the default."""

    @contextmanager
    def span(
        self, name: str, attributes: Attributes | None = None, parent: Span | None = None
    ) -> Iterator[Span]:
        yield NOOP_SPAN


NOOP_TRACER = NoopTracer()
