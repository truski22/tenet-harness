"""Retrying model calls that fail for transient reasons: rate limits, overload, timeouts, dropped connections.

The runtime wraps every model call of a run in a :class:`RetryPolicy`. Failures are classified without
importing any provider SDK: connection and timeout errors, HTTP statuses that mean "try again" (408, 409,
425, 429, 5xx and Anthropic's 529), and the SDKs' own error class names (``RateLimitError``,
``APITimeoutError``...). Anything else (a bad request, an authentication failure, a bug) fails the run
at once.

Waits grow exponentially with jitter, honour a server's ``Retry-After`` and never outlast the run: when the
next wait would end after the run deadline, the runtime stops retrying and reports the model as unavailable.
"""

from __future__ import annotations

import random
from collections.abc import Callable
from dataclasses import dataclass, field

TRANSIENT_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})
TRANSIENT_NAMES = frozenset(
    {
        "APIConnectionError",
        "APITimeoutError",
        "RateLimitError",
        "InternalServerError",
        "OverloadedError",
        "ServiceUnavailableError",
        "TimeoutException",
        "ConnectError",
        "ConnectTimeout",
        "ReadTimeout",
        "WriteTimeout",
        "PoolTimeout",
        "ReadError",
        "RemoteProtocolError",
    }
)


def status_code(exc: BaseException) -> int | None:
    """The HTTP status an SDK error carries (``exc.status_code`` or ``exc.response.status_code``), if any."""
    for holder in (exc, getattr(exc, "response", None)):
        value = getattr(holder, "status_code", None)
        if isinstance(value, int):
            return value
    return None


def is_transient(exc: BaseException) -> bool:
    """Whether retrying the same call may succeed."""
    if isinstance(exc, (ConnectionError, TimeoutError)):
        return True
    status = status_code(exc)
    if status is not None:
        return status in TRANSIENT_STATUS
    return any(cls.__name__ in TRANSIENT_NAMES for cls in type(exc).__mro__)


def retry_after(exc: BaseException) -> float | None:
    """Seconds a server asked us to wait (``Retry-After`` in seconds, or ``retry-after-ms``), if it said."""
    headers = getattr(getattr(exc, "response", None), "headers", None)
    if headers is None or not hasattr(headers, "get"):
        return None
    for name, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        raw = headers.get(name) or headers.get(name.title())
        try:
            seconds = float(raw) * scale
        except (TypeError, ValueError):  # absent, or an HTTP date: fall back to our own backoff
            continue
        if seconds >= 0:
            return seconds
    return None


@dataclass(frozen=True)
class RetryPolicy:
    """How a run retries a model call that failed transiently.

    ``max_attempts`` counts the first call (1 disables retries). The wait before retry ``n`` is
    ``initial_delay * multiplier ** (n - 1)``, capped at ``max_delay``, reduced by up to ``jitter`` (a
    fraction) at random so that many runs do not retry in step, and raised to the server's ``Retry-After``
    when it sent one. ``retry_on`` decides which errors are transient.
    """

    max_attempts: int = 3
    initial_delay: float = 1.0
    max_delay: float = 30.0
    multiplier: float = 2.0
    jitter: float = 0.25
    retry_on: Callable[[BaseException], bool] = field(default=is_transient, compare=False)

    def __post_init__(self) -> None:
        if self.max_attempts < 1:
            raise ValueError("max_attempts must be at least 1.")
        if self.initial_delay < 0 or self.max_delay < 0 or self.multiplier < 1 or not 0 <= self.jitter <= 1:
            raise ValueError("Delays must be non-negative, multiplier >= 1 and jitter between 0 and 1.")

    def delay(
        self, retry: int, exc: BaseException | None = None, rng: Callable[[], float] = random.random
    ) -> float:
        """Seconds to wait before retry number ``retry`` (1 for the first retry)."""
        backoff = min(self.max_delay, self.initial_delay * self.multiplier ** (retry - 1))
        backoff *= 1 - self.jitter * rng()
        asked = retry_after(exc) if exc is not None else None
        return max(backoff, asked) if asked is not None else backoff


NO_RETRY = RetryPolicy(max_attempts=1)
"""Fail on the first error, transient or not."""
