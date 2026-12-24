import pytest

from tenet_harness.runtime.retry import NO_RETRY, RetryPolicy, is_transient, retry_after, status_code


class Response:
    def __init__(self, status=None, headers=None):
        self.status_code, self.headers = status, headers or {}


class APIStatusError(Exception):
    """Shaped like the OpenAI and Anthropic SDK errors: a status code and the HTTP response."""

    def __init__(self, status, headers=None):
        super().__init__(f"HTTP {status}")
        self.status_code, self.response = status, Response(status, headers)


class HTTPStatusError(Exception):
    """Shaped like httpx's: the status only on the response."""

    def __init__(self, status):
        super().__init__(f"HTTP {status}")
        self.response = Response(status)


class APITimeoutError(Exception):
    pass


class RateLimitError(APIStatusError):
    pass


@pytest.mark.parametrize("status", [408, 409, 425, 429, 500, 502, 503, 504, 529])
def test_retryable_statuses_are_transient(status):
    assert is_transient(APIStatusError(status)) and is_transient(HTTPStatusError(status))


@pytest.mark.parametrize("status", [400, 401, 403, 404, 413, 422])
def test_client_errors_are_not_transient(status):
    assert not is_transient(APIStatusError(status))


def test_connection_failures_timeouts_and_sdk_class_names_are_transient():
    assert is_transient(ConnectionResetError()) and is_transient(TimeoutError())
    assert is_transient(APITimeoutError("read timed out"))  # matched by class name, no status
    assert not is_transient(ValueError("bad prompt")) and not is_transient(KeyError("x"))


def test_a_status_decides_over_the_class_name():
    assert not is_transient(RateLimitError(400))  # a name that sounds transient, a status that is not
    assert status_code(RateLimitError(429)) == 429 and status_code(ValueError()) is None


def test_retry_after_reads_seconds_or_milliseconds_and_ignores_dates():
    assert retry_after(APIStatusError(429, {"retry-after": "7"})) == 7
    assert retry_after(APIStatusError(429, {"Retry-After": "2.5"})) == 2.5
    assert retry_after(APIStatusError(429, {"retry-after-ms": "1500", "retry-after": "9"})) == 1.5
    assert retry_after(APIStatusError(429, {"retry-after": "Wed, 21 Oct 2026 07:28:00 GMT"})) is None
    assert retry_after(APIStatusError(429, {"retry-after": "-1"})) is None
    assert retry_after(APIStatusError(429)) is None and retry_after(ValueError()) is None


def test_backoff_grows_is_capped_and_jittered():
    policy = RetryPolicy(initial_delay=1, multiplier=2, max_delay=5, jitter=0.5)
    assert [policy.delay(n, rng=lambda: 0.0) for n in (1, 2, 3, 4)] == [1, 2, 4, 5]
    assert policy.delay(2, rng=lambda: 1.0) == 1  # at most half of the wait removed
    assert policy.delay(1, APIStatusError(429, {"retry-after": "3"}), rng=lambda: 0.0) == 3  # the server wins
    assert policy.delay(3, APIStatusError(429, {"retry-after": "1"}), rng=lambda: 0.0) == 4  # never shorter


def test_invalid_policies_are_refused():
    with pytest.raises(ValueError, match="max_attempts"):
        RetryPolicy(max_attempts=0)
    with pytest.raises(ValueError, match="jitter between 0 and 1"):
        RetryPolicy(jitter=2)
    with pytest.raises(ValueError, match="multiplier >= 1"):
        RetryPolicy(multiplier=0.5)
    assert NO_RETRY.max_attempts == 1 and RetryPolicy() == RetryPolicy(retry_on=lambda exc: False)
