import time
from collections.abc import Iterator
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage, SystemMessage
from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
from langgraph.checkpoint.memory import MemorySaver
from pydantic import Field

from tenet_harness import AgentDefinition, Registry, RetryPolicy, RunRequest, Runtime
from tenet_harness.events import ModelRetryEvent, parse_events
from tenet_harness.testing import FakeProvider, InMemoryStore

FAST = RetryPolicy(max_attempts=3, initial_delay=0.01, max_delay=0.05, jitter=0)


class Overloaded(Exception):
    status_code = 529


class BadRequest(Exception):
    status_code = 400


def runtime_for(provider, **options):
    registry = Registry()
    registry.register(AgentDefinition("a", "A", "", (), lambda ctx: SystemMessage(content="Test.")))
    return Runtime(registry, provider, InMemoryStore(), checkpointer=MemorySaver(), **options)


def run(runtime, run_id="r1", timeout=10):
    runtime.submit(RunRequest(run_id=run_id, thread_id=run_id, agent_id="a", text="hello"))
    assert runtime.wait(run_id, timeout)
    return runtime.store.run(run_id), parse_events(runtime.store.events(run_id))


def test_transient_failures_are_retried_and_announced():
    provider = FakeProvider([Overloaded("busy"), TimeoutError(), AIMessage(content="Hi there")])
    runtime = runtime_for(provider, retry=FAST)
    try:
        record, events = run(runtime)
    finally:
        runtime.close()
    assert record["status"] == "completed" and record["reply"] == "Hi there"
    retries = [e for e in events if isinstance(e, ModelRetryEvent)]
    assert [(e.data.attempt, e.data.error_type) for e in retries] == [(1, "Overloaded"), (2, "TimeoutError")]
    assert retries[1].data.delay == 0.02 and retries[0].message == "The model is busy; retrying."
    assert len(provider.model_instance.calls) == 3 and record["model_calls"] == 1  # only the answer counts


def test_exhausted_retries_fail_the_run_as_model_unavailable():
    provider = FakeProvider([Overloaded("busy")])
    runtime = runtime_for(provider, retry=FAST)
    try:
        record, events = run(runtime)
    finally:
        runtime.close()
    assert record["status"] == "failed"
    assert record["error"] == "The model is unavailable right now. Try again in a moment."
    assert len(provider.model_instance.calls) == 3
    assert [e.type for e in events][-3:] == ["model_retry", "error", "done"]


def test_permanent_errors_are_not_retried():
    provider = FakeProvider([BadRequest("bad"), AIMessage(content="never")])
    runtime = runtime_for(provider, retry=FAST)
    try:
        record, events = run(runtime)
    finally:
        runtime.close()
    assert record["status"] == "failed" and record["error"].startswith("The response could not be completed")
    assert len(provider.model_instance.calls) == 1 and not any(e.type == "model_retry" for e in events)


def test_retries_can_be_disabled():
    provider = FakeProvider([Overloaded("busy"), AIMessage(content="never")])
    runtime = runtime_for(provider, retry=None)
    try:
        record, _ = run(runtime)
    finally:
        runtime.close()
    assert record["status"] == "failed" and len(provider.model_instance.calls) == 1


def test_no_retry_waits_past_the_run_deadline():
    provider = FakeProvider([Overloaded("busy"), AIMessage(content="too late")])
    slow = RetryPolicy(initial_delay=30, jitter=0)
    runtime = runtime_for(provider, retry=slow, run_timeout=2)
    started = time.monotonic()
    try:
        record, events = run(runtime)
    finally:
        runtime.close()
    assert time.monotonic() - started < 2  # gave up at once instead of sleeping 30 s
    assert record["error"].startswith("The model is unavailable") and len(provider.model_instance.calls) == 1
    assert not any(e.type == "model_retry" for e in events)


def test_cancelling_interrupts_a_backoff():
    provider = FakeProvider([Overloaded("busy"), AIMessage(content="never")])
    runtime = runtime_for(provider, retry=RetryPolicy(initial_delay=20, jitter=0))
    try:
        runtime.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="a", text="hello"))
        deadline = time.monotonic() + 5
        while not any(e["type"] == "model_retry" for e in runtime.store.events("r1")):
            assert time.monotonic() < deadline
            time.sleep(0.01)
        started = time.monotonic()
        runtime.cancel("r1")
        assert runtime.wait("r1", 5) and time.monotonic() - started < 2
        assert runtime.store.run("r1")["status"] == "cancelled"
    finally:
        runtime.close()


def test_the_model_slot_is_free_during_a_backoff():
    """Another run uses the only model slot while the first one waits to retry."""
    provider = FakeProvider([Overloaded("busy"), AIMessage(content="first"), AIMessage(content="second")])
    runtime = runtime_for(provider, retry=RetryPolicy(initial_delay=1.5, jitter=0), max_concurrent_runs=2)
    try:
        runtime.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="a", text="hello"))
        while not any(e["type"] == "model_retry" for e in runtime.store.events("r1")):
            time.sleep(0.01)
        runtime.submit(RunRequest(run_id="r2", thread_id="t2", agent_id="a", text="hello"))
        assert runtime.wait("r2", 1)  # finished while r1 is still backing off
        assert runtime.store.run("r1")["status"] == "running"
        assert runtime.wait("r1", 5) and runtime.store.run("r1")["status"] == "completed"
    finally:
        runtime.close()


class FlakyStreamingModel(BaseChatModel):
    """Streams part of an answer, then drops the connection; the next attempt streams a whole answer."""

    attempts: list[int] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "flaky"

    def _generate(self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs) -> ChatResult:
        text = "".join(chunk.message.content for chunk in self._stream(messages, stop, run_manager))
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=text))])

    def _stream(
        self, messages: list[BaseMessage], stop=None, run_manager=None, **kwargs
    ) -> Iterator[ChatGenerationChunk]:
        self.attempts.append(1)
        first = len(self.attempts) == 1
        pieces = ["Half an "] if first else ["Whole ", "answer."]
        for piece in pieces:
            chunk = ChatGenerationChunk(message=AIMessageChunk(content=piece))
            if run_manager:
                run_manager.on_llm_new_token(piece, chunk=chunk)
            yield chunk
        if first:
            raise ConnectionResetError("connection dropped mid-stream")


class StreamingProvider:
    model = "flaky"

    def __init__(self) -> None:
        self.instance = FlakyStreamingModel()

    def chat(self, structured: bool = False) -> Any:
        return self.instance


def test_a_retry_after_partial_output_resets_the_streamed_text():
    runtime = runtime_for(StreamingProvider(), retry=FAST)
    try:
        record, events = run(runtime)
    finally:
        runtime.close()
    assert record["reply"] == "Whole answer."
    tokens = [e.text for e in events if e.type == "token"]
    # A client rebuilding the text from tokens since the last reset shows only the successful attempt.
    shown = ""
    for event in events:
        if event.type == "reset":
            shown = ""
        elif event.type == "token":
            shown += event.text
    assert shown == "Whole answer."
    assert "Half an " in tokens  # the dropped attempt did stream...
    assert [e.type for e in events].count("reset") >= 2  # ...and its text was reset before the retry's
    assert len(runtime.provider.instance.attempts) == 2
