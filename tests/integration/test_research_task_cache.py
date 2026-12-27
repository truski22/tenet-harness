"""``reuse_hours``: identical tasks finished recently are reused across runs, and say so."""

import json
import re

import pytest
from langchain_core.messages import AIMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel

from tenet_harness import Effect, Registry, RunRequest, Runtime, Source, Tool, ToolResult, Toolset
from tenet_harness.cli import describe
from tenet_harness.dynamic import GraphLimits, ResearchAgent, Worker
from tenet_harness.dynamic import cache as cache_module
from tenet_harness.dynamic.cache import task_key
from tenet_harness.evaluation.research import research_metrics
from tenet_harness.policy import Policy
from tenet_harness.testing import InMemoryStore, ScriptedProvider


class Query(BaseModel):
    q: str


class Bench:
    """A research agent over a counted lookup tool; each run plans the task(s) in ``self.tasks``."""

    def __init__(self, effect=Effect.READ, policy=None, limits=None, deep=False, **options):
        self.calls = 0
        self.status = "success"
        self.domain = "Research."
        self.tasks = [{"id": "spain", "question": "Market in Spain"}]
        self.finding = "Spain grew 12%."
        toolset = Toolset("kb", "Knowledge base", (Tool("lookup", "Look up", Query, self.lookup, effect),))
        agent = ResearchAgent(
            "research",
            "Research",
            "",
            (toolset,),
            lambda ctx: SystemMessage(content=self.domain),
            workers=(Worker("search", "Looks up", ("kb",), deep=deep), Worker("analyst", "Thinks")),
            limits=limits or GraphLimits(),
            **{"reuse_hours": 24, **options},
        )
        registry = Registry()
        registry.register(agent)
        self.provider = ScriptedProvider(self.respond)
        self.runtime = Runtime(
            registry, self.provider, InMemoryStore(), checkpointer=MemorySaver(), policy=policy
        )
        self.runs = 0

    def lookup(self, ctx, args):
        self.calls += 1
        return ToolResult(status=self.status, data=self.finding, sources=[Source(ref="kb/es")])

    def respond(self, call):
        if call.role == "planner":
            tasks = self.tasks if "No tasks yet." in call.text else []
            return json.dumps({"tasks": tasks, "done": True})
        if call.role == "worker:compare":
            return "Compared: " + re.search(r"Result of task spain .*:\n(.*)", call.text)[1]
        if call.role.startswith("worker:"):
            if not call.tool_results:
                return AIMessage(content="", tool_calls=[{"id": "c1", "name": "lookup", "args": {"q": "es"}}])
            return self.finding
        return "Answer [spain]."

    def run(self, thread=None):
        self.runs += 1
        run_id = f"r{self.runs}"
        self.runtime.submit(
            RunRequest(run_id=run_id, thread_id=thread or f"t{run_id}", agent_id="research", text="Spain?")
        )
        assert self.runtime.wait(run_id, 20)
        assert self.runtime.store.run(run_id)["status"] == "completed"
        return self.runtime.graph(run_id)


@pytest.fixture
def bench():
    made = []

    def make(**options):
        made.append(Bench(**options))
        return made[-1]

    yield make
    for item in made:
        item.runtime.close()


def test_an_identical_task_is_reused_by_another_run_and_says_so(bench):
    b = bench(list_sources=True)
    first = b.run().tasks["spain"]
    assert first.reused is None and first.tokens > 0
    b.tasks = [{"id": "es", "question": "  market in SPAIN "}]  # the id, case and spacing do not matter
    graph = b.run()
    node = graph.tasks["es"]
    assert b.calls == 1 and "worker:es" not in b.provider.roles()
    assert (node.status, node.result, node.sources) == ("done", first.result, first.sources)
    assert node.tokens == 0 and node.reused["run_id"] == "r1" and node.reused["tokens"] == first.tokens
    done = [e for e in b.runtime.all_events("r2") if e.type == "graph_task" and e.status == "done"]
    assert describe(done[0]) == "  ✓ es (reused from run r1)"
    metrics = research_metrics(graph.to_dict(), "Answer [es].")
    assert (metrics["reused"], metrics["saved_tokens"], metrics["task_tokens"]) == (1, first.tokens, 0)


def test_reuse_is_off_by_default(bench):
    b = bench(reuse_hours=0)
    b.run()
    assert b.run().tasks["spain"].reused is None and b.calls == 2


@pytest.mark.parametrize("hours", [-1, float("nan"), float("inf")])
def test_reuse_hours_must_make_sense(hours):
    with pytest.raises(ValueError, match="reuse_hours must be between"):
        Bench(reuse_hours=hours)


def test_results_expire(bench, monkeypatch):
    b = bench(reuse_hours=1)
    b.run()

    class Later(cache_module.datetime):
        @classmethod
        def now(cls, tz=None):
            return super().now(tz) + cache_module.timedelta(hours=2)

    monkeypatch.setattr(cache_module, "datetime", Later)
    assert b.run().tasks["spain"].reused is None and b.calls == 2


def test_a_different_context_or_input_is_a_miss(bench):
    b = bench()
    b.tasks.append({"id": "compare", "question": "Compare", "depends_on": ["spain"], "worker": "analyst"})
    b.run()
    same = b.run()
    assert same.tasks["spain"].reused and same.tasks["compare"].reused
    b.domain = "Research for another customer."
    b.finding = "Spain grew 13%."
    changed = b.run()
    assert not changed.tasks["spain"].reused and not changed.tasks["compare"].reused
    assert changed.tasks["compare"].result == "Compared: Spain grew 13%."


def test_keys_keep_meaningful_differences():
    def key(question):
        return task_key("a", "w", "system", ["kb"], question, "")

    assert key("What is  C?") == key("what is c?")
    assert len({key(q) for q in ("C", "C++", "+3%", "-3%", "日本の市場", "中国の市場")}) == 6


def test_workers_that_can_write_always_do_the_work(bench):
    b = bench(effect=Effect.WRITE)
    b.run()
    assert b.run().tasks["spain"].reused is None and b.calls == 2


def test_results_that_met_a_tool_failure_are_not_kept(bench):
    b = bench()
    b.status = "error"
    b.run()
    b.status = "success"
    assert b.run().tasks["spain"].reused is None and b.calls == 2
    assert b.run().tasks["spain"].reused["run_id"] == "r2" and b.calls == 2


def test_results_a_person_had_to_approve_are_not_shared(bench):
    rules = [{"id": "ask", "tools": ["lookup"], "decision": "require_approval"}]
    b = bench(policy=Policy.from_dict({"rules": rules}))
    for n in (1, 2):
        run_id = f"r{n}"
        b.runtime.submit(RunRequest(run_id=run_id, thread_id=f"t{n}", agent_id="research", text="Spain?"))
        approval = None
        for _ in range(400):
            if pending := b.runtime.store.approvals(run_id=run_id, status="pending"):
                approval = pending[0]
                break
            b.runtime.wait(run_id, 0.02)
        assert approval is not None  # the second run asks again
        b.runtime.resolve_approval(approval["id"], True, "ana")
        assert b.runtime.wait(run_id, 20)
    assert b.calls == 2


def test_deleting_the_conversation_forgets_its_results(bench):
    b = bench()
    b.run()
    b.runtime.store.delete_thread("tr1")
    assert b.run().tasks["spain"].reused is None and b.calls == 2


def test_results_with_a_failed_input_are_not_kept(bench):
    b = bench(limits=GraphLimits(worker_max_steps=1))  # the lookup leaves "spain" no step to answer
    b.tasks.append({"id": "notes", "question": "Notes", "depends_on": ["spain"], "worker": "analyst"})
    original = b.provider.responder

    def respond(call):
        return "Worked around it." if call.role == "worker:notes" else original(call)

    b.provider.responder = respond
    assert b.run().tasks["spain"].status == "failed"
    again = b.run().tasks["notes"]
    assert again.status == "done" and again.reused is None


def test_a_cache_that_cannot_write_does_not_fail_the_task(bench, monkeypatch):
    b = bench()

    def broken(*args):
        raise OSError("disk full")

    monkeypatch.setattr(b.runtime.store, "cache_task", broken)
    assert b.run().tasks["spain"].status == "done"
