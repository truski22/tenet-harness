"""Plan review: a research run waits for a person to approve its plan before any work starts."""

import json
import threading
import time

from langchain_core.messages import SystemMessage

from tenet_harness import Registry, RunRequest, Runtime, Store
from tenet_harness.dynamic import ResearchAgent, Worker
from tenet_harness.dynamic.executor import REVIEW
from tenet_harness.events import ApprovalRequiredEvent, GraphTaskEvent
from tenet_harness.testing import ScriptedProvider


def agent(review_plan=True):
    return ResearchAgent(
        "research",
        "Research",
        "",
        (),
        lambda ctx: SystemMessage(content="Research."),
        workers=(Worker("analyst", "Thinks"),),
        review_plan=review_plan,
    )


def runtime_for(db, provider, review_plan=True, **options):
    registry = Registry()
    registry.register(agent(review_plan))
    return Runtime(registry, provider, Store(db), **options)


def wait_for_review(runtime, seen=0):
    deadline = time.monotonic() + 10
    while len(runtime.store.approvals(run_id="r1")) <= seen:
        assert time.monotonic() < deadline, "no review was requested"
        time.sleep(0.01)
    return runtime.store.approvals(run_id="r1")[seen]


class Responder:
    def __init__(self, store):
        self.store, self.worked_before_approval = store, False

    def __call__(self, call):
        if call.role == "planner":
            if "No tasks yet." in call.text:
                return json.dumps({"tasks": [{"id": "broad", "question": "Everything about energy"}]})
            if "Rejected in review: too broad, focus on Spain" in call.text and "spain" not in call.text:
                return json.dumps({"tasks": [{"id": "spain", "question": "Heat pumps in Spain"}]})
            return json.dumps({"done": True})
        if call.role.startswith("worker:"):
            approvals = self.store.approvals(run_id="r1")
            self.worked_before_approval |= not approvals or approvals[-1]["status"] != "approved"
            return "A finding."
        return "Answer [spain]." if "spain" in call.text else "Answer [broad]."


def test_work_starts_only_after_the_plan_is_approved(tmp_path):
    store = Store(tmp_path / "r.sqlite")
    responder = Responder(store)
    provider = ScriptedProvider(responder)
    runtime = Runtime(_registry(), provider, store)
    try:
        runtime.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="research", text="Research energy"))
        review = wait_for_review(runtime)
        assert review["tool"] == REVIEW and review["effect"] == "review" and review["status"] == "pending"
        assert [t["id"] for t in review["args"]["tasks"]] == ["broad"]
        assert store.run("r1")["status"] == "awaiting_approval"
        assert not [r for r in provider.roles() if r.startswith("worker:")]
        runtime.resolve_approval(review["id"], True, actor="alice")
        assert runtime.wait("r1", 10)
        events = runtime.all_events("r1")
    finally:
        runtime.close()
    assert store.run("r1")["status"] == "completed" and not responder.worked_before_approval
    types = [e.type for e in events]
    assert types.index("approval_resolved") < types.index("graph_task")
    required = next(e for e in events if isinstance(e, ApprovalRequiredEvent))
    assert required.name == REVIEW and required.data.effect == "review"


def test_a_rejected_plan_sends_the_planner_back_with_the_note(tmp_path):
    store = Store(tmp_path / "r.sqlite")
    responder = Responder(store)
    provider = ScriptedProvider(responder)
    runtime = Runtime(_registry(), provider, store)
    try:
        runtime.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="research", text="Research energy"))
        first = wait_for_review(runtime)
        runtime.resolve_approval(first["id"], False, actor="alice", note="too broad, focus on Spain")
        second = wait_for_review(runtime, seen=1)
        assert [t["id"] for t in second["args"]["tasks"]] == ["spain"]
        runtime.resolve_approval(second["id"], True, actor="alice")
        assert runtime.wait("r1", 10)
        events = runtime.all_events("r1")
        graph = runtime.graph("r1")
    finally:
        runtime.close()
    assert store.run("r1")["reply"] == "Answer [spain]."
    assert provider.roles().count("worker:broad") == 0 and provider.roles().count("worker:spain") == 1
    failed = [e for e in events if isinstance(e, GraphTaskEvent) and e.status == "failed"]
    assert [(e.name, e.message) for e in failed] == [
        ("broad", "Rejected in review: too broad, focus on Spain")
    ]
    assert graph is not None and graph.tasks["broad"].status == "failed"


def test_a_review_decided_after_a_restart_resumes_the_run(tmp_path):
    db = tmp_path / "r.sqlite"
    first = runtime_for(db, ScriptedProvider(Responder(Store(db))), approval_timeout=30)
    first.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="research", text="Research energy"))
    review = wait_for_review(first)
    first.close()  # stopping while the plan waits for review: the run is suspended
    assert Store(db).run("r1")["status"] == "awaiting_approval"

    store = Store(db)
    responder = Responder(store)
    provider = ScriptedProvider(responder)
    second = Runtime(_registry(), provider, store)
    try:
        second.resolve_approval(review["id"], True, actor="bob")
        assert second.wait("r1", 10)
    finally:
        second.close()
    assert store.run("r1")["status"] == "completed" and store.run("r1")["reply"] == "Answer [broad]."
    assert provider.roles() == ["worker:broad", "planner", "synthesis"]  # straight to the approved work
    assert len(store.approvals(run_id="r1")) == 1  # the decided review was not asked again


def test_a_rejection_decided_after_a_restart_replans(tmp_path):
    db = tmp_path / "r.sqlite"
    first = runtime_for(db, ScriptedProvider(Responder(Store(db))), approval_timeout=30)
    first.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="research", text="Research energy"))
    review = wait_for_review(first)
    first.close()

    store = Store(db)
    second = Runtime(_registry(), ScriptedProvider(Responder(store)), store)
    try:
        second.resolve_approval(review["id"], False, actor="bob", note="too broad, focus on Spain")
        again = wait_for_review(second, seen=1)
        threading.Timer(0.05, second.resolve_approval, (again["id"], True)).start()
        assert second.wait("r1", 10)
    finally:
        second.close()
    assert store.run("r1")["reply"] == "Answer [spain]."


def test_without_review_plan_no_review_is_requested(tmp_path):
    store = Store(tmp_path / "r.sqlite")
    runtime = Runtime(_registry(review_plan=False), ScriptedProvider(Responder(store)), store)
    try:
        runtime.submit(RunRequest(run_id="r1", thread_id="t1", agent_id="research", text="Research energy"))
        assert runtime.wait("r1", 10)
    finally:
        runtime.close()
    assert store.approvals(run_id="r1") == [] and store.run("r1")["status"] == "completed"


def _registry(review_plan=True):
    registry = Registry()
    registry.register(agent(review_plan))
    return registry
