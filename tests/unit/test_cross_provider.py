import itertools

import pytest

from tenet_harness.evaluation import (
    EvalCase,
    Observation,
    dataset_fingerprint,
    observation_from_events,
    run_suite,
)
from tenet_harness.events import DoneEvent, ReplyEvent, StartEvent, ToolResultEvent

H = {"run_id": "r", "thread_id": "t"}
CASES = [
    EvalCase("a", ("q a",), {"reply": {"all": ["yes"]}}, critical=True),
    EvalCase("b", ("q b",), {"reply": {"all": ["yes"]}}, category="other"),
]


def fake_clock():
    ticks = itertools.count()
    return lambda: float(next(ticks))


def observed(reply, status="completed"):
    return Observation(status=status, reply=reply, tools=[], calls=[], seconds=0.5)


def test_eval_case_is_validated():
    with pytest.raises(ValueError, match="needs an id"):
        EvalCase("", ("x",))
    with pytest.raises(ValueError, match="at least one non-empty turn"):
        EvalCase("x", ("  ",))


def test_fingerprint_is_stable_and_content_sensitive():
    assert dataset_fingerprint(CASES) == dataset_fingerprint(list(CASES))
    changed = [CASES[0], EvalCase("b", ("q b",), {"reply": {"all": ["no"]}}, category="other")]
    assert dataset_fingerprint(changed) != dataset_fingerprint(CASES)


def test_run_suite_repeats_scores_and_records_meta():
    calls = []

    def run_case(case):
        calls.append(case.id)
        return observed("yes" if case.id == "a" else "no")

    report = run_suite(CASES, run_case, label="p1", repeat=2, clock=fake_clock())
    assert calls == ["a", "a", "b", "b"]
    assert report["meta"]["model"] == "p1" and report["meta"]["repeat"] == 2
    assert report["meta"]["cases_sha256"] == dataset_fingerprint(CASES)
    assert report["meta"]["duration_seconds"] > 0
    assert report["summary"]["pass_at_1"] == 0.5
    assert [c["pass_rate"] for c in report["summary"]["per_case"]] == [1.0, 0.0]


def test_a_crashing_run_is_a_failure_not_an_abort():
    def run_case(case):
        if case.id == "a":
            raise TimeoutError("provider down")
        return observed("yes")

    report = run_suite(CASES, run_case, label="p", repeat=1)
    failing = report["summary"]["per_case"][0]
    assert failing["passes"] == 0 and "crashed:TimeoutError" in failing["failures"][0]
    assert report["summary"]["critical_failures"] == 1


def test_run_suite_rejects_bad_arguments():
    with pytest.raises(ValueError, match="repeat must be at least 1"):
        run_suite(CASES, lambda case: observed("yes"), label="p", repeat=0)
    with pytest.raises(ValueError, match="unique"):
        run_suite([CASES[0], CASES[0]], lambda case: observed("yes"), label="p")


def test_observation_from_typed_events():
    events = [
        StartEvent(sequence=1, **H),
        ToolResultEvent(sequence=2, name="count", status="success", data={"data": {"count": 42}}, **H),
        ReplyEvent(sequence=3, text="42 apples", **H),
        DoneEvent(sequence=4, status="completed", **H),
    ]
    obs = observation_from_events(events, seconds=1.5, state={"k": 1})
    assert obs.status == "completed" and obs.reply == "42 apples" and obs.seconds == 1.5
    assert obs.tools == [{"name": "count", "status": "success"}]
    assert "42" in obs.evidence and obs.state == {"k": 1} and obs.calls == []
    assert observation_from_events([], seconds=0).status == "incomplete"
