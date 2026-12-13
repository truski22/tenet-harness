import itertools

import pytest

from tenet_harness.evaluation import (
    EvalCase,
    Observation,
    compare_providers,
    dataset_fingerprint,
    observation_from_events,
    render_provider_matrix,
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


def _report(label, pass_rates, repeat=10, sha=None):
    """Report where case i passes round(rate * repeat) times."""

    seen: dict[str, int] = {}

    def run_case(case):
        index = seen.setdefault(case.id, 0)
        seen[case.id] += 1
        rate = pass_rates[case.id]
        return observed("yes" if index < round(rate * repeat) else "no")

    cases = [EvalCase(case_id, (f"q {case_id}",), {"reply": {"all": ["yes"]}}) for case_id in pass_rates]
    report = run_suite(cases, run_case, label=label, repeat=repeat)
    if sha:
        report["meta"]["cases_sha256"] = sha
    return report


def test_compare_providers_metrics_ranking_and_disagreements():
    strong = _report("strong", {"a": 1.0, "b": 1.0})
    weak = _report("weak", {"a": 1.0, "b": 0.2})
    result = compare_providers({"weak": weak, "strong": strong})
    assert result["same_dataset"]
    assert result["metrics"]["pass_at_1"]["best"] == ["strong"]
    assert result["metrics"]["pass_at_1"]["values"] == {"weak": 0.6, "strong": 1.0}
    assert [row["provider"] for row in result["ranking"]] == ["strong", "weak"]
    assert result["disagreements"] == [{"id": "b", "pass_rates": {"weak": 0.2, "strong": 1.0}}]
    assert result["distinguishable"] and not result["ranking"][1]["tied_with_leader"]
    assert all(gate["ok"] for gate in result["gate"].values())


def test_small_gaps_are_reported_as_ties():
    result = compare_providers(
        {"x": _report("x", {"a": 1.0}, repeat=3), "y": _report("y", {"a": 2 / 3}, repeat=3)}
    )
    assert not result["distinguishable"] and result["ranking"][1]["tied_with_leader"]
    assert "No provider is distinguishable" in render_provider_matrix(result)


def test_dataset_mismatch_missing_cases_and_lower_is_better():
    one = _report("one", {"a": 1.0, "b": 1.0}, sha="111")
    two = _report("two", {"a": 1.0}, sha="222")
    result = compare_providers({"one": one, "two": two})
    assert not result["same_dataset"]
    assert {"id": "b", "pass_rates": {"one": 1.0, "two": None}} in result["disagreements"]
    assert result["metrics"]["critical_failures"]["best"] == ["one", "two"]
    markdown = render_provider_matrix(result)
    assert "WARNING: the reports were produced from different datasets" in markdown
    assert "| `b` | 100% | missing |" in markdown


def test_render_marks_best_and_gate():
    strong = _report("strong", {"a": 1.0})
    weak = _report("weak", {"a": 0.0})
    weak["summary"]["critical_failures"] = 2
    markdown = render_provider_matrix(compare_providers({"strong": strong, "weak": weak}))
    assert "| pass@1 | **100.0%** | 0.0% |" in markdown
    assert "- `weak`: FAILED - 2 critical run(s) failed" in markdown
    assert "- `strong`: OK" in markdown


def test_compare_needs_two_providers():
    with pytest.raises(ValueError, match="at least two providers"):
        compare_providers({"only": _report("only", {"a": 1.0})})
