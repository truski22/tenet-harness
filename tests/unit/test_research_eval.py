"""Rule-based checks of research runs: coverage, size, failures, citations and grounding."""

import pytest

from tenet_harness.evaluation import Observation, render_markdown, score, summarize
from tenet_harness.evaluation.research import research_metrics, research_problems


def task(task_id, question, status="done", result="", depth=1, attempts=1, tokens=100):
    return {
        "id": task_id,
        "question": question,
        "status": status,
        "result": result,
        "depth": depth,
        "attempts": attempts,
        "tokens": tokens,
    }


GRAPH = {
    "tasks": [
        task("spain", "Heat pump market in Spain", result="Sales grew 12% in 2025."),
        task("norway", "Heat pump market in Norway", result="Growth of 3.5% in 2025."),
        task("compare", "Compare both", depth=2, result="Spain grows faster."),
        task("france", "France market", status="failed", attempts=2),
    ],
    "rounds": [{"round": 1}, {"round": 2}],
}
REPLY = "Spain grew 12% and Norway 3.5% in 2025 [spain] [norway] [compare]."


def test_metrics_describe_the_graph_and_the_reply():
    metrics = research_metrics(GRAPH, REPLY, ["spain", "norw", "germany"])
    assert metrics == {
        "tasks": 4,
        "rounds": 2,
        "carried": 0,
        "failed": 1,
        "retried": 1,
        "max_depth": 2,
        "reused": 0,
        "saved_tokens": 0,
        "task_tokens": 400,
        "citations": ["compare", "norway", "spain"],
        "cited_share": 1.0,
        "sourced_share": 0.0,
        "sources": 0,
        "covered": 2,
        "coverage": 0.667,
        "uncovered": ["germany"],
    }
    assert research_metrics({"tasks": []}, "")["cited_share"] is None


def test_a_good_run_passes_every_rule():
    rules = {"covers": ["spain", "norway"], "min_tasks": 3, "max_tasks": 4, "max_rounds": 2, "cites": "all"}
    assert research_problems({**rules, "grounded": True}, GRAPH, REPLY) == []


@pytest.mark.parametrize(
    ("rules", "reply", "problem"),
    [
        ({"covers": ["france"]}, REPLY, "no finished task covers ['france']"),
        ({"min_tasks": 5}, REPLY, "4 task(s), expected at least 5"),
        ({"max_tasks": 2}, REPLY, "4 task(s), expected at most 2"),
        ({"max_rounds": 1}, REPLY, "2 planning round(s), expected at most 1"),
        ({"no_failed": True}, REPLY, "failed task(s) ['france']"),
        ({"cites": True}, "No citations.", "the reply cites no task"),
        (
            {"cites": True},
            "See [france] and [ghost].",
            "cites unknown or unfinished task(s) ['france', 'ghost']",
        ),
        ({"cites": "all"}, "Only [spain].", "the reply does not cite ['compare', 'norway']"),
        (
            {"grounded": True},
            "Spain grew 15% by 2030 [spain].",
            "not found in any task result: ['15', '2030']",
        ),
        ({"cover": ["x"]}, REPLY, "unknown research rule(s) ['cover']"),
        ({"sourced": True}, "Only [spain] and [france].", "cited task(s) without sources ['spain']"),
    ],
)
def test_each_rule_reports_what_went_wrong(rules, reply, problem):
    problems = research_problems(rules, GRAPH, reply)
    assert len(problems) == 1 and problem in problems[0]


def test_a_run_without_a_graph_fails_research_rules():
    assert research_problems({"min_tasks": 1}, None, "x") == ["the run built no task graph"]


def observation(graph, reply=REPLY):
    return Observation(status="completed", reply=reply, tools=[], calls=[], graph=graph, seconds=1.0)


def test_score_adds_the_research_check_and_metrics():
    passing = score({"research": {"covers": ["spain"], "cites": True}}, observation(GRAPH))
    assert passing["passed"] and passing["checks"]["research"] and passing["research"]["coverage"] == 1.0
    failing = score({"research": {"no_failed": True}}, observation(GRAPH))
    assert not failing["passed"] and failing["failures"] == ["research: failed task(s) ['france']"]
    plain = score({}, observation(None))
    assert plain["research"] is None and "research" not in plain["checks"]
    assert score({}, observation(GRAPH))["research"]["tasks"] == 4  # metrics even without rules


def test_reports_summarise_research_runs():
    runs = [
        score({"research": {"covers": ["spain", "germany"]}}, observation(GRAPH)),
        score({"research": {"covers": ["spain"]}}, observation(GRAPH, "No citations.")),
    ]
    summary = summarize([{"id": "c", "category": "research", "critical": False, "runs": runs}])
    assert summary["research"] == {
        "runs": 2,
        "mean_tasks": 4,
        "mean_rounds": 2,
        "mean_task_tokens": 400,
        "mean_reused": 0,
        "mean_saved_tokens": 0,
        "coverage": 0.75,
        "cited_share": 0.5,
        "sourced_share": 0.0,
        "runs_with_failed_tasks": 2,
    }
    meta = {"model": "m", "repeat": 2, "duration_seconds": 1, "cases_sha256": "0" * 64}
    markdown = render_markdown({"meta": meta, "summary": summary})
    assert "| Research coverage (required sub-questions investigated) | 75.0% |" in markdown
    assert "| Research runs: mean tasks / mean planning rounds | 4 / 2 |" in markdown
    assert "| Research: mean tokens spent by tasks per run | 400 |" in markdown
    plain = summarize(
        [{"id": "c", "category": "x", "critical": False, "runs": [score({}, observation(None))]}]
    )
    assert "research" not in plain and "Research" not in render_markdown({"meta": meta, "summary": plain})


def test_sources_count_towards_the_sourced_rule_and_metrics():
    graph = {
        "tasks": [
            {**task("a", "Question A"), "sources": [{"ref": "https://x.test/1", "title": ""}]},
            {**task("b", "Question B"), "sources": [{"ref": "https://x.test/1", "title": "same"}]},
            task("c", "Question C"),
            {**task("d", "Compare A and B"), "depends_on": ["a", "b"]},
            {**task("e", "Compare A and C"), "depends_on": ["a", "c"]},
        ],
        "rounds": [],
    }
    assert research_problems({"sourced": True}, graph, "From [a] and [b].") == []
    assert research_problems({"sourced": True}, graph, "From [a] and [c].") == [
        "cited task(s) without sources ['c']"
    ]
    assert research_problems({"sourced": True}, graph, "From [d].") == []  # backed by what it depends on
    assert research_problems({"sourced": True}, graph, "From [e].") == ["cited task(s) without sources ['e']"]
    metrics = research_metrics(graph, "x")
    assert metrics["sourced_share"] == 0.6 and metrics["sources"] == 1
