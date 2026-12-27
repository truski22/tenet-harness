import json

import pytest
from langchain_core.messages import SystemMessage
from pydantic import BaseModel, ValidationError

from tenet_harness import Registry, Tool, ToolResult, Toolset
from tenet_harness.dynamic import GraphLimits, PlanStep, ResearchAgent, TaskGraph, TaskSpec, Worker


def step(*tasks, done=False):
    return PlanStep(tasks=[TaskSpec(**t) for t in tasks], done=done)


def graph(**limits):
    return TaskGraph(GraphLimits(**limits), ("search", "analyst"))


def test_tasks_are_accepted_with_their_depth_round_and_worker():
    g = graph()
    accepted, rejected = g.apply(
        step(
            {"id": "eu", "question": "Prices in the EU?"},
            {"id": "us", "question": "Prices in the US?"},
            {
                "id": "compare",
                "question": "Compare EU and US",
                "depends_on": ["eu", "us"],
                "worker": "analyst",
            },
        ),
        round_number=1,
    )
    assert rejected == [] and [n.id for n in accepted] == ["eu", "us", "compare"]
    assert [(n.depth, n.worker, n.round) for n in accepted] == [
        (1, "search", 1),
        (1, "search", 1),
        (2, "analyst", 1),
    ]
    assert [n.id for n in g.ready()] == ["eu", "us"]  # compare waits for both


def test_the_graph_stays_acyclic_because_dependencies_must_already_exist():
    g = graph()
    _, rejected = g.apply(
        step(
            {"id": "a", "question": "First question", "depends_on": ["b"]},
            {"id": "b", "question": "Second question", "depends_on": ["a"]},
            {"id": "c", "question": "Third question", "depends_on": ["c"]},
        ),
        1,
    )
    assert [(r.task_id, r.reason) for r in rejected] == [
        ("a", "unknown dependencies: b"),
        ("b", "unknown dependencies: a"),
        ("c", "unknown dependencies: c"),
    ]
    assert g.tasks == {}


def test_limits_reject_what_does_not_fit_with_a_reason():
    g = graph(max_tasks=4, max_depth=2, max_new_per_round=3)
    _, rejected = g.apply(
        step(
            {"id": "a", "question": "Question A"},
            {"id": "b", "question": "Question B", "depends_on": ["a"]},
            {"id": "c", "question": "Question C", "depends_on": ["b"]},  # depth 3
            {"id": "d", "question": "Question D"},
            {"id": "e", "question": "Question E"},  # fourth accepted this round
        ),
        1,
    )
    assert [(r.task_id, r.reason) for r in rejected] == [
        ("c", "too deep (depth 3, limit 2)"),
        ("e", "too many new tasks this round (limit 3)"),
    ]
    _, later = g.apply(step({"id": "f", "question": "Question F"}, {"id": "h", "question": "Question H"}), 2)
    assert [r.reason for r in later] == ["task limit reached (4)"]
    assert len(g.tasks) == 4


def test_duplicates_unknown_workers_and_repeated_questions_are_rejected():
    g = graph()
    g.apply(step({"id": "a", "question": "What does it cost?"}), 1)
    _, rejected = g.apply(
        step(
            {"id": "a", "question": "Another question"},
            {"id": "b", "question": "  what does it COST  "},
            {"id": "c", "question": "Who sells it?", "worker": "poet"},
        ),
        2,
    )
    assert [r.reason for r in rejected] == [
        "duplicate id",
        "same question as task a",
        "unknown worker 'poet' (available: search, analyst)",
    ]


def test_questions_in_any_script_are_told_apart():
    g = graph()
    accepted, rejected = g.apply(
        step(
            {"id": "jp", "question": "日本の市場"},
            {"id": "cn", "question": "中国の市場"},
            {"id": "again", "question": "日本の市場。"},
        ),
        1,
    )
    assert [n.id for n in accepted] == ["jp", "cn"]
    assert [(r.task_id, r.reason) for r in rejected] == [("again", "same question as task jp")]


def test_ready_and_settled_follow_results_and_failures():
    g = graph()
    g.apply(
        step(
            {"id": "a", "question": "Question A"},
            {"id": "b", "question": "Question B"},
            {"id": "c", "question": "Question C", "depends_on": ["a", "b"]},
        ),
        1,
    )
    g.tasks["a"].status = g.tasks["b"].status = "running"
    assert g.ready() == [] and not g.settled
    g.finish("a", result="x" * 5000)
    g.finish("b", error="search failed")
    assert len(g.tasks["a"].result) == 4000  # bounded by result_chars
    assert g.tasks["b"].status == "failed"
    assert [n.id for n in g.ready()] == ["c"]  # a failed dependency does not block: the worker is told
    assert [d.id for d in g.dependency_results(g.tasks["c"])] == ["a", "b"]
    g.finish("c", result="combined")
    assert g.settled


def test_outline_and_exports_show_the_graph():
    g = graph()
    g.apply(
        step(
            {"id": "eu-prices", "question": 'Prices "now" in <EU>?'},
            {"id": "sum", "question": "Summarise " + "very " * 20, "depends_on": ["eu-prices"]},
        ),
        1,
    )
    g.finish("eu-prices", result="10 EUR\nper unit")
    outline = g.outline()
    assert "- [done] eu-prices (search): Prices" in outline and "  result: 10 EUR\n  per unit" in outline
    assert "- [pending] sum (search) (after eu-prices)" in outline
    mermaid = g.to_mermaid()
    assert mermaid.startswith("flowchart TD")
    assert "t_eu_prices[\"eu-prices<br/>Prices 'now' in &lt;EU&gt;?\"]:::done" in mermaid
    assert "t_eu_prices --> t_sum" in mermaid and '..."]:::pending' in mermaid
    data = g.to_dict()["tasks"]
    assert data[1]["depends_on"] == ["eu-prices"] and data[0]["status"] == "done"
    assert '"id": "sum"' in g.to_json()
    assert TaskGraph().outline() == "No tasks yet."


def test_planner_output_is_validated():
    assert PlanStep.model_validate({"tasks": [{"id": "a", "question": "Why?", "extra": 1}], "done": False})
    with pytest.raises(ValidationError, match="String should match pattern"):
        TaskSpec(id="Not A Slug", question="Question")
    with pytest.raises(ValidationError, match="at least 3 characters"):
        TaskSpec(id="a", question="?")


class Query(BaseModel):
    q: str


def search_toolset():
    tool = Tool("search", "Search", Query, lambda ctx, args: ToolResult(status="success"))
    return Toolset("web", "Web search", (tool,), always_on=True)


def make_agent(**overrides):
    options = {
        "id": "research",
        "name": "Research",
        "description": "Researches topics",
        "toolsets": (search_toolset(),),
        "context": lambda ctx: SystemMessage(content="You research markets."),
        "workers": (Worker("search", "Finds facts", ("web",)), Worker("analyst", "Compares findings")),
    }
    return ResearchAgent(**{**options, **overrides})


def test_research_agents_validate_their_workers_and_register_like_any_agent():
    agent = make_agent()
    assert agent.worker(None).id == "search" and agent.worker("analyst").toolsets == ()
    assert agent.limits == GraphLimits()
    with pytest.raises(KeyError, match="poet"):
        agent.worker("poet")
    registry = Registry()
    registry.register(agent)
    assert registry.list()[0]["tools"] == ["search"]
    with pytest.raises(ValueError, match="at least one worker"):
        make_agent(workers=())
    with pytest.raises(ValueError, match="Duplicate worker ids"):
        make_agent(workers=(Worker("a", "x"), Worker("a", "y")))
    with pytest.raises(ValueError, match="lowercase slugs: Bad Id"):
        make_agent(workers=(Worker("Bad Id", "x"),))
    with pytest.raises(ValueError, match="unknown toolsets: mail"):
        make_agent(workers=(Worker("a", "x", ("mail",)),))


def test_graph_limits_are_validated():
    with pytest.raises(ValueError, match="max_parallel must be at least 1"):
        GraphLimits(max_parallel=0)
    with pytest.raises(ValueError, match="result_chars must be at least 200"):
        GraphLimits(result_chars=10)


def test_planner_replies_are_read_with_or_without_surrounding_prose():
    from tenet_harness.dynamic.executor import parse_plan

    assert parse_plan('{"tasks": [], "done": true}')[0].done
    fenced = 'Here is the plan:\n```json\n{"tasks": [{"id": "a", "question": "Why?"}]}\n```'
    assert [t.id for t in parse_plan(fenced)[0].tasks] == ["a"]
    with pytest.raises(ValueError, match="no JSON object"):
        parse_plan("I would research prices first.")
    with pytest.raises(ValueError, match="not text"):
        parse_plan([{"type": "text", "text": "{}"}])
    tasks = [{"id": "BAD ID", "question": "Why?"}, {"id": "ok", "question": "Fine?"}, "junk"]
    step, invalid = parse_plan(json.dumps({"tasks": tasks, "retry": ["x"]}))
    assert [t.id for t in step.tasks] == ["ok"] and step.retry == ["x"]
    assert [(r.task_id, r.reason.split(":")[0]) for r in invalid] == [
        ("BAD ID", "invalid task"),
        ("#3", "invalid task"),
    ]
    assert "id: String should match pattern" in invalid[0].reason
    with pytest.raises(ValueError, match="not a JSON object"):
        parse_plan("[1, 2]")
    with pytest.raises(ValueError, match="'tasks' must be a list"):
        parse_plan('{"tasks": "a"}')
    with pytest.raises(ValidationError):
        parse_plan('{"tasks": [], "done": "maybe"}')


def test_scripted_provider_tells_roles_apart_and_records_calls():
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

    from tenet_harness.testing import ScriptedProvider, prompt_role

    provider = ScriptedProvider(lambda call: ValueError("boom") if call.text == "fail" else f"{call.role}")
    model = provider.chat().bind_tools([{"name": "search"}])
    worker = [SystemMessage(content="x", id="tenet-worker:eu"), HumanMessage(content="go")]
    assert model.invoke(worker).content == "worker:eu"
    assert provider.calls[0].tools == ("search",) and not provider.calls[0].structured
    assert (
        provider.chat(structured=True).invoke([SystemMessage(content="p", id="tenet-planner")]).content
        == "planner"
    )
    with pytest.raises(ValueError, match="boom"):
        provider.chat().invoke([HumanMessage(content="fail")])
    assert provider.roles() == ["worker:eu", "planner", "agent"]
    assert (
        prompt_role([SystemMessage(content="s", id="tenet-synthesis")]) == "synthesis"
        and prompt_role([]) == "agent"
    )
    turn = [HumanMessage(content="q"), AIMessage(content=""), ToolMessage(content="r1", tool_call_id="1")]
    provider.chat().invoke(turn)
    assert provider.calls[-1].tool_results == ["r1"] and provider.calls[-1].text == "r1"


def test_failed_tasks_can_be_retried_a_limited_number_of_times():
    g = graph(max_retries=1)
    g.apply(step({"id": "a", "question": "Question A"}, {"id": "b", "question": "Question B"}), 1)
    g.finish("a", error="timeout")
    retried, refused = g.retry(["a", "a", "b", "zzz"])
    assert (
        [n.id for n in retried] == ["a"] and g.tasks["a"].status == "pending" and g.tasks["a"].attempts == 2
    )
    assert [(r.task_id, r.reason) for r in refused] == [
        ("b", "cannot retry: the task is pending"),
        ("zzz", "cannot retry: unknown task"),
    ]
    g.finish("a", error="timeout again")
    assert g.retry(["a"])[1][0].reason == "cannot retry: retried 1 time(s)"
    assert g.tasks["a"].to_dict()["attempts"] == 2
    with pytest.raises(ValueError, match="max_retries must not be negative"):
        GraphLimits(max_retries=-1)
    with pytest.raises(ValueError, match="task_max_tokens must be at least 1"):
        GraphLimits(task_max_tokens=0)
