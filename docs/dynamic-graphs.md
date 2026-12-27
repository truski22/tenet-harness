# Dynamic task graphs: architecture

A `ResearchAgent` investigates a request by building its own graph of tasks at run time. This document explains
how a research run is put together, what keeps it bounded and safe, how it survives failures, and how it is
evaluated. Usage is in the README ("Dynamic task graphs"). The code is in `src/tenet_harness/dynamic/`.

## The shape of a run

A static agent loops: model, tools, model. A research run is a small LangGraph `StateGraph` whose *topology* is
fixed, but whose *work* is decided by a model:

```text
            ┌───────────────── Send × N (≤ max_parallel) ─────────────────┐
  start ──► plan ──route──► work(task a) ─┐                                │
              ▲            work(task b) ─┼──► plan ──route──► … ──► synthesize ──► end
              └────────────────────────────┘
```

- **`plan`** applies the results of the wave that just finished. When no task is ready, it asks the planner for
  the next `PlanStep`: new tasks, failed tasks to retry, or `done`.
- **`route`** sends every ready task, up to `max_parallel`, to its own `work` node with LangGraph's `Send`. When
  nothing is ready and planning is over, it goes to `synthesize`.
- **`work`** runs one task: a worker loop with its own prompt, tools and step limit.
- **`synthesize`** writes the answer from every result, citing tasks as `[task-id]`. Only its tokens stream to
  clients.

So the LangGraph graph has four nodes, while the *task graph*, the thing the planner builds, can have any shape
the limits allow. Keeping the two apart is the central design choice. LangGraph gives parallel fan-out and
cancellation points. `TaskGraph` (plain Python, no LangGraph) holds every rule about what the planner may do.
Because of that split, the rules are unit-tested without a model and the executor stays small.

## Components

| Module | Responsibility |
| --- | --- |
| `dynamic/spec.py` | `ResearchAgent`, `Worker`, `GraphLimits`: declared up front, validated at construction |
| `dynamic/plan.py` | `TaskSpec` / `PlanStep` (the planner's output schema), `TaskNode`, `TaskGraph` and its acceptance rules, export to JSON / Mermaid / outline |
| `dynamic/executor.py` | `ResearchRun`: the LangGraph graph above, prompts, the worker loop, restore after a crash |
| `dynamic/replay.py` | `graph_from_events`: rebuilds a `TaskGraph` from stored events |
| `runtime/executor.py` | Dispatches research agents to `ResearchRun` and shares the run machinery: policy, approvals, budget, retries, tracing |
| `evaluation/research.py` | Rule-based checks of a finished graph and its reply |

## Bounding a model-designed graph

The planner is a model, so its output is untrusted input. Every `PlanStep` goes through `TaskGraph.apply`, which
accepts each task or refuses it with a reason:

- **It is a DAG by construction.** A task may depend only on tasks that already exist or come earlier in the
  same step, so a cycle cannot be expressed. No cycle detection is needed.
- **Size and shape are capped:**
  - `max_tasks` in total;
  - `max_new_per_round`;
  - `max_depth`, where depth is 1 + the deepest dependency;
  - `max_rounds` of planning;
  - `max_parallel` workers at once;
  - `worker_max_steps` model turns per task;
  - `task_max_tokens` per task.
- **It does no busywork.** Duplicate ids, repeated questions, unknown workers and unknown dependencies are refused.
  Planning ends when the planner says `done`, when a round adds nothing new, or when the rounds run out.
- **Budget is visible.** Every planning prompt states the tasks, run tokens and time left, so the planner can
  scale its ambition to what remains. If it does not, the wrap-up threshold stops it.
- **Refusals are feedback.** Refused tasks, with their reasons, are shown to the planner in its next round, so a
  model can correct itself instead of failing the run.

On top of the graph rules, every worker runs under the same governance as any agent: the `Policy`, approvals, the
loop guard, redaction, the audit log, the run deadline, the run and daily token budgets and the model concurrency
gate. A worker only sees the toolsets its `Worker` declares.

## A model per role

The roles do not need the same model. Planning (decomposing a question, judging whether results suffice) and
synthesis (writing a cited answer) benefit from a strong model. Most worker tasks (search, extract, summarise)
do not. Each role resolves its provider through `ResearchAgent.provider_for(role, default)`:
`planner_provider`, `synthesis_provider`, `Worker.provider`, or the runtime's provider.

Everything that protects a run stays shared across providers:

- the token budgets, metered on every call whichever provider served it;
- the model gate;
- the retry policy;
- cancellation and the deadline.

Capabilities are checked when the agent is built: a worker with toolsets must have a provider that declares tool
calling. Tokens are attributed to each task (`graph_task.tokens`, `TaskNode.tokens`, and the `task_tokens`
research metric). Comparing "everything on the strong model" with "cheap workers" is therefore a suite run, not
a guess.

## Failure model

Failures are sorted by blast radius:

| Failure | Effect |
| --- | --- |
| Planner reply that does not parse | one repair attempt; then `PLAN_INVALID` if nothing was planned yet, otherwise answer from the results so far |
| One malformed task in a plan | that task is refused; the rest of the plan stands |
| Tool or model error inside a worker, steps or task tokens exhausted | that task is `failed`; dependents and synthesis are told why; the planner may `retry` it (≤ `max_retries`) or plan around it |
| Run close to its token budget or deadline (`wrap_up_at`, default 80%) | planning stops, unstarted tasks are marked failed, and the synthesis answers from what was found |
| Cancel, run deadline, run budget, `MODEL_UNAVAILABLE` | the whole run stops, because every task shares them |
| Process crash or shutdown | the run is `interrupted` (or stays `awaiting_approval`) and can be resumed |

Transient model errors are retried with backoff by the shared `RetryPolicy` before they become any of the above.

## Durability: events are the checkpoint

A research run does not keep a LangGraph checkpoint of its inner graph. Its durable state is the event log the
runtime already persists:

- `graph_plan`, once per round: tasks added (with worker, dependencies and depth), retried and refused, the note,
  and `done`.
- `graph_task`, per task transition: `running`, then `done` with the result or `failed` with the reason. It is
  emitted as soon as a task ends, not when its wave does.

`graph_from_events` folds these into a `TaskGraph`. The same function serves three purposes:

1. **Surfaces.** `runtime.graph(run_id)`, `tenet graph`, `GET /v1/runs/{id}/graph` and the `/ui/graph` page
   show a live or finished run from any process. The page re-reads the graph whenever a `graph_*` event
   arrives on the run's SSE stream.
2. **Recovery.** `ResearchRun.restore(events)` rebuilds the graph, the rounds and the last refusals, then
   continues planning. Finished tasks are never redone.
3. **Evaluation.** `observation_from_events` attaches the graph to the `Observation` that suites score.

A task that was `running` when the process died needs a decision, because its worker may have acted. If every
tool its worker can reach is `Effect.READ`, the task runs again. Otherwise it is marked failed ("the outcome of
its actions is unknown") and the planner decides whether to plan around it. A write is never repeated blindly.
This rule also covers an approval decided after a restart: the run resumes from its events, and the
interrupted writer task is not replayed.

Using events rather than a second checkpointer keeps one source of truth, and that source is already replicated
to every surface. The cost is that a worker's in-progress conversation is lost on a crash. That is acceptable
because tasks are small by design: `worker_max_steps` defaults to 6.

## Deep research (nested graphs)

Some tasks are too broad for a handful of tool calls. A `deep` worker can call `research_deeper(question)`,
which runs a whole research graph for that sub-question inside the task:

- The nested graph plans, fans out and synthesises like the outer one. Its answer goes back to the worker as a
  tool result, together with the sources of the nested tasks it cites, and is never streamed to the client.
- Depth is bounded by `max_nesting`; below the last level the tool is not offered.
- Size is bounded by `nested_limits`: at most 4 tasks, 2 rounds, 2 in parallel, and no carried tasks.
- Every level draws on the same token budget, deadline and model gate.
- A nested graph whose planner fails only fails the tool call: the worker answers without it. Cancellation,
  budget and deadline still stop the whole run.
- A deep worker can reach every toolset through its sub-graph. When any of them writes, its interrupted tasks
  are not re-run during recovery.

Nested `graph_plan` and `graph_task` events carry the path of the task that owns the sub-graph, and their tool
events carry the full path (`overview/norway`). `graph_from_events(events, task="overview")` rebuilds that
sub-graph, and the outer task is marked `subgraph`.

## Answer check

The synthesis may claim more than the tasks found. `check_answer` adds a deterministic critic after the first
draft, the same kind of rules the evaluation uses, applied at run time:

- uncited claims;
- citations of unfinished tasks;
- figures absent from every result and from the request;
- questions left open by failed tasks.

Gaps are fed to the planner as feedback, and the synthesize node routes back to plan for one more round. It
does this once, and only while rounds and budget remain, so a run cannot loop. The check is recorded as a
`graph_check` event, so a restored run does not check twice and clients can show what was found.

## Plan review

A plan is the cheapest point at which a person can steer research: before any tokens or tool calls are spent on
the wrong questions. `review_plan` turns the first plan into an approval request through the same
`ApprovalBroker` that guards risky tool calls, so there is one queue, one API and one audit trail:

- `ApprovalBroker.review()` is the non-tool form of `request()`, and it returns the decision with its note.
- A rejection is feedback, not failure. The rejected tasks are marked failed with the note, and the planner sees
  it next round.
- The review's call id is non-empty, so startup recovery treats it as resumable. A decision made while the run
  is suspended is applied with `settle_review()` after the graph has been rebuilt from events. An approval
  already recorded in the events is never asked again.

## Follow-ups: a conversation of graphs

Research is iterative: the second question usually builds on the first. A follow-up run looks up the previous
research run of the thread (its user message carries the run id) and rebuilds that run's graph from its
events. It then carries the last `carry_over` finished tasks into the new graph as round 0:

- the tasks are finished and independent, keeping their results and sources;
- their old dependencies are dropped, because their results are self-contained now;
- they do not count against `max_tasks`, so carrying knowledge never starves new work;
- they are recorded as a round-0 `graph_plan` plus `graph_task` events, so replay, recovery, the UI and
  evaluation see them like any other task. A resumed run restores them from its own events and does not carry
  them again.

## Reuse across runs

Follow-ups reuse work inside a conversation; `reuse_hours` reuses it between conversations. Before a task runs,
`dynamic/cache.py` digests everything its worker would be given (agent, worker, system prompt, toolsets, question
and dependency results) and looks for a result stored under that key within the time allowed. Sharing results
between runs is only sound if the work would have come out the same, so the rules err towards doing it again:

- workers that can write are never skipped: their point is the side effect;
- a result that met a tool error, a failed nested task, a failed dependency or a nested graph cut short by the budget
  is not kept, so one bad run does not spread;
- a result that needed a person's approval is not kept: the approval was for that run;
- a reused result is not stored again, so its age counts from when the work was really done.

The key does not include the model, so changing the provider keeps old results until they expire. Tool policies are
not checked again for a reused result either: after tightening one, delete the affected conversations or turn reuse
off until the entries expire. When evaluating, leave reuse off unless it is what you are measuring: repeated runs
would otherwise not be independent.

## Provenance

Citations of tasks (`[task-id]`) say *which part of the investigation* a claim comes from. Sources say *where
the facts come from*. Tools attach them to their results (`ToolResult.sources`), and the worker collects them
from its own `tool_result` events, so tools need no research-specific code. They travel with the task's
`graph_task` event. With `list_sources`, the harness, not the model, appends them to the answer for the tasks
the answer cites. A listed source therefore always came out of a tool call in this run. The model can omit a
source, but it cannot invent one.

## Reading the web

`dynamic/web.py` gives workers a guarded, dependency-free way to read pages: `fetch_page`, plus `search_web`
over a pluggable `SearchBackend`. No search provider is bundled: each needs an account and a key, and the
backend protocol is one method. Because the URL is chosen by a model that reads untrusted text, fetching is
treated as an SSRF surface:

- schemes are restricted, and a host allowlist is optional;
- every redirect hop is resolved and refused if it points to a non-public address;
- bodies, characters, redirects and time are capped, and only text content types are read.

The results carry their sources, so they feed provenance directly.

## Concurrency

Workers run on LangGraph's thread pool. Shared state is either confined to the executor thread (the `TaskGraph`,
which is mutated only in `plan`) or protected by a lock (`UsageMeter`, `EventEmitter`, the scripted test
provider). Parallelism is bounded twice: by `route` (`max_parallel` sends per wave) and by the runtime's model
gate (`model_concurrency`). LangGraph's own `max_concurrency` is deliberately not used, because a value of 1
deadlocks the fan-out.

Each worker gets a copy of the run context (`dataclasses.replace`) whose emitter tags events with `task` and
whose spans nest under `research_task {id}`. Interleaved tool events from parallel workers can therefore always
be told apart.

## Evaluation

Research runs are scored like everything else in tenet: by rules over what happened, never by an LLM judge.
`expect.research` checks:

- **coverage** (`covers`): did a finished task investigate each required sub-question;
- **shape** (`min_tasks`, `max_tasks`, `max_rounds`): the size of the investigation;
- **reliability** (`no_failed`);
- **attribution** (`cites`): citations name finished tasks only, and with `all` every finished task is cited;
- **grounding** (`grounded`): every number in the answer appears in a task result;
- **provenance** (`sourced`): every cited task rests on sources, its own or those of its dependencies.

Reports add mean tasks and rounds, coverage, the share of finished tasks cited and the runs with failed tasks, so
two planners (or two models behind the same planner) can be compared on the same suite with confidence intervals.

## Testing

`ScriptedProvider` answers by role: `planner`, `worker:<task-id>`, `synthesis`. Tests of parallel, dynamic runs
are therefore deterministic whatever order the calls arrive in. Recovery tests crash a run mid-wave by copying
its SQLite database while workers are blocked inside tools, then resume the copy in a fresh runtime.

## Known limits and next steps

- Tasks are independent units. Sharing scratch memory between workers is not supported: results flow only along
  dependencies and through the planner.
- `max_parallel` is per run. A global cap on workers across runs is the model gate's job today.
