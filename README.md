# tenet-harness

A small, model-agnostic runtime for building LLM agents that behave predictably: bounded runs,
explicit tool contracts, per-turn tool routing, durable event logs and a deterministic evaluation
toolkit. Python, built on LangGraph.

> **Status: 0.1, extracted from a working application.** [second-brain](https://github.com/truski22/second-brain)
> is the reference consumer. The public API may still change between minor versions. See the
> [roadmap](#roadmap) for what is built and what is not.

## What it does today

| Concern | What the harness provides |
| --- | --- |
| Tool contracts | `Tool`, `Toolset`, `Effect` (read / write / destructive), validated pydantic inputs, `ToolResult` with explicit status |
| Bounded runs | Tool-call budget, per-run deadline, per-run cooperative cancellation, no automatic replay of side-effecting tools, retries with backoff for transient model failures |
| Concurrency | `max_concurrent_runs` (one active run per conversation) and a shared `ModelGate` that limits simultaneous model calls; `Runtime.exclusive()` for safe model switches |
| Context control | Per-turn toolset routing (keyword and embedding routers), history trimming to a token budget, `use_toolset` meta-tool for on-demand tools |
| Governance | Policy-as-code (YAML, first match wins, external writes need approval by default), human approval checkpoints, loop and failure detection, per-run and per-day token budgets, append-only audit log with secret redaction. See [docs/governance.md](docs/governance.md) |
| Untrusted data | Toolsets marked `external` wrap results as `untrusted_data`, and their write or destructive tools need human approval under the baseline policy |
| Durability | `RunStore` protocol (SQLite, PostgreSQL and in-memory implementations), replayable events by sequence number, LangGraph checkpoints, idempotent run IDs, interrupted-run recovery |
| Operations | `tenet` CLI (run, replay, evaluate) and an optional token-protected HTTP API for submitting runs, streaming their events (SSE) and deciding approvals |
| Evaluation | Rule-based scoring (no LLM judge), pass@1 with Wilson intervals, pass^k reliability, critical-failure gate, baseline comparison, cross-provider reports |
| Testing | `tenet_harness.testing.FakeProvider` for deterministic, offline agent tests |
| Localisation | Runtime texts are injected through `Messages`; error codes are stable |

## Quickstart

```bash
uv sync --extra integrations
uv run python examples/echo_agent.py       # scripted model, no Ollama needed
uv run python examples/approval_agent.py   # an external write paused for human approval
uv run python examples/cross_provider_eval.py  # one suite, two providers, compared side by side
uv run tenet run examples/echo_agent.py:app "Say hello"   # the same agent through the CLI
uv run pytest -q
```

A complete agent is a few lines (see [`examples/echo_agent.py`](examples/echo_agent.py)):

```python
echo = Tool("echo", "Return the supplied text.", EchoInput,
            lambda context, args: ToolResult(status="success", data=args.text), Effect.READ)
agent = AgentDefinition(
    id="echo", name="Echo", description="Example agent.",
    toolsets=(Toolset("echo", "Echo text back.", (echo,), always_on=True),),
    context=lambda context: SystemMessage(content="Use only your registered tools."),
)
```

## Providers

| Adapter | Install | Notes |
| --- | --- | --- |
| `OllamaProvider(model, url, timeout, context_window, embedding_model)` | included | Local inference; also provides `embed()` for the embedding router |
| `OpenAICompatibleProvider(model, base_url=None, api_key=None, ...)` | `pip install tenet-harness[openai]` | OpenAI and any server speaking its chat API (vLLM, LM Studio, OpenRouter...). Structured calls use JSON mode; set `json_mode=False` for servers without it |
| `AnthropicProvider(model, api_key=None, max_tokens=4096, ...)` | `pip install tenet-harness[anthropic]` | Claude models. No JSON mode: structured calls ask for JSON and strip code fences |

Keys fall back to `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`. Each adapter publishes `Capabilities`
(`tool_calling`, `streaming`, `json_mode`, `reports_usage`, `context_window`). The runtime uses the declared
`context_window` unless you pass one to `Runtime`, and refuses to bind tools to a model that declares no tool
calling. Embedding routing needs a provider with `embed()` (Ollama today); keyword routing works with any.
A custom provider needs only `chat(structured=False)` and may expose a `capabilities` attribute. `chat()` returns
the tool-calling `BaseChatModel`; `chat(structured=True)` returns a `StructuredModel` (anything with
`invoke(messages) -> AIMessage` whose reply is one JSON object), which adapters without a JSON mode satisfy with a wrapper.

### Retries and timeouts

Model calls that fail for a transient reason (HTTP 408/409/425/429/5xx and 529, timeouts, dropped connections,
and the SDKs' `RateLimitError`, `APITimeoutError` and similar) are retried by the runtime, whatever the provider.
Bad requests, authentication errors and bugs fail at once.

```python
from tenet_harness import RetryPolicy, Runtime

runtime = Runtime(registry, provider, store, retry=RetryPolicy(max_attempts=4, initial_delay=1, max_delay=30))
runtime = Runtime(registry, provider, store, retry=None)   # no retries
```

- **Backoff:** waits double from `initial_delay` up to `max_delay`, minus up to `jitter` (25 %) at random, and
  are never shorter than a server's `Retry-After`. The default is 3 attempts.
- **Bounded by the run:** a retry whose wait would end after the run deadline (`run_timeout`) is not attempted.
  The run fails with `MODEL_UNAVAILABLE` and the `Messages.model_unavailable` text instead of hanging.
- **Visible:** each retry emits a `model_retry` event (attempt, delay, error type; never the error message,
  which may echo the prompt) and sets `tenet.model.retries` on the `chat` span. Text streamed by a failed attempt
  is followed by `reset`, so clients show only the attempt that succeeded.
- **Fair:** the model slot is released while waiting, and cancelling a run interrupts its wait.
- **Timeouts:** each request is bounded by its provider's `timeout` (120 s for OpenAI-compatible and Anthropic,
  required for Ollama). A timed-out request counts as a transient failure.
- **SDK retries:** the OpenAI and Anthropic SDKs also retry on their own (`max_retries=2`). Pass `max_retries=0`
  to their adapters to leave retrying to the runtime alone.
- **Testing:** `FakeProvider` accepts exceptions in its script, so `FakeProvider([RateLimited(), AIMessage("Hi")])`
  fails once and then answers.

Toolset fields: `summary` (shown by `use_toolset`), `keywords` / `examples` (routing),
`instructions` (appended to the prompt only when active), `max_result_chars` (results are truncated),
`available` (unconfigured toolsets are never bound) and `external`. Raise `ToolError` for expected
failures; unexpected exceptions become a generic error result and never leak details to the model.

## Dynamic task graphs (research agents)

A `ResearchAgent` does not follow a fixed loop: on every run a planner model builds a graph of tasks to research
the request, workers carry the tasks out, the planner looks at what was found and may add tasks, and a final step
writes the answer. The graph's shape depends on the question and on the findings; `GraphLimits` bound it.

```python
from tenet_harness.dynamic import GraphLimits, ResearchAgent, Worker

agent = ResearchAgent(
    "research", "Research", "Market research", toolsets=(web_search,),
    context=lambda ctx: SystemMessage(content="You research B2B software markets."),
    workers=(
        Worker("search", "Finds facts on the web", toolsets=("web",)),
        Worker("analyst", "Compares and reasons over findings"),     # no tools: works from the results it depends on
    ),
    limits=GraphLimits(max_tasks=12, max_depth=3, max_rounds=4, max_parallel=4),
)
```

Each planning round returns a `PlanStep` (tasks with `id`, `question`, `depends_on`, `worker`). `TaskGraph.apply`
accepts what fits and rejects the rest with a reason the planner reads next round. The graph is a DAG by construction,
because a task may only depend on tasks that already exist or come earlier in the same step. Unknown workers,
duplicate ids, repeated questions and anything past the task, depth or per-round limits are refused.
`TaskGraph.to_mermaid()` and `to_json()` export the graph.

Register it like any agent and submit runs as usual: the CLI, the HTTP API and SSE streaming work unchanged.

**A model per role.** Planning and synthesis need a strong model; most tasks do not. `ResearchAgent(...,
planner_provider=..., synthesis_provider=...)` and `Worker(..., provider=...)` give a role its own provider, and
a role without one uses the runtime's. A worker with toolsets needs a provider that can call tools; this is
checked when the agent is built. Every role shares the run's budget, model gate and retry policy. Each task's
tokens are reported in `graph_task.tokens` and `TaskNode.tokens`, and evaluation reports average them, so the
cost of a cheap-worker setup can be measured.

```text
plan ──► work (task a) ──┐          a ─┐
     ──► work (task b) ──┼─► plan ──►   ├─► c ──► plan ... ──► synthesize
     ──► ...             ┘          b ─┘
```

- **Planning.** The planner is called when no task is ready: at the start, and after each wave of work has
  finished. It sees the request, the previous answer in the conversation, every task with its status and result,
  and the tasks refused last round with the reason. A plan that does not parse is shown back to the planner once.
  If it still fails, the run fails with `PLAN_INVALID` before any work starts, or is answered from the results
  already found. Planning stops when the planner says `done`, when a round adds nothing, or after `max_rounds`.
- **Working.** Ready tasks fan out with LangGraph's `Send`, up to `max_parallel` at a time. Each worker gets the
  task, the results of the tasks it depends on and its own toolsets. It calls tools for at most
  `worker_max_steps` model turns under the same `Policy`, approvals, loop guard, redaction and audit log as any
  run. Its tool events carry `task` so clients can tell parallel workers apart.
- **Failure handling.** A task that fails (a tool or model error, or no answer within its steps) is marked
  `failed`, and its dependents and the synthesis are told why; the rest of the run continues. A cancel, the run
  deadline, the run token budget and `MODEL_UNAVAILABLE` stop the whole run, because every task shares them, as it
  shares the model gate and the retry policy.
- **Synthesis.** The final step writes the answer from the results, citing tasks as `[task-id]`. Its tokens stream
  as `token` events, and the question and answer are added to the conversation so that follow-ups see them.
- **Events.** `graph_plan` is emitted per round: tasks added with their depth and worker, tasks refused with the
  reason, and whether planning is done. `graph_task` is emitted per task: `running`, then `done` with the result
  in `text`, or `failed`, both with the attempt's `tokens`. Spans `research_plan`, `research_task {id}` and `research_synthesis` nest the model and
  tool spans of each step.

**When things go wrong.**

- **Bad plans.** A malformed task is refused on its own, with the validation error as the reason. The valid tasks in
  the same reply still run, and the planner sees the refusal in its next round. A reply with no readable plan gets
  one repair attempt.
- **Failed tasks.** A failed task (an exception, `worker_max_steps` used up, or more than
  `GraphLimits(task_max_tokens=...)` tokens) fails alone. The planner can list it in `"retry"` (at most
  `max_retries` times, `graph_plan.data.retried`) or replace it with a task asked differently.
- **Crashes, stops and restarts.** Finished tasks are recorded as soon as they end. After a crash or a stop:
  - `runtime.resume_research(run_id)` (`POST /v1/runs/{id}/resume`) continues an `interrupted` research run from
    its events. Finished work is kept.
  - A task that was running runs again if its worker only reads. Otherwise it is marked failed, because its actions
    may already have happened, and the planner decides what to do.
  - A worker suspended on an approval continues the same way once the approval is decided, even in a new process.

**Deep research.**

- A `Worker(..., deep=True)` gets a `research_deeper` tool. It hands a sub-question to a nested research graph
  with its own plan, tasks and synthesis.
- Its answer and the sources it cites come back as the tool result.
- The nesting is bounded:
  - `GraphLimits(max_nesting=1)` sets how many levels a graph may go down;
  - a nested graph runs with at most 4 tasks, 2 rounds and 2 tasks in parallel;
  - every level shares the run's token budget and deadline.
- Nested events carry the task path (`overview`, then `overview/norway` for that sub-graph's tasks).
- To see a nested graph:
  - `runtime.graph(run_id, task="overview")`;
  - `tenet graph RUN --task overview`;
  - `GET /v1/runs/{id}/graph?task=overview`;
  - the "nested graph →" link in `/ui/graph`.

**Answer check.**

- With `ResearchAgent(check_answer=True)`, a rule-based critic (`dynamic/check.py`, no model) reads the first
  draft against the task results. It looks for:
  - no citations, or citations of tasks that did not finish;
  - figures that appear in no task result or in the request;
  - failed tasks, whose questions are still open.
- On gaps, if rounds remain, the planner gets them as feedback for one more round and the answer is written
  again. Streaming clients get a `reset`.
- The verdict is a `graph_check` event: `◇ answer check: 1 gap(s), another round`.

**Plan review.** With `ResearchAgent(review_plan=True)` nothing is worked on until a person approves the plan:

- The first plan becomes an approval request named `review_plan`, with effect `review` and the planned tasks as
  `args`. It appears in `GET /v1/approvals` and is decided with `POST /v1/approvals/{id}/approve|reject`.
- A rejection marks the tasks failed with the reviewer's note (`Rejected in review: …`) and sends the planner
  back with that note. Its next plan is reviewed again.
- Once a plan is approved, later rounds run without asking.
- Reviews survive restarts like tool approvals: a review decided after a restart resumes the run from its events
  without asking again.

**Follow-ups.**

- A new question in the same conversation starts from the previous research run's graph. Its last
  `GraphLimits.carry_over` finished tasks (default 8) join the new graph as finished tasks of round 0, with
  their results and sources (`graph_plan` round 0, "Carried over from the previous run").
- The planner builds on them with `depends_on` instead of redoing them, and repeating one of their questions is
  refused. The synthesis can cite them too.
- Carried tasks do not count against `max_tasks`. `carry_over=0` starts every turn afresh.

**Reuse across runs.** With `ResearchAgent(reuse_hours=24)` a task takes the result of an identical task that any
run of the agent finished in the last 24 hours, instead of doing the work again:

- Identical means the same worker, instructions, context, toolsets, dependency results and question (ignoring case
  and spacing). Change any of them and the work is done.
- Never reused: tasks of workers that can write, tasks where a tool failed or a person had to approve a call, and
  tasks with a failed dependency.
- It is visible: `✓ spain (reused from run r1)`, `graph_task.reused` and `TaskNode.reused` (run, time, tokens saved), a
  chip in `/ui/graph`, and the `reused` and `saved_tokens` metrics in evaluation reports.
- Results cross conversations and users. Turn it on only if every user of the agent may see what the others' tasks
  found, or put the user in the agent's `context`. Off by default.
- Entries live in the `RunStore`, expire after `reuse_hours`, and go away with the conversation that produced them.

**Sources.** A tool can say where its data comes from: `ToolResult(..., sources=[Source(ref=url, title=...)])`.
A research run keeps the sources each task's tools cited, at most 20 per task:

- in `graph_task.sources`, `TaskNode.sources`, the outline the synthesis reads and `tenet graph --format json`;
- with `ResearchAgent(list_sources=True)`, the answer ends with a `Sources:` list of the cited tasks' sources,
  written by the harness rather than by the model, so no source is invented;
- the `sourced` evaluation rule requires every cited task to be backed by sources: its own, or those of the tasks
  it depends on.

Results without sources serialise exactly as before.

**Researching the web.** `web_toolset()` gives workers `fetch_page`: the page's title and visible text, with
the page as a source. With a `search=` backend, which is anything with `search(query, limit) -> [SearchHit]`, it
also gives `search_web`. The toolset is `external`, so page text reaches the model as untrusted data. The URL
comes from a model that reads untrusted pages, so fetching is guarded:

- `http` and `https` only, and only the hosts in `allow=["*.gov", "example.org"]` when given;
- no private, loopback, link-local or reserved addresses, checked on every redirect hop (`allow_private=True`
  for intranets);
- limits on redirects, bytes, characters and time (`PageFetcher(...)`), and text content types only.

It uses only the standard library.

```python
from tenet_harness.dynamic import ResearchAgent, Worker, web_toolset

web = web_toolset(search=my_search_client, allow=["*.europa.eu", "*.iea.org"])
agent = ResearchAgent("research", "Research", "Energy policy", (web,), context=...,
                      workers=(Worker("reader", "Searches and reads sources", ("web",)), Worker("analyst", "Compares")),
                      list_sources=True)
```

**Budgets.**

- The planner sees what is left with the graph: tasks, run tokens (with a run budget) and time.
- Once a run has used `GraphLimits.wrap_up_at` of its token budget or of its time (default 80%), it wraps up.
  Planning stops, tasks not yet started are marked failed ("Not started: …"), the last `graph_plan` says why
  (`Wrapping up: …`), and the synthesis answers from what was found. The run completes instead of failing at the
  hard limit, which stays enforced.

**Seeing the graph.** The events are the record, so the graph can be rebuilt at any time, while the run is going or
long after, in any process:

- `runtime.graph(run_id)` or `graph_from_events(events)` return a `TaskGraph` with every task's status, result,
  depth and round, plus the planning rounds with their notes and refusals.
- `tenet graph <run_id> --format mermaid|json|outline` prints it, and `GET /v1/runs/{id}/graph` serves it.
- `tenet serve` also serves a web console (`/` redirects to it):
  - `/ui` says what the harness does, with an animated example of a research graph.
  - Once given the API token, `/ui` lists the server's agents and recent runs and starts new research runs.
  - `/ui/graph#<run_id>` follows a run live:
    - the task graph by depth, with dependency edges and a detail panel per task (result, sources, error);
    - the planning rounds and an activity feed;
    - progress and token counters;
    - plan review (approve or reject with a note);
    - the answer as it streams, with clickable citations.

    `#<run_id>/<task>` opens a deep task's nested graph.
  - The pages, stylesheet and scripts are static and hold no data. The browser keeps the token for the session
    and sends it as a header, never in the URL.
  - The CSP allows no inline scripts or styles, and model text is only ever inserted as text.
- `tenet run` shows the graph growing: `◆ plan round 1: +spain, +norway, +compare (after spain, norway)`, then
  `▶`, `✓` and `✗` per task, and worker tool calls as `[spain] → kb_search`.

[`examples/research_agent.py`](examples/research_agent.py) runs offline. A disputed finding makes its planner add
a second round.

**Evaluating research runs.** Add an `expect.research` block to a suite case. The checks are rules over the graph
the run built and its reply, with no LLM judge:

- `covers`: regexes for the sub-questions a finished task must investigate.
- `min_tasks`, `max_tasks`, `max_rounds`, `no_failed`.
- `cites: true|all`: citations name finished tasks, and with `all` every finished task is cited.
- `grounded`: every number in the reply appears in a task result.
- `sourced`: every cited task is backed by sources.

Reports add the research coverage, the share of finished tasks cited, mean tasks and rounds, and the runs with
failed tasks. [`examples/research_suite.yaml`](examples/research_suite.yaml):
`tenet eval examples/research_suite.yaml --app examples/research_agent.py:app`.

How it works inside, and why it is built this way: [docs/dynamic-graphs.md](docs/dynamic-graphs.md).

For tests, `tenet_harness.testing.ScriptedProvider(responder)` answers each call from a function of
`call.role`, which is `planner`, `synthesis` or `worker:<task-id>` (`agent` for ordinary runs), and of the
prompt. Tests of parallel workers are deterministic that way, whatever order the calls arrive in.

## Storage

Runs, events, approvals, the audit log and the memory queue live in a `RunStore`. `Store(path)` (SQLite) is the
default and also provides the LangGraph checkpointer; `InMemoryStore` (in `tenet_harness.testing`) is for tests.
For a server, `pip install tenet-harness[postgres]` adds a PostgreSQL store with the same contract:

```python
from tenet_harness.storage.postgres import PostgresStore

store = PostgresStore("postgresql://tenet:...@db:5432/tenet", schema="tenet")   # pooled connections
runtime = Runtime(registry, provider, store, checkpointer=store.checkpointer())  # checkpoints in the same schema
```

It returns the same records as the SQLite store and keeps its guarantees across connections and processes: event
sequence numbers come from a per-run advisory lock (no gaps, no duplicates), an approval is decided by one
conditional `UPDATE` (exactly once), and memory jobs are claimed with `SKIP LOCKED`. `schema=` separates
installations sharing a database. On open it recovers from a crash like the SQLite store (runs left `running` become
`interrupted`, resumable approvals survive); pass `recover=False` when another process may be using the same schema.
The database must be UTF-8.

All three stores pass one contract suite, `tests/integration/test_store_contract.py`. It covers records and their
shapes, event sequencing under concurrent writers, paging, exactly-once approval decisions, thread deletion and the
memory queue, with SQLite as the reference. A new `RunStore` implementation should be added to its `STORES` fixture;
`scripts/check.sh` and CI run the Postgres case against a real server.

## Run events

Every run writes an ordered, replayable event log. Each event type has its own frozen pydantic model in
`tenet_harness.events`; stores validate every event against it **before** writing, so a malformed event fails at
the emitter and never reaches a reader. `Runtime.events(run_id, after=sequence)` returns the typed events:

```python
from tenet_harness.events import DoneEvent, ToolResultEvent

for event in runtime.events(run_id):
    match event:
        case ToolResultEvent(name=name, status=status):
            print(f"{name}: {status}")
        case DoneEvent(status=status, data=usage):
            print(status, usage.output_tokens if usage else 0)
```

Types: `start`, `resumed`, `suspended`, `reset`, `token`, `tool_start`, `tool_result`, `reply`, `memory_queued`,
`memory_saved`, `memory_failed`, `warning`, `error`, `loop_detected`, `budget_exceeded`, `model_retry`, `graph_plan`,
`graph_task`, `approval_required`,
`approval_resolved` and `done` (always last). `parse_event` is strict. `load_event` / `load_events` read events
written by older versions: unknown fields are dropped, and anything that still does not fit comes back as an
`UnknownEvent` with the raw payload instead of raising. `store.events()` keeps returning plain dictionaries, and
`event_json_schema()` exports the union as JSON Schema for clients in other languages.

## Command line

`tenet` (also `python -m tenet_harness`) runs agents, replays runs and evaluates suites. It finds your agents through
an *app*: a `CliApp(registry, provider, agent_id, label=..., runtime_options={...})`, or a function returning one,
named as `module:attribute` or `path/to/file.py:attribute`.

```bash
tenet run app.py:app "Close OPS-42" --db tenet.sqlite     # streams tool calls and the reply
tenet run app.py:app "..." --approvals reject --json       # never prompt; events as JSON lines
tenet events r-1a2b3c --db tenet.sqlite --after 10         # replay a stored run
tenet graph r-1a2b3c --db tenet.sqlite --format mermaid     # the task graph of a research run (json, outline)
tenet eval suite.yaml --app ollama.py:app --app claude.py:app --repeat 5 --markdown report.md
tenet serve app.py:app --db tenet.sqlite                   # HTTP API, see below
tenet mcp app.py:app                                       # the agent's tools for MCP clients (stdio)
```

`run` prompts before any tool the policy sends for approval (`--approvals ask|approve|reject`) and exits `0`
(completed), `1` (failed) or `3` (cancelled, timed out or suspended). `eval` reads a YAML list of cases (`id`, `text` or
`turns`, `expect`, `category`, `critical`), prints the single-provider report or the cross-provider matrix, and exits
`1` when any provider fails a critical case, so it can gate a CI job. Usage errors exit `2`.

## MCP tools

`pip install tenet-harness[mcp]` lets an agent use the tools of any
[Model Context Protocol](https://modelcontextprotocol.io) server. Each server tool becomes a `Tool` in a `Toolset`:

```python
from tenet_harness.mcp import McpClient

with McpClient.stdio("uvx", ["mcp-server-time"], name="time") as time_server:   # or McpClient.http(url)
    clock = time_server.toolset("time", "Current time and timezone conversion.", trust_annotations=True)
    registry.register(AgentDefinition("assistant", "Assistant", "...", (clock,), context))
    runtime = Runtime(registry, provider, store)
    ...
```

- The client keeps one session open on a background thread, so the synchronous runtime can call it from any run.
  Every call is bounded by the client's `timeout` and by the run's own deadline; cancellation is checked first.
- Arguments are validated against the server's JSON schema (top-level types, required keys, `additionalProperties`)
  before the call, and the model is shown that schema unchanged.
- Results map to `ToolResult`: `structuredContent` becomes `data`, text becomes `message`, images and resources are
  described in the message, and `isError` results become tool errors.
- `include=[...]` / `exclude=[...]` pick tools by their server name (an unknown name in `include` fails at start-up),
  `prefix=` avoids collisions, and names are sanitised to what models accept.
- Each tool's effect comes from, in order: `effects={"name": Effect...}`, then `effect=` for every tool, then the
  tool's MCP annotations: no annotations is `WRITE`, `readOnlyHint` is `READ`, otherwise `destructiveHint` (true
  unless the server says false) gives `DESTRUCTIVE` or `WRITE`. Annotations are the server's claims, so by default
  they can only make an effect stricter: `readOnlyHint` is honoured only with `trust_annotations=True`.
- MCP toolsets are `external` by default: results reach the model as `untrusted_data`, and under the baseline policy
  every non-read tool waits for a person. Pass `external=False` only for a server you trust like your own code.
- `memory_transport(server)` runs a `FastMCP` server in-process, for tests and embedded servers.

### Offering your tools to MCP clients

The other direction: `toolset_server(toolsets, policy=..., approver=...)` returns an MCP server, so Claude Desktop, an
IDE or another agent can call your tools. `tenet mcp app.py:app` serves an app's agent over stdio, for example in a
desktop client's configuration:

```json
{"mcpServers": {"tickets": {"command": "tenet", "args": ["mcp", "/path/to/app.py:app"]}}}
```

Calls get the same governance as inside a run: the tool's pydantic schema validates the arguments, the policy (the
app's `runtime_options["policy"]`, else the baseline) allows, denies or asks for approval, and results are bounded to
the toolset's `max_result_chars`. Failures, refusals and invalid arguments come back as MCP tool errors; unexpected
exceptions never leak their message. A call that needs approval runs only if an `approver(ApprovalQuery) -> bool`
says yes (it sees redacted arguments); without one it is refused, because an MCP client cannot be assumed to show the
request to a person. Tools carry truthful annotations (`readOnlyHint`, `destructiveHint`, `openWorldHint` for
external toolsets), and toolsets whose `available()` is false are not offered.

## HTTP API

`pip install tenet-harness[server]` adds a small HTTP API: submit runs, follow them live as Server-Sent Events, and
let approvers act from a web page, a chat bot or a script instead of the terminal. Serve it next to your agents
(`create_app(runtime, token=..., agent_id=...)` returns an ASGI app for any server) or with the CLI:

```bash
export TENET_API_TOKEN=$(openssl rand -hex 24)
tenet serve app.py:app --db tenet.sqlite --host 127.0.0.1 --port 8080
H="Authorization: Bearer $TENET_API_TOKEN"

curl -H "$H" -d '{"text": "Close OPS-42"}' localhost:8080/v1/runs            # 202 {"id": "r-...", ...}
curl -N -H "$H" localhost:8080/v1/runs/r-1a2b3c/events                      # live events until the run ends
curl -H "$H" localhost:8080/v1/approvals?status=pending
curl -H "$H" -d '{"actor": "alice", "note": "checked"}' localhost:8080/v1/approvals/<id>/approve   # or /reject
```

| Route | Returns |
| --- | --- |
| `GET /healthz` (no token) | `{"status": "ok", "active_runs": n}` |
| `POST /v1/runs` | `202` and the run record plus `events_url`; body `{"text", "agent_id"?, "thread_id"?, "run_id"?}`. Missing ids are generated, `agent_id` defaults to the app's agent. Resubmitting the same run id and text is idempotent (`200`) |
| `GET /v1/runs?limit=` | `{"runs": [...]}`: summaries of the latest runs (id, agent, thread, question, status, times), newest first; `limit` 1-200, default 50 |
| `GET /v1/agents` | `{"agents": [...]}`: id, name, description, tools, toolsets, `kind` (`research` or `chat`), `default`, and the workers of research agents |
| `GET /v1/runs/{id}` | the run record: status, token usage |
| `GET /v1/runs/{id}/events?after=` | `text/event-stream`: one frame per event (`id:` is the sequence number, `event:` the type, `data:` the JSON event), until the run is no longer active |
| `POST /v1/runs/{id}/resume` | `202` and the run: continues an `interrupted` research run from its events. `409 NOT_RESUMABLE` otherwise |
| `POST /v1/runs/{id}/cancel` | `{"run_id", "cancelling"}`; `202` when an active run was asked to stop |
| `GET /ui` · `GET /ui/graph#<run_id>` | public static pages (`/` redirects to `/ui`): the console and the live view of a research run; they ask for the token |
| `GET /v1/runs/{id}/graph?format=` | the task graph of a research run, rebuilt from its events: `{"run_id", "tasks", "rounds", "mermaid"}`, or Mermaid text with `format=mermaid`. `404 NOT_A_RESEARCH_RUN` for other runs |
| `GET /v1/approvals?status=&run_id=` | `{"approvals": [...]}`, oldest first, arguments already redacted |
| `GET /v1/approvals/{id}` | one request |
| `POST /v1/approvals/{id}/approve` · `/reject` | the decided request; body `{"actor", "note"}`, both optional |

The event stream replays from `after` (or the `Last-Event-ID` header a browser `EventSource` sends when it
reconnects), so a client never misses or repeats an event. While a run waits it sends a `: keep-alive` comment
every 15 seconds so proxies keep the connection open. A client that disconnects does not stop the run; cancel it
explicitly.

Every route but `/healthz` needs `Authorization: Bearer <token>` (compared in constant time; at least 16
characters). Without a token the server refuses to start unless you pass `--insecure-no-auth`
(`allow_unauthenticated=True`), meant for local development only. Errors are `{"error": {"code", "message"}}`:
`401 UNAUTHORIZED`; `404 RUN_NOT_FOUND`, `UNKNOWN_AGENT`, `APPROVAL_NOT_FOUND`; `409 IDEMPOTENCY_CONFLICT`,
`OTHER_AGENT`, `APPROVAL_PENDING`, `APPROVAL_NOT_PENDING`; `410 APPROVAL_STALE` (older than `approval_ttl` after a
restart); `429 BUSY` (capacity or conversation in use) and `DAILY_BUDGET_EXCEEDED`; `400`/`413`/`422` for bad
input. A decision resumes a waiting run, or a run suspended by a restart, exactly like `Runtime.resolve_approval`.
Bind to localhost or put the server behind TLS.

## Tracing and metrics

Pass a `tracer` to the runtime to see every run as a trace and to get metrics. `pip install tenet-harness[otel]` adds the
OpenTelemetry adapter (it needs only the OpenTelemetry API; configure the SDK and exporter as usual):

```python
from tenet_harness.otel import OpenTelemetryTracer

runtime = Runtime(registry, provider, store, tracer=OpenTelemetryTracer())   # global provider, or tracer_provider=
```

Each run is one trace: an `invoke_agent <agent>` span with a `chat <model>` child per model call and an
`execute_tool <tool>` child per tool call, nested explicitly even when the graph moves work across threads.

| Span | Attributes |
| --- | --- |
| `invoke_agent` | `tenet.run.id`, `tenet.thread.id`, `gen_ai.agent.id`, `tenet.run.resumed`, `tenet.run.status` (`completed`, `failed`, `cancelled`, `suspended`), `tenet.run.stop_reason`, `gen_ai.usage.input_tokens` / `output_tokens`, `tenet.model.calls` |
| `chat` | `gen_ai.operation.name`, `gen_ai.request.model`, `gen_ai.usage.input_tokens` / `output_tokens`, `gen_ai.response.finish_reasons`, `tenet.model.tool_calls`, `tenet.model.retries` |
| `execute_tool` | `gen_ai.tool.name`, `gen_ai.tool.call.id`, `tenet.toolset.id`, `tenet.toolset.external`, `tenet.tool.effect`, `tenet.policy.decision` (`allow`, `deny`, `require_approval`, `not_permitted`, `loop_blocked`), `tenet.policy.rule_id`, `tenet.approval.status`, `tenet.tool.status`, `tenet.tool.resumed` |

Names follow the OpenTelemetry GenAI semantic conventions where they exist. Spans never carry prompts, replies, tool
arguments or exception messages (only exception types), so traces are safe to ship to a shared backend. Failed
runs and failed or refused tool calls get an error status; a run suspended for approval or cancelled does not. Any
other backend can implement the two-method `Tracer` / `Span` protocols in `tenet_harness.telemetry`; the default
`NoopTracer` records nothing.

`OpenTelemetryTracer` also records metrics (on the global meter provider, or `meter_provider=`; turn them off with
`record_metrics=False`). They are taken from the spans as they end, so metrics and traces always agree:

| Metric | Type, unit | Attributes |
| --- | --- | --- |
| `gen_ai.client.token.usage` | histogram, `{token}` | `gen_ai.token.type` (`input` / `output`), `gen_ai.operation.name`, `gen_ai.request.model` |
| `gen_ai.client.operation.duration` | histogram, `s` | `gen_ai.operation.name`, `gen_ai.request.model`, `error.type` |
| `tenet.runs` / `tenet.run.duration` | counter, `{run}` / histogram, `s` | `gen_ai.agent.id`, `tenet.run.status`, `tenet.run.resumed` |
| `tenet.tool.calls` | counter, `{call}` | `gen_ai.tool.name`, `tenet.toolset.id`, `tenet.tool.effect`, `tenet.tool.status`, `tenet.policy.decision`, `tenet.approval.status`, `tenet.toolset.external` |
| `tenet.tool.duration` | histogram, `s` | `gen_ai.tool.name`, `tenet.toolset.id`, `tenet.tool.effect`, `tenet.tool.status` |

Attributes are low-cardinality only (never run, thread or call ids, never content), so the metrics are safe for any
backend. Run and tool durations include time spent waiting for a person to approve. A tool call interrupted by a
shutdown is counted with status `interrupted`.

## Evaluating across providers

Write the suite once as `EvalCase`s, give `run_suite` a function that drives your agent through one case and
returns an `Observation` (`observation_from_events(runtime.events(run_id), seconds=...)` fills in status, reply,
tool results and evidence), and run it once per provider. `compare_providers` puts the reports side by side:

```python
reports = {name: run_suite(CASES, make_runner(provider), label=name) for name, provider in providers.items()}
print(render_provider_matrix(compare_providers(reports)))
```

The matrix shows every metric per provider (best in bold), a ranking by pass@1 with 95% intervals, the cases where
providers disagree and a critical-failure gate per provider. It refuses to call a gap meaningful when the intervals
overlap ("statistically tied"), and warns when the reports come from different datasets (`dataset_fingerprint`).
A run that raises is scored as a failure instead of aborting the suite. See
[`examples/cross_provider_eval.py`](examples/cross_provider_eval.py).

## Package layout

```
tenet_harness/
  tools.py  agents.py  runs.py  events.py  errors.py  messages.py   # contracts: tools, agents, requests, typed run events
  policy.py  redaction.py                                # policy-as-code, secret masking
  runtime/      engine (Runtime facade) · executor (one run) · binding (toolset selection) · tool_executor
                approvals · loops · budget · governance · graph (agent loop) · gate (model concurrency)
                events · history · memory (background worker)
  providers/    Provider protocol · Capabilities · Ollama, OpenAI-compatible and Anthropic adapters
  routing/      Router protocol · keyword, embedding and combined routers
  dynamic/      research agents: spec (workers, limits) · plan (task graph, acceptance rules) · executor · replay
  storage/      RunStore protocol · SQLite implementation · PostgreSQL (optional `postgres` extra)
  evaluation/   scoring · research (graph checks) · stats · report · suite (runner) · matrix (cross-provider)
  integrations/ Integration protocol, secrets
  telemetry.py  Tracer / Span protocols, NoopTracer · otel.py: OpenTelemetry traces and metrics (optional `otel` extra)
  testing.py    FakeProvider, InMemoryStore
  cli.py        the `tenet` command: run · events · graph · eval · serve · mcp
  server.py     HTTP API: runs, SSE event streams, approvals (optional `server` extra)
  mcp/          client (an MCP server's tools as a Toolset) · server (toolsets for MCP clients); `mcp` extra
```

Security model and its limits: [docs/threat-model.md](docs/threat-model.md).

## Design decisions

- **Deterministic evaluation, no LLM judge.** Rules check observable behaviour (tools called,
  arguments, resulting state, grounding of numbers). Cheaper, reproducible, and it fails loudly.
- **Tool allow-lists are code-level boundaries, not a sandbox.** Do not load untrusted third-party tools.
- **Run events expose actions and status, not hidden reasoning.**
- **Concurrency is opt-in.** Defaults (1 run, 1 model call) match a single-user local app. Runs are
  threads inside one process; scaling out needs a shared store and checkpointer (see roadmap).

## Roadmap

Done and still open, in order:

1. ~~Split `Runtime._run`; per-run cancellation and concurrent runs; storage protocol~~ (done in 0.1)
2. ~~Policy-as-code, human approval, loop detection, token budgets, audit log~~ (done in 0.1)
3. ~~Provider adapters (Anthropic, OpenAI-compatible), provider capabilities, cross-provider eval report~~ (done)
4. ~~Typed run events, `mypy --strict`~~ (done)
5. ~~Durable approvals that survive a restart; HTTP API with approval endpoints and SSE run streaming~~ (done)
6. ~~MCP client (tools as a `Toolset`, effects from annotations, external by default) and MCP server~~ (done)
7. ~~OpenTelemetry traces and metrics~~ (done)
8. ~~Postgres store~~ (done); container image, Helm chart

## License

MIT
