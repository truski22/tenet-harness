# Development plan

One item per day, each delivered as a pull request merged into `main` with a green pipeline
(see [AGENTS.md](AGENTS.md)). Tick an item in the same pull request that delivers it.

- [x] Day 0 — CI gates for multi-agent development: split pipeline, coverage threshold, format check,
      conventions checker, build and minimal-install checks, secret scan, PR template, dependabot
- [x] Day 1 — Typed run events: a closed set of pydantic event models in `runtime/events.py`
- [x] Day 2 — Runtime and stores emit and persist typed events; old stored events still load
- [x] Day 3 — `mypy --strict` on contracts: `tools`, `agents`, `runs`, `policy`, `errors`, `messages`
- [x] Day 4 — `mypy --strict` on `runtime/`, `providers/`, `storage/`; strict mode enforced in CI
      (went further: the whole package, so `strict = true` is global)
- [x] Day 5 — Wider ruff rule set (isort, bugbear, pyupgrade, simplify) and the fixes it requires
- [x] Day 6 — Cross-provider evaluation report: one suite against several providers, side by side
- [x] Day 7 — `tenet` CLI: `run`, `eval`, `events <run_id>`
- [x] Day 8 — HTTP server (optional extra): approval endpoints — list, approve, reject
- [x] Day 9 — HTTP server: submit runs and stream run events (SSE)
- [x] Day 10 — MCP client: load an MCP server's tools as a `Toolset`
- [x] Day 11 — MCP client: effect mapping, external marking, tests against an in-process fake server
- [x] Day 12 — MCP server: expose a `Toolset` as an MCP server
- [x] Day 13 — OpenTelemetry traces for runs, model calls and tool calls (optional extra)
- [x] Day 14 — OpenTelemetry metrics: tokens, latency, tool outcomes
- [x] Day 15 — Postgres `RunStore` (optional extra)
- [x] Day 16 — Store contract suite runs on in-memory, SQLite and Postgres; Postgres service in CI
- [x] Day 17 — Provider retries with backoff for transient errors, and timeouts
- [ ] **Priority (requested by the owner): dynamic task graphs for research.** These items come before Day 18;
      take them in order.
  - [x] D1 — Graph model: `ResearchAgent`, `Worker`, `GraphLimits`, planner output (`PlanStep`, `TaskSpec`),
        `TaskGraph` acceptance rules (acyclic by construction, limits, duplicates), outline, JSON and Mermaid export
  - [x] D2 — Dynamic executor: plan → parallel fan-out (LangGraph `Send`) → re-plan → synthesis, workers with
        tools under policy, approvals and budgets, `graph_*` events, deterministic scripted provider for tests
  - [x] D3 — Surfaces: graph rebuilt from events, `tenet graph <run_id>` (Mermaid/JSON), `GET /v1/runs/{id}/graph`,
        task spans in traces, runnable `examples/research_agent.py`
  - [x] D4 — Robustness: planner output repair, failed tasks retried or replaced by the planner, per-task token
        budget, crash recovery from the graph checkpoint
  - [x] D5 — Evaluation of research runs (sub-question coverage, grounding in task results) and an architecture
        doc for dynamic graphs
  - [x] D6 — Per-role models: planner, synthesis and each worker may use their own provider (strong planner,
        cheap workers), validated against capabilities; tokens reported per task in events, graph and evals
  - [x] D7 — Budget-aware planning: the planner sees what is left (tasks, rounds, tokens, time) and a run close to
        its token budget or deadline stops planning and answers from what it has instead of failing
  - [x] D8 — Provenance: tools return `sources`, tasks keep them, answers list the cited tasks' sources
        (harness-written), `sourced` evaluation rule
  - [x] D9 — Web research toolset: `fetch_page` and pluggable `search_web` with sources, host allowlist, SSRF
        guards on every redirect hop, size and time limits, standard library only
  - [x] D10 — Live graph page: a page that renders a research run's task graph and follows it over SSE
  - [x] D11 — Follow-ups: a new question in the same conversation starts from the previous research run's
        finished tasks (carried over as round 0, not counted against limits)
  - [x] D12 — Plan review: optionally pause after the first plan so a person approves, edits or rejects tasks
        before any work starts (through the approvals API)
  - [x] D13 — Answer check: before replying, a rule-based critic compares the draft with the task results
        (uncited claims, numbers not in any result, open questions) and may run one more planning round
        to fill the gaps
  - [x] D14 — Deep research: a worker can hand a sub-question to a nested graph (bounded depth and budget),
        shown as a sub-graph in events, CLI, API and the live page
  - [ ] D15 — Task cache: identical questions answered by a finished task in the last N hours are reused
        across runs (opt-in, per agent), with the reuse visible in events and evaluation
- [ ] Day 18 — Dockerfile and docker-compose example (server + Postgres), image build in CI
- [ ] Day 19 — Helm chart, linted in CI
- [ ] Day 20 — Architecture doc, CHANGELOG, README roadmap update, release 0.2.0
