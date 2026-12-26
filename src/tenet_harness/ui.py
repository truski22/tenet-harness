"""A live view of a research run's task graph, served by ``tenet serve`` at ``/ui/graph#<run_id>``.

The page and its script are static and public: they hold no data. The browser asks for the API token, keeps it
in ``sessionStorage``, reads ``GET /v1/runs/{id}/graph`` and follows ``GET /v1/runs/{id}/events`` (with the
token in the ``Authorization`` header, never in the URL), re-reading the graph whenever it changes. Task text
comes from models and tools, so the script only ever sets ``textContent``; the CSP forbids inline scripts.
"""

GRAPH_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Research graph</title>
<style>
  :root { color-scheme: light dark; --line: #8884; --done: #2e7d32; --failed: #c62828; --running: #1565c0;
          --pending: #757575; font-family: system-ui, sans-serif; }
  body { margin: 0; padding: 1.5rem; max-width: 80rem; }
  header { display: flex; gap: 1rem; align-items: baseline; flex-wrap: wrap; }
  h1 { font-size: 1.25rem; margin: 0; }
  #status { color: var(--pending); }
  form { display: flex; gap: .5rem; margin: 1rem 0; }
  form[hidden] { display: none; }
  input { flex: 1; padding: .4rem; font: inherit; }
  #columns { display: grid; grid-auto-flow: column; grid-auto-columns: minmax(14rem, 1fr); gap: 1rem;
             overflow-x: auto; margin-top: 1rem; }
  .column h2 { font-size: .8rem; text-transform: uppercase; letter-spacing: .05em; color: var(--pending); }
  .task { border: 1px solid var(--line); border-left: 4px solid var(--pending); border-radius: 6px;
          padding: .6rem .7rem; margin-bottom: .75rem; }
  .task.done { border-left-color: var(--done); }
  .task.failed { border-left-color: var(--failed); }
  .task.running { border-left-color: var(--running); }
  .task .id { font-weight: 600; }
  .task .meta, .task .after { font-size: .8rem; color: var(--pending); }
  .task details { font-size: .85rem; margin-top: .4rem; white-space: pre-wrap; }
  .task .error { color: var(--failed); font-size: .85rem; }
  #rounds { font-size: .9rem; } #rounds li { margin: .2rem 0; }
  #answer { white-space: pre-wrap; border-top: 1px solid var(--line); padding-top: 1rem; }
</style>
</head>
<body>
<header><h1>Research graph <span id="run"></span></h1><span id="status">connecting…</span></header>
<form id="login" hidden>
  <input id="token" type="password" placeholder="API token" autocomplete="off" required>
  <button>Open</button>
</form>
<div id="columns"></div>
<h2>Planning rounds</h2>
<ol id="rounds"></ol>
<div id="answer"></div>
<script src="/ui/graph.js"></script>
</body>
</html>
"""

GRAPH_SCRIPT = r"""
"use strict";
const [runId, ...taskPath] = location.hash.slice(1).split("/").map(decodeURIComponent);
const task = taskPath.join("/");
const graphPath = () =>
  "/v1/runs/" + encodeURIComponent(runId) + "/graph" + (task ? "?task=" + encodeURIComponent(task) : "");
window.addEventListener("hashchange", () => location.reload());
const $ = (id) => document.getElementById(id);
let token = sessionStorage.getItem("tenet-token") || "";
let refreshing = null;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;  // text only: task text is untrusted
  return node;
}

function status(text) { $("status").textContent = text; }

async function api(path) {
  const response = await fetch(path, { headers: { Authorization: "Bearer " + token } });
  if (response.status === 401) { askToken("The token was refused."); throw new Error("unauthorized"); }
  if (!response.ok) throw new Error((await response.json()).error?.message || response.statusText);
  return response;
}

function render(graph) {
  const columns = $("columns");
  columns.replaceChildren();
  const byDepth = new Map();
  for (const task of graph.tasks) {
    if (!byDepth.has(task.depth)) byDepth.set(task.depth, []);
    byDepth.get(task.depth).push(task);
  }
  for (const depth of [...byDepth.keys()].sort((a, b) => a - b)) {
    const column = el("section", "column");
    column.append(el("h2", "", depth === 1 ? "Independent" : "Depth " + depth));
    for (const task of byDepth.get(depth)) {
      const card = el("article", "task " + task.status);
      card.append(el("div", "id", task.id), el("div", "", task.question));
      const parts = [task.status, task.worker, "round " + task.round];
      if (task.tokens) parts.push(task.tokens + " tokens");
      if (task.attempts > 1) parts.push("attempt " + task.attempts);
      const meta = parts.join(" · ");
      card.append(el("div", "meta", meta));
      if (task.depends_on.length) card.append(el("div", "after", "after " + task.depends_on.join(", ")));
      if (task.error) card.append(el("div", "error", task.error));
      if (task.subgraph) {
        const link = el("a", "meta", "nested graph →");
        link.href = "#" + [runId, ...taskPath, task.id].map(encodeURIComponent).join("/");
        card.append(link);
      }
      if (task.result) {
        const details = el("details");
        details.append(el("summary", "", "result"), document.createTextNode(task.result));
        for (const source of task.sources || []) details.append(el("div", "meta", "source: " + source.ref));
        card.append(details);
      }
      column.append(card);
    }
    columns.append(column);
  }
  $("rounds").replaceChildren(...graph.rounds.map((round) => {
    const added = round.added.length ? "+" + round.added.join(", +") : "no new tasks";
    const refused = round.rejected.length ? " · refused " + round.rejected.map((r) => r.id).join(", ") : "";
    const note = round.note ? " — " + round.note : "";
    return el("li", "", added + refused + note + (round.done ? " (done)" : ""));
  }));
}

async function refresh() {
  try {
    render(await (await api(graphPath())).json());
  } catch (error) {
    if (error.message !== "unauthorized") status(error.message);
  }
}

function scheduleRefresh() {
  clearTimeout(refreshing);
  refreshing = setTimeout(refresh, 150);
}

async function follow() {
  const response = await api("/v1/runs/" + encodeURIComponent(runId) + "/events");
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  status("live");
  for (;;) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += value;
    let end;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const frame = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      const type = (frame.match(/^event: (.*)$/m) || [])[1];
      const data = () => JSON.parse((frame.match(/^data: (.*)$/m) || [])[1]);
      if (type === "graph_plan" || type === "graph_task") scheduleRefresh();
      if (type === "reply") $("answer").textContent = data().text;
      if (type === "done") status(data().status);
    }
  }
}

async function start() {
  $("run").textContent = task ? runId + " > " + task.replaceAll("/", " > ") : runId;
  const run = await (await api("/v1/runs/" + encodeURIComponent(runId))).json();
  if (run.reply) $("answer").textContent = run.reply;
  status(run.status);
  await refresh();
  if (!["completed", "failed", "cancelled", "interrupted"].includes(run.status)) await follow();
  await refresh();
}

function askToken(message) {
  status(message || "enter the API token");
  $("login").hidden = false;
}

$("login").addEventListener("submit", (event) => {
  event.preventDefault();
  token = $("token").value;
  sessionStorage.setItem("tenet-token", token);
  $("login").hidden = true;
  start().catch((error) => status(error.message));
});

if (!runId) status("add the run id to the address: /ui/graph#<run_id>");
else if (!token) askToken();
else start().catch((error) => status(error.message));
"""

CONTENT_SECURITY_POLICY = (
    "default-src 'none'; script-src 'self'; style-src 'unsafe-inline'; connect-src 'self'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'"
)
