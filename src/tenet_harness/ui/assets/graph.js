"use strict";
// The graph view: /ui/graph#<run_id> for a run, /ui/graph#<run_id>/<task>[/<task>…] for the nested graph of a deep
// task. Reads GET /v1/runs/{id}/graph and follows GET /v1/runs/{id}/events with the token in a header (never in
// the URL); task text comes from models and tools, so it is only set with textContent.

const [runId, ...taskPath] = location.hash.slice(1).split("/").filter(Boolean).map(decodeURIComponent);
const task = taskPath.join("/");
const graphPath = () =>
  "/v1/runs/" + encodeURIComponent(runId) + "/graph" + (task ? "?task=" + encodeURIComponent(task) : "");
const hashFor = (path) => "#" + [runId, ...path].map(encodeURIComponent).join("/");
window.addEventListener("hashchange", () => location.reload());

const cards = new Map();
let graph = { tasks: [], rounds: [] };
let selected = null;
let refreshing = null;
let streaming = false;
let pendingReview = null;

// --- header ------------------------------------------------------------------------------------------------------

function crumbs() {
  const nav = $("crumbs");
  const home = el("a", "", "Console");
  home.href = "/ui#console";
  const parts = [home, el("span", "", "›")];
  const top = el("a", "mono", runId);
  top.href = hashFor([]);
  parts.push(top);
  taskPath.forEach((name, index) => {
    const link = el("a", "mono", name);
    link.href = hashFor(taskPath.slice(0, index + 1));
    parts.push(el("span", "", "›"), link);
  });
  nav.replaceChildren(...parts);
}

let runStatus = "accepted";

function setStatus(status) {
  runStatus = status;
  $("status").replaceChildren(badge(status));
  $("progress").classList.toggle("live", !FINISHED.includes(status));
}

function stats() {
  const tasks = graph.tasks.filter((t) => t.round > 0);
  const done = tasks.filter((t) => t.status === "done").length;
  const failed = tasks.filter((t) => t.status === "failed").length;
  const tokens = graph.tasks.reduce((sum, t) => sum + (t.tokens || 0), 0);
  $("s-tasks").textContent = tasks.length;
  $("s-done").textContent = done;
  $("s-failed").textContent = failed;
  $("s-rounds").textContent = graph.rounds.filter((r) => r.round > 0).length;
  $("s-tokens").textContent = tokens.toLocaleString();
  $("progress").firstElementChild.style.width = tasks.length ? (100 * (done + failed)) / tasks.length + "%" : "0";
}

// --- the graph ---------------------------------------------------------------------------------------------------

function cardFor(item) {
  let card = cards.get(item.id);
  if (!card) {
    card = el("article", "task");
    card.isNew = true;
    card.tabIndex = 0;
    card.dataset.id = item.id;
    card.addEventListener("click", () => openTask(item.id));
    card.addEventListener("keydown", (event) => { if (event.key === "Enter") openTask(item.id); });
    cards.set(item.id, card);
  }
  card.className = "task " + item.status + (selected === item.id ? " selected" : "") + (card.isNew ? " enter" : "");
  card.isNew = false;
  const top = el("div", "top");
  top.append(el("span", "id", item.id), badge(item.status));
  const meta = el("div", "meta");
  meta.append(el("span", "chip", item.worker));
  if (item.round === 0) meta.append(el("span", "chip", "carried over"));
  if (item.reused) meta.append(el("span", "chip", "reused"));
  if (item.tokens) meta.append(el("span", "chip", item.tokens.toLocaleString() + " tok"));
  if (item.sources?.length) meta.append(el("span", "chip", plural(item.sources.length, "source")));
  if (item.attempts > 1) meta.append(el("span", "chip", "attempt " + item.attempts));
  const parts = [top, el("div", "question", item.question), meta];
  if (item.subgraph) {
    const link = el("a", "nested", "Open nested graph →");
    link.href = hashFor([...taskPath, item.id]);
    link.addEventListener("click", (event) => event.stopPropagation());
    parts.push(link);
  }
  card.replaceChildren(...parts);
  return card;
}

function render() {
  const byDepth = new Map();
  for (const item of graph.tasks) {
    if (!byDepth.has(item.depth)) byDepth.set(item.depth, []);
    byDepth.get(item.depth).push(item);
  }
  const columns = [...byDepth.keys()].sort((a, b) => a - b).map((depth) => {
    const column = el("section", "column");
    column.append(el("h4", "", depth === 1 ? "Starting points" : "Step " + depth + " · builds on earlier tasks"));
    column.append(...byDepth.get(depth).map(cardFor));
    return column;
  });
  $("columns").replaceChildren(...columns);
  $("no-tasks").hidden = graph.tasks.length > 0;
  requestAnimationFrame(drawEdges);
  renderRounds();
  stats();
  if (selected) openTask(selected, false);
}

function drawEdges() {
  const svg = $("edges"), canvas = $("canvas");
  const box = canvas.getBoundingClientRect();
  svg.setAttribute("width", canvas.scrollWidth);
  svg.setAttribute("height", canvas.scrollHeight);
  const ns = "http://www.w3.org/2000/svg";
  const paths = [];
  for (const item of graph.tasks) {
    const target = cards.get(item.id);
    for (const dep of item.depends_on) {
      const source = cards.get(dep);
      if (!source || !target) continue;
      const a = source.getBoundingClientRect(), b = target.getBoundingClientRect();
      const x1 = a.right - box.left + canvas.scrollLeft, y1 = a.top + a.height / 2 - box.top + canvas.scrollTop;
      const x2 = b.left - box.left + canvas.scrollLeft, y2 = b.top + b.height / 2 - box.top + canvas.scrollTop;
      const bend = Math.max(24, (x2 - x1) / 2);
      const path = document.createElementNS(ns, "path");
      path.setAttribute("d", `M${x1} ${y1} C${x1 + bend} ${y1} ${x2 - bend} ${y2} ${x2} ${y2}`);
      const kind = { running: "hot", done: "ok", failed: "bad" }[item.status];
      if (kind) path.setAttribute("class", kind);
      paths.push(path);
    }
  }
  svg.replaceChildren(...paths);
}

const plural = (n, word) => n + " " + word + (n === 1 ? "" : "s");
let shownRounds = 0;

function renderRounds() {
  const items = graph.rounds.map((round, index) => {
    const item = el("li", (round.note.startsWith("Wrapping up") ? "wrap-up" : "") + (index >= shownRounds ? " enter" : ""));
    const title = round.round === 0 ? "Carried over" : "Round " + round.round;
    item.append(el("b", "", title + (round.done ? " · planning done" : "")));
    const added = round.added.length ? "Added " + round.added.join(", ") : "No new tasks";
    item.append(el("div", "", added));
    if (round.rejected.length) {
      item.append(el("div", "hint", "Refused: " + round.rejected.map((r) => r.id + " (" + r.reason + ")").join("; ")));
    }
    if (round.note) item.append(el("div", "hint", round.note));
    return item;
  });
  shownRounds = graph.rounds.length;
  $("rounds").replaceChildren(...(items.length ? items : [el("li", "", "Waiting for the first plan…")]));
}

// --- task details ------------------------------------------------------------------------------------------------

function openTask(id, animate = true) {
  const item = graph.tasks.find((t) => t.id === id);
  if (!item) return;
  selected = id;
  cards.forEach((card, key) => card.classList.toggle("selected", key === id));
  $("d-title").textContent = item.id;
  const rows = [];
  const row = (label, value, className) => {
    if (value === undefined || value === null || value === "") return;
    rows.push(el("dt", "", label));
    const dd = el("dd", className || "");
    if (value instanceof Node) dd.append(value);
    else dd.textContent = value;
    rows.push(dd);
  };
  row("Status", badge(item.status));
  row("Question", item.question);
  row("Why", item.reason);
  row("Worker", item.worker);
  row("Depends on", item.depends_on.join(", "));
  row("Round · depth", item.round + " · " + item.depth);
  row("Tokens", item.tokens ? item.tokens.toLocaleString() : "");
  if (item.reused) {
    const origin = el("a", "mono", item.reused.run_id);
    origin.href = "#" + encodeURIComponent(item.reused.run_id);
    row("Reused from run", origin);
  }
  row("Error", item.error, "error");
  row("Result", item.result);
  if (item.sources?.length) {
    const list = el("div");
    for (const source of item.sources) list.append(el("div", "mono", source.title ? source.ref + " · " + source.title : source.ref));
    row("Sources", list);
  }
  if (item.subgraph) {
    const link = el("a", "", "Open the nested graph →");
    link.href = hashFor([...taskPath, item.id]);
    row("Nested research", link);
  }
  $("d-body").replaceChildren(...rows);
  if (animate) {
    $("drawer").classList.add("open");
    $("scrim").classList.add("open");
    $("drawer").setAttribute("aria-hidden", "false");
  }
}

function closeTask() {
  selected = null;
  cards.forEach((card) => card.classList.remove("selected"));
  $("drawer").classList.remove("open");
  $("scrim").classList.remove("open");
  $("drawer").setAttribute("aria-hidden", "true");
}

// --- live updates ------------------------------------------------------------------------------------------------

async function refresh() {
  try {
    graph = await (await api(graphPath())).json();
    render();
  } catch (error) {
    // Before the first plan the graph does not exist yet; only a finished run without one is not research.
    if (error.code !== "NOT_A_RESEARCH_RUN") toast(error.message);
    else if (FINISHED.includes(runStatus)) $("no-tasks").textContent = "This run is not a research run: it has no task graph.";
  }
}

function scheduleRefresh() {
  clearTimeout(refreshing);
  refreshing = setTimeout(refresh, 120);
}

const mine = (event) => (event.task || "") === task || (event.task || "").startsWith(task ? task + "/" : "");

function feed(icon, text, detail) {
  const list = $("feed");
  const item = el("li");
  const body = el("div", "", text);
  if (detail) body.append(" ", el("code", "", detail));
  item.append(el("span", "", icon), body);
  list.prepend(item);
  while (list.children.length > 80) list.lastElementChild.remove();
}

function onEvent(type, event) {
  if (type.startsWith("graph_") && (event.task || "") === task) scheduleRefresh();
  switch (type) {
    case "graph_plan":
      if ((event.task || "") === task) {
        const added = event.data.added.map((t) => t.id).join(", ");
        feed("◆", "Round " + event.data.round + ": " + (added || "no new tasks"));
      }
      break;
    case "graph_task":
      if (mine(event)) {
        const icon = { running: "▶", done: "✓", failed: "✗" }[event.status] || "·";
        feed(icon, event.name + " " + event.status, event.task || "");
      }
      break;
    case "tool_start":
      if (mine(event)) feed("→", event.name, event.task || "");
      break;
    case "graph_check":
      if ((event.task || "") === task) {
        const gaps = event.data.gaps;
        $("check").replaceChildren(badge(gaps.length ? "waiting" : "done"));
        $("check").firstChild.textContent = gaps.length ? gaps.length + " gap(s) found" : "check passed";
        feed("◇", gaps.length ? "Answer check: " + gaps.join(" ") : "Answer check: no gaps");
      }
      break;
    case "approval_required":
      if (event.data?.effect === "review") showReview(event.data.approval_id);
      break;
    case "approval_resolved":
      hideReview();
      break;
    case "reset":
      if (streaming && !task) answer("", true);
      break;
    case "token":
      if (streaming && !task && !event.task) answer(answerText + event.text, true);
      break;
    case "reply":
      if (!task) answer(event.text, false);
      break;
    case "done":
      setStatus(event.status || "completed");
      checkHealth();
      $("answer").classList.remove("streaming");
      scheduleRefresh();
      break;
  }
}

let answerText = "";

function answer(text, live) {
  const node = $("answer");
  answerText = text;
  node.classList.toggle("placeholder", !text && !live);
  node.classList.toggle("streaming", live);
  if (!text) {
    node.textContent = live ? "" : "No answer was produced.";
    return;
  }
  // Citations like [spain] become links to their task; everything stays text.
  const parts = [];
  let last = 0;
  for (const match of text.matchAll(/\[([a-z0-9][a-z0-9_-]{0,39})\]/g)) {
    parts.push(document.createTextNode(text.slice(last, match.index)));
    const cite = el("span", "cite", match[1]);
    cite.title = "Open task " + match[1];
    cite.addEventListener("click", () => openTask(match[1]));
    parts.push(cite);
    last = match.index + match[0].length;
  }
  parts.push(document.createTextNode(text.slice(last)));
  node.replaceChildren(...parts);
}

// --- plan review -------------------------------------------------------------------------------------------------

function showReview(approvalId) {
  pendingReview = approvalId;
  $("review").hidden = false;
}

function hideReview() {
  pendingReview = null;
  $("review").hidden = true;
}

async function decide(action) {
  if (!pendingReview) return;
  try {
    await api("/v1/approvals/" + encodeURIComponent(pendingReview) + "/" + action, {
      method: "POST",
      body: { actor: "console", note: $("review-note").value },
    });
    hideReview();
    toast(action === "approve" ? "Plan approved: the tasks start now." : "Plan rejected: the planner tries again.");
  } catch (error) {
    toast(error.message);
  }
}

// --- start -------------------------------------------------------------------------------------------------------

async function nestedAnswer() {
  const parent = taskPath.slice(0, -1).join("/");
  const path = "/v1/runs/" + encodeURIComponent(runId) + "/graph" + (parent ? "?task=" + encodeURIComponent(parent) : "");
  const outer = await (await api(path)).json();
  const owner = outer.tasks.find((t) => t.id === taskPath[taskPath.length - 1]);
  $("answer-title").textContent = "What this sub-graph gave back to task " + taskPath[taskPath.length - 1];
  answer(owner?.result || "", false);
}

async function start() {
  $("view").hidden = false;
  crumbs();
  const run = await (await api("/v1/runs/" + encodeURIComponent(runId))).json();
  $("question").textContent = task ? "Nested research for task " + taskPath[taskPath.length - 1] : run.user_text;
  document.title = (task ? task + " · " : "") + run.user_text + " · Tenet Harness";
  setStatus(run.status);
  streaming = !FINISHED.includes(run.status);
  if (task) await nestedAnswer();
  else if (run.reply) answer(run.reply, false);
  await refresh();
  if (!task && run.status !== "completed") {
    const pending = (await (await api("/v1/approvals?status=pending&run_id=" + encodeURIComponent(runId))).json()).approvals;
    const review = pending.find((a) => a.effect === "review");
    if (review) showReview(review.id);
  }
  await followEvents(runId, onEvent);
  await refresh();
  if (task) await nestedAnswer();
}

async function picker() {
  $("picker").hidden = false;
  const runs = (await (await api("/v1/runs?limit=30")).json()).runs;
  $("runs").replaceChildren(...(runs.length ? runs.map((run) => {
    const item = el("li"), link = el("a"), body = el("div");
    link.href = "#" + encodeURIComponent(run.id);
    body.append(el("div", "q", run.user_text), el("div", "sub", run.agent_id + " · " + ago(run.started_at)));
    link.append(badge(run.status), body, el("span", "go", "→"));
    item.append(link);
    return item;
  }) : [el("li", "empty", "No runs yet. Start one from the console.")]));
}

function boot() {
  $("connect").hidden = true;
  const work = runId ? start() : picker();
  work.catch((error) => {
    if (error.status === 401) {
      auth.token = "";
      ask("That token was refused.");
    } else if (error.code === "RUN_NOT_FOUND") {
      $("view").hidden = true;
      toast("No run " + runId + " on this server.");
      picker().catch((problem) => toast(problem.message));
    } else {
      toast(error.message);
    }
  });
}

function ask(message) {
  $("view").hidden = true;
  $("picker").hidden = true;
  $("connect").hidden = false;
  $("connect-error").hidden = !message;
  $("connect-error").textContent = message || "";
}

$("connect-form").addEventListener("submit", (event) => {
  event.preventDefault();
  auth.token = $("token").value.trim();
  boot();
});
$("d-close").addEventListener("click", closeTask);
$("scrim").addEventListener("click", closeTask);
document.addEventListener("keydown", (event) => { if (event.key === "Escape") closeTask(); });
$("approve").addEventListener("click", () => decide("approve"));
$("reject").addEventListener("click", () => decide("reject"));
window.addEventListener("resize", () => requestAnimationFrame(drawEdges));
$("canvas").addEventListener("scroll", () => requestAnimationFrame(drawEdges));

if (auth.token) boot();
else ask();
