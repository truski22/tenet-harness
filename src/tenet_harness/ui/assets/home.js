"use strict";
// The home page: an animated example of a research graph, then the console (agents, new run, recent runs).

// --- the hero animation: one research run, step by step, on a loop ---------------------------------------------

const STEPS = [
  "You ask a question in plain words.",
  "The planner splits it into tasks and decides which depend on which.",
  "Workers research the independent tasks in parallel, with tools and sources.",
  "A new round adds a task that builds on what was found.",
  "A critic checks the draft against the results before it answers.",
  "You get a cited answer, and the whole graph stays open to inspect.",
];

function demo() {
  const svg = $("demo");
  if (!svg) return;
  const nodes = (step) => svg.querySelectorAll('[data-step="' + step + '"]');
  const node = (id) => svg.querySelector("#" + id);
  const caption = (n) => {
    const text = $("demo-text");
    text.classList.add("fade");
    setTimeout(() => {
      $("demo-no").textContent = String(n);
      text.textContent = STEPS[n - 1];
      text.classList.remove("fade");
    }, 250);
  };
  const on = (step) => nodes(step).forEach((item) => item.classList.add("on"));
  const set = (id, state) => {
    const item = node(id);
    item.classList.remove("running", "done", "checking");
    if (state) item.classList.add(state);
  };
  const edges = (step, state) => nodes(step).forEach((item) => {
    if (item.tagName === "path") item.classList.toggle(state, true);
  });

  if (!motionOK) {  // show the finished graph, no movement
    for (let step = 1; step <= 5; step++) on(step);
    ["t1", "t2", "t3", "t4"].forEach((id) => set(id, "done"));
    caption(6);
    return;
  }

  const timeline = [
    [0, () => {
      svg.querySelectorAll(".on, .hot, .ok").forEach((item) => item.classList.remove("on", "hot", "ok"));
      ["t1", "t2", "t3", "t4", "answer"].forEach((id) => set(id, null));
      node("round").textContent = "round 1";
      node("answer-sub").textContent = "with sources";
      on(1); caption(1);
    }],
    [1500, () => { on(2); caption(2); }],
    [3000, () => { on(3); ["t1", "t2", "t3"].forEach((id) => set(id, "running")); edges(3, "hot"); caption(3); }],
    [4600, () => set("t2", "done")],
    [5300, () => set("t1", "done")],
    [5800, () => set("t3", "done")],
    [6200, () => {
      edges(3, "ok"); nodes(3).forEach((item) => item.classList.remove("hot"));
      node("round").textContent = "round 2";
      on(4); set("t4", "running"); edges(4, "hot"); caption(4);
    }],
    [8000, () => { set("t4", "done"); nodes(4).forEach((item) => item.classList.replace("hot", "ok")); }],
    [8500, () => { on(5); set("answer", "checking"); node("answer-sub").textContent = "checking draft…"; caption(5); }],
    [10200, () => { set("answer", null); node("answer-sub").textContent = "cited · 4 sources"; edges(5, "ok"); caption(6); }],
  ];
  const cycle = 13500;
  const play = () => timeline.forEach(([at, step]) => setTimeout(step, at));
  play();
  setInterval(play, cycle);
}

// --- the console -------------------------------------------------------------------------------------------------

let agents = [];

function showConnect(message) {
  $("connect").hidden = false;
  $("workspace").hidden = true;
  const error = $("connect-error");
  error.hidden = !message;
  error.textContent = message || "";
}

async function connect() {
  try {
    const [agentList, runList] = await Promise.all([
      api("/v1/agents").then((r) => r.json()),
      api("/v1/runs?limit=20").then((r) => r.json()),
    ]);
    agents = agentList.agents;
    $("connect").hidden = true;
    $("workspace").hidden = false;
    renderAgents();
    renderRuns(runList.runs);
  } catch (error) {
    if (error.status === 401) {
      auth.token = "";
      showConnect("That token was refused. Check the one tenet serve printed or was given.");
    } else {
      showConnect(error.message);
    }
  }
}

function renderAgents() {
  const select = $("agent");
  select.replaceChildren(...agents.map((agent) => {
    const option = el("option", "", agent.name + (agent.kind === "research" ? " (research)" : ""));
    option.value = agent.id;
    return option;
  }));
  const preferred = agents.find((a) => a.default) || agents.find((a) => a.kind === "research") || agents[0];
  if (preferred) select.value = preferred.id;
  describeAgent();
}

function describeAgent() {
  const agent = agents.find((a) => a.id === $("agent").value);
  const info = $("agent-info");
  info.hidden = !agent;
  if (!agent) return;
  const parts = [el("div", "", agent.description || (agent.kind === "research"
    ? "Plans a task graph for your question and answers with citations."
    : "A conversational agent with tools."))];
  if (agent.workers?.length) {
    const list = el("div", "workers");
    for (const worker of agent.workers) {
      const chip = el("span", "chip" + (worker.deep ? " deep" : ""), worker.id + (worker.deep ? " · deep" : ""));
      chip.title = worker.description;
      list.append(chip);
    }
    parts.push(list);
  }
  info.replaceChildren(...parts);
}

function renderRuns(runs) {
  const list = $("runs");
  if (!runs.length) {
    list.replaceChildren(el("li", "empty", "No runs yet. Ask your first question on the left."));
    return;
  }
  list.replaceChildren(...runs.map((run) => {
    const item = el("li");
    const link = el("a");
    link.href = "/ui/graph#" + encodeURIComponent(run.id);
    const body = el("div");
    body.append(el("div", "q", run.user_text), el("div", "sub", run.agent_id + " · " + ago(run.started_at) + " · " + run.id));
    link.append(badge(run.status), body, el("span", "go", "→"));
    item.append(link);
    return item;
  }));
}

async function refreshRuns() {
  try {
    renderRuns((await (await api("/v1/runs?limit=20")).json()).runs);
  } catch (error) {
    toast(error.message);
  }
}

function wireConsole() {
  $("connect-form").addEventListener("submit", (event) => {
    event.preventDefault();
    auth.token = $("token").value.trim();
    connect();
  });
  $("logout").addEventListener("click", () => {
    auth.token = "";
    $("token").value = "";
    showConnect();
  });
  $("refresh").addEventListener("click", refreshRuns);
  $("agent").addEventListener("change", describeAgent);
  for (const button of $("examples").querySelectorAll("button")) {
    button.addEventListener("click", () => { $("question").value = button.textContent; $("question").focus(); });
  }
  $("new-run").addEventListener("submit", async (event) => {
    event.preventDefault();
    const submit = $("submit"), error = $("run-error");
    submit.disabled = true;
    submit.textContent = "Starting…";
    error.hidden = true;
    try {
      const run = await (await api("/v1/runs", {
        method: "POST",
        body: { agent_id: $("agent").value, text: $("question").value.trim() },
      })).json();
      location.href = "/ui/graph#" + encodeURIComponent(run.id || run.run_id);
    } catch (problem) {
      error.textContent = problem.message;
      error.hidden = false;
      submit.disabled = false;
      submit.textContent = "Start research →";
    }
  });
}

demo();
revealOnScroll();
wireConsole();
if (auth.token) connect();
else showConnect();
