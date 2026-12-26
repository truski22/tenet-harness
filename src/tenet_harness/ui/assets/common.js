"use strict";
// Shared by the home page and the graph view. Data from runs comes from models and tools: it is only ever put on
// the page with textContent, never parsed as markup.

const TOKEN_KEY = "tenet-token";
const $ = (id) => document.getElementById(id);
const FINISHED = ["completed", "failed", "cancelled", "interrupted"];

const auth = {
  get token() { return sessionStorage.getItem(TOKEN_KEY) || ""; },
  set token(value) {
    if (value) sessionStorage.setItem(TOKEN_KEY, value);
    else sessionStorage.removeItem(TOKEN_KEY);
  },
};

class ApiError extends Error {
  constructor(status, code, message) {
    super(message);
    this.status = status;
    this.code = code;
  }
}

async function api(path, options = {}) {
  const token = auth.token;
  const headers = { Authorization: "Bearer " + token };
  if (options.body !== undefined) headers["Content-Type"] = "application/json";
  const response = await fetch(path, {
    method: options.method || "GET",
    headers,
    body: options.body === undefined ? undefined : JSON.stringify(options.body),
  });
  if (!response.ok) {
    let code = "HTTP_" + response.status, message = response.statusText;
    try {
      const body = await response.json();
      code = body.error?.code || code;
      message = body.error?.message || message;
    } catch (_) { /* not JSON */ }
    throw new ApiError(response.status, code, message);
  }
  return response;
}

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function badge(status) {
  return el("span", "badge " + status, status);
}

function ago(iso) {
  if (!iso) return "";
  const seconds = Math.max(0, (Date.now() - new Date(iso).getTime()) / 1000);
  if (seconds < 60) return "just now";
  if (seconds < 3600) return Math.floor(seconds / 60) + " min ago";
  if (seconds < 86400) return Math.floor(seconds / 3600) + " h ago";
  return new Date(iso).toLocaleDateString();
}

function toast(message) {
  const node = $("toast");
  if (!node) return;
  node.textContent = message;
  node.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => node.classList.remove("show"), 3200);
}

async function checkHealth() {
  const pill = $("health");
  if (!pill) return;
  const [dot, label] = pill.children;
  try {
    const health = await (await fetch("/healthz")).json();
    dot.className = "dot ok";
    label.textContent = health.active_runs ? health.active_runs + " running now" : "server online";
  } catch (_) {
    dot.className = "dot bad";
    label.textContent = "server unreachable";
  }
}

function revealOnScroll() {
  const items = document.querySelectorAll(".reveal");
  if (!("IntersectionObserver" in window)) {
    items.forEach((item) => item.classList.add("in"));
    return;
  }
  const observer = new IntersectionObserver((entries) => {
    for (const entry of entries) {
      if (entry.isIntersecting) {
        entry.target.classList.add("in");
        observer.unobserve(entry.target);
      }
    }
  }, { threshold: 0.12 });
  items.forEach((item) => observer.observe(item));
}

// Read a run's server-sent events (with the token in a header, which EventSource cannot send).
async function followEvents(runId, onEvent) {
  const response = await api("/v1/runs/" + encodeURIComponent(runId) + "/events");
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  for (;;) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    let end;
    while ((end = buffer.indexOf("\n\n")) >= 0) {
      const frame = buffer.slice(0, end);
      buffer = buffer.slice(end + 2);
      const type = (frame.match(/^event: (.*)$/m) || [])[1];
      const data = (frame.match(/^data: (.*)$/m) || [])[1];
      if (type && data) onEvent(type, JSON.parse(data));
    }
  }
}

const motionOK = !window.matchMedia("(prefers-reduced-motion: reduce)").matches;
checkHealth();
setInterval(checkHealth, 15000);
