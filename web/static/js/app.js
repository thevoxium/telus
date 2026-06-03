/**
 * ARIA chat UI — vanilla JS client for the FastAPI backend.
 */

const POLL_MS     = 2500;
const LOG_POLL_MS = 900;
const TERMINAL    = new Set(["completed", "failed"]);

const EXAMPLES = [
  "What are the latest breakthroughs in quantum computing?",
  "How is AI transforming drug discovery in pharma?",
  "What are the economic impacts of offshore wind energy?",
  "How do large language models work under the hood?",
  "What is the current state of nuclear fusion research?",
  "How are autonomous vehicles changing urban transportation?",
];

const $ = (sel) => document.querySelector(sel);

const messagesEl    = $("#messages");
const historyListEl = $("#history-list");
const queryInput    = $("#query-input");
const composer      = $("#composer");
const btnSend       = $("#btn-send");
const btnNew        = $("#btn-new");
const statusPill    = $("#status-pill");
const topbarTitle   = $("#topbar-title");

let activeRunId  = null;
let mountedRunId = null;
let pollTimer    = null;
let logPollTimer = null;
let logOffset    = 0;
let isSubmitting = false;

marked.setOptions({ gfm: true, breaks: true });

function renderMarkdown(text) {
  if (!text) return "";
  const raw = marked.parse(text);
  return DOMPurify.sanitize(raw, { USE_PROFILES: { html: true } });
}

function formatDate(iso) {
  try {
    return new Date(iso).toLocaleString(undefined, {
      month: "short", day: "numeric",
      hour: "2-digit", minute: "2-digit",
    });
  } catch { return ""; }
}

function statusLabel(status) {
  return { pending: "Queued", running: "Researching…", completed: "Done", failed: "Failed" }[status] || status;
}

function setStatusPill(status) {
  if (!status) { statusPill.hidden = true; return; }
  statusPill.hidden = false;
  statusPill.textContent = statusLabel(status);
  statusPill.className = "status-pill";
  if (status === "running" || status === "pending") statusPill.classList.add("running");
  if (status === "failed") statusPill.classList.add("failed");
}

function setBusy(busy) {
  isSubmitting     = busy;
  btnSend.disabled = busy;
  queryInput.disabled = busy;
}

function clearMessages() {
  messagesEl.innerHTML = "";
  mountedRunId = null;
}

/* ── Welcome screen ────────────────────────────────────────── */
function showWelcome() {
  clearMessages();
  stopLogPolling();

  const el = document.createElement("div");
  el.className = "welcome";
  el.innerHTML = `
    <div class="welcome-icon" aria-hidden="true">
      <svg width="26" height="26" viewBox="0 0 16 16" fill="none">
        <path d="M8 1.5L10.2 6.3L15.5 6.85L11.6 10.45L12.7 15.6L8 12.85L3.3 15.6L4.4 10.45L0.5 6.85L5.8 6.3L8 1.5Z" fill="white"/>
      </svg>
    </div>
    <h2>What would you like to research?</h2>
    <p>ARIA decomposes your question into tasks, retrieves evidence, resolves conflicts, and synthesizes a cited report with quality evaluation.</p>
    <div class="welcome-examples" role="list">
      ${EXAMPLES.map(q => `<button type="button" class="example-pill" data-example="${escapeAttr(q)}">${escapeHtml(q)}</button>`).join("")}
    </div>
  `;
  messagesEl.appendChild(el);
}

/* ── Message rendering ─────────────────────────────────────── */
function messageTpl(role, contentHtml) {
  const label  = role === "user" ? "You" : "ARIA";
  const letter = role === "user" ? "Y"   : "A";
  return `
    <div class="message-header">
      <div class="message-avatar" aria-hidden="true">${letter}</div>
      <span class="message-label">${label}</span>
    </div>
    <div class="message-bubble">${contentHtml}</div>
  `;
}

function appendMessage(role, html, extraClass = "") {
  const wrap = document.createElement("article");
  wrap.className = `message ${role} ${extraClass}`.trim();
  wrap.innerHTML = messageTpl(role, html);
  messagesEl.appendChild(wrap);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return wrap;
}

/* ── Pipeline log panel ────────────────────────────────────── */
function ensureLogPanel() {
  let panel = document.getElementById("progress-log");
  if (!panel) {
    panel = document.createElement("div");
    panel.id = "progress-log";
    panel.className = "progress-log";
    panel.setAttribute("aria-label", "Pipeline log");
    panel.innerHTML = `
      <div class="progress-log-header">Pipeline log</div>
      <pre class="progress-log-body" id="progress-log-body"></pre>
    `;
    const assistantSlot = document.getElementById("assistant-slot");
    if (assistantSlot) messagesEl.insertBefore(panel, assistantSlot);
    else messagesEl.appendChild(panel);
  }
  return document.getElementById("progress-log-body");
}

function appendLogLines(lines) {
  if (!lines.length) return;
  const pre = ensureLogPanel();
  pre.appendChild(document.createTextNode(`${lines.join("\n")}\n`));
  pre.scrollTop = pre.scrollHeight;
  const panel = pre.closest(".progress-log");
  if (panel) panel.scrollIntoView({ block: "nearest", behavior: "smooth" });
}

/* ── Assistant slot ────────────────────────────────────────── */
function ensureAssistantSlot() {
  let slot = document.getElementById("assistant-slot");
  if (!slot) {
    slot = document.createElement("div");
    slot.id = "assistant-slot";
    slot.className = "assistant-slot";
    messagesEl.appendChild(slot);
  }
  return slot;
}

/* ── Score badge ───────────────────────────────────────────── */
function scoreBadge(detail) {
  if (detail.aggregate_score == null) return "";
  const pass  = detail.passed === true;
  const cls   = pass ? "score-badge" : "score-badge fail";
  const label = pass ? "Quality gate passed" : "Below quality threshold";
  return `<div class="${cls}">${label} &middot; ${Number(detail.aggregate_score).toFixed(2)}/10</div>`;
}

function reportHtml(detail) {
  const md = detail.report_markdown || detail.partial_markdown;
  if (!md) {
    if (detail.status === "failed") return "<p>The research run failed. Check server logs and API keys, then try again.</p>";
    if (TERMINAL.has(detail.status)) return "<p>No report content available.</p>";
    return "";
  }
  const partialNote =
    !detail.report_markdown && detail.partial_markdown && !TERMINAL.has(detail.status)
      ? "<p><em>Partial report (still running)…</em></p>"
      : "";
  return `${partialNote}<div class="md-content">${renderMarkdown(md)}</div>${scoreBadge(detail)}`;
}

function renderAssistantContent(detail) {
  const slot = ensureAssistantSlot();

  if (TERMINAL.has(detail.status)) {
    const html = reportHtml(detail);
    slot.innerHTML = `
      <article class="message assistant">
        <div class="message-header">
          <div class="message-avatar" aria-hidden="true">A</div>
          <span class="message-label">ARIA</span>
        </div>
        <div class="message-bubble">${html || "<p>No report content yet.</p>"}</div>
      </article>
    `;
    return;
  }

  const reportPart = reportHtml(detail);
  slot.innerHTML = `
    <article class="message assistant thinking-msg">
      <div class="message-header">
        <div class="message-avatar" aria-hidden="true">A</div>
        <span class="message-label">ARIA</span>
      </div>
      <div class="message-bubble">
        <div class="thinking">
          <span>Running research pipeline</span>
          <span class="thinking-dots" aria-hidden="true"><span></span><span></span><span></span></span>
        </div>
        ${reportPart}
      </div>
    </article>
  `;
}

/* ── Conversation management ───────────────────────────────── */
function mountConversation(detail) {
  clearMessages();
  mountedRunId = detail.run_id;
  logOffset    = 0;

  topbarTitle.textContent = truncate(detail.query, 72);
  setStatusPill(detail.status);

  appendMessage("user", `<p>${escapeHtml(detail.query)}</p>`);
  ensureLogPanel();
  document.getElementById("progress-log-body").textContent = "";
  ensureAssistantSlot();
  renderAssistantContent(detail);
  messagesEl.scrollTop = messagesEl.scrollHeight;
}

function updateConversation(detail) {
  setStatusPill(detail.status);
  renderAssistantContent(detail);
}

function renderConversation(detail) {
  if (mountedRunId === detail.run_id && document.getElementById("progress-log")) {
    updateConversation(detail);
    return;
  }
  mountConversation(detail);
}

/* ── Utilities ─────────────────────────────────────────────── */
function truncate(str, n) {
  return str.length <= n ? str : `${str.slice(0, n - 1)}…`;
}

function escapeHtml(str) {
  const d = document.createElement("div");
  d.textContent = str;
  return d.innerHTML;
}

function escapeAttr(str) {
  return str.replace(/"/g, "&quot;").replace(/'/g, "&#39;");
}

/* ── API helper ────────────────────────────────────────────── */
async function api(path, options = {}) {
  const res = await fetch(path, {
    headers: { "Content-Type": "application/json", ...options.headers },
    ...options,
  });
  if (!res.ok) {
    let detail = res.statusText;
    try { const body = await res.json(); detail = body.detail || detail; } catch { /* ignore */ }
    throw new Error(typeof detail === "string" ? detail : JSON.stringify(detail));
  }
  return res.json();
}

/* ── Log polling ───────────────────────────────────────────── */
async function pollLogs(runId) {
  try {
    const data = await api(`/api/runs/${runId}/logs?offset=${logOffset}`);
    if (data.lines?.length) { appendLogLines(data.lines); logOffset = data.offset; }
  } catch (err) { console.error("log poll failed:", err); }
}

function stopLogPolling() {
  if (logPollTimer) { clearInterval(logPollTimer); logPollTimer = null; }
}

function startLogPolling(runId) {
  stopLogPolling();
  logOffset = 0;
  const body = document.getElementById("progress-log-body");
  if (body) body.textContent = "";
  pollLogs(runId);
  logPollTimer = setInterval(() => pollLogs(runId), LOG_POLL_MS);
}

/* ── History ───────────────────────────────────────────────── */
async function loadHistory() {
  const runs = await api("/api/runs?limit=60");
  historyListEl.innerHTML = "";

  if (!runs.length) {
    historyListEl.innerHTML = '<p class="history-empty">No past queries yet.<br>Start a new research question!</p>';
    return;
  }

  const tpl = document.getElementById("tpl-history-item");
  for (const run of runs) {
    const node = tpl.content.cloneNode(true);
    const btn  = node.querySelector(".history-item");
    btn.dataset.runId = run.run_id;
    node.querySelector(".history-query").textContent = run.query;
    node.querySelector(".history-meta").textContent  = `${statusLabel(run.status)} · ${formatDate(run.created_at)}`;
    if (run.run_id === activeRunId) btn.classList.add("active");
    btn.addEventListener("click", () => selectRun(run.run_id));
    historyListEl.appendChild(node);
  }
}

async function selectRun(runId) {
  stopPolling();
  stopLogPolling();
  activeRunId = runId;
  setBusy(false);

  document.querySelectorAll(".history-item").forEach((el) =>
    el.classList.toggle("active", el.dataset.runId === runId)
  );

  const detail = await api(`/api/runs/${runId}`);
  renderConversation(detail);
  startLogPolling(runId);

  if (!TERMINAL.has(detail.status)) startPolling(runId);
}

/* ── Run polling ───────────────────────────────────────────── */
function stopPolling() {
  if (pollTimer) { clearInterval(pollTimer); pollTimer = null; }
}

function startPolling(runId) {
  stopPolling();
  pollTimer = setInterval(async () => {
    try {
      const detail = await api(`/api/runs/${runId}`);
      renderConversation(detail);
      if (TERMINAL.has(detail.status)) {
        stopPolling();
        stopLogPolling();
        await pollLogs(runId);
        setBusy(false);
        await loadHistory();
      }
    } catch (err) { console.error(err); }
  }, POLL_MS);
}

/* ── Submit ────────────────────────────────────────────────── */
async function submitQuery(query) {
  setBusy(true);
  stopPolling();
  stopLogPolling();

  topbarTitle.textContent = truncate(query, 72);
  setStatusPill("pending");

  const summary = await api("/api/chat", { method: "POST", body: JSON.stringify({ query }) });

  activeRunId = summary.run_id;
  const detail = await api(`/api/runs/${summary.run_id}`);
  renderConversation(detail);

  await loadHistory();
  document.querySelectorAll(".history-item").forEach((el) =>
    el.classList.toggle("active", el.dataset.runId === activeRunId)
  );

  startLogPolling(summary.run_id);
  startPolling(summary.run_id);
}

/* ── New chat ──────────────────────────────────────────────── */
function newChat() {
  stopPolling();
  stopLogPolling();
  activeRunId = null;
  setBusy(false);
  setStatusPill(null);
  topbarTitle.textContent = "Research Assistant";
  queryInput.value = "";
  queryInput.style.height = "auto";
  document.querySelectorAll(".history-item").forEach((el) => el.classList.remove("active"));
  showWelcome();
  queryInput.focus();
}

/* ── Event listeners ───────────────────────────────────────── */
composer.addEventListener("submit", async (e) => {
  e.preventDefault();
  const query = queryInput.value.trim();
  if (!query || isSubmitting) return;
  try {
    await submitQuery(query);
    queryInput.value = "";
    queryInput.style.height = "auto";
  } catch (err) {
    setBusy(false);
    clearMessages();
    appendMessage("user", `<p>${escapeHtml(query)}</p>`);
    appendMessage("assistant", `<p><strong>Error:</strong> ${escapeHtml(err.message)}</p>`);
    setStatusPill("failed");
  }
});

btnNew.addEventListener("click", newChat);

queryInput.addEventListener("input", () => {
  queryInput.style.height = "auto";
  queryInput.style.height = `${Math.min(queryInput.scrollHeight, 160)}px`;
});

queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); composer.requestSubmit(); }
});

// Example pill click — fills the composer and submits
messagesEl.addEventListener("click", (e) => {
  const pill = e.target.closest(".example-pill");
  if (!pill) return;
  const query = pill.dataset.example;
  if (!query || isSubmitting) return;
  queryInput.value = query;
  queryInput.style.height = "auto";
  queryInput.style.height = `${Math.min(queryInput.scrollHeight, 160)}px`;
  composer.requestSubmit();
});

/* ── Init ──────────────────────────────────────────────────── */
async function init() {
  showWelcome();
  try { await loadHistory(); } catch (err) { console.error("Could not load history:", err); }
}

init();
