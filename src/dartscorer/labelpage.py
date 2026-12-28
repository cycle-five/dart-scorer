"""The label page served at ``/label``: the queue of rounds, and the label kit for the open round.

The kit (``labelkit.py``) does all the clicking; this page owns the tabs, the
filters, the session picker, the round queue and the progress line. Nothing is
fetched from anywhere but the server itself, and nothing polls. All dynamic text
goes into the DOM through ``textContent``. The page adds no key of its own: the
kit takes Enter, Backspace, Delete, Space, the arrows, PageDown/PageUp and Escape.
"""

from .labelkit import KIT_CSS, KIT_SCRIPT

LABEL_PAGE_JS = r"""
// ---- the page ---------------------------------------------------------------
const FILTERS = [["all", "Everything"], ["reviewed", "Reviewed"], ["wrong", "Model was wrong"],
                 ["unsure", "Unsure"], ["unsure_right", "Unsure, was right"], ["unsure_wrong", "Unsure, was wrong"],
                 ["unlabelled", "Unlabelled"], ["covered", "Covered tips"], ["needs_you", "Worth a look"]];
const WHY = {record: "the record does not match the picture", hidden: "a hidden tip"};

const S = {
  sessions: [], session: "all", filter: "all",
  queue: null,                   // {rounds, counts} from the server
  roundId: null, notice: null,
  loading: true, offline: null,  // offline: the retry to run
};
let kit = null, qseq = 0;

const $ = id => document.getElementById(id);
function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined && text !== null) n.textContent = text;
  return n;
}

async function api(path) {
  let r;
  try { r = await fetch(path); }
  catch (e) { const err = new Error("cannot reach the server"); err.offline = true; throw err; }
  let data = null;
  try { data = await r.json(); } catch (e) { data = null; }
  if (!r.ok) throw new Error((data && data.error) || ("HTTP " + r.status));
  return data;
}

// ---- state helpers ------------------------------------------------------------

function filterFromAddress(search) {
  const want = new URLSearchParams(search).get("filter");
  return FILTERS.some(f => f[0] === want) ? want : "all";
}
function shown() { return S.queue ? S.queue.rounds : []; }
function firstTodo() { return shown().find(r => r.status !== "labelled") || null; }
// Leaving the open round for another list or round: the kit asks about unsaved points first.
// Nothing happens while a queue load is in flight (a half-loaded list must not be navigated).
function navigate(go) { if (S.loading) return; if (kit) kit.leave(go); else go(); }
function roundIndex() { return shown().findIndex(r => r.id === S.roundId); }
function openInHistory() {
  const r = shown().find(x => x.id === S.roundId);
  if (r) location.href = "/?session=" + r.session_id + "&round=" + r.number;
}
function destroyKit() { if (kit) { kit.destroy(); kit = null; } }

async function guard(fn) {
  try { S.offline = null; await fn(); }
  catch (e) {
    if (e.offline) S.offline = () => guard(fn);
    else S.notice = "error: " + e.message;
    S.loading = false;
    renderAll();
  }
}

function loadQueue(openId) {
  return guard(async () => {
    const mine = ++qseq;
    destroyKit();
    S.roundId = null; S.loading = true; renderAll();
    const q = await api("/api/label/rounds?filter=" + encodeURIComponent(S.filter) + "&session=" + encodeURIComponent(S.session));
    if (mine !== qseq) return;
    S.queue = q;
    S.loading = false;
    const list = shown();
    const pick = list.find(r => r.id === openId) || firstTodo() || list[0];
    if (pick) openRound(pick.id); else renderAll();
  });
}

function openRound(id) {
  S.roundId = id; S.notice = null;
  renderAll();                   // the kit's box must be showing, with a size, before it mounts
  kit = LabelKit.mount($("kitbox"), {
    roundId: id, editable: true,
    onSaved: onSaved,
    onNextRound: () => moveRound(1),
    onPrevRound: () => moveRound(-1),
    canNextRound: () => roundIndex() < shown().length - 1,
    canPrevRound: () => roundIndex() > 0,
  });
  const row = $("queue").querySelector(".qr.sel");
  if (row) row.scrollIntoView({block: "nearest"});
}

function moveRound(step) {
  const list = shown();
  const i = list.findIndex(r => r.id === S.roundId);
  const nx = list[i + step];
  if (!nx) { S.notice = step > 0 ? "that was the last round in this list" : "this is the first round in this list"; renderBar(); return; }
  openRound(nx.id);
}

// A save changed the round: the queue row and the counts follow the kit's answer.
function onSaved(view) {
  if (!S.queue) return;
  const row = S.queue.rounds.find(r => r.id === view.id);
  if (!row) return;
  (row.covered || []).forEach(d => {
    if (["labelled", "excluded"].includes(view.status.darts[d.id])) d.label = false;
  });
  row.status = view.status.round; row.labelled = view.status.labelled; row.of = view.status.of;
  const c = S.queue.counts;
  c.darts = S.queue.rounds.reduce((n, r) => n + r.of, 0);
  c.labelled = S.queue.rounds.reduce((n, r) => n + r.labelled, 0);
  renderQueue(); renderProgress();
}

// What the covered darts of a round still need: "dart 3: label it, check the score".
function coveredWords(left) {
  return left.filter(d => d.label || d.check).map(d => "dart " + d.position + ": "
    + [d.label && "label it", d.check && "check the score"].filter(Boolean).join(", ")).join("; ");
}

// ---- building the bar and the queue -------------------------------------------------

function renderBar() {
  const bar = $("bar");
  bar.replaceChildren();
  const tabs = el("span", "tabs");
  [["Live", "/live"], ["History", "/"], ["Stats", "/#stats"], ["Label", null]].forEach(([label, href]) => {
    if (href === null) tabs.appendChild(el("a", "tab on", label));
    else { const a = el("a", "tab", label); a.href = href; tabs.appendChild(a); }
  });
  bar.appendChild(tabs);
  const chips = el("span", "chips");
  FILTERS.forEach(([name, label]) => {
    const n = (name === "needs_you" || name === "covered") && S.queue ? S.queue.counts[name] : 0;
    const b = el("button", S.filter === name ? "on" : "", n ? label + " " + n : label);
    b.type = "button";
    b.addEventListener("click", () => {
      b.blur();
      if (S.filter !== name) navigate(() => { S.filter = name; renderBar(); loadQueue(); });
    });
    chips.appendChild(b);
  });
  bar.appendChild(chips);
  const sel = el("select");
  sel.setAttribute("aria-label", "session");
  const all = el("option", null, "All sessions"); all.value = "all"; sel.appendChild(all);
  S.sessions.forEach(s => {
    const o = el("option", null, sessionLabel(s)); o.value = String(s.id); sel.appendChild(o);
  });
  sel.value = S.session;
  sel.addEventListener("change", () => {
    const want = sel.value;
    sel.blur();
    navigate(() => { S.session = want; renderBar(); loadQueue(); });
    sel.value = S.session;       // stays on the old one when the kit asked first
  });
  bar.appendChild(sel);
  const todo = el("button", null, "To do");
  todo.type = "button";
  todo.title = "Go to the first round in the list that is not fully labelled";
  todo.addEventListener("click", () => {
    todo.blur();
    navigate(() => {
      const r = firstTodo();
      if (r) openRound(r.id); else { S.notice = "every round in this list is labelled"; renderBar(); }
    });
  });
  bar.appendChild(todo);
  if (S.roundId !== null) {
    const hist = el("button", null, "Open in History");
    hist.type = "button";
    hist.title = "Show this round in the History page";
    hist.addEventListener("click", () => { hist.blur(); navigate(openInHistory); });
    bar.appendChild(hist);
  }
  bar.appendChild(el("span", "note", S.notice || "")).id = "note";
  bar.appendChild(el("span", "progress", "")).id = "progress";
  renderProgress();
}

function sessionLabel(s) {
  const t = new Date(s.started_at * 1000).toLocaleString("en-GB", {
    weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", hourCycle: "h23"});
  return t + (s.ended_at === null ? " \u00b7 live" : "");
}

function renderProgress() {
  const p = $("progress");
  if (!p) return;
  if (!S.queue) { p.textContent = ""; return; }
  const list = shown(), i = list.findIndex(r => r.id === S.roundId), c = S.queue.counts;
  p.textContent = (i >= 0 ? "round " + (i + 1) + " of " + list.length + " \u00b7 " : plural(list.length, "round") + " \u00b7 ")
    + c.labelled + " of " + plural(c.darts, "dart") + " labelled";
}

function renderQueue() {
  const box = $("queue");
  const top = box.scrollTop;
  box.replaceChildren();
  shown().forEach(r => {
    const sess = S.session === "all" && S.sessions.find(x => x.id === r.session_id);
    const row = el("button", "qr " + r.status + (r.id === S.roundId ? " sel" : ""));
    row.type = "button";
    row.appendChild(el("span", "qn", "round " + r.number));
    const why = r.reason && r.status !== "labelled";      // labelled since the list was read
    const left = coveredWords(r.covered || []);
    row.appendChild(el("span", left ? "qs left" : "qs", left || (why ? WHY[r.reason] : statusWord(r.status))));
    row.appendChild(el("span", "qc", r.labelled + " / " + r.of));
    if (sess) row.appendChild(el("span", "qd", sessionLabel(sess)));
    row.addEventListener("click", () => { row.blur(); if (r.id !== S.roundId) navigate(() => openRound(r.id)); });
    box.appendChild(row);
  });
  if (S.queue && S.queue.more) box.appendChild(el("div", "more", "and " + S.queue.more + " more"));
  box.scrollTop = top;
}

function renderAll() {
  const hasRound = S.roundId !== null;
  $("kitbox").style.display = hasRound ? "" : "none";
  $("empty").style.display = hasRound ? "none" : "";
  if (!hasRound) {
    let msg = "";
    if (S.offline) msg = "cannot reach the server.";
    else if (S.loading) msg = "loading\u2026";
    else if (S.queue && S.queue.rounds.length === 0) msg = "Nothing matches this filter.";
    else if (S.queue) msg = "Pick a round.";
    $("empty").replaceChildren(el("div", S.offline ? "banner" : null, msg));
    if (S.offline) { const r = el("button", null, "retry"); r.addEventListener("click", () => navigate(S.offline)); $("empty").appendChild(r); }
    if (S.notice) $("empty").appendChild(el("div", "banner", S.notice));
  }
  renderQueue();
  renderBar();
}

window.addEventListener("beforeunload", ev => {
  if (kit && kit.hasUnsaved()) { ev.preventDefault(); ev.returnValue = ""; }
});

guard(async () => {
  try { const s = await api("/api/sessions"); S.sessions = s.sessions; } catch (e) { if (e.offline) throw e; }
  S.filter = filterFromAddress(location.search);
  renderBar();
  await loadQueue();
});
"""

LABEL_SCRIPT = KIT_SCRIPT + LABEL_PAGE_JS

LABEL_CSS = r"""
:root {
  --bg: #12141a; --panel: #1b1e27; --line: #2b3040; --fg: #e6e8ee; --dim: #7f8696;
  --amber: #ffb52e; --green: #4cd27a; --red: #ff5a5a; --blue: #6cb4ff; --sel: #262b3a;
}
* { box-sizing: border-box; }
html, body { height: 100%; }
body {
  margin: 0; background: var(--bg); color: var(--fg);
  font: 16px/1.4 ui-monospace, "DejaVu Sans Mono", Menlo, Consolas, monospace;
}
#root { height: 100vh; display: flex; flex-direction: column; padding: 0.6rem 1rem 0.6rem; }
#bar {
  flex: none; display: flex; flex-wrap: wrap; gap: 0.4rem 1rem; align-items: center;
  padding: 0.3rem 0 0.6rem; border-bottom: 1px solid var(--line);
}
.tabs, .chips { display: inline-flex; gap: 0.4rem; flex-wrap: wrap; }
.chips { order: 10; flex: 1 0 100%; }
select, #bar button, a.tab {
  font: inherit; color: var(--fg); background: var(--panel);
  border: 1px solid var(--line); border-radius: 4px; padding: 0.1rem 0.5rem; text-decoration: none;
}
select { max-width: 15rem; }
.chips button { font-size: 0.85em; }
#bar button, a.tab { cursor: pointer; }
#bar button:hover, a.tab:hover { border-color: var(--dim); }
#bar button.on, a.tab.on { border-color: var(--amber); color: var(--amber); }
select:focus, button:focus-visible, a.tab:focus-visible { outline: 2px solid var(--blue); outline-offset: 1px; }
.progress { color: var(--dim); margin-left: auto; font-size: 0.9em; }
#note { color: var(--amber); font-size: 0.85em; }
#main { flex: 1; min-height: 0; display: grid; grid-template-columns: 12rem minmax(0, 1fr); gap: 0.8rem; padding-top: 0.6rem; }
#queue { overflow-y: auto; border: 1px solid var(--line); border-radius: 4px; min-height: 0; }
.qr {
  display: grid; grid-template-columns: 1fr auto; gap: 0 1ch; width: 100%; text-align: left;
  font: inherit; font-size: 0.85em; color: var(--fg); background: transparent; cursor: pointer;
  border: 0; border-bottom: 1px solid var(--line); border-left: 3px solid transparent; border-radius: 0; padding: 0.25rem 0.5rem;
}
.qr:hover { background: var(--panel); }
.qr.sel { background: var(--sel); border-left-color: var(--blue); }
.qr:focus-visible { outline: 2px solid var(--blue); outline-offset: -2px; }
.qr .qn { grid-column: 1; grid-row: 1; }
.qr .qc { grid-column: 2; grid-row: 1; text-align: right; }
.qr .qs { grid-column: 1 / 3; grid-row: 2; color: var(--dim); }
.qr .qd { grid-column: 1 / 3; grid-row: 3; color: var(--dim); font-size: 0.9em; }
.qr.labelled .qs, .qr.labelled .qc { color: var(--green); }
.qr.partial .qs, .qr.partial .qc { color: var(--amber); }
.qr.labelled .qs.left, .qr .qs.left { color: var(--amber); }
.more { padding: 0.25rem 0.5rem; color: var(--dim); font-size: 0.85em; }
#kitwrap { min-width: 0; min-height: 0; position: relative; border: 1px solid var(--line); border-radius: 4px; overflow: hidden; }
#kitbox { width: 100%; height: 100%; }
#empty { color: var(--dim); padding: 3rem 1rem; }
.banner { color: var(--red); }
@media (max-width: 52rem) {
  #main { grid-template-columns: minmax(0, 1fr); grid-template-rows: 7.5rem minmax(0, 1fr); }
}
"""

LABEL_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Label</title>
<style>@@CSS@@
@@KITCSS@@</style>
</head>
<body>
<div id="root">
<div id="bar"></div>
<div id="main">
  <nav id="queue" aria-label="rounds to label"></nav>
  <div id="kitwrap">
    <div id="empty">loading…</div>
    <div id="kitbox" style="display:none"></div>
  </div>
</div>
</div>
<script>
@@SCRIPT@@
</script>
</body>
</html>
"""

LABEL_PAGE = (LABEL_HTML.replace("@@CSS@@", LABEL_CSS).replace("@@KITCSS@@", KIT_CSS)
              .replace("@@SCRIPT@@", LABEL_SCRIPT))
