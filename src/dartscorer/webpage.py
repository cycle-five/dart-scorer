"""The single HTML page served at ``/``: the dart history editor.

One document, inline CSS and JavaScript, no external requests. All dynamic
text goes into the DOM through ``textContent``. The label kit (``labelkit.py``)
is part of the document: a round's label chip opens it in a layer over the page.
"""

from .labelkit import KIT_CSS, KIT_SCRIPT

# Which darts want the owner's eye: flagged ones, and ones clicked outside their recorded
# segment. No DOM, so node can test it.
REVIEW_JS = r"""
function toReview(d) { return Boolean(d.needs_review || d.click); }
function reviewCount(rounds) {
  return rounds.reduce((n, r) => n + r.darts.filter(toReview).length, 0);
}
"""

# The add form's decisions, from what the page knows; no DOM, so node can test it.
ADD_JS = r"""
// f: picture (the round has one), last (the chosen place), live (darts in the round), shown (the
// stamp of the picture on screen or null), failed (it cannot be loaded), tick, sending.
function addPlan(f) {
  const loading = f.picture && f.last && !f.shown && !f.failed;
  let status = null, hint = null;
  if (f.picture) {
    if (loading) status = "loading the picture\u2026";
    else if (f.last && !f.shown) status = "the picture could not be loaded: the dart is added without it";
    if (!f.last) hint = "it will be labelled on the picture of the dart after it";
    else if (f.live >= 1) hint = "thrown before a dart that was scored? choose its place instead";
  }
  return {
    send: f.picture && f.last && f.tick ? f.shown : null,    // the stamp to save with the dart
    // not twice, and not while loading: the picture would be saved unseen or silently left out
    allowed: !f.sending && !(loading && f.tick),
    status, hint,
  };
}
"""

_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Dartboard</title>
<style>
:root {
  --bg: #12141a; --panel: #1b1e27; --line: #2b3040; --fg: #e6e8ee; --dim: #7f8696;
  --amber: #ffb52e; --green: #4cd27a; --red: #ff5a5a; --blue: #6cb4ff; --sel: #262b3a;
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--fg);
  font: 18px/1.45 ui-monospace, "DejaVu Sans Mono", Menlo, Consolas, monospace;
}
#root { max-width: 60rem; margin: 0 auto; padding: 0.8rem 1rem 4rem; }
header {
  display: flex; flex-wrap: wrap; gap: 0.8rem 1.5rem; align-items: center;
  padding: 0.5rem 0 0.8rem; border-bottom: 1px solid var(--line);
}
header .count { color: var(--dim); }
header .grow { flex: 1; }
select, input, button {
  font: inherit; color: var(--fg); background: var(--panel);
  border: 1px solid var(--line); border-radius: 4px; padding: 0.2rem 0.6rem;
}
button { cursor: pointer; }
button:hover { border-color: var(--dim); }
button.on { border-color: var(--amber); color: var(--amber); }
input:focus, select:focus, button:focus-visible { outline: 2px solid var(--blue); outline-offset: 1px; }
.banner { color: var(--red); padding: 0.4rem 0; }
.empty { color: var(--dim); padding: 2rem 0; }
.round { margin-top: 1.1rem; }
.round-head {
  display: flex; justify-content: space-between; color: var(--dim);
  border-bottom: 1px solid var(--line); padding: 0.2rem 0;
}
.round-head .total { color: var(--fg); }
.dart {
  display: grid; grid-template-columns: 2ch 15ch 4ch 9ch 9ch 5ch 1fr;
  gap: 0 1ch; align-items: baseline; padding: 0.15rem 0.5rem; cursor: pointer;
  border-left: 3px solid transparent; border-radius: 3px;
}
.dart:hover { background: var(--panel); }
.dart.sel { background: var(--sel); border-left-color: var(--blue); }
.dart .score { text-align: right; }
.dart .pct { color: var(--dim); }
.dart.flagged .flag { color: var(--amber); font-weight: bold; }
.dart.needs .name, .dart.needs .score { color: var(--amber); }
.dart.confirmed .state { color: var(--green); }
.dart.corrected .state { color: var(--blue); }
.dart.added .state { color: var(--blue); }
.dart.deleted { color: var(--dim); opacity: 0.6; }
.dart.deleted .name, .dart.deleted .score { text-decoration: line-through; }
.dart .state button { margin-left: 1ch; font-size: 0.85em; }
.err { color: var(--red); padding: 0.1rem 0.5rem 0.1rem 3rem; }
.editor {
  margin: 0.2rem 0 0.5rem 0.5rem; padding: 0.6rem; background: var(--panel);
  border: 1px solid var(--line); border-radius: 4px;
}
.editor .controls { display: flex; flex-wrap: wrap; gap: 0.6rem; align-items: center; }
.editor input { width: 14ch; }
.editor canvas { display: block; margin-top: 0.6rem; max-width: 100%; height: auto; border-radius: 3px; }
.editor .noframe { display: block; margin-top: 0.6rem; color: var(--dim); }
.addbox { text-align: right; padding: 0.3rem 0.5rem; }
.addbox .form { display: inline-flex; gap: 0.6rem; align-items: center; flex-wrap: wrap; justify-content: flex-end; }
.addbox input { width: 14ch; }
.addbox input[type="checkbox"] { width: auto; }
.addpic { max-width: 30rem; margin: 0.5rem 0 0 auto; color: var(--dim); }
.addpic img { display: block; width: 100%; height: auto; border-radius: 3px; }
.addpic label { display: inline-block; padding-top: 0.3rem; color: var(--fg); cursor: pointer; }
.hint { color: var(--dim); font-size: 0.75em; margin-top: 2rem; }
header .tabs, header .scopes { display: inline-flex; gap: 0.4rem; }
select:disabled { opacity: 0.4; }
.stats { padding-top: 0.6rem; }
.stats .head { display: flex; justify-content: space-between; flex-wrap: wrap; gap: 0.3rem 1.5rem; color: var(--dim); padding: 0.4rem 0; }
.stats section { padding: 0.9rem 0; border-bottom: 1px solid var(--line); }
.stats h3 { margin: 0 0 0.5rem; font-size: 0.8em; font-weight: normal; letter-spacing: 0.08em; text-transform: uppercase; color: var(--dim); }
.stats .score-block { display: flex; flex-wrap: wrap; gap: 0.5rem 3rem; align-items: flex-end; }
.stats .big { font-size: 5rem; line-height: 1; font-weight: bold; }
.stats .big small { display: block; font-size: 0.2em; font-weight: normal; color: var(--dim); letter-spacing: 0.08em; text-transform: uppercase; }
.stats .best b { color: var(--green); }
.stats .brow { display: grid; grid-template-columns: 14ch 5ch 5ch 1fr; gap: 0 1ch; align-items: center; padding: 0.05rem 0; }
.stats .brow .n, .stats .brow .p { text-align: right; }
.stats .brow .p { color: var(--dim); }
.stats .track { height: 0.7rem; background: var(--panel); border-radius: 2px; }
.stats .bar { height: 100%; background: var(--blue); border-radius: 2px; opacity: 0.7; }
.stats .line { padding: 0.1rem 0; }
.stats .dim { color: var(--dim); }
.stats .caveat { color: var(--amber); padding: 0.1rem 0; }
.stats .caveat button { margin-left: 1ch; }
.stats .boardwrap svg, .stats .trend svg { display: block; max-width: 100%; height: auto; }
.stats .boardwrap svg { width: 440px; }
.stats .legend { display: flex; flex-wrap: wrap; gap: 0.2rem 1.5rem; color: var(--dim); font-size: 0.8em; padding-top: 0.3rem; }
.stats .legend .sw { display: inline-block; width: 1.4em; height: 3px; margin-right: 0.5ch; vertical-align: middle; }
.stats .numhead { margin-top: 0.7rem; font-size: 0.8em; }
.stats .numgrid { display: grid; grid-template-columns: repeat(10, 1fr); gap: 3px; max-width: 36rem; }
.stats .numcell { display: flex; flex-direction: column; align-items: center; padding: 0.15rem 0; border-radius: 3px; line-height: 1.25; }
.stats .numcell .k { color: var(--dim); font-size: 0.75em; }
.stats .trend svg { width: 100%; max-width: 600px; }
.stats .accuracy { color: var(--dim); font-size: 0.85em; }
.stats .error { color: var(--red); padding: 1rem 0; }
.round-head .rh { display: inline-flex; align-items: baseline; gap: 1.2ch; }
.round-head .lchip {
  font: inherit; font-size: 0.8em; line-height: 1.3; padding: 0 0.8ch; border-radius: 3px; cursor: pointer;
  background: transparent; color: var(--dim); border: 1px solid var(--line);
}
.round-head .lchip:hover { border-color: var(--dim); background: var(--panel); }
.round-head .lchip.partial { color: var(--amber); border-color: var(--amber); }
.round-head .lchip.labelled { color: var(--green); border-color: var(--green); }
.dart .lm { margin-left: 1ch; font-size: 0.75em; color: var(--dim); }
.dart .lm.labelled { color: var(--green); }
.dart .lm.tip { color: var(--amber); }
#lklayer { position: fixed; left: 0; top: 0; right: 0; bottom: 0; z-index: 50; background: #12141a; }
#lklayer .lkhost { width: 100%; height: 100%; }
@media (max-width: 56rem) {     /* no room beside the columns: the label's note gets its own line */
  .dart .state.note { grid-column: 2 / -1; }
}
@media (max-width: 40rem) {
  .dart { grid-template-columns: 2ch 12ch 3ch 1fr; }
  .dart .pct { display: none; }
}
@@KITCSS@@
</style>
</head>
<body>
<div id="root"></div>
<script>
@@KITSCRIPT@@
</script>
<script>
"use strict";
@@REVIEWJS@@
@@ADDJS@@
const state = {
  sessions: [], defaultId: null,
  sessionId: null, manual: false,
  session: null,
  version: null,
  selected: null,                // dart id
  editing: null,                 // {id, text}
  adding: null,                  // {roundId, text, pos, tick}
  errors: {},                    // "d<id>" / "r<id>" -> message
  onlyReview: false,
  offline: false,
  focusKey: null,                // data-fk to focus after the next render
  view: location.hash === "#stats" ? "stats" : "history",
  scope: "session",              // session | day | all
  stats: null, statsFor: null,   // last good result and the scope string it answers
  statsError: null, statsErrorFor: null,
  scrollTop: false,              // next render starts at the top (a view switch)
  jump: null,                    // {session, round}: scroll this round into view once loaded
  layer: null,                   // {roundId, kit, host, stale}: the label kit's layer, while it is open
};
const frames = new Map();        // dart id -> {status, img}
const root = document.getElementById("root");

// ---- small DOM helpers -------------------------------------------------

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined && text !== null) n.textContent = text;
  return n;
}
function pct(v) { return v === null || v === undefined ? "—" : Math.round(v * 100) + "%"; }
function when(t) {
  return new Date(t * 1000).toLocaleString("en-GB", {
    weekday: "short", day: "numeric", month: "short",
    hour: "2-digit", minute: "2-digit", hourCycle: "h23",
  });
}
function sessionLabel(s) { return when(s.started_at) + (s.ended_at === null ? " · live" : ""); }

// ---- network -----------------------------------------------------------

async function api(method, path, body) {
  const opt = { method };
  if (method === "POST") {
    opt.headers = { "Content-Type": "application/json" };
    opt.body = JSON.stringify(body || {});
  }
  const r = await fetch(path, opt);
  let data = null;
  try { data = await r.json(); } catch (e) { data = null; }
  if (!r.ok) {
    const err = new Error((data && data.error) || ("HTTP " + r.status));
    err.status = r.status;
    throw err;
  }
  return data;
}

function localDay() {
  const d = new Date();
  const two = n => String(n).padStart(2, "0");
  return d.getFullYear() + "-" + two(d.getMonth() + 1) + "-" + two(d.getDate());
}
function statsScope() {
  if (state.scope === "all") return "all";
  if (state.scope === "day") return "day:" + localDay();
  return state.sessionId === null ? null : "session:" + state.sessionId;
}
async function loadStats() {
  const sc = statsScope();
  if (sc === null) { state.stats = null; state.statsFor = null; state.statsError = null; return true; }
  try {
    state.stats = await api("GET", "/api/stats?scope=" + encodeURIComponent(sc));
    state.statsFor = sc;
    state.statsError = null;
    return true;
  } catch (e) {
    state.stats = null; state.statsFor = null;
    state.statsError = e.message; state.statsErrorFor = sc;
    return false;
  }
}

async function loadAll() {
  const list = await api("GET", "/api/sessions");
  state.sessions = list.sessions;
  const ids = state.sessions.map(s => s.id);
  if (state.sessionId === null || !ids.includes(state.sessionId)) {
    state.sessionId = list.default;
    state.manual = false;
  } else if (!state.manual && list.default !== state.defaultId) {
    state.sessionId = list.default;       // a newer run started: follow it
    state.selected = null; state.editing = null; state.adding = null;
  }
  state.defaultId = list.default;
  state.session = state.sessionId === null ? null : await api("GET", "/api/sessions/" + state.sessionId);
}

let refreshing = null, refreshAgain = false;
function refresh() {
  if (refreshing) { refreshAgain = true; return refreshing; }
  refreshing = (async () => {
    do {
      refreshAgain = false;
      await refreshOnce();
    } while (refreshAgain);
  })().finally(() => { refreshing = null; });
  return refreshing;
}

async function refreshOnce() {
  try {
    const v = await api("GET", "/api/version");
    await loadAll();
    // The version only advances when everything fetched, so a failure is retried by the next poll.
    const ok = state.view === "stats" ? await loadStats() : true;
    if (ok) state.version = v.version;
    state.offline = false;
  } catch (e) {
    state.offline = true;
  }
  renderUnlessPicking();
}

// A focused <select> has its popup destroyed by a re-render; wait for it.
let deferred = false;
function renderUnlessPicking() {
  const a = document.activeElement;
  if (a && a.tagName === "SELECT") { deferred = true; return; }
  render();
}
document.addEventListener("focusout", ev => {
  if (deferred && ev.target.tagName === "SELECT") { deferred = false; setTimeout(render, 0); }
});

let polling = false;
async function poll() {
  if (polling) return;
  polling = true;
  try {
    const v = await api("GET", "/api/version");
    if (state.offline || v.version !== state.version) await refresh();
  } catch (e) {
    if (!state.offline) { state.offline = true; render(); }
  } finally {
    polling = false;
  }
}

// ---- actions -----------------------------------------------------------

async function act(key, path, body, onOk) {
  try {
    await api("POST", path, body);
    delete state.errors[key];
    if (onOk) onOk();
  } catch (e) {
    if (e.status >= 400 && e.status < 500) state.errors[key] = e.message;
    else state.errors[key] = "request failed: " + e.message;
    render();
    return;
  }
  await refresh();
}

function confirmDart(id) { return act("d" + id, "/api/darts/" + id + "/confirm", {}, () => closeEditor(id)); }
function deleteDart(id) { return act("d" + id, "/api/darts/" + id + "/delete", {}, () => closeEditor(id)); }
function restoreDart(id) { return act("d" + id, "/api/darts/" + id + "/restore", {}); }
function correctDart(id, text) {
  return act("d" + id, "/api/darts/" + id + "/correct", { segment: text }, () => closeEditor(id));
}
let addSending = false;     // one add at a time: a second Enter or click does nothing
function addDart(roundId, text, pos, picture) {
  addSending = true;
  const body = { segment: text };
  if (pos !== "last") body.position = parseInt(pos, 10);
  if (picture) body.picture = picture;    // the stamp of the picture on screen
  return act("r" + roundId, "/api/rounds/" + roundId + "/darts", body, () => { state.adding = null; })
    // refused: the picture may have moved on, and only a refresh shows the new one
    .then(() => { if (picture && state.errors["r" + roundId]) return refresh(); })
    .finally(() => { addSending = false; });
}
function closeEditor(id) { if (state.editing && state.editing.id === id) state.editing = null; }

// ---- derived views -----------------------------------------------------

function visibleRounds() {
  if (!state.session) return [];
  const out = [];
  for (const r of state.session.rounds) {
    const darts = state.onlyReview
      ? r.darts.filter(d => toReview(d) || d.id === state.selected ||
                            (state.editing && state.editing.id === d.id))
      : r.darts;
    if (darts.length) out.push({ round: r, darts });
  }
  return out;
}
function displayOrder() {
  const ids = [];
  for (const v of visibleRounds()) for (const d of v.darts) ids.push(d.id);
  return ids;
}
function findDart(id) {
  if (!state.session) return null;
  for (const r of state.session.rounds) for (const d of r.darts) if (d.id === id) return d;
  return null;
}

// ---- building the page -------------------------------------------------

function setView(v) {
  if (state.view === v) return;
  state.view = v;
  state.scrollTop = true;
  try { history.replaceState(null, "", v === "stats" ? "#stats" : location.pathname + location.search); }
  catch (e) { /* hash is only a convenience */ }
  render();
  refresh();
}
// Show one round of one session in History (the Stats links use this).
function openRound(sessionId, roundNumber) {
  state.view = "history";
  state.scrollTop = true;
  state.onlyReview = false;
  if (state.sessionId !== sessionId) {
    state.sessionId = sessionId;
    state.manual = sessionId !== state.defaultId;
    state.selected = null; state.editing = null; state.adding = null;
  }
  state.jump = roundNumber === null ? null : { session: sessionId, round: roundNumber };
  try { history.replaceState(null, "", location.pathname + location.search); } catch (e) { /* ignore */ }
  render();
  refresh();
}
function setScope(sc) {
  if (state.scope === sc) return;
  state.scope = sc;
  render();
  refresh();
}
window.addEventListener("hashchange", () => setView(location.hash === "#stats" ? "stats" : "history"));

function buildHeader() {
  const h = el("header");
  const tabs = el("span", "tabs");
  for (const [v, label] of [["history", "History"], ["stats", "Stats"]]) {
    const b = el("button", state.view === v ? "on" : "", label);
    b.addEventListener("click", () => setView(v));
    tabs.appendChild(b);
  }
  const lab = el("button", null, "Label");
  lab.addEventListener("click", () => { location.href = "/label"; });
  tabs.appendChild(lab);
  h.appendChild(tabs);
  const sel = el("select");
  sel.disabled = state.view === "stats" && state.scope !== "session";
  sel.dataset.fk = "picker";
  sel.setAttribute("aria-label", "session");
  for (const s of state.sessions) {
    const o = el("option", null, sessionLabel(s));
    o.value = String(s.id);
    if (s.id === state.sessionId) o.selected = true;
    sel.appendChild(o);
  }
  sel.addEventListener("change", () => {
    state.sessionId = parseInt(sel.value, 10);
    state.manual = state.sessionId !== state.defaultId;
    state.selected = null; state.editing = null; state.adding = null; state.jump = null;
    sel.blur();
    refresh();
  });
  h.appendChild(sel);
  const s = state.session;
  if (state.view === "stats") {
    const sw = el("span", "scopes");
    for (const [k, label] of [["session", "This session"], ["day", "Today"], ["all", "All time"]]) {
      const b = el("button", state.scope === k ? "on" : "", label);
      b.addEventListener("click", () => setScope(k));
      sw.appendChild(b);
    }
    h.appendChild(sw);
    h.appendChild(el("span", "grow"));
    return h;
  }
  const avg = s && s.three_dart_average !== null ? s.three_dart_average.toFixed(1) : null;
  h.appendChild(el("span", "count", s
    ? plural(s.darts, "dart") + " · " + plural(s.round_count, "round") + (avg === null ? "" : " · avg " + avg)
    : ""));
  h.appendChild(el("span", "grow"));
  const btn = el("button", state.onlyReview ? "on" : "", "needs review: " + (s ? reviewCount(s.rounds) : 0));
  btn.dataset.fk = "review";
  btn.addEventListener("click", () => { state.onlyReview = !state.onlyReview; render(); });
  h.appendChild(btn);
  return h;
}

function buildState(d) {
  const st = el("span", "state");
  if (d.status === "confirmed") st.textContent = "✓ confirmed";
  else if (d.status === "added") st.textContent = "+ added";
  else if (d.status === "deleted") {
    st.textContent = "deleted";
    const b = el("button", null, "restore");
    b.addEventListener("click", ev => { ev.stopPropagation(); state.selected = d.id; restoreDart(d.id); });
    st.appendChild(b);
  } else if (d.status === "corrected") st.textContent = "corrected (was " + d.model_name + ")";
  else if (d.click) {     // the label's click lies outside the recorded segment
    st.classList.add("note");
    st.textContent = "label says " + d.click.name;
    const b = el("button", null, "use it");
    b.addEventListener("click", ev => {
      ev.stopPropagation(); state.selected = d.id; correctDart(d.id, d.click.segment);
    });
    st.appendChild(b);
  }
  return st;
}

// A small mark after the dart's name, inside the same grid cell, so the columns do not move.
function buildLabelMark(d) {
  const marks = { labelled: ["\u25cf", "labelled"], tip: ["\u25d0", "tip only"], unlabelled: ["\u25cb", "not labelled"],
                  excluded: ["\u2013", "skipped"] };
  const m = marks[d.label];
  if (!m) return null;
  const n = el("span", "lm " + d.label, m[0]);
  n.title = "label: " + m[1];
  return n;
}

function buildDartRow(d) {
  const row = el("div", "dart " + d.status);
  if (d.flag) row.classList.add("flagged");
  if (d.needs_review) row.classList.add("needs");
  if (d.id === state.selected) row.classList.add("sel");
  row.dataset.dart = String(d.id);
  row.appendChild(el("span", "pos", d.position === null ? "·" : String(d.position)));
  const name = el("span", "name", d.name);
  const mark = buildLabelMark(d);
  if (mark) name.appendChild(mark);
  row.appendChild(name);
  row.appendChild(el("span", "score", String(d.score)));
  row.appendChild(el("span", "pct", "yolo " + pct(d.yolo_confidence)));
  row.appendChild(el("span", "pct", "geo " + pct(d.geo_confidence)));
  row.appendChild(el("span", "flag", d.flag ? "[" + d.flag + "]" : ""));
  row.appendChild(buildState(d));
  row.addEventListener("click", () => {
    state.selected = d.id;
    if (d.status !== "deleted") openEditor(d.id);
    render();
  });
  return row;
}

function openEditor(id) {
  if (state.editing && state.editing.id === id) return;
  state.editing = { id, text: "" };
  state.focusKey = "edit";
}

function ensureFrame(d) {
  let f = frames.get(d.id);
  if (f) return f;
  f = { status: "loading", img: new Image() };
  frames.set(d.id, f);
  if (!d.frame_path) { f.status = "fail"; return f; }
  f.img.onload = () => { f.status = "ok"; render(); };
  f.img.onerror = () => { f.status = "fail"; render(); };
  f.img.src = "/api/darts/" + d.id + "/frame";
  return f;
}

function buildFrame(d) {
  const f = ensureFrame(d);
  if (f.status === "fail") return el("span", "noframe", "no frame");
  if (f.status === "loading") return el("span", "noframe", "loading frame…");
  const c = el("canvas");
  c.width = f.img.naturalWidth; c.height = f.img.naturalHeight;
  const g = c.getContext("2d");
  g.drawImage(f.img, 0, 0);
  if (d.tip_x !== null && d.tip_y !== null) {
    const r = Math.max(12, c.width / 40);
    g.lineWidth = Math.max(2, c.width / 200);
    g.strokeStyle = "#ffb52e";
    g.beginPath(); g.arc(d.tip_x, d.tip_y, r, 0, Math.PI * 2); g.stroke();
    g.beginPath();
    g.moveTo(d.tip_x - r * 1.6, d.tip_y); g.lineTo(d.tip_x - r * 0.5, d.tip_y);
    g.moveTo(d.tip_x + r * 0.5, d.tip_y); g.lineTo(d.tip_x + r * 1.6, d.tip_y);
    g.moveTo(d.tip_x, d.tip_y - r * 1.6); g.lineTo(d.tip_x, d.tip_y - r * 0.5);
    g.moveTo(d.tip_x, d.tip_y + r * 0.5); g.lineTo(d.tip_x, d.tip_y + r * 1.6);
    g.stroke();
  }
  return c;
}

function buildEditor(d) {
  const box = el("div", "editor");
  const ctl = el("div", "controls");
  const input = el("input");
  input.type = "text";
  input.placeholder = "t20 d16 s5 sb db m";
  input.value = state.editing.text;
  input.dataset.fk = "edit";
  input.autocomplete = "off";
  input.spellcheck = false;
  input.addEventListener("input", () => { state.editing.text = input.value; });
  input.addEventListener("keydown", ev => {
    if (ev.key === "Enter") {
      ev.preventDefault();
      const t = input.value.trim();
      if (t) correctDart(d.id, t);
    } else if (ev.key === "Escape") {
      ev.preventDefault();
      state.editing = null; state.focusKey = null;
      render();
      if (document.activeElement) document.activeElement.blur();
    }
  });
  ctl.appendChild(input);
  const right = el("button", null, "right");
  right.addEventListener("click", () => confirmDart(d.id));
  const no = el("button", null, "not a dart");
  no.addEventListener("click", () => deleteDart(d.id));
  ctl.appendChild(right);
  ctl.appendChild(no);
  const close = el("button", null, "close");
  close.addEventListener("click", () => { state.editing = null; render(); });
  ctl.appendChild(close);
  box.appendChild(ctl);
  box.appendChild(buildFrame(d));
  return box;
}

// The add form's picture of the round. One entry: the image on screen stays until the next one
// has loaded, so a redraw neither flashes it nor fetches it again.
const roundPic = { key: null, shown: null, failed: false };   // shown: {roundId, stamp, img}

function ensurePicture(round) {
  const stamp = round.picture, key = round.id + "/" + stamp;
  if (roundPic.key !== key) {
    roundPic.key = key;
    roundPic.failed = false;
    const img = new Image();
    img.alt = "the round's picture";
    img.onload = () => {
      if (roundPic.key !== key) return;
      roundPic.shown = { roundId: round.id, stamp, img };
      renderUnlessPicking();
    };
    img.onerror = () => {
      if (roundPic.key !== key) return;
      roundPic.shown = null; roundPic.failed = true;
      renderUnlessPicking();
    };
    img.src = "/api/rounds/" + round.id + "/picture?v=" + stamp;
  }
  return roundPic.shown && roundPic.shown.roundId === round.id ? roundPic.shown : null;
}

function buildAddBox(round) {
  const live = round.darts.filter(d => d.status !== "deleted").length;
  if (live >= 3) return null;
  const wrap = el("div", "addbox");
  if (state.adding && state.adding.roundId === round.id) {
    const form = el("span", "form");
    const input = el("input");
    input.type = "text"; input.placeholder = "t20 d16 s5 sb db m";
    input.value = state.adding.text; input.dataset.fk = "add-" + round.id;
    input.autocomplete = "off"; input.spellcheck = false;
    input.addEventListener("input", () => { state.adding.text = input.value; });
    const pos = el("select");
    pos.dataset.fk = "addpos-" + round.id;
    const opts = ["last"];
    for (let i = 1; i <= live + 1; i++) opts.push(String(i));
    for (const v of opts) {
      const o = el("option", null, v); o.value = v;
      if (v === state.adding.pos) o.selected = true;
      pos.appendChild(o);
    }
    // off the selector (it holds back the redraws that bring a new picture) and back to the
    // segment, or the next keys would reach the page's own: s opens Stats, x deletes a dart
    pos.addEventListener("change", () => {
      state.adding.pos = pos.value; pos.blur(); state.focusKey = "add-" + round.id; render();
    });
    const go = el("button", null, "add");
    const last = pos.value === "last" || parseInt(pos.value, 10) === live + 1;
    const shown = round.picture && last ? ensurePicture(round) : null;
    // what this form shows is fixed as it is built; the tick and a send in flight are read late
    const facts = { picture: !!round.picture, last, live, shown: shown ? shown.stamp : null,
                    failed: roundPic.failed };
    const plan = () => addPlan({ ...facts, tick: !!(state.adding && state.adding.tick), sending: addSending });
    let pic = null;
    if (round.picture) {
      const { status, hint } = plan();
      pic = el("div", "addpic");
      if (shown) {
        const tick = el("input");
        tick.type = "checkbox"; tick.checked = state.adding.tick; tick.dataset.fk = "addtick-" + round.id;
        tick.addEventListener("change", () => { state.adding.tick = tick.checked; });
        const label = el("label");
        label.append(tick, " this picture shows the dart");
        pic.append(shown.img, label);
      }
      for (const line of [status, hint]) if (line) pic.appendChild(el("div", null, line));
    }
    const submit = () => {
      const t = input.value.trim(), now = plan();
      if (t && now.allowed) addDart(round.id, t, pos.value, now.send);
    };
    go.addEventListener("click", submit);
    input.addEventListener("keydown", ev => {
      if (ev.key === "Enter") { ev.preventDefault(); submit(); }
      else if (ev.key === "Escape") {
        ev.preventDefault(); state.adding = null; state.focusKey = null;
        render(); if (document.activeElement) document.activeElement.blur();
      }
    });
    const cancel = el("button", null, "cancel");
    cancel.addEventListener("click", () => { state.adding = null; render(); });
    for (const n of [input, pos, go, cancel]) form.appendChild(n);
    wrap.appendChild(form);
    if (pic) wrap.appendChild(pic);
  } else {
    const b = el("button", null, "+ add a missed dart");
    b.dataset.fk = "addopen-" + round.id;
    b.addEventListener("click", () => {
      state.adding = { roundId: round.id, text: "", pos: "last", tick: true };
      if (roundPic.failed) roundPic.key = null;     // try it again
      state.focusKey = "add-" + round.id;
      render();
    });
    wrap.appendChild(b);
  }
  return wrap;
}

// The round's label status: words and colour, a real button. No pictures, no chip.
function buildLabelChip(r) {
  if (!r.label || r.label.round === "none") return null;
  const b = el("button", "lchip " + r.label.round, statusWord(r.label.round) + " " + r.label.labelled + "/" + r.label.of);
  b.type = "button";
  b.dataset.lchip = String(r.id);
  b.title = "Open this round's labels: tips and tails";
  b.addEventListener("click", ev => { ev.stopPropagation(); openLayer(r.id); });
  return b;
}

function buildRound(v) {
  const r = v.round;
  const sec = el("section", "round");
  sec.dataset.round = String(r.number);
  const head = el("div", "round-head");
  const left = el("span", "rh");
  left.appendChild(el("span", null, "Round " + r.number));
  const chip = buildLabelChip(r);
  if (chip) left.appendChild(chip);
  head.appendChild(left);
  head.appendChild(el("span", "total", "total " + r.total));
  sec.appendChild(head);
  for (const d of v.darts) {
    sec.appendChild(buildDartRow(d));
    if (state.errors["d" + d.id]) sec.appendChild(el("div", "err", state.errors["d" + d.id]));
    if (state.editing && state.editing.id === d.id && d.status !== "deleted") sec.appendChild(buildEditor(d));
  }
  if (state.errors["r" + r.id]) sec.appendChild(el("div", "err", state.errors["r" + r.id]));
  const add = buildAddBox(r);
  if (add) sec.appendChild(add);
  return sec;
}

// ---- the Stats view ----------------------------------------------------

const SVGNS = "http://www.w3.org/2000/svg";
const SECTOR_ORDER = [20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5];

function svgEl(tag, attrs, text) {
  const n = document.createElementNS(SVGNS, tag);
  for (const k in attrs) n.setAttribute(k, String(attrs[k]));
  if (text !== undefined) n.textContent = text;
  return n;
}
function segName(c) {
  if (c === "MISS") return "Miss";
  if (c === "S_BULL") return "Single Bull";
  if (c === "D_BULL") return "Double Bull";
  const word = { S: "Single", D: "Double", T: "Triple" }[c.charAt(0)];
  return word ? word + " " + c.slice(1) : c;
}
function duration(sec) {
  const m = Math.round(sec / 60);
  if (m < 60) return m + " min";
  return Math.floor(m / 60) + " h " + String(m % 60).padStart(2, "0") + " min";
}
function numLabel(n) { return n === 25 ? "bulls" : n + "s"; }
function share(n, total) { return total > 0 ? Math.round(n / total * 100) : 0; }
function dayLabel(t) {
  return new Date(t * 1000).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric" });
}

function statsSection(title) {
  const sec = el("section");
  if (title) sec.appendChild(el("h3", null, title));
  return sec;
}
function barRow(label, count, pctOfDarts, fraction) {
  const row = el("div", "brow");
  row.appendChild(el("span", null, label));
  row.appendChild(el("span", "n", String(count)));
  row.appendChild(el("span", "p", pctOfDarts === null ? "" : pctOfDarts + "%"));
  const track = el("div", "track");
  const bar = el("div", "bar");
  bar.style.width = Math.max(0, Math.min(1, fraction)) * 100 + "%";
  track.appendChild(bar);
  row.appendChild(track);
  return row;
}

function buildBoard(st) {
  const svg = svgEl("svg", { viewBox: "-196 -196 392 392", role: "img", "aria-label": "where the darts landed" });
  // tinted bands: doubles (162-170 mm), triples (99-107 mm), bull (0-15.9 mm)
  for (const [r, w, c] of [[166, 8, "rgba(255,90,90,0.22)"], [103, 8, "rgba(76,210,122,0.22)"]]) {
    svg.appendChild(svgEl("circle", { cx: 0, cy: 0, r, fill: "none", stroke: c, "stroke-width": w }));
  }
  svg.appendChild(svgEl("circle", { cx: 0, cy: 0, r: 15.9, fill: "rgba(255,90,90,0.18)", stroke: "none" }));
  for (const r of [170, 162, 107, 99, 15.9, 6.35]) {
    svg.appendChild(svgEl("circle", { cx: 0, cy: 0, r, fill: "none", stroke: "#5b6580", "stroke-width": 1.3 }));
  }
  for (let k = 0; k < 20; k++) {
    const a = (9 + 18 * k) * Math.PI / 180;
    svg.appendChild(svgEl("line", {
      x1: (15.9 * Math.sin(a)).toFixed(2), y1: (-15.9 * Math.cos(a)).toFixed(2),
      x2: (170 * Math.sin(a)).toFixed(2), y2: (-170 * Math.cos(a)).toFixed(2),
      stroke: "#5b6580", "stroke-width": 1,
    }));
  }
  SECTOR_ORDER.forEach((n, k) => {
    const a = 18 * k * Math.PI / 180;
    svg.appendChild(svgEl("text", {
      x: (184 * Math.sin(a)).toFixed(2), y: (-184 * Math.cos(a)).toFixed(2),
      "text-anchor": "middle", "dominant-baseline": "central", "font-size": 12, fill: "#9aa3b8",
    }, String(n)));
  });
  for (const p of st.positions) {
    svg.appendChild(svgEl("circle", { cx: p[0], cy: p[1], r: 3, fill: "#ffb52e", "fill-opacity": 0.75 }));
  }
  return svg;
}

function buildTrend(st) {
  const ss = st.sessions;
  const box = el("div", "trend");
  if (ss.length < 2) { box.appendChild(el("div", "dim", "not enough sessions yet")); return box; }
  const W = 600, H = 200, L = 36, R = 40, T = 10, B = 28;
  let max = 0;
  for (const s of ss) max = Math.max(max, s.three_dart_average);
  const top = max > 0 ? Math.ceil(max / 10) * 10 : 10;
  const x = i => L + (W - L - R) * i / (ss.length - 1);
  const y = v => T + (H - T - B) * (1 - v / top);
  const yShare = v => T + (H - T - B) * (1 - v);
  const svg = svgEl("svg", { viewBox: "0 0 " + W + " " + H, role: "img", "aria-label": "three-dart average, triple share and miss share per session" });
  for (const v of [0, top]) {
    svg.appendChild(svgEl("line", { x1: L, x2: W - R, y1: y(v), y2: y(v), stroke: "#2b3040", "stroke-width": 1 }));
    svg.appendChild(svgEl("text", { x: L - 6, y: y(v), "text-anchor": "end", "dominant-baseline": "central", "font-size": 12, fill: "#7f8696" }, String(v)));
  }
  for (const [v, label] of [[0, "0%"], [1, "100%"]]) {
    svg.appendChild(svgEl("text", { x: W - R + 6, y: yShare(v), "text-anchor": "start", "dominant-baseline": "central", "font-size": 12, fill: "#7f8696" }, label));
  }
  const line = (get, scale, color, width) => svg.appendChild(svgEl("polyline", {
    points: ss.map((s, i) => x(i).toFixed(1) + "," + scale(get(s)).toFixed(1)).join(" "),
    fill: "none", stroke: color, "stroke-width": width,
  }));
  line(s => s.triple_share, yShare, "#4cd27a", 1.2);
  line(s => s.miss_share, yShare, "#ff5a5a", 1.2);
  line(s => s.three_dart_average, y, "#6cb4ff", 2);
  ss.forEach((s, i) => svg.appendChild(svgEl("circle", { cx: x(i), cy: y(s.three_dart_average), r: 3.5, fill: "#6cb4ff" })));
  svg.appendChild(svgEl("text", { x: L, y: H - 8, "text-anchor": "start", "font-size": 12, fill: "#7f8696" }, dayLabel(ss[0].started_at)));
  svg.appendChild(svgEl("text", { x: W - R, y: H - 8, "text-anchor": "end", "font-size": 12, fill: "#7f8696" }, dayLabel(ss[ss.length - 1].started_at)));
  box.appendChild(svg);
  const legend = el("div", "legend");
  for (const [color, label] of [["#6cb4ff", "average (left scale)"], ["#4cd27a", "triples (right, %)"], ["#ff5a5a", "misses (right, %)"]]) {
    const item = el("span", "key");
    const sw = el("span", "sw");
    sw.style.background = color;
    item.appendChild(sw);
    item.appendChild(document.createTextNode(label));
    legend.appendChild(item);
  }
  box.appendChild(legend);
  return box;
}

function buildAccuracy(st) {
  const a = st.accuracy;
  const sec = statsSection("scorer accuracy");
  sec.className = "accuracy";
  if (a.reviewed === 0) {
    sec.appendChild(el("div", "line", "no reviewed darts yet — confirm or correct some in History"));
    return sec;
  }
  sec.appendChild(el("div", "line", "scorer: " + a.confirmed + " of " + a.reviewed +
    " reviewed darts were right (" + share(a.confirmed, a.reviewed) + "%)"));
  for (const k of ["none", "?", "~", "!geo"]) {
    const f = a.by_flag[k];
    if (f && f.reviewed > 0) {
      sec.appendChild(el("div", "line", "flag " + (k === "none" ? "none" : "[" + k + "]") + ": " +
        f.confirmed + " of " + f.reviewed + " right (" + share(f.confirmed, f.reviewed) + "%)"));
    }
  }
  for (const m of a.by_model) {
    if (m.reviewed > 0) {
      sec.appendChild(el("div", "line", "model " + m.model + " (" + m.model_kind + "): " +
        m.confirmed + " of " + m.reviewed + " right (" + share(m.confirmed, m.reviewed) + "%)"));
    }
  }
  const per100 = n => a.scored > 0 ? " (" + (n / a.scored * 100).toFixed(1) + " per 100 scored)" : "";
  sec.appendChild(el("div", "line", "missed by the camera: " + a.added + per100(a.added)));
  sec.appendChild(el("div", "line", "phantoms removed: " + a.deleted + per100(a.deleted)));
  for (const c of a.top_corrections) {
    sec.appendChild(el("div", "line", segName(c.from) + " → " + segName(c.to) + " ×" + c.count));
  }
  return sec;
}

function viewSession(sessionId, roundNumber) {
  const b = el("button", null, "view session");
  b.style.marginLeft = "1ch";
  b.addEventListener("click", () => openRound(sessionId, roundNumber));
  return b;
}

function reviewThem() {
  state.onlyReview = true;
  state.view = "history";
  state.scrollTop = true;
  try { history.replaceState(null, "", location.pathname + location.search); } catch (e) { /* ignore */ }
  render();
  refresh();
}

function buildStats() {
  const wrap = el("div", "stats");
  const sc = statsScope();
  if (state.statsError && state.statsErrorFor === sc) {
    wrap.appendChild(el("div", "error", state.statsError));
    return wrap;
  }
  if (sc === null) { wrap.appendChild(el("div", "empty", "no darts in this scope yet")); return wrap; }
  const st = state.statsFor === sc ? state.stats : null;
  if (!st) { wrap.appendChild(el("div", "empty", "loading…")); return wrap; }
  const v = st.volume;
  if (v.darts === 0) { wrap.appendChild(el("div", "empty", "no darts in this scope yet")); return wrap; }

  const head = el("div", "head");
  const sess = state.sessions.find(s => s.id === state.sessionId);
  head.appendChild(el("span", null, state.scope === "session" && sess ? sessionLabel(sess)
    : state.scope === "day" ? "Today" : "All time"));
  head.appendChild(el("span", null, plural(v.darts, "dart") + " · " + plural(v.rounds, "round") +
    " · " + duration(v.seconds) + (state.scope === "all" ? " · " + plural(v.sessions, "session") : "")));
  wrap.appendChild(head);

  // scoring
  const sc1 = statsSection("scoring");
  const blk = el("div", "score-block");
  const big = el("div", "big", st.scoring.three_dart_average === null ? "—" : st.scoring.three_dart_average.toFixed(1));
  big.appendChild(el("small", null, "3-dart average"));
  blk.appendChild(big);
  const best = st.scoring.best_round;
  const bestBox = el("div", "best");
  if (best) {
    bestBox.appendChild(document.createTextNode("best round "));
    bestBox.appendChild(el("b", null, String(best.total)));
    bestBox.appendChild(document.createTextNode(" (" + best.segments.join(" ") + ")"));
  } else bestBox.appendChild(el("span", "dim", "no full round yet"));
  blk.appendChild(bestBox);
  sc1.appendChild(blk);
  const bands = st.scoring.bands;
  const bandRows = [["180", "180"], ["140", "140–179"], ["100", "100–139"], ["60", "60–99"], ["under_60", "under 60"]];
  let bmax = 0;
  for (const [k] of bandRows) bmax = Math.max(bmax, bands[k]);
  const bw = el("div", "line");
  bw.style.marginTop = "0.8rem";
  for (const [k, label] of bandRows) bw.appendChild(barRow("rounds " + label, bands[k], null, bmax > 0 ? bands[k] / bmax : 0));
  sc1.appendChild(bw);
  wrap.appendChild(sc1);

  // where they land
  const land = statsSection("where they land");
  const ringRows = [["single", "single"], ["double", "double"], ["triple", "triple"],
                    ["outer_bull", "outer bull"], ["bull", "bull"], ["miss", "miss"]];
  for (const [k, label] of ringRows) {
    const n = st.rings[k];
    land.appendChild(barRow(label, n, share(n, v.darts), v.darts > 0 ? n / v.darts : 0));
  }
  const nmax = Math.max(0, ...Object.values(st.numbers));
  const grid = el("div", "numgrid");
  for (let n = 1; n <= 20; n++) {
    const c = st.numbers[String(n)];
    const cell = el("div", "numcell");
    cell.style.background = "rgba(108,180,255," + (nmax > 0 ? (0.04 + 0.5 * c / nmax).toFixed(2) : "0.04") + ")";
    cell.appendChild(el("span", "k", String(n)));
    cell.appendChild(el("span", "c", String(c)));
    grid.appendChild(cell);
  }
  land.appendChild(el("div", "dim numhead", "count per number"));
  land.appendChild(grid);
  if (st.top_segments.length) {
    const top = el("div", "line");
    top.style.marginTop = "0.6rem";
    top.appendChild(el("span", "dim", "most hit  "));
    top.appendChild(document.createTextNode(st.top_segments.map(s => s.segment + " ×" + s.count).join("   ")));
    land.appendChild(top);
  }
  wrap.appendChild(land);

  // streaks
  const stk = statsSection("streaks");
  const sk = st.streaks;
  const now = state.scope === "session";
  const same = sk.same_number;
  stk.appendChild(el("div", "line", "60+ rounds: best " + sk.rounds_60.best + (now ? ", now " + sk.rounds_60.current : "")));
  stk.appendChild(el("div", "line", "100+ rounds: best " + sk.rounds_100.best + (now ? ", now " + sk.rounds_100.current : "")));
  stk.appendChild(el("div", "line", "same number: best " + same.best +
    (same.best_number === null ? "" : " (" + numLabel(same.best_number) + ")") +
    (now ? ", now " + same.current + (same.current_number === null ? "" : " (" + numLabel(same.current_number) + ")") : "")));
  wrap.appendChild(stk);

  // caveats
  const cv = st.caveats;
  if (cv.unreviewed_flagged > 0 || cv.overfull_rounds.length > 0) {
    const sec = el("section");
    if (cv.unreviewed_flagged > 0) {
      const line = el("div", "caveat", "! " + plural(cv.unreviewed_flagged, "flagged dart") +
        " not reviewed yet — numbers may shift");
      if (state.scope === "session") {
        const b = el("button", null, "review them");
        b.addEventListener("click", reviewThem);
        line.appendChild(b);
      }
      sec.appendChild(line);
    }
    const o = cv.overfull_rounds.length;
    if (o > 0) {
      sec.appendChild(el("div", "caveat", o === 1
        ? "1 round needs sorting out (more than 3 darts)"
        : o + " rounds need sorting out (more than 3 darts)"));
      for (const r of cv.overfull_rounds) {
        const line = el("div", "caveat");
        const b = el("button", null, "round " + r.round_number + " of the " + dayLabel(r.session_started_at) + " session");
        b.addEventListener("click", () => openRound(r.session_id, r.round_number));
        line.appendChild(b);
        line.appendChild(document.createTextNode(" " + r.darts + " darts"));
        sec.appendChild(line);
      }
    }
    wrap.appendChild(sec);
  }

  // board
  const bs = statsSection("board");
  const bwrap = el("div", "boardwrap");
  bwrap.appendChild(buildBoard(st));
  bs.appendChild(bwrap);
  if (st.positions.length < v.darts) {
    bs.appendChild(el("div", "dim", st.positions.length + " of " + v.darts + " darts shown"));
  }
  wrap.appendChild(bs);

  if (state.scope !== "session") {
    const tr = statsSection("three-dart average per session");
    tr.appendChild(buildTrend(st));
    wrap.appendChild(tr);
  }

  if (state.scope === "all") {
    const pb = statsSection("personal bests");
    const b = st.bests.round;
    const bl = el("div", "line", b
      ? "best round " + b.total + " (" + b.segments.join(" ") + ") · " + dayLabel(b.started_at)
      : "best round: no full round yet");
    if (b) bl.appendChild(viewSession(b.session_id, b.round_number));
    pb.appendChild(bl);
    const sa = st.bests.session_average;
    const sl = el("div", "line", sa
      ? "best session average " + sa.average.toFixed(1) + " · " + dayLabel(sa.started_at) + " · " + plural(sa.darts, "dart")
      : "best session average: no session with 30 darts yet");
    if (sa) sl.appendChild(viewSession(sa.session_id, null));
    pb.appendChild(sl);
    wrap.appendChild(pb);
  }

  wrap.appendChild(buildAccuracy(st));
  return wrap;
}

function buildAll() {
  const frag = document.createDocumentFragment();
  frag.appendChild(buildHeader());
  if (state.offline) frag.appendChild(el("div", "banner", "cannot reach the server; retrying…"));
  if (state.view === "stats") {
    frag.appendChild(buildStats());
    frag.appendChild(el("div", "hint", "h history · s stats · l label"));
    return frag;
  }
  const rounds = visibleRounds();
  if (!state.session) frag.appendChild(el("div", "empty", "No sessions yet. Throw some darts."));
  else if (!rounds.length) frag.appendChild(el("div", "empty", state.onlyReview ? "Nothing needs review." : "No darts in this session yet."));
  for (const v of rounds) frag.appendChild(buildRound(v));
  frag.appendChild(el("div", "hint", "j/k move · Enter edit · y right · x not a dart · u restore · Esc close · s stats · l label"));
  return frag;
}

function render() {
  if (state.layer) return;       // the layer is open: closeLayer draws again
  const y = state.scrollTop ? 0 : window.scrollY;
  state.scrollTop = false;
  const active = document.activeElement;
  let fk = state.focusKey, selStart = null, selEnd = null;
  if (!fk && active && active.dataset && active.dataset.fk) {
    fk = active.dataset.fk;
    if (typeof active.selectionStart === "number") { selStart = active.selectionStart; selEnd = active.selectionEnd; }
  }
  state.focusKey = null;
  root.replaceChildren(buildAll());
  if (fk) {
    const n = root.querySelector('[data-fk="' + fk + '"]');
    if (n) {
      n.focus();
      if (selStart !== null) { try { n.setSelectionRange(selStart, selEnd); } catch (e) { /* not a text field */ } }
    }
  }
  window.scrollTo(0, y);
  if (state.jump && state.view === "history" && state.session && state.session.id === state.jump.session) {
    const target = root.querySelector('[data-round="' + state.jump.round + '"]');
    state.jump = null;
    if (target) target.scrollIntoView({ block: "start" });
  }
}

// ---- the label layer ---------------------------------------------------

// The label kit over the whole window. While it is open the page behind neither redraws nor
// answers keys (the kit takes its own); closing it draws the page again with the new status.
function openLayer(roundId) {
  if (state.layer) return;
  const opener = document.activeElement;
  if (opener && opener.blur) opener.blur();   // or the kit's Enter would press the chip
  const host = el("div");
  host.id = "lklayer";
  const box = el("div", "lkhost");
  host.appendChild(box);
  document.body.appendChild(host);
  document.body.style.overflow = "hidden";
  state.layer = { roundId, kit: null, host, opener };
  root.inert = true;             // nothing behind the layer can be tabbed to or pressed
  state.layer.kit = LabelKit.mount(box, { roundId, editable: true, onClose: closeLayer });
  host.tabIndex = -1;
  host.focus();                  // keys and Tab start inside the layer
}
function closeLayer() {
  const l = state.layer;
  if (!l) return;
  state.layer = null;
  if (l.kit) l.kit.destroy();
  l.host.remove();
  document.body.style.overflow = "";
  root.inert = false;
  render();
  // back to the chip that opened it (found by its round; the page is drawn again after the refresh too)
  const toChip = () => { const c = root.querySelector('[data-lchip="' + l.roundId + '"]'); if (c) c.focus(); };
  toChip();
  refresh().then(() => { if (!state.layer && !typing()) toChip(); });
}
window.addEventListener("beforeunload", ev => {
  if (state.layer && state.layer.kit && state.layer.kit.hasUnsaved()) { ev.preventDefault(); ev.returnValue = ""; }
});

// ---- keyboard ----------------------------------------------------------

function typing() {
  const a = document.activeElement;
  return a && (a.tagName === "INPUT" || a.tagName === "SELECT" || a.tagName === "TEXTAREA");
}

document.addEventListener("keydown", ev => {
  if (state.layer) return;       // the label kit has the keys
  if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
  if (ev.key === "Escape" && !typing() && (state.editing || state.adding)) {
    state.editing = null; state.adding = null; render(); return;
  }
  if (typing()) return;
  const tag = document.activeElement && document.activeElement.tagName;
  if (tag === "BUTTON" && (ev.key === "Enter" || ev.key.length === 1)) return;
  if (ev.key === "l") { ev.preventDefault(); location.href = "/label"; return; }
  if (ev.key === "h" || ev.key === "s") { ev.preventDefault(); setView(ev.key === "s" ? "stats" : "history"); return; }
  if (state.view === "stats") return;
  const order = displayOrder();
  const i = order.indexOf(state.selected);
  const cur = state.selected === null ? null : findDart(state.selected);
  switch (ev.key) {
    case "j": case "ArrowDown":
    case "k": case "ArrowUp": {
      ev.preventDefault();
      if (!order.length) return;
      const down = ev.key === "j" || ev.key === "ArrowDown";
      let n = i < 0 ? (down ? 0 : order.length - 1) : i + (down ? 1 : -1);
      n = Math.max(0, Math.min(order.length - 1, n));
      state.selected = order[n];
      if (state.editing && state.editing.id !== state.selected) state.editing = null;
      render();
      const row = root.querySelector('[data-dart="' + state.selected + '"]');
      if (row) row.scrollIntoView({ block: "nearest" });
      return;
    }
    case "Enter":
      if (cur && cur.status !== "deleted") { ev.preventDefault(); openEditor(cur.id); render(); }
      return;
    case "y": if (cur) { ev.preventDefault(); confirmDart(cur.id); } return;
    case "x": if (cur) { ev.preventDefault(); deleteDart(cur.id); } return;
    case "u": if (cur) { ev.preventDefault(); restoreDart(cur.id); } return;
  }
});

// Loaded as /?session=<id>&round=<number> (the label page's "o"): open that round, then drop the query.
function openFromQuery() {
  const q = new URLSearchParams(location.search);
  if (!q.has("session") || !q.has("round")) return;
  const sid = parseInt(q.get("session"), 10), rn = parseInt(q.get("round"), 10);
  try { history.replaceState(null, "", location.pathname + location.hash); } catch (e) { /* ignore */ }
  if (Number.isInteger(sid) && Number.isInteger(rn) && state.sessions.some(s => s.id === sid)) {
    openRound(sid, rn);
    try { history.replaceState(null, "", location.pathname); } catch (e) { /* ignore */ }
  }
}
// Loaded as /?label=<round id>: open that round's labels at once (how stills are taken).
function openLabelFromQuery() {
  const q = new URLSearchParams(location.search);
  if (!q.has("label")) return;
  const id = parseInt(q.get("label"), 10);
  try { history.replaceState(null, "", location.pathname + location.hash); } catch (e) { /* ignore */ }
  if (Number.isInteger(id) && id > 0) openLayer(id);
}
refresh().then(openFromQuery).then(openLabelFromQuery);
setInterval(poll, 1000);
</script>
</body>
</html>
"""

PAGE = (_PAGE.replace("@@KITCSS@@", KIT_CSS).replace("@@KITSCRIPT@@", KIT_SCRIPT)
        .replace("@@ADDJS@@", ADD_JS).replace("@@REVIEWJS@@", REVIEW_JS))
