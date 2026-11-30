"""The single HTML page served at ``/``: the dart history editor.

One document, inline CSS and JavaScript, no external requests. All dynamic
text goes into the DOM through ``textContent``.
"""

PAGE = r"""<!doctype html>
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
.hint { color: var(--dim); font-size: 0.75em; margin-top: 2rem; }
@media (max-width: 40rem) {
  .dart { grid-template-columns: 2ch 12ch 3ch 1fr; }
  .dart .pct { display: none; }
}
</style>
</head>
<body>
<div id="root"></div>
<script>
"use strict";

const state = {
  sessions: [], defaultId: null,
  sessionId: null, manual: false,
  session: null,
  version: null,
  selected: null,                // dart id
  editing: null,                 // {id, text}
  adding: null,                  // {roundId, text, pos}
  errors: {},                    // "d<id>" / "r<id>" -> message
  onlyReview: false,
  offline: false,
  focusKey: null,                // data-fk to focus after the next render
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
function plural(n, word) { return n + " " + word + (n === 1 ? "" : "s"); }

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
    state.version = v.version;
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
function addDart(roundId, text, pos) {
  const body = { segment: text };
  if (pos !== "last") body.position = parseInt(pos, 10);
  return act("r" + roundId, "/api/rounds/" + roundId + "/darts", body, () => { state.adding = null; });
}
function closeEditor(id) { if (state.editing && state.editing.id === id) state.editing = null; }

// ---- derived views -----------------------------------------------------

function visibleRounds() {
  if (!state.session) return [];
  const out = [];
  for (const r of state.session.rounds) {
    const darts = state.onlyReview
      ? r.darts.filter(d => d.needs_review || d.id === state.selected ||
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

function buildHeader() {
  const h = el("header");
  const sel = el("select");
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
    state.selected = null; state.editing = null; state.adding = null;
    sel.blur();
    refresh();
  });
  h.appendChild(sel);
  const s = state.session;
  h.appendChild(el("span", "count", s ? plural(s.darts, "dart") + " · " + plural(s.rounds.length, "round") : ""));
  h.appendChild(el("span", "grow"));
  const btn = el("button", state.onlyReview ? "on" : "", "needs review: " + (s ? s.needs_review : 0));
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
  return st;
}

function buildDartRow(d) {
  const row = el("div", "dart " + d.status);
  if (d.flag) row.classList.add("flagged");
  if (d.needs_review) row.classList.add("needs");
  if (d.id === state.selected) row.classList.add("sel");
  row.dataset.dart = String(d.id);
  row.appendChild(el("span", "pos", d.position === null ? "·" : String(d.position)));
  const name = el("span", "name", d.name);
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
    pos.addEventListener("change", () => { state.adding.pos = pos.value; });
    const go = el("button", null, "add");
    const submit = () => {
      const t = input.value.trim();
      if (t) addDart(round.id, t, pos.value);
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
  } else {
    const b = el("button", null, "+ add a missed dart");
    b.dataset.fk = "addopen-" + round.id;
    b.addEventListener("click", () => {
      state.adding = { roundId: round.id, text: "", pos: "last" };
      state.focusKey = "add-" + round.id;
      render();
    });
    wrap.appendChild(b);
  }
  return wrap;
}

function buildRound(v) {
  const r = v.round;
  const sec = el("section", "round");
  const head = el("div", "round-head");
  head.appendChild(el("span", null, "Round " + r.number));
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

function buildAll() {
  const frag = document.createDocumentFragment();
  frag.appendChild(buildHeader());
  if (state.offline) frag.appendChild(el("div", "banner", "cannot reach the server; retrying…"));
  const rounds = visibleRounds();
  if (!state.session) frag.appendChild(el("div", "empty", "No sessions yet. Throw some darts."));
  else if (!rounds.length) frag.appendChild(el("div", "empty", state.onlyReview ? "Nothing needs review." : "No darts in this session yet."));
  for (const v of rounds) frag.appendChild(buildRound(v));
  frag.appendChild(el("div", "hint", "j/k move · Enter edit · y right · x not a dart · u restore · Esc close"));
  return frag;
}

function render() {
  const y = window.scrollY;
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
}

// ---- keyboard ----------------------------------------------------------

function typing() {
  const a = document.activeElement;
  return a && (a.tagName === "INPUT" || a.tagName === "SELECT" || a.tagName === "TEXTAREA");
}

document.addEventListener("keydown", ev => {
  if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
  if (ev.key === "Escape" && !typing() && (state.editing || state.adding)) {
    state.editing = null; state.adding = null; render(); return;
  }
  if (typing()) return;
  const tag = document.activeElement && document.activeElement.tagName;
  if (tag === "BUTTON" && (ev.key === "Enter" || ev.key.length === 1)) return;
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

refresh();
setInterval(poll, 1000);
</script>
</body>
</html>
"""
