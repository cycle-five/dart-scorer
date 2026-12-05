"""The label page served at ``/label``: click the true tip of every dart in the saved play frames.

``LABEL_JS`` holds the pure helpers (no DOM access, so node can run them);
``LABEL_SCRIPT`` is those plus the page's own script; ``LABEL_PAGE`` is the one
inline HTML document. Nothing is fetched from anywhere but the server itself,
and nothing polls. All dynamic text goes into the DOM through ``textContent``.
"""

LABEL_JS = r"""
// ---- pure helpers (no DOM) ------------------------------------------------

function toPicture(clientX, clientY, rect, natW, natH) {
  const dx = clientX - rect.left, dy = clientY - rect.top;
  if (dx < 0 || dy < 0 || dx >= rect.width || dy >= rect.height) return null;
  return [Math.round(dx * natW / rect.width * 100) / 100, Math.round(dy * natH / rect.height * 100) / 100];
}

function nearestTip(tips, x, y, reach) {
  let best = -1, bestD = Infinity;
  tips.forEach(function (t, i) {
    const d = Math.hypot(t[0] - x, t[1] - y);
    if (d <= reach && d < bestD) { best = i; bestD = d; }
  });
  return best;
}

function copyTips(tips) { return tips.map(function (t) { return [t[0], t[1]]; }); }

function sameTips(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i][0] !== b[i][0] || a[i][1] !== b[i][1]) return false;
  return true;
}

function startTips(frames, i) {
  const own = frames[i] && frames[i].label;
  if (own && own.state === "labelled") return {tips: copyTips(own.tips), carried: false};
  for (let j = i - 1; j >= 0; j--) {
    const l = frames[j].label;
    if (l && l.state === "labelled") return {tips: copyTips(l.tips), carried: true};
  }
  return {tips: [], carried: false};
}

function needsSave(frame, tips) {
  const l = frame.label;
  if (!l) return true;
  if (l.state === "labelled") return !sameTips(l.tips, tips);
  if (l.state === "excluded") return tips.length > 0;
  return true;
}

function enterAction(frame, tips, isLast, confirmed) {
  if (needsSave(frame, tips)) {
    const short = tips.length === 0 || (frame.expected !== null && tips.length < frame.expected);
    return short && !confirmed ? "confirm" : "save";
  }
  return isLast ? "next-round" : "next-frame";
}

function plural(n, word) { return n + " " + word + (n === 1 ? "" : "s"); }

function flagWords(flag) {
  return {"?": "very unsure", "~": "unsure", "!geo": "geometry disagreed"}[flag] || flag;
}

function rowNotes(label, positions) {
  if (!label) return [];
  if (label.state === "excluded") return [{kind: "ok", text: "skipped"}];
  const c = label.check;
  if (label.state !== "labelled" || !c) return [];
  const unit = c.calibrated ? "mm" : "px";
  let worst = null;
  c.darts.forEach(function (d) {
    const e = c.calibrated ? d.error_mm : d.error_px;
    if (e !== null && e !== undefined && (worst === null || e > worst)) worst = e;
  });
  const out = [{kind: "ok", text: plural(c.tips, "tip") + (worst === null ? "" : " · worst " + worst + " " + unit)}];
  c.darts.forEach(function (d) {
    const pos = positions && positions[d.dart_id] !== undefined && positions[d.dart_id] !== null ? positions[d.dart_id] : null;
    if (d.click === null) {
      out.push({kind: "warn", text: pos === null ? "no click near the " + d.segment + " dart" : "no click near dart " + pos + " (" + d.segment + ")"});
    } else if (d.agrees === false) {
      out.push({kind: "warn", text: (pos === null ? "" : "dart " + pos + ": ") + "click is in " + d.click_segment + ", the record says " + d.segment});
    }
  });
  if (c.expected !== null && c.tips !== c.expected) {
    out.push({kind: "warn", text: plural(c.tips, "tip") + ", the record expects " + c.expected});
  }
  return out;
}

// What each key does. The letters are the quick ones. The named keys exist because a
// keyboard-navigation browser extension takes the letters before the page sees them
// (x closes the tab); every action also has a button.
const KEY_ACTIONS = {
  "Enter": "act", " ": "act", "x": "skip", "Delete": "skip", "z": "undo", "Backspace": "undo", "u": "clear",
  "j": "next-frame", "ArrowDown": "next-frame", "ArrowRight": "next-frame",
  "k": "prev-frame", "ArrowUp": "prev-frame", "ArrowLeft": "prev-frame",
  "n": "next-round", "PageDown": "next-round", "p": "prev-round", "PageUp": "prev-round",
  "o": "open", "h": "history", "s": "stats", "Escape": "escape",
};
const ONCE_ACTIONS = ["act", "skip", "clear"];   // a held key never repeats these
function keyAction(key) {
  return Object.prototype.hasOwnProperty.call(KEY_ACTIONS, key) ? KEY_ACTIONS[key] : null;
}
"""

LABEL_PAGE_JS = r"""
// ---- the page ---------------------------------------------------------------
const FILTERS = [["all", "Everything"], ["reviewed", "Reviewed"], ["wrong", "Model was wrong"],
                 ["unsure", "Unsure"], ["unsure_right", "Unsure, was right"], ["unsure_wrong", "Unsure, was wrong"]];
const LENS_SPAN = 60;            // picture pixels across the lens
const LENS_PX = 360;             // css pixels across the lens
const COLOR = {new: "#6cb4ff", carried: "#ffffff", saved: "#4cd27a", model: "#ffb52e"};

const S = {
  sessions: [], session: "all", filter: "all", todo: true,
  queue: null,                   // {rounds, counts} from the server
  roundId: null, round: null, fi: 0,
  tips: [], kinds: [], dirty: false,
  confirming: false, saving: false, error: null, notice: null,
  img: "loading",                // loading | ok | missing
  nat: {w: 632, h: 557}, scale: 1, pointer: null,
  loading: true, offline: null,  // offline: the retry to run
};
const drafts = new Map();        // dart id -> {tips, kinds}: edits not yet saved
let seq = 0, qseq = 0;
const stash = new Map();         // dart id -> tips set aside by x, brought back by u

const $ = id => document.getElementById(id);
function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined && text !== null) n.textContent = text;
  return n;
}

async function api(method, path, body) {
  const opt = {method};
  if (method === "POST") { opt.headers = {"Content-Type": "application/json"}; opt.body = JSON.stringify(body || {}); }
  let r;
  try { r = await fetch(path, opt); }
  catch (e) { const err = new Error("cannot reach the server"); err.offline = true; throw err; }
  let data = null;
  try { data = await r.json(); } catch (e) { data = null; }
  if (!r.ok) throw new Error((data && data.error) || ("HTTP " + r.status));
  return data;
}

// ---- state helpers ------------------------------------------------------------

function shown() {
  if (!S.queue) return [];
  return S.queue.rounds.filter(r => !S.todo || r.done < r.frames || r.id === S.roundId);
}
function frames() { return S.round ? S.round.frames : []; }
function frame() { return frames()[S.fi] || null; }
function isLast() { return S.fi >= frames().length - 1; }
function isDone(f) { return !!f.label && (f.label.state === "labelled" || f.label.state === "excluded"); }
function imgUrl(f) { return "/api/darts/" + f.dart_id + "/frame"; }

// S.dirty means "touched since the frame opened"; unsaved() is the real question.
function baseline(f) {
  return f.label && f.label.state === "excluded" ? [] : startTips(frames(), S.fi).tips;
}
function unsaved() {
  const f = frame();
  return !!f && S.img !== "missing" && S.dirty && !sameTips(S.tips, baseline(f));
}
function positions() {
  const m = {};
  if (S.round) S.round.frames.concat(S.round.frameless).forEach(d => { m[d.dart_id] = d.position; });
  return m;
}

function leaveFrame() {
  const f = frame();
  if (!f) return;
  if (unsaved()) drafts.set(f.dart_id, {tips: copyTips(S.tips), kinds: S.kinds.slice()});
  else drafts.delete(f.dart_id);
}

function enterFrame(i) {
  leaveFrame();
  const fs = frames();
  S.fi = Math.max(0, Math.min(fs.length - 1, i));
  S.confirming = false; S.error = null; S.notice = null;
  const f = frame();
  if (!f) { S.tips = []; S.kinds = []; S.dirty = false; renderAll(); return; }
  const draft = drafts.get(f.dart_id);
  const set = !draft && !f.label && stash.get(f.dart_id);
  if (draft || set) {
    const d = draft || set;
    stash.delete(f.dart_id);
    S.tips = copyTips(d.tips); S.kinds = d.kinds.slice(); S.dirty = true;
  }
  else if (f.label && f.label.state === "excluded") { S.tips = []; S.kinds = []; S.dirty = false; }
  else {
    const st = startTips(fs, S.fi);
    S.tips = st.tips;
    S.kinds = st.tips.map(() => st.carried ? "carried" : "saved");
    S.dirty = false;
  }
  setImage(imgUrl(f));
  const nx = fs[S.fi + 1];
  if (nx) new Image().src = imgUrl(nx);
  renderAll();
}

function setImage(url) {
  const img = $("pic");
  if (img.getAttribute("src") === url && img.complete && img.naturalWidth > 0) { gotImage(); return; }
  S.img = "loading";
  $("stage").classList.remove("missing");
  img.setAttribute("src", url);
}
function gotImage() {
  const img = $("pic");
  $("stage").classList.remove("missing");
  S.img = "ok";
  S.nat = {w: img.naturalWidth, h: img.naturalHeight};
  fit(); renderSide(); draw();
}

// ---- loading ------------------------------------------------------------------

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
    leaveFrame();
    const mine = ++qseq;
    S.roundId = null; S.round = null; S.loading = true; renderAll();
    const q = await api("GET", "/api/label/rounds?filter=" + encodeURIComponent(S.filter) + "&session=" + encodeURIComponent(S.session));
    if (mine !== qseq) return;
    S.queue = q;
    S.loading = false;
    const list = shown();
    let pick = list.find(r => r.id === openId) || list.find(r => r.done < r.frames) || list[0];
    if (pick) await loadRound(pick.id); else { renderAll(); }
  });
}

async function loadRound(id) {
  const mine = ++seq;
  const round = await api("GET", "/api/label/rounds/" + id);
  if (mine !== seq) return;
  leaveFrame();
  S.roundId = id; S.round = round;
  const first = round.frames.findIndex(f => !isDone(f));
  S.fi = -1;
  enterFrame(first < 0 ? 0 : first);
}

function moveRound(step) {
  const list = shown();
  const i = list.findIndex(r => r.id === S.roundId);
  const nx = list[i + step];
  if (!nx) { S.notice = step > 0 ? "that was the last round in this list" : "this is the first round in this list"; renderSide(); return; }
  guard(() => loadRound(nx.id));
}

// ---- saving -------------------------------------------------------------------

function bumpCounts(round, oldLabel, newLabel) {
  const c = S.queue.counts;
  if (oldLabel && c[oldLabel.state] !== undefined) c[oldLabel.state]--;
  if (newLabel && c[newLabel.state] !== undefined) c[newLabel.state]++;
  const q = S.queue.rounds.find(r => r.id === round.id);
  if (q) q.done = round.frames.filter(isDone).length;
}

async function save(state, advance) {
  const f = frame();
  if (!f || S.saving) return;
  const round = S.round, idx = S.fi, wasConfirming = S.confirming, wasLast = isLast();
  S.saving = true; S.error = null; S.confirming = false;
  renderSide();
  const body = state === "labelled" ? {state, tips: S.tips, width: S.nat.w, height: S.nat.h} : {state};
  const where = "round " + round.number + ", frame " + (idx + 1);
  let r;
  try { r = await api("POST", "/api/label/frames/" + f.dart_id, body); }
  catch (e) {
    S.saving = false;
    stash.delete(f.dart_id);
    const msg = "Not saved: " + e.message + ". The tips are still here; press Enter to try again.";
    if (S.round === round && S.fi === idx) { S.error = msg; S.confirming = wasConfirming; }
    else S.notice = msg.replace("Not saved:", "Not saved (" + where + "):");
    renderAll();
    return;
  }
  // The owner may have moved on while the POST ran: write into the round it was for, by its index.
  round.frames[idx] = r.frame;
  bumpCounts(round, f.label, r.frame.label);
  S.saving = false;
  if (state === "labelled") stash.delete(f.dart_id);
  drafts.delete(f.dart_id);
  if (S.round !== round || S.fi !== idx) { renderAll(); return; }
  S.dirty = false;
  if (state === "labelled") S.kinds = S.tips.map(() => "saved");
  if (advance && !wasLast) enterFrame(idx + 1);
  else if (state === "cleared" || state === "excluded") {
    enterFrame(idx);
    if (state === "excluded" && advance) moveRound(1);   // nothing to read after a skip
  }
  else renderAll();
}

function act() {
  const f = frame();
  if (!f) return;
  if (S.img === "missing") { if (!isLast()) enterFrame(S.fi + 1); else moveRound(1); return; }
  switch (enterAction(f, S.tips, isLast(), S.confirming)) {
    case "confirm": S.confirming = true; renderSide(); break;
    case "save": save("labelled", true); break;
    case "next-frame": enterFrame(S.fi + 1); break;
    case "next-round": moveRound(1); break;
  }
}

function skip() {
  const f = frame();
  if (!f) return;
  if (f.label && f.label.state === "excluded" && !unsaved()) {   // already skipped: just go on
    if (!isLast()) enterFrame(S.fi + 1); else moveRound(1);
    return;
  }
  if (unsaved()) stash.set(f.dart_id, {tips: copyTips(S.tips), kinds: S.kinds.slice()});
  save("excluded", true);
}

// What each action does: the keys and the buttons both come through here.
function run(action) {
  if (action === "history") { location.href = "/"; return; }
  if (action === "stats") { location.href = "/#stats"; return; }
  if (!S.round) return;
  // Nothing is saved, skipped or cleared while the picture or a save is pending.
  if (ONCE_ACTIONS.includes(action) && (S.saving || S.img === "loading")) return;
  switch (action) {
    case "act": act(); return;
    case "escape": if (S.confirming) { S.confirming = false; renderSide(); } return;
    case "undo": undoTip(); return;
    case "skip": skip(); return;
    case "clear": if (frame() && frame().label) save("cleared", false); return;
    case "next-frame": if (!isLast()) enterFrame(S.fi + 1); return;
    case "prev-frame": if (S.fi > 0) enterFrame(S.fi - 1); return;
    case "next-round": moveRound(1); return;
    case "prev-round": moveRound(-1); return;
    case "open": location.href = "/?session=" + S.round.session_id + "&round=" + S.round.number; return;
  }
}

// ---- clicking -----------------------------------------------------------------

function touched() { S.dirty = true; S.confirming = false; S.error = null; S.notice = null; }
function addTip(p) { touched(); S.tips.push(p); S.kinds.push("new"); renderSide(); draw(); }
function removeTip(i) { if (i < 0 || S.saving) return; touched(); S.tips.splice(i, 1); S.kinds.splice(i, 1); renderSide(); draw(); }
function undoTip() {
  const i = S.kinds.lastIndexOf("new");
  if (i >= 0) removeTip(i);
}

function pointerPic(ev) {
  const img = $("pic");
  return toPicture(ev.clientX, ev.clientY, img.getBoundingClientRect(), S.nat.w, S.nat.h);
}

// ---- drawing ------------------------------------------------------------------

function marks() {
  const out = {tips: [], model: [], lines: []};
  S.tips.forEach((t, i) => out.tips.push({x: t[0], y: t[1], kind: S.kinds[i] || "new"}));
  const f = frame(), l = f && f.label;
  if (l && l.state === "labelled" && l.check && sameTips(S.tips, l.tips)) {
    l.check.darts.forEach(d => {
      out.model.push({x: d.model[0], y: d.model[1]});
      if (d.click) out.lines.push({x1: d.model[0], y1: d.model[1], x2: d.click[0], y2: d.click[1]});
    });
  }
  return out;
}

function stroke2(ctx, color, w, path) {
  ctx.lineWidth = w + 3; ctx.strokeStyle = "rgba(0,0,0,0.9)"; path(); ctx.stroke();
  ctx.lineWidth = w; ctx.strokeStyle = color; path(); ctx.stroke();
}

function mark(ctx, kind, x, y, r) {
  const color = COLOR[kind];
  ctx.setLineDash([]);
  if (kind === "model") {
    stroke2(ctx, color, 2, () => { ctx.beginPath(); ctx.moveTo(x, y - r); ctx.lineTo(x + r, y); ctx.lineTo(x, y + r); ctx.lineTo(x - r, y); ctx.closePath(); });
    return;
  }
  if (kind === "carried") ctx.setLineDash([4, 3]);
  stroke2(ctx, color, 2, () => { ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); });
  ctx.setLineDash([]);
  if (kind === "new") {
    stroke2(ctx, color, 2, () => { ctx.beginPath(); ctx.moveTo(x - r - 3, y); ctx.lineTo(x - 3, y); ctx.moveTo(x + 3, y); ctx.lineTo(x + r + 3, y); ctx.moveTo(x, y - r - 3); ctx.lineTo(x, y - 3); ctx.moveTo(x, y + 3); ctx.lineTo(x, y + r + 3); });
  } else if (kind === "saved") {
    ctx.fillStyle = "rgba(0,0,0,0.9)"; ctx.beginPath(); ctx.arc(x, y, 3.5, 0, Math.PI * 2); ctx.fill();
    ctx.fillStyle = color; ctx.beginPath(); ctx.arc(x, y, 2, 0, Math.PI * 2); ctx.fill();
  }
}

// Draw the marks on a canvas whose picture pixel (px, py) sits at (ox, oy), `k` canvas pixels per picture pixel.
function paint(ctx, m, k, ox, oy, r) {
  m.lines.forEach(l => stroke2(ctx, COLOR.model, 1.5, () => { ctx.beginPath(); ctx.moveTo(ox + l.x1 * k, oy + l.y1 * k); ctx.lineTo(ox + l.x2 * k, oy + l.y2 * k); }));
  m.model.forEach(t => mark(ctx, "model", ox + t.x * k, oy + t.y * k, r));
  m.tips.forEach(t => mark(ctx, t.kind, ox + t.x * k, oy + t.y * k, r));
}

function draw() {
  const cv = $("marks"), ctx = cv.getContext("2d");
  ctx.setTransform(1, 0, 0, 1, 0, 0);
  ctx.clearRect(0, 0, cv.width, cv.height);
  if (S.img !== "ok") { drawLens(); return; }
  const dpr = cv.width / cv.clientWidth;
  ctx.scale(dpr, dpr);
  paint(ctx, marks(), S.scale, 0, 0, 8);
  drawLens();
}

function drawLens() {
  const cv = $("lens"), ctx = cv.getContext("2d");
  const dpr = cv.width / LENS_PX;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.fillStyle = "#000"; ctx.fillRect(0, 0, LENS_PX, LENS_PX);
  const p = S.pointer;
  if (S.img !== "ok" || !p) {
    ctx.fillStyle = "#7f8696"; ctx.font = "14px ui-monospace, monospace"; ctx.textAlign = "center";
    ctx.fillText(S.img === "ok" ? "move the pointer over the picture" : "no picture", LENS_PX / 2, LENS_PX / 2);
    return;
  }
  const k = LENS_PX / LENS_SPAN, half = LENS_SPAN / 2;
  ctx.drawImage($("pic"), p[0] - half, p[1] - half, LENS_SPAN, LENS_SPAN, 0, 0, LENS_PX, LENS_PX);
  paint(ctx, marks(), k, LENS_PX / 2 - p[0] * k, LENS_PX / 2 - p[1] * k, 11);
  const c = LENS_PX / 2, gap = 6, arm = 26;
  const cross = () => {
    ctx.beginPath();
    ctx.moveTo(c - gap - arm, c); ctx.lineTo(c - gap, c); ctx.moveTo(c + gap, c); ctx.lineTo(c + gap + arm, c);
    ctx.moveTo(c, c - gap - arm); ctx.lineTo(c, c - gap); ctx.moveTo(c, c + gap); ctx.lineTo(c, c + gap + arm);
  };
  ctx.lineCap = "butt";
  ctx.lineWidth = 3; ctx.strokeStyle = "rgba(0,0,0,0.55)"; cross(); ctx.stroke();
  ctx.lineWidth = 1.5; ctx.strokeStyle = "#ffffff"; cross(); ctx.stroke();
  const l = $("lensxy");
  l.textContent = p[0].toFixed(2) + ", " + p[1].toFixed(2);
}

function fit() {
  const col = $("stagecol"), img = $("pic");
  const top = col.getBoundingClientRect().top + window.scrollY;
  const narrow = window.innerWidth < 832;
  const availW = narrow ? col.clientWidth : window.innerWidth - 380 - 32 - 19 - 20;
  const availH = Math.max(320, window.innerHeight - top - 10);
  const sc = Math.min(availW / S.nat.w, availH / S.nat.h, 2);
  S.scale = sc;
  const w = Math.floor(S.nat.w * sc), h = Math.floor(S.nat.h * sc);
  img.style.width = w + "px"; img.style.height = h + "px";
  const st = $("stage"); st.style.width = w + "px"; st.style.height = h + "px";
  const cv = $("marks"), dpr = window.devicePixelRatio || 1;
  cv.style.width = w + "px"; cv.style.height = h + "px";
  cv.width = Math.round(w * dpr); cv.height = Math.round(h * dpr);
}

// ---- building the bar and the side ------------------------------------------------

function renderBar() {
  const bar = $("bar");
  bar.replaceChildren();
  const tabs = el("span", "tabs");
  [["History", "/"], ["Stats", "/#stats"], ["Label", null]].forEach(([label, href]) => {
    if (href === null) tabs.appendChild(el("a", "tab on", label));
    else { const a = el("a", "tab", label); a.href = href; tabs.appendChild(a); }
  });
  bar.appendChild(tabs);
  const chips = el("span", "chips");
  FILTERS.forEach(([name, label]) => {
    const b = el("button", S.filter === name ? "on" : "", label);
    b.addEventListener("click", () => { b.blur(); if (S.filter !== name) { S.filter = name; renderBar(); loadQueue(); } });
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
  sel.addEventListener("change", () => { S.session = sel.value; sel.blur(); renderBar(); loadQueue(); });
  bar.appendChild(sel);
  const todo = el("button", S.todo ? "on" : "", "to do only");
  todo.addEventListener("click", () => {
    todo.blur(); S.todo = !S.todo; renderBar();
    if (S.round) { renderSide(); return; }
    const first = shown()[0];
    if (first) guard(() => loadRound(first.id)); else renderAll();
  });
  bar.appendChild(todo);
  bar.appendChild(el("span", "progress", "")).id = "progress";
  renderProgress();
}

function sessionLabel(s) {
  const t = new Date(s.started_at * 1000).toLocaleString("en-GB", {
    weekday: "short", day: "numeric", month: "short", hour: "2-digit", minute: "2-digit", hourCycle: "h23"});
  return t + (s.ended_at === null ? " · live" : "");
}

function renderProgress() {
  const p = $("progress");
  if (!p) return;
  if (!S.queue) { p.textContent = ""; return; }
  const list = shown(), i = list.findIndex(r => r.id === S.roundId), c = S.queue.counts;
  p.textContent = (i >= 0 ? "round " + (i + 1) + " of " + list.length + " · " : plural(list.length, "round") + " · ")
    + plural(c.labelled, "frame") + " labelled · " + c.excluded + " skipped";
}

function stateText(f) {
  if (f.dart_id === (frame() && frame().dart_id) && unsaved()) return ["unsaved", "warn"];
  const l = f.label;
  if (!l) return ["no label", "dim"];
  if (l.state === "excluded") return ["skipped", "dim"];
  return ["labelled · " + plural(l.tips.length, "tip"), "ok"];
}

function renderSide() {
  renderProgress();
  const side = $("status");
  side.replaceChildren();
  const f = frame();
  if (S.offline) {
    const b = el("div", "banner", "cannot reach the server. ");
    const r = el("button", null, "retry"); r.addEventListener("click", () => S.offline());
    b.appendChild(r); side.appendChild(b);
  }
  if (S.error) side.appendChild(el("div", "banner", S.error));
  if (S.notice) side.appendChild(el("div", "note", S.notice));
  if (f && S.img === "missing") side.appendChild(el("div", "banner", "The frame file is missing. It can only be skipped (x)."));
  else if (f) {
    const exp = f.expected === null ? "" : " · the record expects " + f.expected;
    side.appendChild(el("div", "count", plural(S.tips.length, "tip") + exp));
    if (S.kinds.some(k => k === "carried")) side.appendChild(el("div", "note", "Carried from an earlier frame. Add the new dart's tip, then Enter."));
  }
  if (S.confirming && f) {
    const why = S.tips.length === 0 ? "No tips on this frame" : "Only " + S.tips.length + " of " + plural(f.expected, "tip");
    side.appendChild(el("div", "confirm", why + ". Enter saves it anyway, Esc keeps clicking."));
  }
  if (S.saving) side.appendChild(el("div", "note", "saving…"));

  const list = $("frames");
  list.replaceChildren();
  const rl = $("roundline");
  const sess = S.round && S.sessions.find(x => x.id === S.round.session_id);
  rl.textContent = S.round ? (sess ? sessionLabel(sess) + " · " : "") + "round " + S.round.number : "";
  frames().forEach((fr, i) => {
    const row = el("div", "fr" + (i === S.fi ? " sel" : ""));
    row.dataset.i = String(i);
    const head = el("div", "frhead");
    head.appendChild(el("span", "pos", fr.position === null ? "·" : String(fr.position)));
    head.appendChild(el("span", "name", fr.name));
    head.appendChild(el("span", "st " + fr.status, fr.status));
    const extra = [];
    if (fr.model_segment !== fr.segment) extra.push("model said " + fr.model_name);
    if (fr.flag) extra.push(flagWords(fr.flag));
    head.appendChild(el("span", "extra", extra.join(" · ")));
    const [text, cls] = stateText(fr);
    head.appendChild(el("span", "lab " + cls, text));
    row.appendChild(head);
    const notes = i === S.fi && unsaved() ? [] : rowNotes(fr.label, positions()).filter(n => n.text !== "skipped");
    notes.forEach(n => row.appendChild(el("div", "rn " + n.kind, n.text)));
    row.addEventListener("click", () => enterFrame(i));
    list.appendChild(row);
  });
  const fl = $("frameless");
  fl.replaceChildren();
  if (S.round) S.round.frameless.forEach(d => {
    fl.appendChild(el("div", "note", "dart " + d.position + " · " + d.name + " · "
      + (d.status === "added" ? "added by hand, " : "") + "no frame of its own: click it in the later frames"));
  });
}

function renderAll() {
  const empty = $("empty");
  const hasRound = !!S.round;
  $("work").style.display = hasRound ? "" : "none";
  empty.style.display = hasRound ? "none" : "";
  if (!hasRound) {
    let msg = "";
    if (S.offline) msg = "cannot reach the server.";
    else if (S.loading) msg = "loading…";
    else if (S.queue && S.queue.rounds.length === 0) msg = "Nothing matches this filter.";
    else if (S.queue) msg = "Everything in this filter is done.";
    empty.replaceChildren(el("div", S.offline ? "banner" : null, msg));
    if (S.offline) { const r = el("button", null, "retry"); r.addEventListener("click", () => S.offline()); empty.appendChild(r); }
    if (S.notice) empty.appendChild(el("div", "banner", S.notice));
    renderProgress();
    return;
  }
  fit(); renderSide(); draw();
}

// ---- events -------------------------------------------------------------------

function wire() {
  const img = $("pic"), stage = $("stage");
  img.addEventListener("load", gotImage);
  img.addEventListener("error", () => { $("stage").classList.add("missing"); S.img = "missing"; S.tips = []; S.kinds = []; S.dirty = false; renderSide(); draw(); });
  let queued = false;
  stage.addEventListener("mousemove", ev => {
    S.pointer = pointerPic(ev);
    if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; drawLens(); }); }
  });
  stage.addEventListener("click", ev => {
    if (ev.button !== 0 || S.img !== "ok" || S.saving) return;
    const p = pointerPic(ev);
    if (p) addTip(p);
  });
  stage.addEventListener("contextmenu", ev => {
    ev.preventDefault();
    const p = pointerPic(ev);
    if (!p || S.img !== "ok") return;
    removeTip(nearestTip(S.tips, p[0], p[1], Math.max(6, 24 / S.scale)));
  });
  window.addEventListener("resize", () => { if (S.round) { fit(); draw(); } });
  $("actions").addEventListener("click", ev => {
    const b = ev.target.closest("button[data-act]");
    if (!b) return;
    b.blur();                     // or the next Enter would press this button again
    run(b.dataset.act);
  });
}

document.addEventListener("keydown", ev => {
  if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
  const a = document.activeElement, tag = a && a.tagName;
  if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
  if ((tag === "BUTTON" || tag === "A") && (ev.key === "Enter" || ev.key === " ")) return;
  const action = keyAction(ev.key);
  if (action === null) return;
  if (action === "escape") { if (S.confirming) { ev.preventDefault(); run(action); } return; }
  if (!S.round && action !== "history" && action !== "stats") return;
  ev.preventDefault();
  // Holding a key must never label a queue: these act once per press.
  if (ev.repeat && ONCE_ACTIONS.includes(action)) return;
  run(action);
});

window.addEventListener("beforeunload", ev => {
  if (unsaved() || drafts.size) { ev.preventDefault(); ev.returnValue = ""; }
});

wire();
guard(async () => {
  try { const s = await api("GET", "/api/sessions"); S.sessions = s.sessions; } catch (e) { if (e.offline) throw e; }
  renderBar();
  await loadQueue();
});
"""

LABEL_SCRIPT = '"use strict";\n' + LABEL_JS + LABEL_PAGE_JS

LABEL_CSS = r"""
:root {
  --bg: #12141a; --panel: #1b1e27; --line: #2b3040; --fg: #e6e8ee; --dim: #7f8696;
  --amber: #ffb52e; --green: #4cd27a; --red: #ff5a5a; --blue: #6cb4ff; --sel: #262b3a;
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--bg); color: var(--fg);
  font: 16px/1.4 ui-monospace, "DejaVu Sans Mono", Menlo, Consolas, monospace;
}
#root { padding: 0.6rem 1rem 0.5rem; }
#bar {
  display: flex; flex-wrap: wrap; gap: 0.5rem 1rem; align-items: center;
  padding: 0.3rem 0 0.6rem; border-bottom: 1px solid var(--line);
}
.tabs, .chips { display: inline-flex; gap: 0.4rem; flex-wrap: wrap; }
select, button, a.tab {
  font: inherit; color: var(--fg); background: var(--panel);
  border: 1px solid var(--line); border-radius: 4px; padding: 0.15rem 0.6rem; text-decoration: none;
}
button, a.tab { cursor: pointer; }
button:hover, a.tab:hover { border-color: var(--dim); }
button.on, a.tab.on { border-color: var(--amber); color: var(--amber); }
select:focus, button:focus-visible, a.tab:focus-visible { outline: 2px solid var(--blue); outline-offset: 1px; }
.progress { color: var(--dim); margin-left: auto; }
#work { display: grid; grid-template-columns: max-content 380px; justify-content: start; gap: 1.2rem; padding-top: 0.7rem; align-items: start; }
#stage { position: relative; background: #000; line-height: 0; }
#stage.missing #pic { visibility: hidden; }
#pic { display: block; user-select: none; -webkit-user-drag: none; }
#marks { position: absolute; left: 0; top: 0; cursor: crosshair; pointer-events: none; }
#stage { cursor: crosshair; }
#side { position: sticky; top: 0.6rem; }
#lens { display: block; width: 360px; height: 360px; border: 1px solid var(--line); background: #000; }
.lensinfo { display: flex; justify-content: space-between; color: var(--dim); font-size: 0.8em; padding: 0.2rem 0 0.5rem; }
.convention { color: var(--dim); font-size: 0.8em; padding: 0 0 0.6rem; }
#status > div { padding: 0.1rem 0; }
.count { color: var(--fg); }
.note { color: var(--dim); font-size: 0.85em; }
.banner { color: var(--red); }
.confirm { color: var(--amber); font-weight: bold; }
#roundline { margin-top: 0.6rem; color: var(--dim); font-size: 0.85em; padding-bottom: 0.2rem; }
#frames { border-top: 1px solid var(--line); }
.fr { padding: 0.3rem 0.5rem; border-left: 3px solid transparent; border-bottom: 1px solid var(--line); cursor: pointer; }
.fr:hover { background: var(--panel); }
.fr.sel { background: var(--sel); border-left-color: var(--blue); }
.frhead { display: flex; flex-wrap: wrap; gap: 0 1ch; align-items: baseline; }
.frhead .pos { color: var(--dim); }
.frhead .st { color: var(--dim); font-size: 0.85em; }
.frhead .st.confirmed { color: var(--green); }
.frhead .st.corrected, .frhead .st.added { color: var(--blue); }
.frhead .st.deleted { color: var(--red); }
.frhead .extra { color: var(--amber); font-size: 0.85em; }
.frhead .lab { margin-left: auto; font-size: 0.85em; }
.ok { color: var(--green); }
.warn { color: var(--amber); }
.dim { color: var(--dim); }
.rn { font-size: 0.85em; padding-left: 2ch; }
#frameless { margin-top: 0.5rem; }
#empty { color: var(--dim); padding: 3rem 0; }
.hint { color: var(--dim); font-size: 0.75em; margin-top: 1rem; }
.hint + .hint { margin-top: 0.4rem; }
#actions { display: flex; flex-wrap: wrap; gap: 0.35rem; margin: 0.6rem 0 0.2rem; }
#actions button { font-size: 0.8em; padding: 0.15rem 0.5rem; }
@media (max-width: 52rem) { #work { grid-template-columns: 1fr; } #side { position: static; } }
"""

LABEL_HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Label</title>
<style>@@CSS@@</style>
</head>
<body>
<div id="root">
<div id="bar"></div>
<div id="empty">loading…</div>
<div id="work" style="display:none">
  <div id="stagecol"><div id="stage"><img id="pic" alt="the saved frame"><canvas id="marks"></canvas></div></div>
  <div id="side">
    <canvas id="lens" width="720" height="720"></canvas>
    <div class="lensinfo"><span>6x</span><span id="lensxy"></span></div>
    <div class="convention">Click where the steel point enters the board, not the end of the barrel.</div>
    <div id="status"></div>
    <div id="actions">
      <button data-act="act" title="Enter or Space">Save and go on</button>
      <button data-act="skip" title="x or Delete">Skip</button>
      <button data-act="undo" title="z or Backspace">Undo tip</button>
      <button data-act="clear" title="u">Clear label</button>
      <button data-act="prev-frame" title="k or the left arrow">&lsaquo; Frame</button>
      <button data-act="next-frame" title="j or the right arrow">Frame &rsaquo;</button>
      <button data-act="prev-round" title="p or PageUp">&lsaquo; Round</button>
      <button data-act="next-round" title="n or PageDown">Round &rsaquo;</button>
      <button data-act="open" title="o">Open in History</button>
    </div>
    <div id="roundline"></div>
    <div id="frames"></div>
    <div id="frameless"></div>
    <div class="hint">click add a tip · right-click remove the nearest · Enter or Space save and go on · x or Delete skip · z or Backspace undo · u clear · j/k or arrows frame · n/p or PageDown/PageUp round · o open in history · h history · s stats</div>
    <div class="hint">If a browser extension takes the letter keys (x closing the tab), use the buttons or the named keys, or tell the extension to leave this address alone.</div>
  </div>
</div>
</div>
<script>
@@SCRIPT@@
</script>
</body>
</html>
"""

LABEL_PAGE = LABEL_HTML.replace("@@CSS@@", LABEL_CSS).replace("@@SCRIPT@@", LABEL_SCRIPT)
