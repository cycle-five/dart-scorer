"""The page served at ``/live``: one page for a whole session of play.

The overlay's board page in a frame of its own, beside it the round being
thrown (large), its corrections, and the session's earlier rounds. Every number
comes from the record; the state the board page hands on (``postMessage``) only
says when to read it, whether the darts were pulled and what the picture check
warns about. ``LIVE_JS`` holds the decisions, with no DOM, so node can test it;
it needs ``roundforms.ROUND_JS`` in front of it. No external requests, and all
dynamic text goes into the DOM through ``textContent``.
"""

from .labelkit import KIT_CSS, KIT_SCRIPT
from .roundforms import FORMS_CSS, FORMS_JS, ROUND_JS

LIVE_JS = r"""
function liveDarts(round) { return round.darts.filter(d => d.status !== "deleted"); }

// The rounds as the page shows them. `top` is the newest round with a dart, deleted ones
// included; `earlier` the others with a live dart or an open form (`open`: their ids), newest
// first. `pulled`: top still has a dart but the scorer's round has none. `state` is the
// board page's, null without a scorer.
function liveRounds(session, state, open) {
  const rounds = session ? [...session.rounds].sort((a, b) => b.number - a.number) : [];
  const top = rounds.find(r => r.darts.length) || null;
  const earlier = rounds.filter(r => r !== top && (liveDarts(r).length || open.includes(r.id)));
  const pulled = !!(top && liveDarts(top).length && state && state.session_id === session.id &&
                    !state.round.darts.length);
  return { top, earlier, pulled, waiting: !rounds.length };
}

// What a dart's row says: its short name, its colour and a word.
function rowView(dart) {
  const labelled = dart.label === "labelled";
  let tone = "plain", word = labelled ? "labelled" : "";
  if (dart.click) {       // an unsure one keeps its amber number
    tone = dart.needs_review ? "unsure" : "differs";
    word = "label says " + shortSegment(dart.click.segment);
  } else if (dart.needs_review) {
    tone = "unsure"; word = "unsure";
  } else if (dart.status === "confirmed" || dart.status === "corrected" || dart.status === "added") {
    tone = "ok"; word = labelled ? "\u2713 labelled" : "\u2713";
  }
  return { name: shortSegment(dart.segment), tone, word };
}

// How many of these rounds still have something to label.
function leftToLabel(rounds) {
  return rounds.filter(r => r.label && r.label.round !== "labelled" && r.label.round !== "none").length;
}

// What to do when the server's session is not the one shown. `busy`: unsaved points or a form
// with something in it.
function sessionStep(shown, wanted, busy) {
  if (wanted === null || wanted === shown) return "stay";
  return shown !== null && busy ? "tell" : "move";
}

// The words of a round's label button, and whether it has something left to label.
function labelButtonView(label) {
  const status = label ? label.round : "none";
  return { words: status === "labelled" ? "Label again" : "Label this round",
           left: status !== "labelled" && status !== "none" };
}

// Whether an Enter `since` ms after one in a field at the side is dropped: it is the second of a
// double tap and was meant for the field, which may be gone by now, not for the label kit.
function swallowsEnter(since, inField) { return !inField && since < 500; }

// Changes when a round's darts do: one added, removed, restored or moved.
function dartsMark(round) { return round.darts.map(d => d.id + ":" + d.status).join(" "); }

// The line over the list; "all labelled" only when every round's status is known.
function leftWords(rounds) {
  const left = leftToLabel(rounds);
  if (left) return left + " to label";
  return rounds.length && rounds.every(r => r.label) ? "all labelled" : "";
}
"""

LIVE_UI_JS = r"""
const S = {
  session: null, sessionId: null,
  version: null, offline: false,
  board: undefined,              // the board page's state; null: it has none; undefined: not heard yet
  boardKey: null,
  edits: new Map(),              // dart id -> the form of its controls, {text}
  adds: new Map(),               // round id -> the add form, {text, pos, tick}
  expanded: new Set(),           // ids of earlier rounds shown dart by dart
  errors: {},                    // "d<dart>" / "r<round>" -> message
  refused: {},                   // "d<dart>" of a refused restore -> its round's darts then
  warnings: [],                  // what the warning bar shows
  newSession: false,             // the scorer started one while a form was open
  failed: false,                 // the last read failed: the next poll reads again
  forms: 0,                      // numbers the form objects, to tell one from another
  kit: null, kitRound: null,     // the label kit in the board's place, and the round it is on
  build: null, outdated: false,  // the scorer's build as first heard; it has changed since
  pictureTick: 0,                // counts the rounds' pictures that arrived
  drawnTick: 0,                  // the count at the last redraw
  focusKey: null,                // data-fk to focus after the next render
};
const $ = id => document.getElementById(id);
const board = $("board");

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined && text !== null) n.textContent = text;
  return n;
}
function button(cls, text, press) {
  const b = el("button", cls, text);
  b.type = "button";
  b.addEventListener("click", press);
  return b;
}

// ---- reading the record ------------------------------------------------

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

function unsaved() { return !!S.kit && S.kit.hasUnsaved(); }
// Something would be lost: the page stays on its session until it is saved or closed.
function busy() {
  return unsaved() || [...S.edits.values(), ...S.adds.values()].some(f => !isEmpty(f));
}

// A new build of the scorer brings a new page: once nothing is unsaved and no form is open.
function reloadWhenSafe() {
  if (S.outdated && !unsaved() && !S.edits.size && !S.adds.size) location.reload();
}

// One read at a time; a call during one makes it read once more.
let refreshing = null, refreshAgain = false;
function refresh() {
  if (refreshing) { refreshAgain = true; return refreshing; }
  refreshing = (async () => {
    do { refreshAgain = false; await refreshOnce(); } while (refreshAgain);
  })().finally(() => { refreshing = null; });
  return refreshing;
}

async function refreshOnce() {
  try {
    const v = await api("GET", "/api/version");      // first, so a change while reading is seen
    const newest = (await api("GET", "/api/sessions")).default;
    const step = id => sessionStep(S.sessionId, id, busy());
    const id = step(newest) === "move" ? newest : S.sessionId;
    const session = id === null ? null : await api("GET", "/api/sessions/" + id);
    if (step(id) === "tell") { refreshAgain = true; return; }   // busy since the read began
    if (id !== S.sessionId) { S.expanded.clear(); S.errors = {}; }
    S.session = session;
    S.sessionId = id;
    S.newSession = newest !== id;
    S.version = v.version;
    S.offline = false;
    S.failed = false;
  } catch (e) {
    readFailed(e);
  }
  render();
}

// Stopped only when the server cannot be reached: an answer with a status is one failed read.
// Either way what is shown stays and the next poll reads again.
function readFailed(e) {
  S.offline = !e.status;
  S.failed = true;
  S.version = null;
}

async function poll() {
  try {
    if (!refreshing) {
      const v = await api("GET", "/api/version");
      if (S.offline || v.version !== S.version) await refresh();
    }
  } catch (e) {
    const was = S.offline;
    readFailed(e);
    if (was !== S.offline) render();
  }
  // the kit can lose its unsaved points (undo, discard) without telling anyone
  if (S.newSession && !busy() && !S.failed) refresh();
  reloadWhenSafe();
  setTimeout(poll, 1000);
}

// The board page says when its state arrives, so the rounds are read at once.
window.addEventListener("message", ev => {
  if (ev.origin !== location.origin || ev.source !== board.contentWindow) return;
  if (!ev.data || ev.data.source !== "dartscorer-board") return;
  const st = ev.data.state;
  if (st === null) {
    if (S.board === null) return;          // said again while the scorer is down
    S.board = null;
    render();
    return;
  }
  S.board = st;
  if (S.build === null) S.build = st.build;
  else if (st.build !== S.build) S.outdated = true;
  const key = JSON.stringify([st.session_id, st.round, st.ended]);
  const changed = key !== S.boardKey;
  S.boardKey = key;
  render();
  if (changed) refresh();
});

// While the tab is hidden the board page lets its connection go: what it said last grows old.
document.addEventListener("visibilitychange", () => {
  if (document.hidden) { S.board = undefined; render(); }
});

// ---- actions -----------------------------------------------------------

// The round of "d<dart>" or "r<round>".
function roundOfKey(key) {
  const id = Number(key.slice(1));
  if (key.charAt(0) === "r") return id;
  const r = S.session && S.session.rounds.find(r => r.darts.some(d => d.id === id));
  return r ? r.id : null;
}

// Whether it worked; a failure is shown under key.
async function post(key, path, body, done) {
  const round = roundOfKey(key);
  try {
    await api("POST", path, body);
    delete S.errors[key];
    if (done) done();
    if (S.kit && round === S.kitRound) S.kit.roundChanged();
  } catch (e) {
    S.errors[key] = e.status >= 400 && e.status < 500 ? e.message : "request failed: " + e.message;
    render();
    if (path.endsWith("/restore")) {   // its line goes when the round's darts change
      await refresh();
      const r = S.session && S.session.rounds.find(r => r.id === round);
      if (r) S.refused[key] = dartsMark(r);
    }
    return false;
  }
  await refresh();
  return true;
}

function closeFix(id) { S.edits.delete(id); delete S.errors["d" + id]; }
function closeAdd(id) { S.adds.delete(id); delete S.errors["r" + id]; }

const forms = RoundForms({
  el, post, render, refresh,
  renderSoon: () => { S.pictureTick += 1; render(); },
  closeFix: d => closeFix(d.id),
  closeAdd: r => closeAdd(r.id),
  focus: key => { S.focusKey = key; },
});

// Whether the owner has put nothing into a form: no text, and an add form's place and tick as opened.
function isEmpty(form) { return !form.text && (form.pos === undefined || (form.pos === "last" && form.tick)); }

// Empty forms make way for the one being opened; what was typed or chosen stays.
function closeEmpty() {
  for (const [id, f] of [...S.edits]) if (isEmpty(f)) closeFix(id);
  for (const [id, f] of [...S.adds]) if (isEmpty(f)) closeAdd(id);
}
function toggleFix(dart) {
  if (S.edits.has(dart.id)) closeFix(dart.id);
  else {
    closeEmpty();
    S.edits.set(dart.id, { text: "", id: ++S.forms });
    S.focusKey = forms.fixKey(dart);
  }
  render();
}
function openAdd(round) {
  closeEmpty();
  S.adds.set(round.id, { ...forms.openAdd(round), id: ++S.forms });
  S.focusKey = forms.addKey(round);
  render();
}
function toggleRound(round) {
  if (S.expanded.has(round.id)) {
    S.expanded.delete(round.id);
    for (const d of round.darts) closeFix(d.id);
    closeAdd(round.id);
  } else {
    S.expanded.add(round.id);
  }
  render();
}

// ---- labelling: the kit in the board's place -----------------------------

// Nothing is left that Enter or Space would press; a field at the side keeps the focus.
function blur() {
  const a = document.activeElement;
  if (a && !(a.matches("input, select") && document.querySelector("aside").contains(a))) a.blur();
}

function mountKit(roundId) {
  blur();
  board.inert = true;
  const box = $("kitbox");
  box.hidden = false;               // the kit needs a size as it mounts
  S.kitRound = roundId;
  S.kit = LabelKit.mount(box, {
    roundId, editable: true,
    lastLabel: "Save, back to the live board",
    onDone: closeKit, onClose: closeKit,
    onSaved: () => { refresh(); },
  });
  render();
}
function closeKit() {
  if (!S.kit) return;
  S.kit.destroy();
  S.kit = null; S.kitRound = null;
  $("kitbox").hidden = true;
  board.inert = false;
  blur();
  render();
  reloadWhenSafe();
}
// Opening another round asks about unsaved points first.
function openKit(roundId) {
  if (!S.kit) mountKit(roundId);
  else if (roundId !== S.kitRound) S.kit.leave(() => { closeKit(); mountKit(roundId); });
}
window.addEventListener("beforeunload", ev => {
  if (!unsaved()) return;
  ev.preventDefault();
  ev.returnValue = "";
});

// To the scorer's new session, dropping the open forms; the kit asks about its points.
function goToNewSession() {
  const go = () => {
    S.edits.clear(); S.adds.clear();
    closeKit();
    refresh();
  };
  if (S.kit) S.kit.leave(go); else go();
}

$("dismiss").addEventListener("click", () => {
  api("POST", "/api/live/dismiss-warning").then(() => {
    if (S.board) S.board.warnings = [];
    S.warnings = [];                 // the owner's own dismiss acts at once
    render();
  }).catch(() => { /* still shown: it can be pressed again */ });
});

// window, capturing: before the kit's own listener on the document.
let fieldEnter = -Infinity;
window.addEventListener("keydown", ev => {
  if (ev.key !== "Enter") return;
  const inField = ev.target.tagName === "INPUT";
  if (inField) fieldEnter = performance.now();
  else if (S.kit && swallowsEnter(performance.now() - fieldEnter, inField)) {
    ev.preventDefault();
    ev.stopPropagation();
  }
}, true);

// A mouse click leaves no button focused, so Enter or Space cannot press it again by accident.
document.addEventListener("click", ev => {
  const b = ev.detail && ev.target.closest && ev.target.closest("button");
  if (b) b.blur();
}, true);

// ---- building the page -------------------------------------------------

// Makes box's children those of `parts`, each {key, sig, build, parts?}. A child whose sig is
// unchanged is left where it is, untouched, so focus, a half-made click and an open list
// survive a redraw around it.
function sync(box, parts) {
  const wanted = new Set(parts.map(p => p.key));
  for (const n of [...box.children]) if (!wanted.has(n.dataset.key)) n.remove();
  const have = new Map([...box.children].map(n => [n.dataset.key, n]));
  parts.forEach((p, i) => {
    let n = have.get(p.key);
    if (!n || n.partSig !== p.sig) {
      const made = p.build();
      made.dataset.key = p.key;
      made.partSig = p.sig;
      if (n) n.replaceWith(made);
      n = made;
    }
    if (box.children[i] !== n) box.insertBefore(n, box.children[i] || null);
    if (p.parts) sync(n, p.parts);
  });
}
function part(key, data, build, parts) { return { key, sig: JSON.stringify(data), build, parts }; }

function errorPart(key) {
  const text = S.errors[key];
  return text ? [part("err-" + key, text, () => el("div", "err", text))] : [];
}

// One dart: its row, its error and, when open, its controls. `big`: the round being thrown.
function dartParts(dart, place, big, many) {
  const view = rowView(dart), open = S.edits.has(dart.id);
  const cls = (big ? "slot" + (many ? " many" : "") : "mini") + " " + view.tone + (open ? " sel" : "");
  const out = [part("d" + dart.id, [place, view, cls], () => {
    const b = button(cls, null, () => toggleFix(dart));
    b.dataset.fk = "slot-" + dart.id;
    const word = el("span", "st");
    if (view.tone === "ok") word.append(el("span", "tick", "\u2713"), view.word.slice(1));
    else word.textContent = view.word;
    b.append(el("span", "n", String(place)), el("span", "name", view.name), word);
    return b;
  })].concat(errorPart("d" + dart.id));
  if (open) {
    const form = S.edits.get(dart.id);
    out.push(part("x" + dart.id, [form.id, dart.click ? dart.click.segment : null], () => {
      const box = el("div", "edit");
      box.appendChild(forms.fix(dart, form));
      return box;
    }));
  }
  return out;
}

// A dart marked "not a dart": a small struck line.
function deletedParts(round) {
  const out = [];
  for (const d of round.darts) {
    if (d.status !== "deleted") continue;
    out.push(part("g" + d.id, d.name, () => {
      const line = el("div", "gone");
      line.append(el("s", null, d.name), el("span", null, "not a dart"), forms.restore(d));
      return line;
    }));
    out.push(...errorPart("d" + d.id));
  }
  return out;
}

function missedButton(round) {
  const b = button(null, "Missed a dart", () => openAdd(round));
  b.disabled = !round || liveDarts(round).length >= 3;
  return b;
}

function addPart(round, pulled) {
  const form = S.adds.get(round.id);
  const live = liveDarts(round).length;
  return part("add" + round.id, [form.id, form.pos, round.picture, live, S.pictureTick, pulled], () => {
    const box = el("div", "add");
    if (pulled) box.appendChild(el("div", "note", "to round " + round.number + ", already pulled"));
    if (live >= 3) box.appendChild(el("div", "note", "the round is full"));
    box.appendChild(forms.add(round, form));
    return box;
  });
}

// A part of its own: it is rebuilt only when what it says changes, not as each dart lands.
function labelPart(round) {
  const view = labelButtonView(round && round.label);
  const none = !round || !!(round.label && round.label.round === "none");
  return part("label", [round && round.id, view, none], () => {
    const b = button(view.left ? "primary" : null, view.words, () => openKit(round.id));
    b.disabled = none;
    return b;
  });
}

function roundParts(v) {
  const top = v.top;
  const live = top ? liveDarts(top) : [];
  const number = top ? top.number : S.session ? 1 : null;
  const status = v.pulled ? "pulled, waiting for your next throw"
    : (!top || !top.darts.length) && S.session ? "waiting for the first dart" : "";
  const parts = [];
  if (S.newSession) {
    parts.push(part("new", 1, () => {
      const note = el("div", "note new");
      note.append(el("span", null, "the scorer started a new session"),
                  button(null, "go to it", goToNewSession));
      return note;
    }));
  }
  parts.push(part("head", [number, status], () => {
    const head = el("div", "rhead");
    head.append(el("b", null, number === null ? "No session yet" : "Round " + number),
                el("span", null, status));
    return head;
  }));
  for (let i = 0; i < Math.max(3, live.length); i++) {
    if (live[i]) parts.push(...dartParts(live[i], i + 1, true, live.length > 3));
    else {
      parts.push(part("e" + i, live.length > 3, () => {
        const slot = el("div", "slot empty");
        slot.append(el("span", "n", String(i + 1)), el("span", "name", "\u2013"));
        return slot;
      }));
    }
  }
  if (top) parts.push(...deletedParts(top));
  parts.push(part("total", top ? top.total : 0, () => {
    const t = el("div", "tot");
    t.append(el("span", null, "total"), el("b", null, String(top ? top.total : 0)));
    return t;
  }));
  if (top) parts.push(...errorPart("r" + top.id));
  if (top && S.adds.has(top.id)) parts.push(addPart(top, v.pulled));
  else {
    parts.push(part("acts", 0, () => el("div", "acts"), [
      part("missed", [top && top.id, live.length >= 3], () => missedButton(top)),
      labelPart(top),
    ]));
  }
  return parts;
}

const LABEL_MARKS = { labelled: "\u25cf", partial: "\u25d0", unlabelled: "\u25cb", none: "\u2013" };

// A round in the list: its line, and when open its darts and forms.
function earlierPart(round) {
  const live = liveDarts(round);
  if (live.some(d => S.edits.has(d.id)) || S.adds.has(round.id)) S.expanded.add(round.id);
  const open = S.expanded.has(round.id);
  const names = live.map(d => shortSegment(d.segment)).join("  ");
  const label = round.label;
  const inKit = round.id === S.kitRound;
  const parts = [part("row", [round.number, names, round.total, label, open, inKit], () => {
    const row = el("div", "or" + (inKit ? " cur" : ""));
    const main = button("ormain", null, () => openKit(round.id));
    main.dataset.fk = "open-" + round.id;
    main.disabled = !!label && label.round === "none";     // no pictures: nothing to open
    const lab = el("span", "lab");
    if (label) {
      lab.classList.add(label.round);
      lab.textContent = LABEL_MARKS[label.round] + " " +
        (label.round === "partial" ? label.labelled + " of " + label.of : statusWord(label.round));
    }
    const fix = button("fix", open ? "close" : "fix", () => toggleRound(round));
    fix.dataset.fk = "fix-" + round.id;
    main.append(el("i", null, String(round.number)), el("span", "ds", names),
                el("b", null, String(round.total)), lab);
    row.append(main, fix);
    return row;
  })];
  if (open) {
    live.forEach((d, i) => parts.push(...dartParts(d, i + 1, false, false)));
    parts.push(...deletedParts(round), ...errorPart("r" + round.id));
    if (S.adds.has(round.id)) parts.push(addPart(round, true));
    else {
      parts.push(part("miss", live.length >= 3, () => {
        const box = el("div", "miss");
        box.appendChild(missedButton(round));
        return box;
      }));
    }
  }
  return part("r" + round.id, 0, () => el("div", "block"), parts);
}

// The list keeps the round at its top edge where it is, unless it was scrolled to the start.
function syncList(parts, words) {
  const list = $("list");
  // beside the board the list scrolls by itself; under it the whole panel does
  const scroller = getComputedStyle($("old")).overflowY === "visible" ? $("old").parentElement : $("old");
  const edge = scroller.getBoundingClientRect().top;
  const anchor = scroller.scrollTop > 0 && list.getBoundingClientRect().top < edge &&
    [...list.children].find(n => n.getBoundingClientRect().bottom > edge);
  const before = anchor ? anchor.getBoundingClientRect().top : 0;
  $("left").textContent = words;
  sync(list, parts);
  if (anchor && anchor.isConnected) scroller.scrollTop += anchor.getBoundingClientRect().top - before;
}

function dropOldRefusals() {
  for (const key of Object.keys(S.refused)) {
    const id = Number(key.slice(1));
    const r = S.session && S.session.rounds.find(r => r.darts.some(d => d.id === id));
    if (S.errors[key] && r && dartsMark(r) === S.refused[key]) continue;
    delete S.errors[key];
    delete S.refused[key];
  }
}

// Forms of darts and rounds that are gone (removed in History) go with them.
function dropStaleForms() {
  if (!S.session) return;
  const darts = new Set(), rounds = new Set();
  for (const r of S.session.rounds) {
    rounds.add(r.id);
    for (const d of liveDarts(r)) darts.add(d.id);
  }
  for (const id of [...S.edits.keys()]) if (!darts.has(id)) closeFix(id);
  for (const id of [...S.adds.keys()]) if (!rounds.has(id)) closeAdd(id);
}

function renderBars() {
  const s = S.session;
  let sum = "";
  if (s) {
    sum = plural(s.darts, "dart");
    if (s.three_dart_average !== null) sum += " \u00b7 average " + s.three_dart_average.toFixed(1);
  }
  $("sum").textContent = sum;
  // while the kit is open the bar stays as it was: coming or going, it would move the picture
  if (!S.kit) S.warnings = S.board && S.board.warnings || [];
  const warnings = S.warnings;
  const text = JSON.stringify(warnings);
  if ($("warn").dataset.shown !== text) {
    $("warn").dataset.shown = text;
    $("warn").hidden = !warnings.length;
    $("warntext").replaceChildren(...warnings.map(w => el("div", null, w.text + " " + w.fix)));
  }
  const down = S.offline ? "The scorer has stopped. This page picks up by itself when it is back."
    : S.board === null ? "No live picture: no scorer with a camera is running here." : "";
  $("down").textContent = down;
  $("down").hidden = !down;
}

function render() {
  const active = document.activeElement;
  const key = active && active.dataset ? active.dataset.fk : null;
  const range = key && active.type === "text" ? [active.selectionStart, active.selectionEnd] : null;
  const wasAbove = !!key && $("round").contains(active);

  dropStaleForms();
  dropOldRefusals();
  renderBars();
  const open = [...S.expanded, ...S.adds.keys()];
  for (const r of S.session ? S.session.rounds : []) {
    if (r.darts.some(d => S.edits.has(d.id))) open.push(r.id);
  }
  const v = liveRounds(S.session, S.board || null, open);
  sync($("round"), roundParts(v));
  syncList(v.earlier.map(earlierPart), leftWords(v.earlier));

  const want = S.focusKey || (key && document.activeElement !== active ? key : null);
  if (want) {
    const n = document.querySelector('[data-fk="' + want + '"]');
    if (n) {
      n.focus({ preventScroll: true });
      if (range && n.type === "text" && want === key) n.setSelectionRange(range[0], range[1]);
      // opened just now, carried into the list by a new round, or pushed down by its
      // picture: it must be in sight
      if (S.focusKey || (wasAbove && $("old").contains(n)) || S.drawnTick !== S.pictureTick) {
        n.scrollIntoView({ block: "nearest" });
      }
    }
  }
  S.focusKey = null;
  S.drawnTick = S.pictureTick;
  if (S.newSession && !busy() && !S.failed) refresh();    // a read in flight reads once more
  reloadWhenSafe();
}

render();
refresh();
setTimeout(poll, 1000);
"""

LIVE_CSS = r"""
:root {
  color-scheme: dark;
  --bg: #12141a; --panel: #1b1e27; --line: #2a2e3a; --fg: #e8eaf0; --dim: #8d93a3;
  --amber: #ffb52e; --green: #3ddc84; --red: #ff6b6b; --blue: #6bb0ff; --sel: #252b3a;
}
* { box-sizing: border-box; }
[hidden] { display: none !important; }
html, body { height: 100%; margin: 0; }
body {
  background: var(--bg); color: var(--fg); overflow: hidden; display: flex; flex-direction: column;
  font: 17px/1.4 "DejaVu Sans Mono", "Fira Mono", monospace;
}
button, input, select {
  font: inherit; color: var(--fg); background: var(--panel);
  border: 1px solid var(--line); border-radius: 5px; padding: 0.35rem 0.8rem;
}
button { cursor: pointer; }
button:hover { border-color: var(--dim); }
button:focus-visible, input:focus, select:focus { outline: 2px solid var(--blue); outline-offset: 1px; }
button:disabled { opacity: 0.4; cursor: default; }
button:disabled:hover { border-color: var(--line); }
button.primary { background: #1f3a2a; border-color: var(--green); color: #d8ffe6; font-weight: bold; }
header {
  display: flex; gap: 0.5rem; align-items: center; padding: 0.5rem 1rem;
  border-bottom: 1px solid var(--line); flex: none;
}
header a {
  color: var(--fg); background: var(--panel); border: 1px solid var(--line); border-radius: 5px;
  padding: 0.35rem 0.8rem; text-decoration: none;
}
header a:hover { border-color: var(--dim); }
header a.on { border-color: var(--amber); color: var(--amber); }
header .sum { margin-left: auto; color: var(--dim); }
#warn {
  flex: none; display: flex; gap: 1rem; align-items: center; padding: 0.5rem 1rem;
  background: #3a2d10; border-bottom: 1px solid var(--amber); color: #ffe2a8;
}
#warn button { margin-left: auto; }
main { flex: 1; min-height: 0; display: flex; }
#stage { flex: 1; min-width: 0; min-height: 0; position: relative; display: flex; flex-direction: column; }
/* the frame's page is transparent; a colour scheme that differs from ours would paint it white */
#board { flex: 1; min-height: 0; width: 100%; border: 0; color-scheme: normal; pointer-events: none; }
#down {
  position: absolute; left: 0; top: 0; right: 0; bottom: 0; display: grid; place-items: center;
  padding: 2rem; text-align: center; color: var(--dim); background: var(--bg);
}
aside {
  width: clamp(400px, 31vw, 620px); flex: none; border-left: 1px solid var(--line);
  display: flex; flex-direction: column; min-height: 0;
}
#round { padding: 0.8rem 1.1rem; flex: 0 1 auto; min-height: 0; overflow-y: auto; border-bottom: 1px solid var(--line); }
.rhead { display: flex; color: var(--dim); gap: 1ch; }
.rhead b { color: var(--fg); }
.note { color: var(--amber); }
.note.new { display: flex; gap: 1rem; align-items: center; justify-content: space-between; }
.slot {
  display: flex; align-items: center; gap: 1.4rem; width: 100%; border: 0; border-left: 5px solid transparent;
  border-radius: 0; background: none; text-align: left; padding: 0.05rem 0.7rem;
  font: 700 clamp(3rem, 8.6vh, 5.6rem)/1.12 "Fira Sans Condensed", "DejaVu Sans Condensed", sans-serif;
}
.slot.many { font-size: clamp(2rem, 5.4vh, 3.4rem); }
.slot .n { font-size: 1.1rem; color: var(--dim); font-weight: 400; width: 1ch; }
.st { margin-left: auto; font: 400 0.95rem "DejaVu Sans Mono", monospace; color: var(--dim); text-align: right; }
.tick { color: var(--green); }
.slot.empty { color: #3a3f4d; }
.slot:hover:not(.sel), .mini:hover:not(.sel) { border-color: transparent; }
button.slot:hover:not(.sel), .mini:hover:not(.sel) { background: var(--panel); }
.unsure .name { color: var(--amber); }
.sel, .slot.sel { background: var(--sel); border-left-color: var(--blue); }
.edit { padding: 0.4rem 0.8rem 0.7rem; background: var(--sel); border-left: 5px solid var(--blue); }
.rf-fix, .rf-add { gap: 0.5rem; }
.err { color: var(--red); padding: 0.1rem 0.8rem; }
.gone { display: flex; gap: 1rem; align-items: center; padding: 0.15rem 0.8rem; color: var(--dim); font-size: 0.9rem; }
.gone button { padding: 0 0.6rem; margin-left: auto; }
.tot { display: flex; align-items: baseline; justify-content: space-between; padding: 0.2rem 0.8rem; color: var(--dim); }
.tot b { font: 700 clamp(3.4rem, 10vh, 6.4rem)/1 "Fira Sans Condensed", "DejaVu Sans Condensed", sans-serif; color: var(--fg); }
.acts { display: flex; gap: 0.6rem; padding-top: 0.4rem; }
/* over the board's place; the board stays loaded behind it */
#kitbox { position: absolute; left: 0; top: 0; right: 0; bottom: 0; }
.acts button { flex: 1; padding: 0.6rem 0.2rem; white-space: nowrap; }
.add { padding-top: 0.6rem; }
/* the picture above the field, as the round's board is above the buttons */
.rf-addform { display: flex; flex-direction: column-reverse; gap: 0.5rem; }
.rf-add { flex-wrap: nowrap; }
.rf-add input { flex: 1; min-width: 0; width: auto; scroll-margin: 1rem; }
.rf-add button:first-of-type { background: #1f3a2a; border-color: var(--green); font-weight: bold; }
.addpic { max-width: none; margin: 0; }
/* low enough that the field and its buttons stay in sight under it */
.addpic img { width: 100%; max-height: 24vh; object-fit: contain; background: #0b0c10; border-radius: 5px; }
#old { flex: 1; min-height: 5rem; overflow-y: auto; overflow-anchor: none; padding: 0.7rem 1.1rem; }
#old h2 { font-size: 1rem; font-weight: normal; color: var(--dim); margin: 0 0 0.4rem; display: flex; }
#old h2 span { margin-left: auto; }
.or { display: flex; gap: 0.8rem; align-items: center; border-bottom: 1px solid var(--line); padding: 0 0.3rem 0 0; }
.or:hover, .or.cur { background: var(--sel); }
.ormain {
  flex: 1; min-width: 0; display: grid; grid-template-columns: 3ch 1fr 4ch 14ch; gap: 0.8rem;
  align-items: baseline; text-align: left; background: none; border: 0; border-radius: 0; padding: 0.35rem 0.3rem;
}
.ormain:disabled { opacity: 1; }
.or i { font-style: normal; color: var(--dim); }
.or .ds { white-space: pre-wrap; }
.or b { text-align: right; }
.lab { color: var(--dim); font-size: 0.85rem; text-align: right; }
.lab.labelled { color: var(--green); }
.lab.partial { color: var(--amber); }
.fix { padding: 0 0.5rem; font-size: 0.85rem; }
.mini {
  display: flex; gap: 1rem; align-items: baseline; width: 100%; text-align: left; background: none;
  border: 0; border-left: 5px solid transparent; border-radius: 0; padding: 0.2rem 0.7rem;
}
.mini .n { color: var(--dim); width: 1ch; }
.mini .name { font-weight: bold; }
.miss { padding: 0.3rem 0.8rem 0.6rem; }
.block .add { padding-bottom: 0.6rem; }
@media (max-width: 1150px) {
  .ormain { grid-template-columns: 3ch 1fr 4ch; }
  .or .lab { grid-column: 2 / 4; grid-row: 2; text-align: left; }
}
@media (max-width: 900px) {     /* no room beside the board: the panel goes under it */
  main { flex-direction: column; }
  #stage { flex: none; height: 55vh; }
  aside { width: auto; flex: 1; border-left: 0; border-top: 1px solid var(--line); overflow-y: auto; }
  #round, #old { flex: none; overflow: visible; }
}
"""

_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Live</title>
<style>@@FORMSCSS@@
@@KITCSS@@
@@CSS@@</style>
</head>
<body>
<header><a class="on" href="/live">Live</a><a href="/">History</a><a href="/#stats">Stats</a><a href="/label">Label</a><span class="sum" id="sum"></span></header>
<div id="warn" hidden><div id="warntext"></div><button type="button" id="dismiss">dismiss</button></div>
<main>
<section id="stage">
<iframe id="board" src="/overlay" title="the live board" tabindex="-1"></iframe>
<div id="down" hidden></div>
<div id="kitbox" hidden></div>
</section>
<aside>
<div id="round"></div>
<div id="old"><h2>Earlier rounds<span id="left"></span></h2><div id="list"></div></div>
</aside>
</main>
<script>
@@KITSCRIPT@@
</script>
<script>
"use strict";
@@ROUNDJS@@
@@FORMSJS@@
@@LIVEJS@@
@@UIJS@@
</script>
</body>
</html>
"""

# the page's own rules come after the shared ones, so they can adjust the forms
LIVE_PAGE = (_PAGE.replace("@@FORMSCSS@@", FORMS_CSS).replace("@@KITCSS@@", KIT_CSS)
             .replace("@@CSS@@", LIVE_CSS)
             .replace("@@KITSCRIPT@@", KIT_SCRIPT).replace("@@ROUNDJS@@", ROUND_JS)
             .replace("@@FORMSJS@@", FORMS_JS).replace("@@LIVEJS@@", LIVE_JS)
             .replace("@@UIJS@@", LIVE_UI_JS))
