"""The label kit: one component that shows, adds or edits the labels of one round.

``KIT_JS`` holds the pure helpers (no DOM access, so node can run them);
``KIT_UI_JS`` is the component; ``KIT_SCRIPT`` is both; ``KIT_CSS`` is the
stylesheet, every selector under ``.lk-``; ``KIT_PAGE`` is the bare page served
at ``/labelkit?round=<id>`` that mounts the kit full window and nothing else.

A host page mounts it with ``LabelKit.mount(container, options)`` (see the
comment above ``mount``) and gives it a container with a size of its own. The
kit never uses ``position: fixed``, never fetches anything but the server's
own endpoints, and never polls. All dynamic text goes into the DOM through
``textContent``.
"""

KIT_JS = r"""
// ---- label kit: pure helpers (no DOM) ---------------------------------------

function toPicture(clientX, clientY, rect, natW, natH) {
  const dx = clientX - rect.left, dy = clientY - rect.top;
  if (dx < 0 || dy < 0 || dx >= rect.width || dy >= rect.height) return null;
  // The server refuses a point at natW or natH, so a rounding up to the edge is pulled back inside.
  const x = Math.min(Math.round(dx * natW / rect.width * 100) / 100, Math.floor((natW - 0.01) * 100) / 100);
  const y = Math.min(Math.round(dy * natH / rect.height * 100) / 100, Math.floor((natH - 0.01) * 100) / 100);
  return [Math.max(0, x), Math.max(0, y)];
}

function plural(n, word) { return n + " " + word + (n === 1 ? "" : "s"); }

// The editable state of one picture, from a round-view picture. `own` is the dart whose
// picture this is; `inherited` is a label clicked on another picture (not editable until moved).
function draftFor(picture) {
  return picture.darts.map(function (d) {
    return {
      dart_id: d.dart_id, name: d.name, own: d.dart_id === picture.picture,
      from: d.from, inherited: d.from !== null && d.from !== undefined && d.from !== picture.picture,
      state: d.state, tip: d.tip, tail: d.tail, legacy: !!d.legacy,
      model: d.model || null, check: d.check || null, late: !!d.late, dirty: false, moved: false,
    };
  });
}

function isUnfinished(e) {
  return !e.inherited && e.state !== "gone" && (!e.tip || e.tail === null || e.tail === undefined);
}

// The dart the next click is for: the own dart when it is unfinished, else the first unfinished one.
function activeDart(draft) {
  let first = -1;
  for (let i = 0; i < draft.length; i++) {
    if (!isUnfinished(draft[i])) continue;
    if (draft[i].own) return i;
    if (first < 0) first = i;
  }
  return first;
}

// The dart the next click is for: the picked dart while it is unfinished, else activeDart.
// A dart picked with "Moved" or "Redo" keeps its clicks (tip, then tail) before the own dart is asked.
function nextActive(draft, pick) {
  if (pick !== null && pick !== undefined && draft[pick] && isUnfinished(draft[pick])) return pick;
  return activeDart(draft);
}

function withEntry(draft, index, patch) {
  return draft.map(function (e, i) { return i === index ? Object.assign({}, e, patch) : e; });
}

// First click is the tip, the next the tail. Inherited, gone or finished darts are left alone.
function placePoint(draft, index, x, y, seen) {
  const e = draft[index];
  if (!e || e.inherited || e.state === "gone") return draft;
  const pt = {x: x, y: y, seen: !!seen};
  if (!e.tip) return withEntry(draft, index, {tip: pt, state: "labelled", dirty: true});
  if (e.tail === null || e.tail === undefined) return withEntry(draft, index, {tail: pt, dirty: true});
  return draft;
}

// Why "No tail" cannot apply to the dart at `index` (-1: none), or null when it can: the dart
// needs its tip and no tail decided yet. A tail already placed or already "none" is never replaced.
function noTailNotice(draft, index) {
  const e = index >= 0 ? draft[index] : null;
  if (!e || e.inherited || e.state === "gone") return "No dart here is waiting for its tail.";
  if (!e.tip) return "Place the tip first.";
  if (e.tail !== null && e.tail !== undefined) return "No dart here is waiting for its tail.";
  return null;
}

function setNoTail(draft, index) {
  if (noTailNotice(draft, index) !== null) return draft;
  return withEntry(draft, index, {tail: {none: true}, dirty: true});
}

// "Moved": forget this dart's points here so it can be clicked again (also "Redo" on its own label).
function markMoved(draft, index) {
  const e = draft[index];
  if (!e || e.state === "gone") return draft;
  return withEntry(draft, index, {tip: null, tail: null, state: null, from: null, inherited: false, moved: true, dirty: false});
}

function markGone(draft, index) {
  const e = draft[index];
  if (!e || e.state === "gone") return draft;
  return withEntry(draft, index, {tip: null, tail: null, state: "gone", inherited: false, dirty: true});
}

// Right-click: take one point back (the tip, or the tail).
function removePoint(draft, index, which) {
  const e = draft[index];
  if (!e || e.inherited || e.state === "gone") return draft;
  if (which === "tip" && e.tip) return withEntry(draft, index, {tip: null, dirty: true});
  if (which === "tail" && e.tail) return withEntry(draft, index, {tail: null, dirty: true});
  return draft;
}

// The nearest editable point to (x, y) within `reach` picture pixels: {index, which} or null.
function nearestPoint(draft, x, y, reach) {
  let best = null, bestD = Infinity;
  draft.forEach(function (e, i) {
    if (e.inherited || e.state === "gone") return;
    [["tip", e.tip], ["tail", e.tail && !e.tail.none ? e.tail : null]].forEach(function (w) {
      if (!w[1]) return;
      const d = Math.hypot(w[1].x - x, w[1].y - y);
      if (d <= reach && d < bestD) { best = {index: i, which: w[0]}; bestD = d; }
    });
  });
  return best;
}

// History is a list of earlier drafts, newest last. Drafts are never changed in place.
function pushHistory(history, draft) { return history.concat([draft]).slice(-200); }
function undo(history) {
  if (!history.length) return null;
  return {draft: history[history.length - 1], history: history.slice(0, -1)};
}

function hasUnsaved(draft) { return draft.some(function (e) { return e.dirty; }); }

function isPhantom(picture, draft) { return !!picture.phantom || !draft.some(function (e) { return e.own; }); }

function pointBody(p) { return [p.x, p.y, !!p.seen]; }

// The POST body for one picture: only darts that changed. A picture with no dart of its own
// (a deleted dart's picture) is marked checked, unless `pictureState` says otherwise.
function saveBody(picture, draft, natW, natH, pictureState) {
  const darts = [];
  draft.forEach(function (e) {
    if (!e.dirty) return;
    if (e.state === "gone") { darts.push({dart_id: e.dart_id, state: "gone"}); return; }
    if (!e.tip) return;
    darts.push({
      dart_id: e.dart_id, state: "labelled", tip: pointBody(e.tip),
      tail: e.tail === null || e.tail === undefined ? null : (e.tail.none ? "none" : pointBody(e.tail)),
    });
  });
  let pic = pictureState || null;
  if (!pic && isPhantom(picture, draft)) pic = "checked";
  return {width: natW, height: natH, darts: darts, picture: pic};
}

function excludeBody(picture, natW, natH) {
  return {width: natW, height: natH, darts: [], picture: "excluded"};
}

// Forget what was saved on this picture: its own dart lines, and `extraIds` (darts shown as gone).
function clearBody(picture, natW, natH, extraIds) {
  const ids = [];
  picture.darts.forEach(function (d) { if (d.from === picture.picture) ids.push(d.dart_id); });
  (extraIds || []).forEach(function (id) { if (ids.indexOf(id) < 0) ids.push(id); });
  return {width: natW, height: natH, picture: "cleared",
          darts: ids.map(function (id) { return {dart_id: id, state: "cleared"}; })};
}

// What Enter does. A picture with unsaved points saves; an empty phantom picture needs a
// separate second Enter; a picture with nothing to say moves on.
function enterAction(picture, draft, isLast, confirmedEmpty) {
  if (!picture) return "nothing";
  if (hasUnsaved(draft)) {
    if (draft.some(function (e) { return e.dirty && e.state !== "gone" && !e.tip; })) return "incomplete";
    return "save";
  }
  if (isPhantom(picture, draft) && picture.state !== "checked" && picture.state !== "excluded") {
    if (draft.length === 0) return confirmedEmpty ? "save" : "confirm-empty";
    if (draft.every(function (e) { return !!e.tip; })) return "save";
  }
  return "next";
}

// The main button's words for an `action` of enterAction. `checking`: the save only marks a
// deleted dart's picture checked. `lastLabel` (the host's words) names it on the last picture.
function enterWord(action, checking, isLast, hasNextRound, lastLabel) {
  if (action === "confirm-empty") return "Mark empty (2 presses)";
  if (isLast && lastLabel) return lastLabel;
  if (action === "save") return checking ? "Mark checked" : !isLast ? "Save and next" : hasNextRound ? "Save, next round" : "Save";
  if (action === "incomplete") return "Save";
  return isLast && !hasNextRound ? "Done" : "Next";
}

// The draft after the round was read again: `newDraft` is the new view's, and a dart still in it
// keeps what was not saved (points, "gone", "moved"). A dart no longer in it loses its entry.
function carryDraft(oldDraft, newDraft) {
  return newDraft.map(function (n) {
    const o = oldDraft.filter(function (e) { return e.dart_id === n.dart_id; })[0];
    if (!o || !(o.dirty || o.moved)) return n;
    return Object.assign({}, n, {state: o.state, tip: o.tip, tail: o.tail, from: o.from,
                                 inherited: o.inherited, dirty: o.dirty, moved: o.moved});
  });
}

// One key map. No letters or digits: the owner's browser takes those before the page sees them.
const KEY_ACTIONS = {
  "Enter": "act", "Backspace": "undo", "Delete": "exclude", " ": "notail",
  "ArrowRight": "next-picture", "ArrowDown": "next-picture",
  "ArrowLeft": "prev-picture", "ArrowUp": "prev-picture",
  "PageDown": "next-round", "PageUp": "prev-round", "Escape": "close",
};
const ONCE_ACTIONS = ["act", "exclude", "clear", "notail"];   // a held key never repeats these
function keyAction(key) {
  return Object.prototype.hasOwnProperty.call(KEY_ACTIONS, key) ? KEY_ACTIONS[key] : null;
}

// The words for a dart's or a round's status, as the server names them.
function statusWord(status) {
  const w = {
    unlabelled: "not labelled", tip: "tip only", labelled: "labelled", excluded: "skipped",
    no_picture: "no picture", partial: "partly labelled", none: "no pictures", gone: "gone",
  };
  return Object.prototype.hasOwnProperty.call(w, status) ? w[status] : String(status);
}

// What one row of the dart list says about the dart in this picture. `ordinals`: picture id -> number.
function dartWord(e, ordinals) {
  if (e.state === "gone") return e.dirty ? "gone (not saved)" : "gone";
  if (e.dirty) return !e.tip ? "unsaved, no tip yet" : (e.tail === null || e.tail === undefined) ? "unsaved, tip only" : "unsaved";
  if (e.inherited) return "from picture " + (ordinals && ordinals[e.from] !== undefined ? ordinals[e.from] : "?");
  if (!e.tip) return e.moved ? "moved: click its tip" : "not labelled";
  if (e.tail === null || e.tail === undefined) return "tip only";
  return e.legacy ? "labelled (old, tip only)" : "labelled";
}

// For the picture strip: skipped, or how far the picture's own dart is labelled.
function pictureWord(p) {
  if (p.state === "excluded") return "skipped";
  const own = p.darts.filter(function (d) { return d.dart_id === p.picture; })[0];
  if (!own) return p.state === "checked" ? "labelled" : "unlabelled";
  if (!own.tip || own.from !== p.picture) return "unlabelled";
  return own.tail === null || own.tail === undefined ? "tip" : "labelled";
}

// The check after a save, as one line (or "" when there is nothing to say).
function checkNote(check, segment, calibrated) {
  if (!check) return "";
  const parts = [];
  const e = calibrated && check.error_mm !== null && check.error_mm !== undefined ? check.error_mm : check.error_px;
  if (e !== null && e !== undefined) parts.push("model " + e + (calibrated && check.error_mm !== null && check.error_mm !== undefined ? " mm" : " px") + " off");
  if (check.agrees === false && check.click_segment) parts.push("click is in " + check.click_segment + (segment ? ", the record says " + segment : ""));
  return parts.join(" · ");
}

// "Gone" is offered for a dart only on a picture that is not its home (where it first appears).
function canGone(view, picture, dartId) {
  return !view.darts.some(function (d) { return d.dart_id === dartId && d.home === picture.picture; });
}

// What a failed save means. A 400 is the server refusing the body (the round changed under the kit:
// a dart was deleted elsewhere), so retrying the same body cannot work; anything else keeps its retry.
// `kept`: the reloaded round still takes some of the unsaved points, so they stay.
function saveFailure(e, kept) {
  if (e && e.status === 400 && !e.offline) {
    return {reload: true, message: "Not saved: " + e.message + ". The round changed, so it was reloaded "
      + (kept ? "and the unsaved points of the darts still in this picture were kept. Press Enter to save them."
              : "and the unsaved points on this picture were dropped. Click the darts again.")};
  }
  return {reload: false, message: "Not saved: " + (e && e.message) + "."};
}

// "Another dart here": a dart the scorer missed that this picture shows. It was up when the picture's own
// dart was scored, so it goes just before that one. {why} when it cannot be added here, else {before, text, note}.
function missedDart(view, picture) {
  const own = view.darts.filter(function (d) { return d.dart_id === picture.picture; })[0];
  if (!own) return {why: "This picture belongs to a dart that was deleted. Add the missed dart on another picture, or in History."};
  if (view.darts.length >= 3) return {why: "This round already has three darts. If one of them is not a dart, remove it in History first."};
  const word = function (d) { return "dart " + d.position + " (" + d.name + ")"; };
  const later = view.darts.filter(function (d) { return d.position > own.position; });
  return {why: null, before: own.dart_id,
    text: "Another dart is up in this picture. It is added before " + word(own) + ".",
    note: later.length
      ? "The round already has " + later.map(word).join(" and ") + " after this one. If that is the dart you see, do not add it: press Skip picture."
      : own.position > 1 ? "If an earlier picture of the round shows it too, add it there." : ""};
}

// What to say when a hidden tip is guessed on a picture (or ""): long after the throw nobody can know it.
const LATE_GUESS = "Guessed too long after the throw, so this picture is not used for training.";
function lateNotice(picture, now) {
  if (!picture.guess_until || now <= picture.guess_until) return "";
  return "A hidden tip can only be known while you are throwing. " + LATE_GUESS + " Press Skip picture instead.";
}

// Darts a `gone` line keeps out of this picture, as the server lists them: [{dart_id, name, since}].
function goneList(picture) { return picture.gone || []; }

// The picture to open: the one for `startDartId` when given, else the first with its own dart unlabelled.
function startPicture(view, startDartId) {
  const ps = view.pictures;
  if (startDartId !== null && startDartId !== undefined) {
    for (let i = 0; i < ps.length; i++) if (ps[i].picture === startDartId) return i;
  }
  for (let i = 0; i < ps.length; i++) {
    if (!ps[i].phantom && pictureWord(ps[i]) !== "labelled" && ps[i].state !== "excluded") return i;
  }
  return 0;
}
"""

KIT_UI_JS = r"""
// ---- label kit: the component -----------------------------------------------------------
const LK_LENS_SPAN = 56;         // picture pixels across the lens
const LK_LENS_PX = 280;          // css pixels across the lens
const LK_COLOR = {new: "#6cb4ff", inherited: "#ffffff", saved: "#4cd27a", model: "#ffb52e"};

// Buttons: act is what run() does; key is written on the button (null: no key).
const LK_BUTTONS = [
  {act: "act", label: "Save and next", key: "Enter", edit: true},
  {act: "notail", label: "No tail", key: "Space", edit: true},
  {act: "undo", label: "Undo", key: "Backspace", edit: true},
  {act: "guess", label: "Hidden (guess)", key: "Shift+click", edit: true},
  {act: "exclude", label: "Skip picture", key: "Delete", edit: true},
  {act: "clear", label: "Clear picture", key: null, edit: true},
  {act: "missed", label: "Another dart here", key: null, edit: true},
];
const LK_NAV = [
  {act: "prev-picture", label: "\u2039 Picture", key: "\u2190"},
  {act: "next-picture", label: "Picture \u203a", key: "\u2192"},
  {act: "prev-round", label: "\u2039 Round", key: "PageUp", needs: "onPrevRound"},
  {act: "next-round", label: "Round \u203a", key: "PageDown", needs: "onNextRound"},
  {act: "close", label: "Close", key: "Esc", needs: "onClose"},
];

// LabelKit.mount(container, {roundId, startDartId, editable, onSaved(roundView), onClose(),
//   onNextRound(), onPrevRound(), canNextRound(), canPrevRound(), onReady(), lastLabel, onDone()})
//   -> {destroy(), hasUnsaved(), close(), leave(go), roundChanged(), placeAt(x, y, seen), lensAt(x, y)}
// The container needs a size of its own (the kit fills it) and is emptied. A callback that is
// absent hides its button and key. `close()` asks about unsaved points, then calls onClose.
// `leave(go)` runs `go` now, or after the same question when points are unsaved (a host that
// changes the round itself uses it); while a save is in flight it waits for it first.
// `lastLabel` names the main button on the last picture. `onDone()` is called after the last picture is
// saved with that button or Enter, or skipped, and when they are used there with nothing to save (not
// just after the picture opened: that press belongs to the one before). A host gives `onDone` or
// `onNextRound`, not both.
// `roundChanged()` tells the kit that the host changed the round (a dart removed, added or corrected):
// it reads the round again, stays on the same picture and keeps the unsaved points of the darts still in it.
// Only one kit can be live in a page: mount destroys the previous one first (two would both take the keys).
// `placeAt` is a click without a pointer and `lensAt` a pointer without a mouse, both for the bare test page.
let lkLive = null;               // the one live kit: mounting another destroys it
const LabelKit = {mount: function (container, opts) {
  if (lkLive) lkLive.destroy();
  opts = opts || {};
  const editable = opts.editable !== false;
  const S = {
    view: null, pi: 0, draft: [], history: [], pick: null, guessNext: false,
    img: "loading", nat: {w: 640, h: 541}, scale: 1, pointer: null,
    loading: true, saving: false, error: null, notice: null, confirmEmpty: false,
    confirm: null, missing: null, offline: null, destroyed: false, readyDone: false,
    stale: false, reading: false,     // roundChanged(): a read is owed, or in flight
    waiting: null,                    // a press that sends darts, held until that read is in
    done: false,                      // onDone was called and nothing has changed since
    openedAt: 0,                      // when the picture was opened
    leaving: null,                    // a leave() asked for while a save was in flight
    adding: null,                     // the "Another dart here" form: {pid, before, input, go, error}
    added: null, addedAt: 0,          // the dart it added last (asked for first), and when
  };
  let seq = 0;
  let writes = 0;                  // loads and posts begun: a refresh that overlaps one is thrown away

  function el(tag, cls, text) {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = text;
    return n;
  }
  function button(def, cls) {
    const b = el("button", "lk-btn" + (cls ? " " + cls : ""));
    b.type = "button";
    b.dataset.act = def.act;
    b.appendChild(el("span", "lk-bl", def.label));
    if (def.key) b.appendChild(el("kbd", "lk-key", def.key));
    return b;
  }

  async function api(method, path, body) {
    const o = {method: method};
    if (method === "POST") { o.headers = {"Content-Type": "application/json"}; o.body = JSON.stringify(body || {}); }
    let r;
    try { r = await fetch(path, o); }
    catch (e) { const err = new Error("cannot reach the server"); err.offline = true; throw err; }
    let data = null;
    try { data = await r.json(); } catch (e) { data = null; }
    if (!r.ok) { const err = new Error((data && data.error) || ("HTTP " + r.status)); err.status = r.status; throw err; }
    return data;
  }

  // ---- DOM ----
  container.replaceChildren();
  const root = el("div", "lk-root");
  const head = el("div", "lk-head");
  const confirmBar = el("div", "lk-confirm");
  const addBar = el("div", "lk-confirm lk-add"); addBar.style.display = "none";
  const body = el("div", "lk-body");
  const stageBox = el("div", "lk-stagebox");
  const stage = el("div", "lk-stage");
  const img = el("img", "lk-pic"); img.alt = "the saved picture";
  const marks = el("canvas", "lk-marks");
  stage.appendChild(img); stage.appendChild(marks);
  const stageMsg = el("div", "lk-stagemsg");
  stageBox.appendChild(stage); stageBox.appendChild(stageMsg);
  const side = el("div", "lk-side");
  const prompt = el("div", "lk-prompt");
  const msgs = el("div", "lk-msgs");
  const lens = el("canvas", "lk-lens"); lens.width = LK_LENS_PX * 2; lens.height = LK_LENS_PX * 2;
  const lensInfo = el("div", "lk-lensinfo");
  const lensScale = el("span", null, Math.round(LK_LENS_PX / LK_LENS_SPAN * 10) / 10 + "x");
  const lensXY = el("span");
  lensInfo.appendChild(lensScale); lensInfo.appendChild(lensXY);
  const list = el("div", "lk-darts");
  const help = el("div", "lk-help");
  help.textContent = "Tip: click where the steel point enters the board, not the end of the barrel. "
    + "Tail: click the back of the flight. A point you cannot see: Shift+click, or press Hidden first, "
    + "and place it where the shaft says it is. Right-click a point to take it back.";
  const foot = el("div", "lk-foot");
  side.appendChild(prompt); side.appendChild(msgs); side.appendChild(lens); side.appendChild(lensInfo);
  side.appendChild(list); side.appendChild(help);
  body.appendChild(stageBox); body.appendChild(side);
  root.appendChild(head); root.appendChild(confirmBar); root.appendChild(addBar); root.appendChild(body); root.appendChild(foot);
  container.appendChild(root);

  // ---- state helpers ----
  function pictures() { return S.view ? S.view.pictures : []; }
  function picture() { return pictures()[S.pi] || null; }
  function isLast() { return S.pi >= pictures().length - 1; }
  function unsaved() { return hasUnsaved(S.draft); }
  function busy() { return S.saving || S.img === "loading"; }
  function posOf(id) {
    const d = S.view && S.view.darts.filter(x => x.dart_id === id)[0];
    return d && d.position !== null && d.position !== undefined ? d.position : null;
  }
  function segOf(id) {
    const d = S.view && S.view.darts.filter(x => x.dart_id === id)[0];
    return d ? d.segment : null;
  }
  function ordinals() {
    const m = {};
    pictures().forEach((p, i) => { m[p.picture] = i + 1; });
    return m;
  }
  function active() {
    return nextActive(S.draft, S.pick);
  }
  function usable() { return editable && S.img === "ok" && !S.saving && !S.confirm; }
  function imgUrl(p) { return "/api/darts/" + p.picture + "/frame"; }
  function touch() { S.notice = null; S.error = null; S.confirmEmpty = false; }

  // ---- loading and moving ----
  // `refused` ({pid, draft, body, failure}): a save the server refused. What the new round still takes of
  // that draft is kept; when that is the very body it refused, the points are dropped.
  async function load(startDartId, keepIndex, refused) {
    const mine = ++seq;
    writes++;
    S.loading = true; S.offline = null; renderAll();
    let v;
    try { v = await api("GET", "/api/rounds/" + opts.roundId + "/labels"); }
    catch (e) {
      if (mine !== seq || S.destroyed) return;
      S.loading = false;
      if (e.offline) S.offline = () => load(startDartId, keepIndex, refused);
      else S.missing = e.status === 404 ? "There is no such round." : "Could not load the round: " + e.message;
      renderAll();
      settled();
      return;
    }
    if (mine !== seq || S.destroyed) return;
    S.view = v; S.loading = false; S.missing = null;
    if (!v.pictures.length) { S.pi = 0; S.draft = []; if (refused) carryRefused(refused, false); renderAll(); fireReady(); settled(); return; }
    const at = refused ? v.pictures.map(p => p.picture).indexOf(refused.pid) : -1;
    openPicture(at >= 0 ? at : keepIndex ? Math.min(S.pi, v.pictures.length - 1) : startPicture(v, startDartId));
    if (refused) carryRefused(refused, at >= 0);
    settled();
  }

  function carryRefused(refused, samePicture) {
    let kept = false;
    if (samePicture) {
      const draft = carryDraft(refused.draft, S.draft);
      if (hasUnsaved(draft) && JSON.stringify(saveBody(picture(), draft, S.nat.w, S.nat.h, null)) !== refused.body) {
        S.draft = draft; kept = true;
      }
    }
    S.error = saveFailure(refused.failure, kept).message;
    renderAll();
  }

  // Run `go` (something that sends the darts) now, or once the owed read is in, so that it does not
  // send a dart the host removed. One press is held: another one replaces it.
  function afterRead(go) {
    if (!S.stale && !S.reading) { go(); return; }
    const p = picture();
    S.waiting = {pid: p && p.picture, go: go};
  }
  function runWaiting() {
    const w = S.waiting, p = picture();
    S.waiting = null;
    if (w && p && p.picture === w.pid && !S.confirm && !busy()) w.go();
  }

  // The read that roundChanged() owes. It waits for a load or a save to end, asks nothing, posts
  // nothing, and a failed one keeps what is shown.
  async function settled() {
    if (!S.stale || S.destroyed || S.saving || S.loading || S.reading) return;
    S.stale = false; S.reading = true;
    const mine = writes;
    let v = null;
    try { v = await api("GET", "/api/rounds/" + opts.roundId + "/labels"); }
    catch (e) { v = null; }
    S.reading = false;
    if (S.destroyed) return;
    if (writes !== mine) S.stale = true;     // a save or a load began meanwhile: this view may be older
    else if (v) takeView(v);
    if (S.stale) settled(); else runWaiting();
  }

  function takeView(v) {
    S.done = false;
    const old = picture();
    const picked = S.pick !== null && S.draft[S.pick] ? S.draft[S.pick].dart_id : null;
    S.view = v; S.missing = null;
    const i = old ? v.pictures.map(p => p.picture).indexOf(old.picture) : -1;
    if (i < 0) {                             // the picture is gone (or none was open): start afresh
      S.confirm = null; S.offline = null;
      if (v.pictures.length) { openPicture(startPicture(v, opts.startDartId)); return; }
      S.pi = 0; S.draft = []; S.history = []; S.pick = null; renderAll(); fireReady(); return;
    }
    S.pi = i;
    S.draft = carryDraft(S.draft, draftFor(v.pictures[i]));
    S.history = [];
    const j = S.draft.map(e => e.dart_id).indexOf(S.added !== null ? S.added : picked);
    S.pick = j < 0 ? null : j;
    S.added = null;
    if (S.confirmEmpty) { S.confirmEmpty = false; S.notice = null; }
    if (S.confirm && S.confirm.unsaved && !unsaved()) S.confirm = null;   // nothing left to ask about
    renderAll();
  }

  function openPicture(i) {
    const ps = pictures();
    S.pi = Math.max(0, Math.min(ps.length - 1, i));
    S.offline = null; S.done = false; S.openedAt = Date.now();
    const p = picture();
    S.draft = draftFor(p); S.history = []; S.pick = null; S.guessNext = false;
    S.confirmEmpty = false; S.error = null; S.notice = null; S.confirm = null;
    closeAdd();
    setImage(imgUrl(p));
    if (ps[S.pi + 1]) new Image().src = imgUrl(ps[S.pi + 1]);
    renderAll();
  }

  function setImage(url) {
    stage.classList.remove("lk-missing");
    if (img.getAttribute("src") === url && img.complete && img.naturalWidth > 0) { gotImage(); return; }
    S.img = "loading";
    img.setAttribute("src", url);
  }
  function gotImage() {
    S.img = "ok";
    S.nat = {w: img.naturalWidth, h: img.naturalHeight};
    stage.classList.remove("lk-missing");
    fit(); renderAll(); fireReady();
  }
  function fireReady() {
    if (S.readyDone) return;
    S.readyDone = true;
    if (opts.onReady) opts.onReady();
  }

  // Ask before leaving a picture with unsaved points. `go` runs when it is fine to leave.
  function leave(go) {
    if (S.saving) { S.leaving = go; return; }     // no question about points that are being saved
    if (!unsaved()) { go(); return; }
    S.confirm = {text: "This picture has unsaved points.", unsaved: true, options: [
      {label: "Save, then go", run: () => { S.confirm = null; renderAll(); afterRead(async () => { if (await save(false)) go(); }); }},
      {label: "Discard and go", run: () => { S.confirm = null; if (picture()) { S.draft = draftFor(picture()); S.history = []; } go(); }},
      {label: "Stay", run: () => { S.confirm = null; renderAll(); }},
    ]};
    renderAll();
  }
  // After a save: the leave() that waited for it.
  function runLeaving() {
    const go = S.leaving;
    S.leaving = null;
    if (go && !S.destroyed) leave(go);
  }
  function gotoPicture(i) {
    if (i < 0 || i >= pictures().length || i === S.pi) return;
    const id = pictures()[i].picture;       // its place may change while the question is up
    leave(() => {
      const j = pictures().map(p => p.picture).indexOf(id);
      if (j >= 0) openPicture(j); else renderAll();
    });
  }
  // `canNextRound` / `canPrevRound` (optional, return false at the end of a list): the host is told at once,
  // with no question about unsaved points, since nothing will be left.
  function nextRound() {
    if (!opts.onNextRound) return;
    if (opts.canNextRound && !opts.canNextRound()) { opts.onNextRound(); return; }
    leave(() => opts.onNextRound());
  }
  function prevRound() {
    if (!opts.onPrevRound) return;
    if (opts.canPrevRound && !opts.canPrevRound()) { opts.onPrevRound(); return; }
    leave(() => opts.onPrevRound());
  }
  function forward() {
    if (!isLast()) openPicture(S.pi + 1);
    else if (opts.onNextRound) opts.onNextRound();
    else if (opts.onDone) { if (Date.now() - S.openedAt >= 400) finish(); }   // not a double tap
    else renderAll();
  }
  // onDone once, until a picture is opened, a point is changed or the round is.
  function finish() {
    if (S.done || !opts.onDone) return;
    S.done = true;
    opts.onDone();
  }
  // Save with the main button or Enter. The host is told when that was the last picture (a dart that
  // landed meanwhile adds one, and the kit goes on to it instead).
  async function saveAndGo() {
    const at = S.pi;
    if (await save(true) && S.pi === at && isLast()) finish();
  }

  // ---- saving ----
  // POST one save to `pid` (default: the current picture). Returns the round view, or null when the
  // kit was destroyed while the request ran (then only `onSaved` is told, so the host's counts stay true).
  async function post(bodyObj, pid) {
    const target = pid !== undefined ? pid : picture().picture;
    writes++; S.waiting = null;
    const r = await api("POST", "/api/pictures/" + target + "/labels", bodyObj);
    if (S.destroyed) { if (opts.onSaved) opts.onSaved(r.round); return null; }
    S.view = r.round;
    if (opts.onSaved) opts.onSaved(r.round);
    return r.round;
  }
  // Returns true when saved. `advance`: go to the next picture after. `extra`: a ready body (skip, clear)
  // and `hint` the button that tries it again.
  async function save(advance, extra, hint) {
    const p = picture();
    if (!p || S.saving) return false;
    const idx = S.pi, pid = p.picture;
    S.offline = null;
    if (!extra) {
      const bad = S.draft.filter(x => x.dirty && x.state !== "gone" && !x.tip)[0];
      if (bad) {
        S.error = "Dart " + (posOf(bad.dart_id) || "") + " has no tip. Click it, or press Undo.";
        renderAll(); return false;
      }
    }
    S.saving = true; S.error = null; S.notice = null; S.confirmEmpty = false; renderAll();
    const b = extra ? extra : saveBody(p, S.draft, S.nat.w, S.nat.h, null);
    const sent = S.draft;
    let r;
    try { r = await post(b, pid); }
    catch (e) {
      if (S.destroyed) return false;
      S.saving = false;
      const fail = saveFailure(e);
      if (fail.reload) {
        // the server refused the body: reload the round and say so; the same body is never sent again
        if (extra) load(undefined, true).then(() => { if (!S.destroyed) { S.error = fail.message; renderAll(); runLeaving(); } });
        else load(undefined, true, {pid: pid, draft: sent, body: JSON.stringify(b), failure: e}).then(runLeaving);
        return false;
      }
      S.error = fail.message + " " + (hint || "Your points are still here; press Enter to try again.");
      // The retry belongs to this picture only; on any other picture it does nothing.
      if (e.offline) S.offline = () => { const c = picture(); if (c && c.picture === pid) afterRead(() => save(advance, extra, hint)); };
      renderAll();
      settled();
      runLeaving();
      return false;
    }
    S.saving = false;
    if (S.destroyed || r === null) return false;
    settled();
    const onward = advance && idx < pictures().length - 1;
    openPicture(onward ? idx + 1 : idx);
    if (S.leaving) { S.done = true; runLeaving(); }    // the host is going elsewhere: no onDone
    else if (advance && !onward && opts.onNextRound) opts.onNextRound();
    return true;
  }

  // A dart marked gone comes back by clearing the gone line, which is keyed to the picture it was saved on.
  async function bringBack(d) {
    if (S.saving) return;
    S.saving = true; S.error = null; S.offline = null; renderAll();
    try { await post({width: S.nat.w, height: S.nat.h, darts: [{dart_id: d.dart_id, state: "cleared"}], picture: null}, d.since); }
    catch (e) {
      if (S.destroyed) return;
      S.saving = false;
      const fail = saveFailure(e);
      if (fail.reload) { load(undefined, true).then(() => { if (!S.destroyed) { S.error = fail.message; renderAll(); runLeaving(); } }); return; }
      S.error = fail.message + " Press Bring back to try again."; renderAll(); settled(); runLeaving(); return;
    }
    S.saving = false;
    if (!S.destroyed) { openPicture(S.pi); settled(); runLeaving(); }
  }

  // ---- another dart here ----
  // The form is built once and kept, so that a redraw takes neither its text nor its focus.
  function openAdd() {
    const p = picture();
    if (!p || S.adding) { if (S.adding) S.adding.input.focus(); return; }
    const plan = missedDart(S.view, p);
    if (plan.why !== null) { S.notice = plan.why; renderAll(); return; }
    touch();
    addBar.replaceChildren();
    addBar.appendChild(el("span", "lk-ctext", plan.text));
    addBar.appendChild(el("span", null, "Where is it?"));
    const input = el("input", "lk-in");
    input.type = "text"; input.placeholder = "miss, s20, t20, d16, sb, db";
    input.setAttribute("aria-label", "where the missed dart is");
    input.addEventListener("keydown", ev => {
      if (ev.key === "Enter") { ev.preventDefault(); ev.stopPropagation(); if (!ev.repeat) sendAdd(); }
      if (ev.key === "Escape") { ev.preventDefault(); ev.stopPropagation(); closeAdd(); renderAll(); }
    });
    addBar.appendChild(input);
    const go = el("button", "lk-btn", "Add it"), no = el("button", "lk-btn", "Cancel");
    go.type = no.type = "button";
    go.addEventListener("click", () => { go.blur(); sendAdd(); });
    no.addEventListener("click", () => { no.blur(); closeAdd(); renderAll(); });
    addBar.appendChild(go); addBar.appendChild(no);
    const error = el("span", "lk-banner"); addBar.appendChild(error);
    if (plan.note) addBar.appendChild(el("div", "lk-addnote", plan.note));
    S.adding = {before: plan.before, input: input, go: go, error: error};
    renderAll();
    input.focus();
  }
  function closeAdd() { S.adding = null; addBar.replaceChildren(); }

  async function sendAdd() {
    const a = S.adding;
    if (!a || busy()) return;
    const text = a.input.value.trim();
    if (!text) { a.error.textContent = "Type where it is, for example miss or s20."; a.input.focus(); return; }
    S.saving = true; a.error.textContent = ""; writes++; S.waiting = null; renderAll();
    let r;
    try { r = await api("POST", "/api/rounds/" + opts.roundId + "/darts", {segment: text, before: a.before}); }
    catch (e) {
      if (S.destroyed) return;
      S.saving = false;
      if (e.status === 400) a.error.textContent = "Not added: " + e.message;
      else {                                 // no clear answer: it may be in the record all the same
        closeAdd();
        S.error = "No clear answer from the server (" + e.message + "). The dart may have been added: look at the list before you add it again.";
      }
      S.stale = true;                        // and the round may have changed: read it again
      renderAll(); settled(); runLeaving();
      if (S.adding === a) a.input.focus();
      return;
    }
    if (opts.onSaved) opts.onSaved(r.round);
    if (S.destroyed) return;
    S.saving = false; S.added = r.dart.id; S.addedAt = Date.now();
    closeAdd();
    takeView(r.round);                       // keeps the unsaved points, and asks for the new dart first
    S.added = null;
    S.notice = "Added. Click it now, then save.";
    renderAll(); settled(); runLeaving();
  }

  // ---- actions: keys and buttons both come through here ----
  function act() {
    const p = picture();
    if (!p) return;
    if (S.img === "missing") { forward(); return; }
    switch (enterAction(p, S.draft, isLast(), S.confirmEmpty)) {
      case "save": saveAndGo(); break;
      case "next": forward(); break;
      case "confirm-empty":
        S.confirmEmpty = true;
        S.notice = "No darts in this picture. Press Enter again to mark it empty (a picture of a board with nothing on it).";
        renderAll(); break;
      case "incomplete": {
        const e = S.draft.filter(x => x.dirty && x.state !== "gone" && !x.tip)[0];
        S.error = "Dart " + (posOf(e.dart_id) || "") + " has no tip. Click it, or press Undo.";
        renderAll(); break;
      }
    }
  }

  function edit(newDraft) {
    if (newDraft === S.draft) return false;
    S.history = pushHistory(S.history, S.draft);
    S.draft = newDraft; S.done = false;
    touch();
    renderAll();
    return true;
  }

  function run(action) {
    if (ONCE_ACTIONS.indexOf(action) >= 0 && busy()) return;
    // While a save is in flight nothing may leave the picture (a second bar would open).
    if (S.saving && ["close", "next-round", "prev-round", "next-picture", "prev-picture"].indexOf(action) >= 0) return;
    if (action === "act" && Date.now() - S.addedAt < 500) return;     // a double tap on the form's Enter
    const editing = ["act", "notail", "undo", "guess", "exclude", "clear", "missed"].indexOf(action) >= 0;
    if (editing && !editable) { if (action !== "act") return; }
    if (action !== "act") { if (S.confirmEmpty) { S.confirmEmpty = false; S.notice = null; } }
    switch (action) {
      case "act":
        if (!editable) { forward(); return; }
        afterRead(act); return;
      case "undo": {
        const u = undo(S.history);
        if (u) { S.draft = u.draft; S.history = u.history; S.pick = null; S.done = false; touch(); renderAll(); }
        return;
      }
      case "notail": {
        const i = active();
        const why = noTailNotice(S.draft, i);
        if (why !== null) { S.notice = why; renderAll(); return; }
        edit(setNoTail(S.draft, i));
        return;
      }
      case "guess": S.guessNext = !S.guessNext; renderAll(); return;
      case "missed": if (!busy() && S.img === "ok") openAdd(); return;
      case "exclude": {
        const p = picture();
        if (!p || S.img !== "ok") return;
        const go = async () => {          // skipping the last picture ends the round like a save
          const at = S.pi;
          if (await save(true, excludeBody(p, S.nat.w, S.nat.h), "Press Skip picture to try again.")
              && S.pi === at && isLast()) finish();
        };
        if (!unsaved()) { go(); return; }
        S.confirm = {text: "This picture has unsaved points. Skipping throws them away.", unsaved: true, options: [
          {label: "Skip anyway", run: () => { S.confirm = null; go(); }},
          {label: "Keep editing", run: () => { S.confirm = null; renderAll(); }},
        ]};
        renderAll(); return;
      }
      case "clear": {
        const p = picture();
        if (!p || S.img !== "ok") return;
        S.confirm = {text: (unsaved() ? "Unsaved points here will be lost too. " : "") + "Forget everything saved on this picture?", options: [
          {label: "Clear it", run: () => { S.confirm = null; const c = picture(); save(false, clearBody(c, S.nat.w, S.nat.h, goneList(c).filter(d => d.since === c.picture).map(d => d.dart_id)), "Press Clear picture to try again."); }},
          {label: "Keep it", run: () => { S.confirm = null; renderAll(); }},
        ]};
        renderAll(); return;
      }
      case "next-picture": gotoPicture(S.pi + 1); return;
      case "prev-picture": gotoPicture(S.pi - 1); return;
      case "next-round": nextRound(); return;
      case "prev-round": prevRound(); return;
      case "close":
        if (S.confirm) { S.confirm = null; renderAll(); return; }
        if (S.adding) { closeAdd(); renderAll(); return; }
        if (S.confirmEmpty) { S.confirmEmpty = false; S.notice = null; renderAll(); return; }
        if (opts.onClose) leave(() => opts.onClose());
        return;
    }
  }

  // ---- clicking ----
  function pointerPic(ev) { return toPicture(ev.clientX, ev.clientY, img.getBoundingClientRect(), S.nat.w, S.nat.h); }

  function place(p, shift) {
    const i = active();
    if (i < 0) {
      S.notice = "Every dart here is done. Press Enter to go on, or use Redo or Moved on a dart to click it again.";
      renderAll(); return;
    }
    const seen = !(shift || S.guessNext), late = !seen && !S.draft[i].tip;
    S.guessNext = false;
    edit(placePoint(S.draft, i, p[0], p[1], seen));
    const why = late ? lateNotice(picture(), Date.now() / 1000) : "";
    if (why) { S.notice = why; renderAll(); }
  }

  // Shift+click must not select text, and like any click it takes the focus out of a host's field.
  stageBox.addEventListener("mousedown", ev => {
    if (!ev.shiftKey) return;
    ev.preventDefault();
    if (document.activeElement) document.activeElement.blur();
  });
  stage.addEventListener("mousemove", ev => {
    S.pointer = pointerPic(ev);
    if (!queued) { queued = true; requestAnimationFrame(() => { queued = false; if (!S.destroyed) drawLens(); }); }
  });
  let queued = false;
  stage.addEventListener("click", ev => {
    if (ev.button !== 0 || !usable()) return;
    const p = pointerPic(ev);
    if (p) place(p, ev.shiftKey);
  });
  stage.addEventListener("contextmenu", ev => {
    ev.preventDefault();
    if (!usable()) return;
    const p = pointerPic(ev);
    if (!p) return;
    const hit = nearestPoint(S.draft, p[0], p[1], Math.max(6, 24 / S.scale));
    if (hit) { edit(removePoint(S.draft, hit.index, hit.which)); S.pick = hit.index; renderAll(); }
  });
  img.addEventListener("load", gotImage);
  img.addEventListener("error", () => {
    S.img = "missing"; stage.classList.add("lk-missing");
    S.notice = null; renderAll(); fireReady();
  });

  root.addEventListener("click", ev => {
    const b = ev.target.closest("button[data-act]");
    if (!b || !root.contains(b)) return;
    b.blur();                      // or the next Enter would press this button again
    run(b.dataset.act);
  });

  function onKey(ev) {
    if (S.destroyed) return;
    if (ev.ctrlKey || ev.metaKey || ev.altKey) return;
    const a = document.activeElement, tag = a && a.tagName;
    if (tag === "INPUT" || tag === "SELECT" || tag === "TEXTAREA") return;
    if ((tag === "BUTTON" || tag === "A") && (ev.key === "Enter" || ev.key === " ")) return;
    const action = keyAction(ev.key);
    if (action === null) return;
    if (action === "prev-round" && !opts.onPrevRound) return;
    if (action === "next-round" && !opts.onNextRound) return;
    if (action === "close" && !opts.onClose && !S.confirm && !S.confirmEmpty) return;
    ev.preventDefault();
    ev.stopPropagation();
    // Holding a key must never label a queue: these act once per press.
    if (ev.repeat && ONCE_ACTIONS.indexOf(action) >= 0) return;
    run(action);
  }
  document.addEventListener("keydown", onKey, true);

  // ---- picture size and drawing ----
  function fit() {
    const cs = getComputedStyle(stageBox);
    const padX = parseFloat(cs.paddingLeft) + parseFloat(cs.paddingRight);
    const padY = parseFloat(cs.paddingTop) + parseFloat(cs.paddingBottom);
    const aw = Math.max(80, stageBox.clientWidth - padX), ah = Math.max(80, stageBox.clientHeight - padY);
    const sc = Math.min(aw / S.nat.w, ah / S.nat.h, 2);
    S.scale = sc;
    const w = Math.max(1, Math.floor(S.nat.w * sc)), h = Math.max(1, Math.floor(S.nat.h * sc));
    img.style.width = w + "px"; img.style.height = h + "px";
    stage.style.width = w + "px"; stage.style.height = h + "px";
    const dpr = window.devicePixelRatio || 1;
    marks.style.width = w + "px"; marks.style.height = h + "px";
    marks.width = Math.round(w * dpr); marks.height = Math.round(h * dpr);
  }

  function refit() {
    if (S.destroyed) return;
    root.classList.toggle("lk-narrow", container.clientWidth < 760);
    if (S.img === "ok" || S.img === "missing") { fit(); draw(); }
  }
  window.addEventListener("resize", refit);
  let ro = null;
  if (typeof ResizeObserver !== "undefined") { ro = new ResizeObserver(refit); ro.observe(container); }
  root.classList.toggle("lk-narrow", container.clientWidth < 760);

  function stroke2(ctx, color, w, path, dash) {
    ctx.setLineDash(dash || []);
    ctx.lineWidth = w + 3; ctx.strokeStyle = "rgba(0,0,0,0.9)"; path(); ctx.stroke();
    ctx.lineWidth = w; ctx.strokeStyle = color; path(); ctx.stroke();
    ctx.setLineDash([]);
  }

  function entryColor(e) {
    if (e.dirty) return LK_COLOR.new;
    if (e.inherited) return LK_COLOR.inherited;
    return LK_COLOR.saved;
  }

  // Draw one dart: tip a cross-hair in a circle, tail a ring, a line between; guessed points dashed.
  function paintDart(ctx, e, k, ox, oy, r, isActive, label) {
    if (e.state === "gone" || !e.tip) return;
    const color = entryColor(e), lw = isActive ? 3 : 2;
    const tx = ox + e.tip.x * k, ty = oy + e.tip.y * k;
    const hasTail = e.tail && !e.tail.none;
    if (hasTail) {
      const ax = ox + e.tail.x * k, ay = oy + e.tail.y * k;
      stroke2(ctx, color, 1.5, () => { ctx.beginPath(); ctx.moveTo(tx, ty); ctx.lineTo(ax, ay); }, e.tip.seen && e.tail.seen ? [] : [5, 4]);
      stroke2(ctx, color, lw, () => { ctx.beginPath(); ctx.arc(ax, ay, r * 0.8, 0, Math.PI * 2); }, e.tail.seen ? [] : [4, 3]);
    }
    stroke2(ctx, color, lw, () => { ctx.beginPath(); ctx.arc(tx, ty, r, 0, Math.PI * 2); }, e.tip.seen ? [] : [4, 3]);
    stroke2(ctx, color, lw, () => {
      ctx.beginPath();
      ctx.moveTo(tx - r - 4, ty); ctx.lineTo(tx - 3, ty); ctx.moveTo(tx + 3, ty); ctx.lineTo(tx + r + 4, ty);
      ctx.moveTo(tx, ty - r - 4); ctx.lineTo(tx, ty - 3); ctx.moveTo(tx, ty + 3); ctx.lineTo(tx, ty + r + 4);
    });
    if (label) {
      ctx.font = "bold " + Math.round(r * 1.5) + "px ui-monospace, monospace";
      ctx.textAlign = "left"; ctx.textBaseline = "alphabetic";
      ctx.lineWidth = 3; ctx.strokeStyle = "rgba(0,0,0,0.9)"; ctx.strokeText(label, tx + r + 5, ty - r - 3);
      ctx.fillStyle = color; ctx.fillText(label, tx + r + 5, ty - r - 3);
    }
  }

  function paintModel(ctx, e, k, ox, oy, r) {
    if (!e.model || e.inherited || e.dirty || !e.tip || e.state === "gone") return;
    const mx = ox + e.model[0] * k, my = oy + e.model[1] * k;
    stroke2(ctx, LK_COLOR.model, 1.5, () => { ctx.beginPath(); ctx.moveTo(mx, my); ctx.lineTo(ox + e.tip.x * k, oy + e.tip.y * k); });
    stroke2(ctx, LK_COLOR.model, 2, () => { ctx.beginPath(); ctx.moveTo(mx, my - r); ctx.lineTo(mx + r, my); ctx.lineTo(mx, my + r); ctx.lineTo(mx - r, my); ctx.closePath(); });
  }

  function paintAll(ctx, k, ox, oy, r) {
    const ai = editable ? active() : -1;
    S.draft.forEach(e => paintModel(ctx, e, k, ox, oy, r));
    S.draft.forEach((e, i) => { if (i !== ai) paintDart(ctx, e, k, ox, oy, r, false, String(posOf(e.dart_id) || "")); });
    if (ai >= 0) paintDart(ctx, S.draft[ai], k, ox, oy, r, true, String(posOf(S.draft[ai].dart_id) || ""));
  }

  function draw() {
    const ctx = marks.getContext("2d");
    ctx.setTransform(1, 0, 0, 1, 0, 0);
    ctx.clearRect(0, 0, marks.width, marks.height);
    if (S.img === "ok") {
      const dpr = marks.width / marks.clientWidth;
      ctx.scale(dpr, dpr);
      paintAll(ctx, S.scale, 0, 0, 10);
    }
    stage.style.cursor = usable() && active() >= 0 ? "crosshair" : "default";
    drawLens();
  }

  function drawLens() {
    const ctx = lens.getContext("2d");
    const dpr = lens.width / LK_LENS_PX;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = "#000"; ctx.fillRect(0, 0, LK_LENS_PX, LK_LENS_PX);
    const p = S.pointer;
    if (S.img !== "ok" || !p) {
      ctx.fillStyle = "#7f8696"; ctx.font = "13px ui-monospace, monospace"; ctx.textAlign = "center";
      ctx.fillText(S.img === "ok" ? "move the pointer over the picture" : "no picture", LK_LENS_PX / 2, LK_LENS_PX / 2);
      lensXY.textContent = "";
      return;
    }
    const k = LK_LENS_PX / LK_LENS_SPAN, half = LK_LENS_SPAN / 2;
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(img, p[0] - half, p[1] - half, LK_LENS_SPAN, LK_LENS_SPAN, 0, 0, LK_LENS_PX, LK_LENS_PX);
    ctx.save();
    ctx.beginPath(); ctx.rect(0, 0, LK_LENS_PX, LK_LENS_PX); ctx.clip();
    paintAll(ctx, k, LK_LENS_PX / 2 - p[0] * k, LK_LENS_PX / 2 - p[1] * k, 11);
    ctx.restore();
    const c = LK_LENS_PX / 2, gap = 6, arm = 24;
    const cross = () => {
      ctx.beginPath();
      ctx.moveTo(c - gap - arm, c); ctx.lineTo(c - gap, c); ctx.moveTo(c + gap, c); ctx.lineTo(c + gap + arm, c);
      ctx.moveTo(c, c - gap - arm); ctx.lineTo(c, c - gap); ctx.moveTo(c, c + gap); ctx.lineTo(c, c + gap + arm);
    };
    ctx.lineCap = "butt";
    ctx.lineWidth = 3; ctx.strokeStyle = "rgba(0,0,0,0.55)"; cross(); ctx.stroke();
    ctx.lineWidth = 1.5; ctx.strokeStyle = "#ff4fd8"; cross(); ctx.stroke();
    lensXY.textContent = p[0].toFixed(1) + ", " + p[1].toFixed(1);
  }

  // ---- building the head, the list, the foot ----
  function enterLabel() {
    const p = picture();
    if (!p || !editable) return "Next";
    return enterWord(enterAction(p, S.draft, isLast(), S.confirmEmpty), isPhantom(p, S.draft) && !unsaved(),
                     isLast(), !!opts.onNextRound, opts.lastLabel);
  }

  function renderHead() {
    head.replaceChildren();
    const v = S.view;
    const title = el("div", "lk-title");
    if (v) {
      title.appendChild(el("b", null, "Round " + v.number));
      title.appendChild(el("span", "lk-st lk-st-" + v.status.round, statusWord(v.status.round)));
      title.appendChild(el("span", "lk-dim", plural(v.status.labelled, "dart") + " of " + v.status.of + " done"));
    } else if (!S.missing) title.appendChild(el("span", "lk-dim", "loading\u2026"));
    head.appendChild(title);
    const strip = el("div", "lk-strip");
    pictures().forEach((p, i) => {
      const b = el("button", "lk-pic-btn lk-w-" + pictureWord(p) + (i === S.pi ? " lk-on" : "") + (p.phantom ? " lk-ph" : ""));
      b.type = "button";
      b.appendChild(el("span", "lk-n", String(i + 1)));
      if (p.phantom) b.appendChild(el("span", "lk-sub", "deleted"));
      b.title = "Picture " + (i + 1) + (p.phantom ? " (a dart that was deleted)" : "") + ": " + pictureWord(p) + (p.old ? ", old label" : "");
      b.addEventListener("click", () => { b.blur(); gotoPicture(i); });
      strip.appendChild(b);
    });
    head.appendChild(strip);
    const nav = el("div", "lk-nav");
    LK_NAV.forEach(d => {
      if (d.needs && !opts[d.needs]) return;
      const b = button(d);
      if (d.act === "prev-picture") b.disabled = S.pi <= 0;
      if (d.act === "next-picture") b.disabled = isLast();
      nav.appendChild(b);
    });
    head.appendChild(nav);
  }

  function renderConfirm() {
    confirmBar.replaceChildren();
    confirmBar.style.display = S.confirm ? "" : "none";
    if (!S.confirm) return;
    confirmBar.appendChild(el("span", "lk-ctext", S.confirm.text));
    S.confirm.options.forEach(o => {
      const b = el("button", "lk-btn", o.label); b.type = "button";
      b.addEventListener("click", () => { b.blur(); o.run(); });
      confirmBar.appendChild(b);
    });
  }

  function renderAdd() {
    addBar.style.display = S.adding ? "" : "none";
    if (S.adding) S.adding.go.disabled = S.adding.input.disabled = S.saving;
  }

  function renderPrompt() {
    prompt.replaceChildren();
    prompt.className = "lk-prompt";
    const p = picture();
    if (!p) { prompt.textContent = S.view && !S.view.pictures.length ? "This round has no saved pictures to label." : ""; return; }
    if (!editable) { prompt.textContent = "View only."; return; }
    if (S.img === "missing") { prompt.textContent = "The picture file is missing; it can only be passed over."; prompt.classList.add("lk-bad"); return; }
    const i = active();
    if (i < 0) {
      prompt.textContent = unsaved() ? "All done here. Enter saves." : "Nothing left to click on this picture.";
      prompt.classList.add("lk-ok"); return;
    }
    const e = S.draft[i], pos = posOf(e.dart_id);
    const what = !e.tip ? "TIP" : "TAIL";
    const line1 = el("div", "lk-p1", "Click the " + what + " of dart " + (pos === null ? "" : pos + " ") + "(" + e.name + ")");
    prompt.appendChild(line1);
    const guess = S.guessNext ? " Next click is a guess (hidden)." : "";
    const hint = !e.tip ? "Where the steel point enters the board." : "The back of the flight. Space if there is none to place.";
    prompt.appendChild(el("div", "lk-p2", hint + guess));
    if (S.guessNext) prompt.classList.add("lk-guess");
  }

  function renderMsgs() {
    msgs.replaceChildren();
    const p = picture();
    if (S.offline) {
      const b = el("div", "lk-banner", "cannot reach the server. ");
      const r = el("button", "lk-btn", "retry"); r.type = "button"; r.addEventListener("click", () => S.offline());
      b.appendChild(r); msgs.appendChild(b);
    }
    if (S.error) msgs.appendChild(el("div", "lk-banner", S.error));
    if (S.notice) msgs.appendChild(el("div", "lk-note", S.notice));
    if (S.saving) msgs.appendChild(el("div", "lk-note", "saving\u2026"));
    if (p && p.state === "excluded") msgs.appendChild(el("div", "lk-note lk-warn", "This picture is skipped: it is not used for training. Clear picture undoes that."));
    if (p && p.old) msgs.appendChild(el("div", "lk-note", "An old label (tips only) covers this picture and still trains as before. Saving here replaces it."));
    if (p && p.phantom) msgs.appendChild(el("div", "lk-note", "A deleted dart's picture. Saving marks it checked: the darts listed are all the darts in it."));
  }

  function rowButton(label, title, fn) {
    const b = el("button", "lk-mini", label); b.type = "button"; b.title = title;
    b.addEventListener("click", ev => { ev.stopPropagation(); b.blur(); fn(); });
    return b;
  }

  function renderList() {
    list.replaceChildren();
    const p = picture();
    if (!p) return;
    const ai = editable ? active() : -1, ords = ordinals();
    S.draft.forEach((e, i) => {
      const cls = "lk-dart" + (i === ai ? " lk-active" : "") + (e.inherited ? " lk-inh" : "") + (e.dirty ? " lk-dirty" : "")
        + (e.state === "gone" ? " lk-gone" : "") + (e.own ? " lk-own" : "");
      const row = el("div", cls);
      const top = el("div", "lk-dtop");
      const sw = el("span", "lk-sw"); sw.style.background = e.state === "gone" ? "transparent" : entryColor(e);
      top.appendChild(sw);
      const pos = posOf(e.dart_id);
      top.appendChild(el("span", "lk-dn", pos === null ? "\u00b7" : String(pos)));
      top.appendChild(el("span", "lk-dname", e.name));
      top.appendChild(el("span", "lk-dword", dartWord(e, ords)));
      row.appendChild(top);
      const note = checkNote(e.check, segOf(e.dart_id), S.view.calibrated);
      if (note && !e.dirty && !e.inherited) row.appendChild(el("div", "lk-dnote", note));
      if (e.late && !e.dirty) row.appendChild(el("div", "lk-dnote", LATE_GUESS));
      if (editable && !S.saving) {
        const btns = el("div", "lk-dbtns");
        if (e.inherited) btns.appendChild(rowButton("Moved", "This dart was knocked or moved: click it again on this picture", () => { S.pick = i; edit(markMoved(S.draft, i)); S.pick = i; renderAll(); }));
        else if (e.tip && e.state !== "gone") btns.appendChild(rowButton("Redo", "Take its points away and click it again", () => { S.pick = i; edit(markMoved(S.draft, i)); S.pick = i; renderAll(); }));
        if (e.state !== "gone" && canGone(S.view, p, e.dart_id)) btns.appendChild(rowButton("Gone", "This dart is no longer in the board from this picture on", () => edit(markGone(S.draft, i))));
        row.appendChild(btns);
      }
      if (editable && isUnfinished(e)) row.addEventListener("click", () => { S.pick = i; renderAll(); });
      list.appendChild(row);
    });
    goneList(p).forEach(d => {
      const row = el("div", "lk-dart lk-gone lk-savedgone");
      const top = el("div", "lk-dtop");
      top.appendChild(el("span", "lk-sw"));
      const pos = posOf(d.dart_id);
      top.appendChild(el("span", "lk-dn", pos === null ? "\u00b7" : String(pos)));
      top.appendChild(el("span", "lk-dname", d.name));
      top.appendChild(el("span", "lk-dword", "gone since picture " + (ords[d.since] !== undefined ? ords[d.since] : "?")));
      row.appendChild(top);
      if (editable && !S.saving) {
        const btns = el("div", "lk-dbtns");
        btns.appendChild(rowButton("Bring back", "Forget that it was marked gone (on picture " + (ords[d.since] !== undefined ? ords[d.since] : "?") + ")", () => leave(() => bringBack(d))));
        row.appendChild(btns);
      }
      list.appendChild(row);
    });
    if (!S.draft.length) list.appendChild(el("div", "lk-note", "No darts are in this picture."));
  }

  function renderFoot() {
    foot.replaceChildren();
    if (!editable) { foot.appendChild(el("span", "lk-dim", "View only: no editing here.")); return; }
    LK_BUTTONS.forEach(d => {
      const def = Object.assign({}, d);
      if (d.act === "act") def.label = enterLabel();
      const b = button(def, d.act === "act" ? "lk-primary" : "");
      if (d.act === "guess" && S.guessNext) b.classList.add("lk-on");
      if (d.act === "undo") b.disabled = !S.history.length;
      if (d.act === "notail") b.disabled = noTailNotice(S.draft, active()) !== null;
      if (busy() || S.img !== "ok") { if (d.act !== "undo" && d.act !== "guess") b.disabled = d.act === "act" ? S.img === "loading" || S.saving : true; }
      foot.appendChild(b);
    });
  }

  function renderAll() {
    if (S.destroyed) return;
    renderHead(); renderConfirm(); renderAdd(); renderPrompt(); renderMsgs(); renderList(); renderFoot();
    stageMsg.textContent = S.missing ? S.missing : S.loading ? "loading\u2026" : S.img === "missing" ? "The picture file is missing." : "";
    stageMsg.style.display = stageMsg.textContent ? "" : "none";
    stage.style.visibility = S.view && pictures().length ? "" : "hidden";
    root.classList.toggle("lk-viewonly", !editable);
    root.classList.toggle("lk-empty", !S.view || !pictures().length);
    if (S.img === "ok") { fit(); draw(); } else drawLens();
  }

  renderAll();
  load(opts.startDartId, false);

  const handle = {
    destroy: function () {
      if (lkLive === handle) lkLive = null;
      S.destroyed = true; seq++;
      document.removeEventListener("keydown", onKey, true);
      window.removeEventListener("resize", refit);
      if (ro) ro.disconnect();
      container.replaceChildren();
    },
    hasUnsaved: function () { return unsaved(); },
    close: function () { run("close"); },
    leave: function (go) { if (!S.destroyed) leave(go); },
    roundChanged: function () { if (!S.destroyed) { S.stale = true; settled(); } },
    placeAt: function (x, y, seen) { if (usable()) place([x, y], seen === false); },
    lensAt: function (x, y) { S.pointer = [x, y]; drawLens(); },
  };
  lkLive = handle;
  return handle;
}};
"""

KIT_SCRIPT = '"use strict";\n' + KIT_JS + KIT_UI_JS

KIT_CSS = r"""
.lk-root {
  --lk-bg: #12141a; --lk-panel: #1b1e27; --lk-line: #2b3040; --lk-fg: #e6e8ee; --lk-dim: #8b92a3;
  --lk-amber: #ffb52e; --lk-green: #4cd27a; --lk-red: #ff6b6b; --lk-blue: #6cb4ff; --lk-sel: #262b3a;
  display: flex; flex-direction: column; width: 100%; height: 100%; min-height: 0; overflow: hidden;
  background: var(--lk-bg); color: var(--lk-fg); box-sizing: border-box; position: relative;
  font: 15px/1.35 ui-monospace, "DejaVu Sans Mono", Menlo, Consolas, monospace;
  user-select: none; -webkit-user-select: none;
}
.lk-root *, .lk-root *::before, .lk-root *::after { box-sizing: border-box; }
.lk-head { display: flex; flex-wrap: wrap; gap: 0.3rem 1rem; align-items: center; padding: 0.4rem 0.7rem; border-bottom: 1px solid var(--lk-line); flex: none; }
.lk-title { display: flex; gap: 0.7ch; align-items: baseline; flex-wrap: wrap; }
.lk-st { font-size: 0.85em; padding: 0 0.6ch; border-radius: 3px; border: 1px solid var(--lk-line); color: var(--lk-dim); }
.lk-st-labelled { color: var(--lk-green); border-color: var(--lk-green); }
.lk-st-partial { color: var(--lk-amber); border-color: var(--lk-amber); }
.lk-dim { color: var(--lk-dim); font-size: 0.9em; }
.lk-strip { display: flex; gap: 0.3rem; flex-wrap: wrap; }
.lk-pic-btn { font: inherit; color: var(--lk-fg); background: var(--lk-panel); border: 1px solid var(--lk-line); border-bottom: 4px solid var(--lk-line); border-radius: 4px; padding: 0.05rem 0.7rem; cursor: pointer; display: flex; flex-direction: column; align-items: center; line-height: 1.15; min-width: 2.6rem; }
.lk-pic-btn .lk-sub { font-size: 0.6em; color: var(--lk-dim); }
.lk-pic-btn.lk-ph { border-style: dashed; }
.lk-pic-btn.lk-w-labelled { border-bottom-color: var(--lk-green); }
.lk-pic-btn.lk-w-tip { border-bottom-color: var(--lk-amber); }
.lk-pic-btn.lk-w-skipped { color: var(--lk-dim); text-decoration: line-through; }
.lk-pic-btn.lk-on { background: var(--lk-sel); border-color: var(--lk-blue); border-bottom-color: var(--lk-blue); }
.lk-nav { display: flex; gap: 0.3rem; flex-wrap: wrap; margin-left: auto; }
.lk-btn { font: inherit; font-size: 0.9em; color: var(--lk-fg); background: var(--lk-panel); border: 1px solid var(--lk-line); border-radius: 4px; padding: 0.2rem 0.6rem; cursor: pointer; display: inline-flex; gap: 0.7ch; align-items: baseline; }
.lk-btn:hover:not(:disabled), .lk-pic-btn:hover, .lk-mini:hover { border-color: var(--lk-dim); }
.lk-btn:disabled { opacity: 0.4; cursor: default; }
.lk-btn.lk-on { border-color: var(--lk-amber); color: var(--lk-amber); }
.lk-btn.lk-primary { background: #1f3a2a; border-color: var(--lk-green); color: #d8ffe6; font-weight: bold; }
.lk-key { font: inherit; font-size: 0.75em; color: var(--lk-dim); border: 1px solid var(--lk-line); border-radius: 3px; padding: 0 0.5ch; background: #0e1015; }
.lk-btn:focus-visible, .lk-pic-btn:focus-visible, .lk-mini:focus-visible { outline: 2px solid var(--lk-blue); outline-offset: 1px; }
.lk-confirm { flex: none; display: flex; gap: 0.6rem; align-items: center; flex-wrap: wrap; padding: 0.4rem 0.7rem; background: #3a2d10; border-bottom: 1px solid var(--lk-amber); color: #ffe2a8; }
.lk-confirm.lk-add { background: #14233a; border-bottom-color: var(--lk-blue); color: var(--lk-fg); }
.lk-in { font: inherit; width: 30ch; color: var(--lk-fg); background: var(--lk-bg); border: 1px solid var(--lk-line); border-radius: 4px; padding: 0.2rem 0.5rem; user-select: text; -webkit-user-select: text; }
.lk-in:focus { outline: none; border-color: var(--lk-blue); }
.lk-addnote { flex-basis: 100%; color: var(--lk-amber); font-size: 0.85em; }
.lk-body { flex: 1; min-height: 0; display: flex; }
.lk-stagebox { flex: 1; min-width: 0; min-height: 0; display: flex; align-items: center; justify-content: center; padding: 6px; position: relative; overflow: hidden; }
.lk-stage { position: relative; background: #000; line-height: 0; flex: none; }
.lk-stage.lk-missing .lk-pic { visibility: hidden; }
.lk-pic { display: block; -webkit-user-drag: none; }
.lk-marks { position: absolute; left: 0; top: 0; pointer-events: none; }
.lk-stagemsg { position: absolute; color: var(--lk-dim); }
.lk-side { width: 312px; flex: none; overflow-y: auto; overflow-x: hidden; border-left: 1px solid var(--lk-line); padding: 0.5rem 0.6rem; }
.lk-prompt { min-height: 5.6em; padding: 0.4rem 0.5rem; border: 1px solid var(--lk-blue); border-radius: 4px; background: #14233a; margin-bottom: 0.4rem; }
.lk-prompt.lk-ok { border-color: var(--lk-green); background: #14301f; }
.lk-prompt.lk-bad { border-color: var(--lk-red); background: #3a1a1a; }
.lk-prompt.lk-guess { border-style: dashed; border-color: var(--lk-amber); }
.lk-p1 { font-weight: bold; }
.lk-p2 { color: var(--lk-dim); font-size: 0.8em; margin-top: 0.1rem; }
.lk-msgs > div { padding: 0.15rem 0; }
.lk-banner { color: var(--lk-red); }
.lk-note { color: var(--lk-dim); font-size: 0.82em; }
.lk-note.lk-warn { color: var(--lk-amber); }
.lk-lens { display: block; width: 280px; height: 280px; border: 1px solid var(--lk-line); background: #000; }
.lk-lensinfo { display: flex; justify-content: space-between; color: var(--lk-dim); font-size: 0.8em; padding: 0.15rem 0 0.4rem; }
.lk-dart { padding: 0.3rem 0.45rem; border-left: 4px solid transparent; border-bottom: 1px solid var(--lk-line); }
.lk-dart.lk-active { background: var(--lk-sel); border-left-color: var(--lk-blue); }
.lk-dart.lk-dirty { border-left-color: var(--lk-blue); }
.lk-dart.lk-inh { color: #d5d8e0; }
.lk-dart.lk-gone { color: var(--lk-dim); }
.lk-dart.lk-gone .lk-dname { text-decoration: line-through; }
.lk-dtop { display: flex; gap: 1ch; align-items: baseline; }
.lk-sw { width: 0.8em; height: 0.8em; border-radius: 50%; border: 2px solid #fff3; flex: none; align-self: center; }
.lk-dn { color: var(--lk-dim); min-width: 1.4ch; }
.lk-dword { margin-left: auto; font-size: 0.82em; color: var(--lk-dim); text-align: right; }
.lk-dart.lk-dirty .lk-dword { color: var(--lk-blue); }
.lk-dnote { color: var(--lk-amber); font-size: 0.78em; padding-left: 3ch; }
.lk-dbtns { display: flex; gap: 0.3rem; padding: 0.2rem 0 0 3ch; }
.lk-mini { font: inherit; font-size: 0.75em; color: var(--lk-fg); background: var(--lk-panel); border: 1px solid var(--lk-line); border-radius: 3px; padding: 0 0.6ch; cursor: pointer; }
.lk-help { color: var(--lk-dim); font-size: 0.75em; padding-top: 0.6rem; }
.lk-foot { flex: none; display: flex; flex-wrap: wrap; gap: 0.35rem; padding: 0.4rem 0.7rem; border-top: 1px solid var(--lk-line); background: var(--lk-bg); }
.lk-empty .lk-side, .lk-empty .lk-foot, .lk-empty .lk-nav { display: none; }
.lk-narrow .lk-body { flex-direction: column; }
.lk-narrow .lk-side { width: auto; max-height: 45%; border-left: none; border-top: 1px solid var(--lk-line); }
.lk-narrow .lk-lens, .lk-narrow .lk-lensinfo { display: none; }
"""

KIT_PAGE_JS = r"""
// The bare page: nothing but the kit, full window. Test hooks, for reviewing the look only:
//   still=<ms>   after the first full draw wait that long, then set document.title to "ready"
//   demo=<json>  [[x, y, seen], ...] placed as clicks after loading (unsaved, nothing is posted)
//   pointer=x,y  put the lens at that picture position
//   dart=<id>    open the picture of that dart
(function () {
  const q = new URLSearchParams(location.search);
  const host = document.getElementById("kit");
  const round = parseInt(q.get("round"), 10);
  if (!(round > 0)) { host.textContent = "No round given. Use /labelkit?round=<round id>."; document.title = "ready"; return; }
  const still = q.get("still");
  let kit = null;
  function ready() {
    if (q.get("demo")) {
      let pts = [];
      try { pts = JSON.parse(q.get("demo")); } catch (e) { pts = []; }
      pts.forEach(function (p) { kit.placeAt(p[0], p[1], p[2] !== false); });
    }
    if (q.get("pointer")) { const xy = q.get("pointer").split(",").map(Number); kit.lensAt(xy[0], xy[1]); }
    if (still !== null) setTimeout(function () { document.title = "ready"; }, parseInt(still, 10) || 0);
  }
  kit = LabelKit.mount(host, {
    roundId: round, editable: q.get("view") !== "1",
    startDartId: q.get("dart") ? parseInt(q.get("dart"), 10) : null,
    onReady: function () { setTimeout(ready, 0); },
  });
})();
"""

KIT_PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Label kit</title>
<style>
html, body { margin: 0; height: 100%; background: #12141a; color: #e6e8ee; font: 15px ui-monospace, "DejaVu Sans Mono", monospace; }
#kit { position: absolute; left: 0; top: 0; right: 0; bottom: 0; }
@@CSS@@
</style>
</head>
<body>
<div id="kit"></div>
<script>
@@SCRIPT@@
@@PAGE@@
</script>
</body>
</html>
""".replace("@@CSS@@", KIT_CSS).replace("@@SCRIPT@@", KIT_SCRIPT).replace("@@PAGE@@", KIT_PAGE_JS)
