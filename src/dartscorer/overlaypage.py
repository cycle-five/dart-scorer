"""The stream overlay pages.

``BOARD_PAGE`` is the picture-and-lights page; ``SCORE_PAGE`` is the scoreboard.
Each is one inline HTML document: nothing is fetched from anywhere but the
scorer. The pieces are named strings so that both pages share ``COMMON_JS`` and
``SHARED_CSS``.
"""

import json

from dartscorer import config

COMMON_JS = r"""
const PARAMS = new URLSearchParams(location.search);
const STILL = PARAMS.has("still") ? Number(PARAMS.get("still")) : null;

// Inside a frame of one of our own pages (not the OBS shell, which is a file).
function framedByUs() {
  try { return typeof window !== "undefined" && window.parent !== window &&
               window.parent.location.origin === location.origin; }
  catch (e) { return false; }
}

function connect(onState, onDown) {
  let firstBuild = null, current = null, retry = null;
  function open() {
    const es = current = new EventSource("/api/overlay/events");
    let first = true;
    let failed = false;
    es.addEventListener("state", function (ev) {
      let state;
      try { state = JSON.parse(ev.data); } catch (e) { return; }
      if (firstBuild === null) firstBuild = state.build;
      else if (state.build !== firstBuild) { location.reload(); return; }
      const wasFirst = first;
      first = false;
      onState(state, wasFirst);
    });
    es.onerror = function () {
      if (failed) return;
      failed = true;
      es.close();
      current = null;
      onDown();
      retry = setTimeout(open, 1000);
    };
  }
  // A browser gives one server six connections and this page holds two, so framed by one of
  // ours it lets them go while its tab is hidden. onDown(true): nothing has stopped.
  if (framedByUs()) {
    let paused = !!document.hidden;
    document.addEventListener("visibilitychange", function () {
      if (!!document.hidden === paused) return;
      paused = !!document.hidden;
      if (!paused) { open(); return; }
      if (retry !== null) { clearTimeout(retry); retry = null; }
      if (current) { current.close(); current = null; onDown(true); }
    });
    if (paused) return;
  }
  open();
}

function landRingClass(dart) {
  if (dart.miss || dart.ring === "miss") return null;
  return dart.ring === "single" ? "cold" : "hot";
}

function diffState(prev, next, opts) {
  const first = !!(opts && opts.first), still = !!(opts && opts.still);
  const out = [];
  const prevDarts = prev ? prev.round.darts : [];
  const nextDarts = next.round.darts;
  const before = new Map(prevDarts.map(function (d) { return [d.id, d]; }));
  const after = new Set(nextDarts.map(function (d) { return d.id; }));
  nextDarts.forEach(function (d) {
    if (first) out.push({kind: still ? "land" : "steady", dart: d});
    else if (!before.has(d.id)) out.push({kind: "land", dart: d});
    else {
      const o = before.get(d.id);
      if (o.label !== d.label || JSON.stringify(o.cells) !== JSON.stringify(d.cells)) out.push({kind: "move", dart: d});
    }
  });
  if (!first) {
    prevDarts.forEach(function (d) {
      if (!after.has(d.id) && (nextDarts.length > 0 || next.ended === null)) out.push({kind: "gone", id: d.id});
    });
  }
  const ended = next.ended;
  if (!first && prevDarts.length > 0 && nextDarts.length === 0 && ended) out.push({kind: "clear", how: ended.how});
  const shortPull = ended && ended.how === "pulled" && (ended.darts === 1 || ended.darts === 2);
  if (nextDarts.length >= 3) {
    const prevTotal = prev ? prev.round.total : null;
    if (!(first && !still) && (prevDarts.length < 3 || prevTotal !== next.round.total))
      out.push({kind: "total", value: next.round.total, tier: next.round.tier, small: false});
  } else if (nextDarts.length === 0 && shortPull) {
    if ((!first && prevDarts.length > 0) || (first && still))
      out.push({kind: "total", value: ended.total, tier: ended.tier, small: true});
  }
  return out;
}

function freezeAt(ms) {
  document.getAnimations().forEach(function (a) { a.pause(); a.currentTime = ms; });
}

function afterFirst(wait) {
  // still mode only: let the first frame of the animations start, then freeze them;
  // `wait` is an optional promise (the scoreboard's stats) to wait for first
  if (STILL === null) return;
  function go() {
    requestAnimationFrame(function () {
      requestAnimationFrame(function () {
        freezeAt(STILL);
        document.documentElement.dataset.frozen = "1";
      });
    });
  }
  if (wait) wait.then(go, go); else go();
}
"""

SHARED_CSS = r"""
:root {
  --sisal: #ecd9a8;
  --ink: #0a0a0a;
  --plate: rgba(10, 10, 10, 0.86);
  --red: #e8364f;
  --green: #17a06a;
  --cold: #59d8ff;
  --hot: #ffb21f;
  --font: "Fira Sans Compressed", "Fira Sans Condensed", "Roboto Condensed", sans-serif;
}
"""

BOARD_CSS = SHARED_CSS + r"""
:root {
  /* timing */
  --t-ring: 600ms;
  --t-flash: 600ms;
  --t-pop: 1400ms;
  --t-total: 2600ms;
  --t-count: 700ms;
  --t-clear: 450ms;
  /* light strength by level (1, 2, 3 darts in a bed): opacity of each stacked layer */
  --tint-1: 0.85; --tint-2: 0.95; --tint-3: 1;
  --glow-1: 1; --glow-2: 1; --glow-3: 1;
  --boost-1: 0;   --boost-2: 0.55; --boost-3: 0.85;
  --core-1: 0;    --core-2: 0.25; --core-3: 0.7;
  --bloom-1: 0.75; --bloom-2: 0.9; --bloom-3: 1;
  --bw-1: 20px; --bw-2: 40px; --bw-3: 64px;
  --bb-1: 7px;  --bb-2: 13px; --bb-3: 20px;
  --rim-1: 0.70;  --rim-2: 0.85;  --rim-3: 1;
  --cream: 0.3;   /* screen strength on cream beds, relative to black ones */
  --rim-width: 1.6px;
  --cold-deep: #12b4f0;
  --hot-deep: #ff9a00;
}
@property --n { syntax: "<integer>"; inherits: false; initial-value: 0; }
html, body { margin: 0; height: 100%; background: transparent; overflow: hidden; }
/* the whole picture, as large as the window allows and centred: the window's shape is whatever the
   browser source was set to, and the picture's changes with every new crop */
body { display: grid; place-items: center; }
#stage { position: relative; width: min(100vw, calc(100vh * var(--ar))); container-type: inline-size;
  visibility: hidden; }
#stage.ready { visibility: visible; }
#stage > *, #plane > * { position: absolute; left: 0; top: 0; width: 100%; height: 100%; display: block; }
/* head-on: the plane is the picture at its own size, carried by one matrix onto the square stage */
#stage.flat { overflow: hidden; }
#stage.flat #plane { transform-origin: 0 0; }
#pic.off, #empty.off, #cut.off { visibility: hidden; }
#tint { mix-blend-mode: multiply; }
#glow { mix-blend-mode: screen; }
svg { overflow: hidden; pointer-events: none; }
path { fill-rule: evenodd; }
.cell.hot { --c: var(--hot); --c-deep: var(--hot-deep); }
.cell.cold { --c: var(--cold); --c-deep: var(--cold-deep); }
.cell.crm { --k: var(--cream); }
.cell[data-level="1"] { --a-tint: var(--tint-1); --a-glow: var(--glow-1); --a-boost: var(--boost-1); --a-core: var(--core-1); --a-bloom: var(--bloom-1); --bw: var(--bw-1); --bb: var(--bb-1); --a-rim: var(--rim-1); }
.cell[data-level="2"] { --a-tint: var(--tint-2); --a-glow: var(--glow-2); --a-boost: var(--boost-2); --a-core: var(--core-2); --a-bloom: var(--bloom-2); --bw: var(--bw-2); --bb: var(--bb-2); --a-rim: var(--rim-2); }
.cell[data-level="3"] { --a-tint: var(--tint-3); --a-glow: var(--glow-3); --a-boost: var(--boost-3); --a-core: var(--core-3); --a-bloom: var(--bloom-3); --bw: var(--bw-3); --bb: var(--bb-3); --a-rim: var(--rim-3); }
.tint { fill: var(--c-deep); --o: var(--a-tint); opacity: var(--o); }
.glow { fill: url(#g-cold); --o: calc(var(--a-glow) * var(--k, 1)); opacity: var(--o); }
.glow.hot { fill: url(#g-hot); }
.boost { fill: url(#g-cold); --o: calc(var(--a-boost) * var(--k, 1)); opacity: var(--o); }
.boost.hot { fill: url(#g-hot); }
.core { fill: #fff; --o: calc(var(--a-core) * var(--k, 1)); opacity: var(--o); }
.bloom { fill: none; stroke: var(--c); stroke-width: var(--bw); stroke-linejoin: round;
  filter: blur(var(--bb)); --o: var(--a-bloom); opacity: var(--o); }
.rim { fill: none; stroke: color-mix(in srgb, var(--c) 35%, white); stroke-width: var(--rim-width);
  stroke-linejoin: round; --o: var(--a-rim); opacity: var(--o); }
.flash { animation: flash var(--t-flash) ease-out; }
.out { animation: out var(--t-clear) ease-in forwards; }
@keyframes flash { 0%, 30% { opacity: 1; } 100% { opacity: var(--o); } }
@keyframes out { to { opacity: 0; } }
.ring { fill: none; stroke-width: 3; opacity: 0; animation: ring var(--t-ring) ease-out forwards;
  filter: drop-shadow(0 0 3px var(--c)); }
.ring.hot { --c: var(--hot); stroke: var(--hot); }
.ring.cold { --c: var(--cold); stroke: var(--cold); }
@keyframes ring { 0% { r: 3px; opacity: 1; stroke-width: 4px; } 100% { r: 58px; opacity: 0; stroke-width: 1px; } }
.pop { font: 800 24px var(--font); font-variant-numeric: tabular-nums; fill: var(--sisal);
  stroke: var(--ink); stroke-width: 3px; paint-order: stroke; stroke-linejoin: round; opacity: 0;
  animation: pop var(--t-pop) ease-out forwards; }
.pop.miss { font-size: 18px; }
@keyframes pop {
  0% { opacity: 0; transform: translateY(6px); }
  12% { opacity: 1; transform: translateY(0); }
  60% { opacity: 1; }
  100% { opacity: 0; transform: translateY(-30px); }
}
#totals { pointer-events: none; }
.total { position: absolute; left: 0; width: 100%; bottom: 7cqw; text-align: center; opacity: 0;
  font-family: var(--font); font-weight: 800; font-variant-numeric: tabular-nums; line-height: 1;
  font-size: var(--size); --col: var(--sisal);
  animation: total var(--t-total) ease-out forwards; }
.total.small { --size-k: 0.62; }
.total.low { --size: calc(15cqw * var(--size-k, 1)); }
.total.good { --size: calc(18cqw * var(--size-k, 1)); --col: #f7e9bd; }
.total.ton { --size: calc(21cqw * var(--size-k, 1)); --col: #ffe9a6; }
.total.high { --size: calc(24cqw * var(--size-k, 1)); --col: #ffd04a; }
.total.max { --size: calc(25cqw * var(--size-k, 1)); --col: #ffc533; }
.total { --sw: calc(max(2px, 0.8cqw) * var(--size-k, 1)); }
.total .num { display: inline-block; position: relative; counter-reset: n var(--n); color: transparent;
  -webkit-text-stroke: var(--sw) var(--col);
  filter: drop-shadow(0 0 0.5cqw rgba(0, 0, 0, 0.8)) drop-shadow(0 0 1.4cqw rgba(0, 0, 0, 0.35))
          drop-shadow(0 0 1.2cqw color-mix(in srgb, var(--col) 45%, transparent));
  animation: count var(--t-total) linear both; }
.total.max .num { color: color-mix(in srgb, var(--col) 78%, transparent); }
.total .num::before { content: counter(n); position: absolute; left: 0; top: 0; z-index: -1; color: transparent;
  -webkit-text-stroke: calc(var(--sw) * 2) var(--ink); }
.total .num::after { content: counter(n); }
@keyframes total {
  0% { opacity: 0; transform: scale(0.9); }
  8% { opacity: 1; transform: scale(1); }
  80% { opacity: 1; transform: scale(1); }
  100% { opacity: 0; transform: scale(1); }
}
@keyframes count {
  from { --n: 0; animation-timing-function: cubic-bezier(0.2, 0.7, 0.3, 1); }
  27% { --n: var(--to); }
  to { --n: var(--to); }
}
"""

BOARD_JS = r"""
const SVGNS = "http://www.w3.org/2000/svg";
const NO_TOTAL = PARAMS.get("total") === "off";
const NO_POINTS = PARAMS.get("points") === "off";
const NO_VIDEO = PARAMS.get("video") === "off";
const NO_MASK = PARAMS.get("mask") === "off";
const NO_FLAT = PARAMS.get("flat") === "off";
const NO_UNDER = PARAMS.get("under") === "off";
const CUT_WAIT_MS = @@WAIT@@;
const stage = document.getElementById("stage");
const plane = document.getElementById("plane");
const decor = document.getElementById("decor");
const pic = document.getElementById("pic");
const layers = {
  tint: document.getElementById("tint"),
  glow: document.getElementById("glow"),
  top: document.getElementById("top"),
};
const totals = document.getElementById("totals");

let geo = null;
let flat = null;            // {size, matrix}: the head-on view, or null for the picture as it is
let view = {w: 0, h: 0};    // the stage in its own units: the square when flat, else the picture
let prev = null;
let session = 0;
let chain = Promise.resolve();
const lights = new Map();   // dart id -> cell keys
const cells = new Map();    // cell key -> {level, els}
// the still picture under the darts: the empty board below the lights, the darts cut out above them.
// Each is the element on the page, the number it shows and the number last asked for.
const pictures = {empty: {el: document.getElementById("empty"), shown: null, want: null, done: null},
                  cut: {el: document.getElementById("cut"), shown: null, want: null, done: null, of: []}};
let still = false;          // the still is what is seen, and the stream is closed
let wantStill = false;
let last = null;            // the newest state's `pictures`
let era = 0;                // a picture asked for before a reset is not used
let maskUrl = null;
const waiting = new Map();  // dart id -> {dart, timer}: landed, its cut not there yet
let heldTotal = null;       // the round total, when the third dart is waiting

function svgEl(name, cls) {
  const e = document.createElementNS(SVGNS, name);
  if (cls) e.setAttribute("class", cls);
  return e;
}

function retire(el) {
  el.classList.remove("flash");
  el.classList.add("out");
  el.addEventListener("animationend", function () { el.remove(); }, {once: true});
}

function restart(el, cls) {
  el.classList.remove(cls);
  void el.getBoundingClientRect();
  el.classList.add(cls);
}

function levelOf(key) {
  let n = 0;
  lights.forEach(function (c) { if (c.indexOf(key) >= 0) n++; });
  return Math.min(3, n);
}

const ORDER = @@ORDER@@;

function isCream(key) {
  // singles alternate black and cream round the board; 20 is black
  const m = /^(inner_single|outer_single):(\d+)$/.exec(key);
  return !!m && ORDER.indexOf(Number(m[2])) % 2 === 1;
}

function makeCell(key) {
  const hot = !/^(inner_single|outer_single)/.test(key);
  const cream = isCream(key);
  const d = geo.cells[key];
  const spec = [["tint", "tint"], ["glow", "glow"], ["glow", "boost"], ["glow", "core"], ["glow", "bloom"], ["top", "rim"]];
  const els = spec.map(function (s) {
    const p = svgEl("path", "cell " + s[1] + (hot ? " hot" : " cold") + (cream ? " crm" : ""));
    p.setAttribute("d", d);
    p.dataset.cell = key;
    layers[s[0]].appendChild(p);
    return p;
  });
  return {level: 0, els: els};
}

function sync(flashKeys) {
  const wanted = new Set();
  lights.forEach(function (c) { c.forEach(function (k) { wanted.add(k); }); });
  cells.forEach(function (rec, key) {
    if (!wanted.has(key)) { cells.delete(key); rec.els.forEach(retire); }
  });
  wanted.forEach(function (key) {
    if (!geo || !geo.cells[key]) return;
    let rec = cells.get(key);
    let fresh = false;
    if (!rec) { rec = makeCell(key); cells.set(key, rec); fresh = true; }
    const level = levelOf(key);
    const changed = rec.level !== level;
    if (changed) {
      rec.level = level;
      rec.els.forEach(function (e) { e.dataset.level = String(level); });
    }
    if (flashKeys && flashKeys.indexOf(key) >= 0 && (fresh || changed)) {
      rec.els.forEach(function (e) { restart(e, "flash"); });
    }
  });
}

function toView(x, y) {
  // picture pixels to stage units; the marks and numbers are drawn upright, never warped
  if (!flat) return [x, y];
  const m = flat.matrix, w = m[6] * x + m[7] * y + m[8];
  return [(m[0] * x + m[1] * y + m[2]) / w, (m[3] * x + m[4] * y + m[5]) / w];
}

function fitPlane() {
  if (!geo || !flat) return;
  const m = flat.matrix, s = stage.clientWidth / flat.size;
  plane.style.transform = "matrix3d(" + [s * m[0], s * m[3], 0, m[6], s * m[1], s * m[4], 0, m[7],
                                         0, 0, 1, 0, s * m[2], s * m[5], 0, m[8]].join(",") + ")";
}
window.addEventListener("resize", fitPlane);

function landDecor(dart) {
  if (!dart.tip) return;
  const at = toView(dart.tip[0], dart.tip[1]);
  const x = at[0], y = at[1];
  const kind = landRingClass(dart);
  if (kind) {
    const ring = svgEl("circle", "ring " + kind);
    ring.setAttribute("cx", x);
    ring.setAttribute("cy", y);
    ring.addEventListener("animationend", function () { ring.remove(); }, {once: true});
    decor.appendChild(ring);
  }
  if (!NO_POINTS) {
    const t = svgEl("text", "pop" + (dart.miss ? " miss" : ""));
    t.setAttribute("x", Math.max(8, Math.min(view.w - 60, x + 10)));
    t.setAttribute("y", Math.max(28, y - 8));
    t.textContent = dart.miss ? "miss" : String(dart.score);
    t.addEventListener("animationend", function () { t.remove(); }, {once: true});
    decor.appendChild(t);
  }
}

function showTotal(a) {
  if (NO_TOTAL) return;
  const box = document.createElement("div");
  box.className = "total " + a.tier + (a.small ? " small" : "");
  box.style.setProperty("--to", String(a.value));
  const num = document.createElement("span");
  num.className = "num";
  box.appendChild(num);
  totals.replaceChildren();
  box.addEventListener("animationend", function (ev) {
    if (ev.target === box) box.remove();
  });
  totals.appendChild(box);
}

function show(dart, landing) {
  const cs = dart.miss ? [] : dart.cells;
  lights.set(dart.id, cs);
  sync(landing ? cs : null);
  if (landing) landDecor(dart);
}

function release(id) {
  const w = waiting.get(id);
  if (!w) return;
  waiting.delete(id);
  clearTimeout(w.timer);
  show(w.dart, true);
  if (waiting.size === 0 && heldTotal) { showTotal(heldTotal); heldTotal = null; }
}

function forget(id) {
  const w = waiting.get(id);
  if (w) clearTimeout(w.timer);
  waiting.delete(id);
}

function stillWanted(p) { return !NO_UNDER && !NO_VIDEO && p.empty !== null; }

function apply(state, first) {
  const actions = diffState(prev, state, {first: first, still: STILL !== null});
  prev = state;
  const p = state.pictures || {empty: null, darts: null, of: []};
  wantStill = stillWanted(p);
  let cleared = false;
  actions.forEach(function (a) {
    if (a.kind === "land" || a.kind === "steady") {
      const d = a.dart;
      // a new dart is on the still only once its cut is here; one without a tip never is
      if (a.kind === "land" && STILL === null && still && wantStill && d.tip &&
          pictures.cut.of.indexOf(d.id) < 0) {
        waiting.set(d.id, {dart: d, timer: setTimeout(function () { release(d.id); }, CUT_WAIT_MS)});
      } else {
        show(d, a.kind === "land");
      }
    } else if (a.kind === "move") {
      if (waiting.has(a.dart.id)) { waiting.get(a.dart.id).dart = a.dart; return; }
      const cs = a.dart.miss ? [] : a.dart.cells;
      lights.set(a.dart.id, cs);
      sync(cs);
    } else if (a.kind === "gone") {
      forget(a.id);
      lights.delete(a.id);
      sync(null);
    } else if (a.kind === "clear") {
      cleared = true;
      Array.from(waiting.keys()).forEach(forget);
      heldTotal = null;
      lights.clear();
      sync(null);
    } else if (a.kind === "total") {
      if (waiting.size > 0) heldTotal = a;
      else showTotal(a);
    }
  });
  if (state.round.darts.length < 3) heldTotal = null;
  takePictures(p, cleared);
}

function applyMask(el) {
  const props = ["mask-image", "-webkit-mask-image", "mask-size", "-webkit-mask-size",
                 "mask-repeat", "-webkit-mask-repeat"];
  const values = [maskUrl, maskUrl, "100% 100%", "100% 100%", "no-repeat", "no-repeat"];
  props.forEach(function (p, i) {
    if (maskUrl === null) el.style.removeProperty(p);
    else el.style.setProperty(p, values[i]);
  });
}

function dropPicture(kind) {
  const k = pictures[kind];
  k.shown = k.want = k.done = null;
  if (kind === "cut") k.of = [];
  k.el.removeAttribute("src");
  k.el.classList.remove("out");
  k.el.classList.add("off");
}

function fadeCut() {
  const k = pictures.cut, el = k.el;
  k.shown = k.want = k.done = null;
  k.of = [];
  el.classList.add("out");
  el.addEventListener("animationend", function () {
    if (k.el === el && k.shown === null) { el.removeAttribute("src"); el.classList.remove("out"); }
  }, {once: true});
}

// Asks for picture `n`; it takes the old one's place only when it is loaded and decoded.
function ask(kind, n, of) {
  const k = pictures[kind];
  if (n === k.want) return k.done;
  k.want = n;
  if (n === k.shown) return (k.done = Promise.resolve());
  const img = new Image();
  img.src = "/overlay/" + (kind === "empty" ? "empty.jpg" : "darts.png") + "?v=" + n;
  const mine = era;
  return (k.done = img.decode().then(function () {
    if (mine !== era || k.want !== n) return;      // overtaken by a newer one
    img.id = kind;
    img.alt = "";
    img.className = still ? "" : "off";
    applyMask(img);
    k.el.replaceWith(img);
    k.el = img;
    k.shown = n;
    if (kind === "cut") k.of = of;
    goStill();
    if (still) Array.from(waiting.keys()).forEach(function (id) {
      if (pictures.cut.of.indexOf(id) >= 0) release(id);
    });
  }, function () {
    if (mine === era && k.want === n) k.want = null;   // asked again with the next state
  }).catch(function (e) { failed("picture", e); }));
}

function goStill() {
  // not before the darts that stand are on it too: they would vanish for a moment
  if (still || !wantStill || pictures.empty.shown === null) return;
  if (last.darts !== null && pictures.cut.shown === null) return;
  still = true;
  pictures.empty.el.classList.remove("off");
  pictures.cut.el.classList.remove("off");
  pic.classList.add("off");
  // a still shot waits for the stream's first frame before it is taken: left open there
  if (STILL === null) pic.removeAttribute("src");
}

function goLive() {
  Array.from(waiting.keys()).forEach(release);
  if (!still) { dropPicture("empty"); dropPicture("cut"); return; }
  still = false;
  // the still stays on top until the stream has a picture to show
  const k = pictures;
  k.empty.shown = k.empty.want = k.cut.shown = k.cut.want = null;
  k.cut.of = [];
  const mine = era;
  let over = false;
  const down = function () {
    if (over || mine !== era) return;
    over = true;
    // a still may be wanted again by now: only the old pictures go, a load under way goes on
    ["empty", "cut"].forEach(function (kind) {
      const k = pictures[kind];
      if (k.shown !== null) return;      // a new one, hidden until the still is whole
      k.el.removeAttribute("src");
      k.el.classList.remove("out");
      k.el.classList.add("off");
    });
  };
  pic.addEventListener("load", down, {once: true});
  setTimeout(down, 2000);        // should the stream never say it has loaded
  pic.classList.remove("off");
  pic.src = "/overlay/stream.mjpg?c=" + Date.now();
}

function takePictures(p, cleared) {
  last = p;
  wantStill = stillWanted(p);
  if (!wantStill) {
    if (still || pictures.empty.want !== null) goLive();
    return Promise.resolve();
  }
  const loads = [ask("empty", p.empty)];
  if (p.darts !== null) loads.push(ask("cut", p.darts, p.of));
  else if (pictures.cut.shown !== null || pictures.cut.want !== null) {
    if (cleared && still) fadeCut();
    else dropPicture("cut");
  }
  goStill();
  return Promise.all(loads);
}

function firstPictures(state) {
  // darts that already stand come with their cut; a still shot waits for it, a live page not for long
  if (!state.pictures) return Promise.resolve();
  const loaded = takePictures(state.pictures, false);
  if (STILL !== null) return loaded;
  return Promise.race([loaded, new Promise(function (res) { setTimeout(res, CUT_WAIT_MS); })]);
}

function clearAll() {
  lights.clear();
  cells.clear();
  Object.keys(layers).forEach(function (k) {
    Array.from(layers[k].children).forEach(function (c) { if (c.tagName !== "defs") c.remove(); });
  });
  decor.replaceChildren();
  totals.replaceChildren();
  Array.from(waiting.keys()).forEach(forget);
  heldTotal = null;
  prev = null;
}

function clearPictures() {
  era += 1;
  still = wantStill = false;
  last = null;
  dropPicture("empty");
  dropPicture("cut");
}

function loadGeometry(mine) {
  return fetch("/api/overlay/geometry").then(function (r) {
    if (!r.ok) throw new Error("no geometry yet");
    return r.json();
  }).catch(function () {
    return new Promise(function (res) { setTimeout(res, 1000); }).then(function () {
      if (mine !== session) return null;
      return loadGeometry(mine);
    });
  });
}

function maskPicture(g) {
  // cut the picture to the board's rim: an SVG mask built here, as a data: URL, scaling with the page.
  // The path may run past the picture, so the frame's own edge is never faded.
  const all = [pic, pictures.empty.el, pictures.cut.el];
  if (NO_MASK || !g.edge) {
    maskUrl = null;
    all.forEach(applyMask);
    return;
  }
  const sigma = Math.max(0.01, (g.feather || 0) / 4);
  const svg = '<svg xmlns="' + SVGNS + '" viewBox="0 0 ' + g.width + ' ' + g.height +
    '" width="' + g.width + '" height="' + g.height + '"><defs>' +
    '<filter id="f" x="-50%" y="-50%" width="200%" height="200%"><feGaussianBlur stdDeviation="' + sigma + '"/></filter>' +
    '</defs><path d="' + g.edge + '" fill="#fff" filter="url(#f)"/></svg>';
  maskUrl = 'url("data:image/svg+xml,' + encodeURIComponent(svg) + '")';
  all.forEach(applyMask);
}

function setUp(g) {
  geo = g;
  maskPicture(g);
  const f = g.flat;
  flat = (!NO_FLAT && f && f.size > 0 && Array.isArray(f.matrix) && f.matrix.length === 9) ? f : null;
  view = flat ? {w: flat.size, h: flat.size} : {w: g.width, h: g.height};
  stage.style.setProperty("--ar", view.w / view.h);
  stage.style.aspectRatio = view.w + " / " + view.h;
  Object.keys(layers).forEach(function (k) {
    layers[k].setAttribute("viewBox", "0 0 " + g.width + " " + g.height);
  });
  decor.setAttribute("viewBox", "0 0 " + view.w + " " + view.h);
  stage.classList.toggle("flat", !!flat);
  plane.style.width = flat ? g.width + "px" : "";
  plane.style.height = flat ? g.height + "px" : "";
  plane.style.transform = "";
  fitPlane();
  stage.classList.add("ready");
  if (!NO_VIDEO && !still) {
    pic.classList.remove("off");
    if (!pic.getAttribute("src")) pic.src = "/overlay/stream.mjpg?c=" + Date.now();
  }
}

if (STILL !== null && !NO_VIDEO) {
  // a still is photographed as soon as the page has loaded: asking for the picture now
  // makes the load wait for its first frame
  pic.src = "/overlay/stream.mjpg?c=" + Date.now();
}

let broken = false;

function failed(where, e) {
  console.error("overlay: " + where + " failed: " + (e && e.message ? e.message : e));
  broken = true;
  try { clearAll(); clearPictures(); if (geo) setUp(geo); } catch (e2) { /* nothing more to do */ }
}

function tellParent(state) {
  // for a page of ours that frames this one; null: the connection is down. A parent
  // of another origin (the OBS shell files) is never sent anything.
  if (window.parent === window) return;
  try { window.parent.postMessage({source: "dartscorer-board", state: state}, location.origin); }
  catch (e) { /* the board goes on without a listener */ }
}

connect(function (state, first) {
  tellParent(state);
  if (first) {
    session += 1;
    const mine = session;
    clearAll();
    clearPictures();
    broken = false;
    chain = loadGeometry(mine).then(function (g) {
      if (mine === session && g) setUp(g);
    }).catch(function (e) { failed("set-up", e); });
  }
  const mine = session;
  chain = chain.then(function () {
    if (mine !== session || !geo) return;
    return first ? firstPictures(state) : undefined;
  }).then(function () {
    if (mine !== session || !geo) return;
    let asFirst = first;
    if (broken) { clearAll(); broken = false; asFirst = true; }
    apply(state, asFirst);
    if (first) afterFirst();
  }).catch(function (e) { failed("state", e); });
}, function (quiet) {
  if (!quiet) tellParent(null);
  session += 1;
  clearAll();
  clearPictures();
  geo = null;
  pic.classList.add("off");
  pic.removeAttribute("src");
  stage.classList.remove("ready");
});
"""

BOARD_SCRIPT = COMMON_JS + (BOARD_JS.replace("@@ORDER@@", json.dumps(list(config.SECTOR_ORDER)))
                            .replace("@@WAIT@@", str(config.OVERLAY_CUT_WAIT_MS)))

BOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>board</title>
<style>@@CSS@@</style>
</head>
<body>
<div id="stage">
<div id="plane">
<img id="pic" class="off" alt="">
<img id="empty" class="off" alt="">
<svg id="tint"></svg>
<svg id="glow"><defs><radialGradient id="g-cold" cx="50%" cy="50%" r="75%"><stop offset="0" style="stop-color:var(--cold)"/><stop offset="1" style="stop-color:var(--cold);stop-opacity:0.5"/></radialGradient><radialGradient id="g-hot" cx="50%" cy="50%" r="75%"><stop offset="0" style="stop-color:var(--hot)"/><stop offset="1" style="stop-color:var(--hot);stop-opacity:0.5"/></radialGradient></defs></svg>
<svg id="top"></svg>
<img id="cut" class="off" alt="">
</div>
<svg id="decor"></svg>
<div id="totals"></div>
</div>
<script>@@SCRIPT@@</script>
</body>
</html>
"""

BOARD_PAGE = BOARD_HTML.replace("@@CSS@@", BOARD_CSS).replace("@@SCRIPT@@", BOARD_SCRIPT)

SCORE_CSS = SHARED_CSS + r"""
@property --n { syntax: "<integer>"; inherits: false; initial-value: 0; }
html, body { margin: 0; background: transparent; overflow: hidden; }
body { font-family: var(--font); color: var(--sisal); font-variant-numeric: tabular-nums; }
#plate { position: relative; width: 100vw; height: 29vw; box-sizing: border-box; overflow: hidden;
  background: var(--plate); border-radius: 0.9vw;
  display: grid; grid-template-columns: 62fr 38fr; grid-template-rows: 22.4vw 6.6vw; }
#plate.down { visibility: hidden; }
/* the double ring, laid along the top edge */
.rim { position: absolute; left: 0; top: 0; width: 100%; height: 1.3vw; z-index: 2;
  background: repeating-linear-gradient(90deg, var(--red) 0 5%, var(--green) 5% 10%); }
.slots { display: grid; grid-template-columns: repeat(3, 1fr); padding-top: 1.3vw; min-width: 0; }
.slot { position: relative; overflow: hidden; display: flex; flex-direction: column; align-items: center;
  justify-content: center; border-right: 0.18vw solid rgba(236, 217, 168, 0.32); }
.slot .lab { font-weight: 800; font-size: 8vw; line-height: 0.9; letter-spacing: -0.01em; }
.slot .pts { font-weight: 600; font-size: 3.8vw; line-height: 1; margin-top: 1vw; opacity: 0.6; }
.slot.empty .lab { font-size: 5vw; opacity: 0.22; font-weight: 400; }
.slot.empty .pts { visibility: hidden; }
.slot.miss .lab { font-size: 5.2vw; font-weight: 600; opacity: 0.55; }
.slot::after { content: ""; position: absolute; left: 26%; right: 26%; bottom: 2.2vw; height: 0.45vw; opacity: 0; }
.slot.cold::after { background: var(--cold); opacity: 0.9; }
.slot.hot::after { background: var(--hot); opacity: 0.95; }
.slot::before { content: ""; position: absolute; inset: 0; opacity: 0; pointer-events: none; }
.slot.flash-cold::before { background: linear-gradient(90deg, transparent 0, var(--cold) 55%, transparent 100%);
  animation: wipe 750ms ease-out; }
.slot.flash-hot::before { background: linear-gradient(90deg, transparent 0, var(--hot) 55%, transparent 100%);
  animation: wipe 750ms ease-out; }
@keyframes wipe {
  0% { opacity: 0.85; transform: translateX(-100%); }
  55% { opacity: 0.5; transform: translateX(0); }
  100% { opacity: 0; transform: translateX(60%); }
}
.tot { position: relative; display: flex; align-items: center; justify-content: center; padding-top: 1.3vw;
  border-left: 0.35vw solid var(--sisal); overflow: hidden; }
#total { counter-reset: n var(--n); font-weight: 800; font-size: 24vw; line-height: 1; color: var(--sisal);
  transition: opacity 400ms ease-out; }
#total::after { content: counter(n); }
#total[data-zero="1"] { opacity: 0.2; }
#total[data-tier="ton"], #total[data-tier="high"] { color: #ffe9a6; }
#total[data-tier="max"] { color: var(--hot); }
.foot { grid-column: 1 / 3; display: grid; grid-template-columns: 62fr 38fr; align-items: center;
  border-top: 0.18vw solid rgba(236, 217, 168, 0.32); }
.foot > div { padding: 0 2.6vw; white-space: nowrap; }
.foot > div + div { text-align: center; }
.foot .k { font-weight: 400; font-size: 3.2vw; opacity: 0.62; }
.foot .v { font-weight: 800; font-size: 4.6vw; margin-left: 0.8vw; }
"""

SCORE_JS = r"""
function scoreView(state, average) {
  const darts = state.round.darts;
  const slots = [];
  for (let i = 0; i < 3; i++) {
    slots.push(i < darts.length ? {label: darts[i].label, points: darts[i].score} : null);
  }
  const ok = typeof average === "number" && isFinite(average);
  return {
    slots: slots,
    total: state.round.total,
    last: state.last_total === undefined ? null : state.last_total,
    average: ok ? average.toFixed(1) : "–",
  };
}

function startScore() {
  const plate = document.getElementById("plate");
  const slotEls = [0, 1, 2].map(function (i) { return document.getElementById("s" + i); });
  const totalEl = document.getElementById("total");
  const avgEl = document.getElementById("avg");
  const lastEl = document.getElementById("last");

  let prev = null;
  let session = 0;
  let chain = Promise.resolve();
  let broken = false;
  let average = null;       // the last number fetched, or null
  let statsSig = null;      // what the last fetch was asked about
  let statsToken = 0;       // a fetch is stale when a newer one was asked for
  let lastFetch = 0;
  let timer = null;
  let shown = 0;            // the total the count-up is heading for
  let countAnim = null;
  let latest = null;        // the newest state, for the footer

  function word(label) {
    return /^[A-Z]{3,}$/.test(label) ? label.toLowerCase() : label;
  }

  function paintFooter() {
    if (!latest) return;
    const v = scoreView(latest, average);
    avgEl.textContent = v.average;
    lastEl.textContent = v.last === null ? "–" : String(v.last);
  }

  function fetchStats(sid, token) {
    return fetch("/api/stats?scope=session:" + sid).then(function (r) {
      if (!r.ok) throw new Error("stats " + r.status);
      return r.json();
    }).then(function (j) {
      return j && j.scoring ? j.scoring.three_dart_average : null;
    }).catch(function () {
      return null;
    }).then(function (avg) {
      if (token !== statsToken) return;
      average = typeof avg === "number" ? avg : null;
      paintFooter();
    });
  }

  // Asks for the session's average after the darts or the session changed.
  // Live: at most one fetch per 300 ms. A still: now, and the caller waits for it.
  function wantStats(state, now) {
    const sid = state.session_id;
    const sig = sid + ":" + state.round.darts.map(function (d) {
      return d.id + "/" + d.label + "/" + d.score;
    }).join(",");
    if (sig === statsSig) return null;
    statsSig = sig;
    statsToken += 1;
    const token = statsToken;
    clearTimeout(timer);
    if (sid === null || sid === undefined) { average = null; return null; }
    if (now) return fetchStats(sid, token);
    const wait = Math.max(0, 300 - (Date.now() - lastFetch));
    timer = setTimeout(function () {
      lastFetch = Date.now();
      fetchStats(sid, token);
    }, wait);
    return null;
  }

  function restart(el, cls) {
    el.classList.remove("flash-cold", "flash-hot");
    void el.getBoundingClientRect();
    el.classList.add(cls);
  }

  function countTo(value, ms) {
    let from = shown;
    try {
      const cur = parseFloat(getComputedStyle(totalEl).getPropertyValue("--n"));
      if (countAnim && isFinite(cur)) from = cur;
    } catch (e) { /* use the target of the last count */ }
    if (countAnim) countAnim.cancel();
    totalEl.style.setProperty("--n", String(value));
    countAnim = totalEl.animate([{"--n": from}, {"--n": value}],
      {duration: ms, easing: "cubic-bezier(0.2, 0.7, 0.3, 1)"});
    shown = value;
  }

  function apply(state, first) {
    const actions = diffState(prev, state, {first: first, still: STILL !== null});
    prev = state;
    latest = state;
    const v = scoreView(state, average);
    const darts = state.round.darts;
    v.slots.forEach(function (s, i) {
      const el = slotEls[i];
      const d = s ? darts[i] : null;
      const key = s ? s.label + "|" + s.points + "|" + d.ring + "|" + d.miss : "";
      if (el.dataset.key !== key) {
        el.dataset.key = key;
        el.classList.remove("flash-cold", "flash-hot", "hot", "cold", "miss", "empty");
        if (!s) {
          el.classList.add("empty");
          el.children[0].textContent = "–";
          el.children[1].textContent = "";
        } else {
          el.children[0].textContent = word(s.label);
          el.children[1].textContent = String(s.points);
          if (d.miss) el.classList.add("miss");
          else el.classList.add(d.ring === "single" ? "cold" : "hot");
        }
      }
    });
    actions.forEach(function (a) {
      if (a.kind !== "land" && a.kind !== "move") return;
      const i = darts.findIndex(function (d) { return d.id === a.dart.id; });
      if (i < 0 || i > 2 || a.dart.miss) return;
      restart(slotEls[i], a.dart.ring === "single" ? "flash-cold" : "flash-hot");
    });
    totalEl.dataset.zero = v.total === 0 ? "1" : "0";
    totalEl.dataset.tier = state.round.tier;
    if (v.total !== shown) {
      if (first && STILL === null) { shown = v.total; totalEl.style.setProperty("--n", String(v.total)); }
      else countTo(v.total, v.total === 0 ? 450 : 700);
    } else if (first && !countAnim) {
      totalEl.style.setProperty("--n", String(v.total));
    }
    paintFooter();
    plate.classList.remove("down");
  }

  function clearAll() {
    prev = null;
    latest = null;
    average = null;
    statsSig = null;
    statsToken += 1;
    clearTimeout(timer);
    shown = 0;
    if (countAnim) { countAnim.cancel(); countAnim = null; }
    totalEl.style.setProperty("--n", "0");
    slotEls.forEach(function (el) {
      delete el.dataset.key;
      el.classList.remove("flash-cold", "flash-hot");
    });
    avgEl.textContent = "–";
    lastEl.textContent = "–";
  }

  function failed(where, e) {
    console.error("overlay: " + where + " failed: " + (e && e.message ? e.message : e));
    broken = true;
    try { clearAll(); } catch (e2) { /* nothing more to do */ }
  }

  connect(function (state, first) {
    if (first) { session += 1; clearAll(); broken = false; }
    const mine = session;
    chain = chain.then(function () {
      if (mine !== session) return;
      let asFirst = first;
      if (broken) { clearAll(); broken = false; asFirst = true; }
      const wait = wantStats(state, STILL !== null);
      apply(state, asFirst);
      if (first) afterFirst(wait);
    }).catch(function (e) { failed("state", e); });
  }, function () {
    session += 1;
    clearAll();
    plate.classList.add("down");
  });
}

if (document.body) startScore();
"""

SCORE_SCRIPT = COMMON_JS + SCORE_JS

SCORE_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>scoreboard</title>
<style>@@CSS@@</style>
</head>
<body>
<div id="plate" class="down">
<div class="rim"></div>
<div class="slots">
<div class="slot empty" id="s0"><span class="lab">&ndash;</span><span class="pts"></span></div>
<div class="slot empty" id="s1"><span class="lab">&ndash;</span><span class="pts"></span></div>
<div class="slot empty" id="s2"><span class="lab">&ndash;</span><span class="pts"></span></div>
</div>
<div class="tot"><span id="total" data-zero="1"></span></div>
<div class="foot">
<div><span class="k">average</span><span class="v" id="avg">&ndash;</span></div>
<div><span class="k">last round</span><span class="v" id="last">&ndash;</span></div>
</div>
</div>
<script>@@SCRIPT@@</script>
</body>
</html>
"""

SCORE_PAGE = SCORE_HTML.replace("@@CSS@@", SCORE_CSS).replace("@@SCRIPT@@", SCORE_SCRIPT)
