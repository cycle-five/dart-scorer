"""The neon board (``/overlay/neon``): a drawn dartboard for the stream.

Nothing of the camera's picture is shown. The page draws the board from the
board's measures and each dart at its tip, along its tail, in the colours of its
flight, all from the state of ``/api/overlay/events`` and the head-on matrix of
``/api/overlay/geometry``. One inline document, no request to anywhere else.

The page draws in a square of 640 units with the bull in the middle. The resting
board is drawn once into one image. Everything that moves is its own HTML layer
with its own SVG inside, so the browser only moves and fades finished layers
(``opacity`` and ``transform``; the sparks along the wires are stroke dashes).
"""

import json

from dartscorer import config
from dartscorer.overlaypage import COMMON_JS

NEON_CSS = r"""
html, body { margin: 0; height: 100%; background: transparent; overflow: hidden; }
body { display: grid; place-items: center; }
#stage { position: relative; width: min(100vw, 100vh); height: min(100vw, 100vh); visibility: hidden; }
#stage.ready { visibility: visible; }
#stage div, #stage img { position: absolute; left: 0; top: 0; width: 100%; height: 100%; }
#stage svg { display: block; width: 100%; height: 100%; overflow: visible; }
#defs { position: absolute; width: 0; height: 0; overflow: hidden; }

/* the whole board. Only these two change its brightness, both a dark disc over it (so it goes dark
   over any picture behind it): never more than three flashes a second */
#stage #blackout, #stage .dim { left: 0.6%; top: 0.6%; width: 98.8%; height: 98.8%; border-radius: 50%;
  background: #06030f; opacity: 0; }
#blackout.power { animation: power 1.5s steps(1) both; }
@keyframes power {
  0% { opacity: 0; }
  24% { opacity: 0.55; }
  34% { opacity: 0.86; }
  60% { opacity: 0.45; }
  70% { opacity: 0.7; }
  88%, 100% { opacity: 0; }
}
#stage .dim { animation: dim 2.3s linear var(--wait) both; }
@keyframes dim { 0% { opacity: 0; } 8%, 90% { opacity: 0.62; } 100% { opacity: 0; } }

/* a bed */
.bed path.glow { fill: #19d3f5; fill-opacity: 0.88; stroke: #e2fcff; stroke-width: 2.4; filter: url(#n2); }
.bed.hot path.glow { fill: #ff2e88; stroke: #ffe3f0; }
.bed path.core { fill: #fff; opacity: 0; }
.bed[data-level="2"] path.core { opacity: 0.28; }
.bed[data-level="3"] path.core { opacity: 0.55; }
.bed[data-level="2"] path.glow, .bed[data-level="3"] path.glow { fill-opacity: 1; stroke-width: 3.6; }
.bed.strike { animation: strike 0.62s steps(1) 0.15s both; }
@keyframes strike {
  0% { opacity: 0; } 1% { opacity: 0.9; } 14% { opacity: 0.1; } 28% { opacity: 1; }
  40% { opacity: 0.35; } 52%, 100% { opacity: 1; }
}
.number path { fill: none; stroke: #fff; stroke-width: 1.9; stroke-linecap: square; }
.number g.glow { filter: url(#n3); }
.number.struck { animation: appear 0.01s linear 0.3s both; }
@keyframes appear { from { opacity: 0; } to { opacity: 1; } }

/* sparks along the wires beside a bed */
path.run { fill: none; stroke: #19d3f5; stroke-linecap: round; stroke-dasharray: 0.16 1.2;
  stroke-dashoffset: 0.16; opacity: 0; animation: run 0.6s cubic-bezier(0.2, 0.6, 0.4, 1) var(--wait) both; }
path.run.wide { stroke-width: 11; }
path.run.thin { stroke: #e2fcff; stroke-width: 3.6; }
.hot path.run.wide { stroke: #ff2e88; }
.hot path.run.thin { stroke: #ffd0e4; }
@keyframes run {
  0% { opacity: 0; stroke-dashoffset: 0.16; } 1% { opacity: var(--o); stroke-dashoffset: 0.16; }
  85% { opacity: var(--o); } 100% { opacity: 0; stroke-dashoffset: -1.05; }
}
.sparks.all path.run { animation-duration: 0.9s; }
path.run.wide { --o: 0.4; }
path.run.thin { --o: 1; }

/* a dart: flies in along itself, from its tail's side */
.dart { transform-origin: var(--ox) var(--oy); }
.dart svg.ghost { opacity: 0.6; }
.dart.fly { animation: fly 0.17s cubic-bezier(0.5, 0, 1, 0.6) backwards; }
@keyframes fly { from { transform: translate(var(--dx), var(--dy)) scale(2.1); opacity: 0; } }
.dart.leave { animation: leave 0.3s ease-in forwards; }
@keyframes leave { to { transform: translate(var(--dx), var(--dy)) scale(1.9); opacity: 0; } }
.fade, .out { animation: fade 0.3s linear forwards; }
@keyframes fade { to { opacity: 0; } }
.dart.fly .spot { animation: appear 0.01s linear 0.16s both; }
circle.ring { fill: none; stroke: #fff; stroke-width: 2.6; vector-effect: non-scaling-stroke; opacity: 0;
  transform-box: fill-box; transform-origin: center; animation: ring 0.55s ease-out 0.16s both; }
@keyframes ring { 0% { opacity: 0; transform: scale(0.6); } 1% { opacity: 1; } 100% { opacity: 0; transform: scale(9); } }

/* the round's total */
.total { opacity: 0; animation: total 2.3s steps(1) var(--wait) both; }
.total path { fill: none; stroke-linecap: square; }
.total g.tube { stroke: #ff2e88; filter: url(#nt); }
.total g.tube path { stroke-width: 2.6; }
.total g.wire { stroke: #fff; }
.total g.wire path { stroke-width: 1.05; }
@keyframes total {
  0% { opacity: 0; } 1% { opacity: 0.9; } 4% { opacity: 0.2; } 8% { opacity: 1; } 13% { opacity: 0.4; }
  17%, 92% { opacity: 1; } 95% { opacity: 0.3; } 97% { opacity: 0.7; } 100% { opacity: 0; }
}
.total.calm { animation: calm 2.3s linear var(--wait) both; }
@keyframes calm { 0% { opacity: 0; } 10%, 90% { opacity: 1; } 100% { opacity: 0; } }
"""

NEON_JS = r"""
const SVGNS = "http://www.w3.org/2000/svg";
const BOARD = @@BOARD@@;
const NO_TOTAL = PARAMS.get("total") === "off";
const CALM = typeof matchMedia === "function" && matchMedia("(prefers-reduced-motion: reduce)").matches;
const SIZE = 640, C = SIZE / 2;
const MM = SIZE / (2 * BOARD.half);          // board millimetres to page units
const COLOUR = /^#[0-9a-fA-F]{6}$/;
const WHITE = ["#eef4ff", "#8fa3c8"];
const PINK = "#ff2e88", BLUE = "#19d3f5", LAVENDER = "#b9a6ff", WIRE = "#8f6bff";
const SPARK_END_MM = 212;               // inside the rim, round caps and all
const DIGITS = {
  "0": "M3 0H7L10 3V13L7 16H3L0 13V3Z", "1": "M2 3.5L6 0V16", "2": "M0 3L3 0H7L10 3V6L0 16H10",
  "3": "M0 0H10L5 6H7L10 9V13L7 16H3L0 13", "4": "M8 16V0L0 11H10", "5": "M10 0H1V7H7L10 10V13L7 16H0",
  "6": "M9 0H6L0 7V13L3 16H7L10 13V10L7 7H1", "7": "M0 0H10L4 16",
  "8": "M3 7L1 5V2L3 0H7L9 2V5L7 7H3L0 10V13L3 16H7L10 13V10L7 7",
  "9": "M1 16H4L10 9V3L7 0H3L0 3V6L3 9H9"
};

// -- drawing ------------------------------------------------------------------

function el(name, attrs, kids) {
  const e = document.createElementNS(SVGNS, name);
  for (const k in attrs || {}) e.setAttribute(k, attrs[k]);
  (kids || []).forEach(function (c) { e.appendChild(c); });
  return e;
}

function div(cls) {
  const d = document.createElement("div");
  d.className = cls;
  return d;
}

function canvas(kids, cls) {
  const attrs = {viewBox: "0 0 " + SIZE + " " + SIZE};
  if (cls) attrs["class"] = cls;
  return el("svg", attrs, kids);
}

function f(v) { return Math.round(v * 100) / 100; }

function polar(mm, deg) {
  const a = deg * Math.PI / 180;
  return [C + mm * MM * Math.sin(a), C - mm * MM * Math.cos(a)];
}

function xy(p) { return f(p[0]) + " " + f(p[1]); }

// The bed of the i-th sector (20 is 0) between two radii in mm, drawn in by `gap` mm.
function bedPath(i, r0, r1, gap) {
  const g0 = gap / Math.max(r0, 18) * 180 / Math.PI, g1 = gap / r1 * 180 / Math.PI;
  const a = i * 18 - 9, b = i * 18 + 9;
  r0 += gap;
  r1 -= gap;
  return "M" + xy(polar(r0, a + g0)) + "L" + xy(polar(r1, a + g1)) +
    "A" + f(r1 * MM) + " " + f(r1 * MM) + " 0 0 1 " + xy(polar(r1, b - g1)) +
    "L" + xy(polar(r0, b - g0)) +
    "A" + f(r0 * MM) + " " + f(r0 * MM) + " 0 0 0 " + xy(polar(r0, a + g0)) + "Z";
}

function circlePath(mm) {
  const r = f(mm * MM);
  return "M" + f(C - mm * MM) + " " + C + "a" + r + " " + r + " 0 1 0 " + f(2 * mm * MM) + " 0a" +
    r + " " + r + " 0 1 0 " + f(-2 * mm * MM) + " 0Z";
}

// The outline of a cell named as the state names it ("triple:19", "bull"), or null.
function cellPath(key, gap) {
  if (key === "bull") return circlePath(BOARD.bull - gap);
  if (key === "outer_bull") return circlePath(BOARD.outerBull - gap) + circlePath(BOARD.bull + gap);
  const m = /^(\w+):(\d+)$/.exec(key);
  const radii = m && BOARD.rings[m[1]];
  const i = m ? BOARD.order.indexOf(Number(m[2])) : -1;
  return radii && i >= 0 ? bedPath(i, radii[0], radii[1], gap) : null;
}

// A number `n` `h` units high, centred on the radius r (mm) of the i-th sector.
function numberEl(n, i, h, r) {
  const at = polar(r, i * 18), k = h / 16, text = String(n);
  const width = (text.length * 10 + (text.length - 1) * 4) * k;
  const g = el("g", {transform: "translate(" + f(at[0] - width / 2) + " " + f(at[1] - h / 2) +
                                ") scale(" + f(k * 1000) / 1000 + ")"});
  Array.from(text).forEach(function (c, j) {
    g.appendChild(el("path", {d: DIGITS[c], transform: "translate(" + j * 14 + " 0)"}));
  });
  return g;
}

function glowFilter(id, blur, slope) {
  // blur, strengthen, and the sharp shape on top
  return el("filter", {id: id, x: "-60%", y: "-60%", width: "220%", height: "220%"}, [
    el("feGaussianBlur", {stdDeviation: blur, result: "b"}),
    el("feComponentTransfer", {"in": "b", result: "c"}, [el("feFuncA", {type: "linear", slope: slope})]),
    el("feMerge", {}, [el("feMergeNode", {"in": "c"}), el("feMergeNode", {"in": "SourceGraphic"})]),
  ]);
}

function gradient(kind, id, attrs, stops) {
  attrs.id = id;
  return el(kind, attrs, stops.map(function (s) {
    const a = {offset: s[0], "stop-color": s[1]};
    if (s[2] !== undefined) a["stop-opacity"] = s[2];
    return el("stop", a);
  }));
}

function definitions() {
  return el("defs", {}, [
    glowFilter("n1", 2.6, 1.1), glowFilter("n2", 9, 1.4), glowFilter("n3", 3.5, 1.6), glowFilter("nt", 1.7, 1.3),
    // a lit bull: the halo round it, and its white-hot middle
    gradient("radialGradient", "bh", {cx: "50%", cy: "50%", r: "50%"},
             [["0", "#ffffff", 1], ["0.16", "#ffd0e4", 1], ["0.3", PINK, 0.95], ["0.6", PINK, 0.45],
              ["1", PINK, 0]]),
    gradient("radialGradient", "bc", {cx: "50%", cy: "50%", r: "50%"},
             [["0", "#ffffff"], ["0.7", "#ffffff"], ["1", "#ffd0e4"]]),
    gradient("radialGradient", "gl", {cx: "50%", cy: "50%", r: "50%"},
             [["0", "#1b0d3a", 0.95], ["0.75", "#0d0620", 0.95], ["1", "#06030f", 0.95]]),
    gradient("linearGradient", "ch", {x1: "0", x2: "0", y1: "0", y2: "1"},
             [["0", "#5b6a8c"], ["0.35", "#f4fbff"], ["0.6", "#3a4566"], ["1", "#0d1224"]]),
  ]);
}

// The board at rest, `px` pixels square: dark glass, the wires the light.
function boardSvg(px) {
  const svg = canvas([definitions()]);
  svg.setAttribute("xmlns", SVGNS);
  svg.setAttribute("width", px);
  svg.setAttribute("height", px);
  function add(name, attrs, kids) { const e = el(name, attrs, kids); svg.appendChild(e); return e; }
  function circle(r, attrs) { attrs.cx = C; attrs.cy = C; attrs.r = f(r); return el("circle", attrs); }
  svg.appendChild(circle(318, {fill: "url(#gl)"}));
  const R = BOARD.rings;
  for (let i = 0; i < 20; i++) {
    const even = i % 2 === 0;
    ["inner_single", "outer_single"].forEach(function (ring) {
      add("path", {d: bedPath(i, R[ring][0], R[ring][1], 0), fill: even ? "#0a0518" : "#24114a"});
    });
    ["triple", "double"].forEach(function (ring) {
      add("path", {d: bedPath(i, R[ring][0], R[ring][1], 0.6), fill: even ? PINK : BLUE, "fill-opacity": 0.34});
    });
  }
  const wires = add("g", {fill: "none", stroke: WIRE, "stroke-width": 1.3, filter: "url(#n1)"});
  [BOARD.outerBull, R.triple[0], R.triple[1], R.double[0], R.double[1]].forEach(function (r) {
    wires.appendChild(circle(r * MM, {}));
  });
  let spokes = "";
  for (let i = 0; i < 20; i++) spokes += "M" + xy(polar(BOARD.outerBull, i * 18 - 9)) +
                                         "L" + xy(polar(R.double[1] + 6, i * 18 - 9));
  wires.appendChild(el("path", {d: spokes}));
  svg.appendChild(circle(BOARD.bull * MM, {fill: PINK, "fill-opacity": 0.4, stroke: PINK, "stroke-width": 1.3,
                                           filter: "url(#n1)"}));
  svg.appendChild(circle(316, {fill: "none", stroke: PINK, "stroke-width": 2, filter: "url(#n1)"}));
  svg.appendChild(circle(309, {fill: "none", stroke: BLUE, "stroke-width": 0.8, "stroke-dasharray": "60 8 4 8"}));
  const numbers = add("g", {fill: "none", stroke: LAVENDER, "stroke-width": 1.7, "stroke-linecap": "square",
                            filter: "url(#n1)"});
  BOARD.order.forEach(function (n, i) { numbers.appendChild(numberEl(n, i, 23, 193)); });
  return svg;
}

// The flight's outline for a dart `L` units long.
function flightPath(L) {
  return "M" + f(L * 0.64) + " 0L" + f(L * 0.75) + " -13L" + f(L) + " -20L" + f(L * 0.94) + " -8L" +
    f(L * 0.99) + " 0L" + f(L * 0.94) + " 8L" + f(L) + " 20L" + f(L * 0.75) + " 13Z";
}

// A dart lying along x from its point at 0, turned and put where it belongs.
function dartSvg(pose, colours, hidden) {
  const L = pose.length, c = colours[0], c2 = colours[1], grip = 18 + L * 0.33;
  const g = el("g", {transform: "translate(" + f(pose.x) + " " + f(pose.y) + ") rotate(" + f(pose.angle) + ")"});
  g.appendChild(el("g", {transform: "translate(4 8)", fill: "#000", opacity: 0.55}, [
    el("rect", {x: 16, y: -5, width: f(L * 0.6), height: 10}), el("path", {d: flightPath(L)})]));
  g.appendChild(el("path", {d: "M0 0L20 -1.8V1.8Z", fill: "#fff"}));
  g.appendChild(el("path", {d: "M18 -4L22 -6H" + f(grip) + "L" + f(grip + 4) + " -3V3L" + f(grip) + " 6H22L18 4Z",
                            fill: "url(#ch)"}));
  for (let j = 0; j < 6; j++)
    g.appendChild(el("rect", {x: f(26 + L * 0.045 * j), y: -6, width: 1.7, height: 12, fill: c}));
  g.appendChild(el("rect", {x: f(22 + L * 0.33), y: -1.6, width: f(L * 0.24), height: 3.2, fill: "#dfe9ff"}));
  g.appendChild(el("path", {d: flightPath(L), fill: "#0b0716", "fill-opacity": 0.92, stroke: c,
                            "stroke-width": 2.4, filter: "url(#n3)"}));
  g.appendChild(el("path", {d: "M" + f(L * 0.66) + " 0H" + f(L * 0.97) + "M" + f(L * 0.77) + " -8L" +
                               f(L * 0.93) + " -12M" + f(L * 0.77) + " 8L" + f(L * 0.93) + " 12",
                            stroke: c2, "stroke-width": 1.8}));
  g.appendChild(el("circle", {"class": "spot", r: 3.2, fill: "#fff", filter: "url(#n3)"}));
  return canvas([g], hidden ? "ghost" : "");
}

// -- places -----------------------------------------------------------------------

function toBoard(flat, x, y) {
  // a point of the camera's picture, head on, in page units
  const m = flat.matrix, w = m[6] * x + m[7] * y + m[8], s = SIZE / flat.size;
  return [s * (m[0] * x + m[1] * y + m[2]) / w, s * (m[3] * x + m[4] * y + m[5]) / w];
}

// Where to draw a dart, or null: no place, no head-on view, or off the board's face.
function dartPose(dart, tail, flat) {
  if (!flat || !dart.tip) return null;
  const t = toBoard(flat, dart.tip[0], dart.tip[1]);
  if (!(Math.hypot(t[0] - C, t[1] - C) <= BOARD.edge * MM)) return null;
  const q = tail ? toBoard(flat, tail[0], tail[1])
                 : [t[0] + BOARD.lean[0] * MM, t[1] + BOARD.lean[1] * MM];
  const dx = q[0] - t[0], dy = q[1] - t[1];
  return {x: t[0], y: t[1], angle: Math.atan2(dy, dx) * 180 / Math.PI,
          length: f(Math.max(60, Math.min(142, 0.95 * Math.hypot(dx, dy))))};
}

function goodColours(c) {
  return Array.isArray(c) && c.length === 2 && c.every(function (v) { return COLOUR.test(v); });
}

// -- the page ------------------------------------------------------------------

const parts = {};
["defs", "stage", "blackout", "rest", "beds", "runs", "nums", "darts", "fx", "over"].forEach(function (id) {
  parts[id] = document.getElementById(id);
});

let flat = null;                 // {size, matrix}, or null: lights and no darts
let ready = false;
let prev = null;
let session = 0;
let chain = Promise.resolve();
let emptyBoard = false;          // the scorer has a picture of it, so a cut will come
let restPx = 0;
let restReady = Promise.resolve();
const darts = new Map();         // id -> {dart, tail, colours, timer, shown, layer, key}
const lights = new Map();        // id -> the cells of a dart that is shown
const beds = new Map();          // cell key -> layer
const numbers = new Map();       // number -> layer

function restart(e, cls) {
  e.classList.remove(cls);
  void e.offsetWidth;
  e.classList.add(cls);
}

// Takes the layer away once its own animation is over.
function leaveWith(layer, cls) {
  layer.classList.add(cls);
  layer.addEventListener("animationend", function (ev) { if (ev.target === layer) layer.remove(); });
}

function retire(layer) {
  layer.classList.remove("strike", "struck");
  leaveWith(layer, "out");
}

function makeBed(key, hot) {
  const d = cellPath(key, 0.6);
  if (d === null) return null;
  const layer = div("bed " + (hot ? "hot" : "cold"));
  layer.dataset.cell = key;
  const shapes = [el("path", {"class": "glow", d: d, "fill-rule": "evenodd"}),
                  el("path", {"class": "core", d: d, "fill-rule": "evenodd"})];
  if (key === "bull") {
    // the best hit there is, and it has no number to light
    shapes.unshift(el("circle", {"class": "halo", cx: C, cy: C, r: f(BOARD.outerBull * MM * 2.8), fill: "url(#bh)"}));
    shapes.push(el("circle", {"class": "heart", cx: C, cy: C, r: f(BOARD.bull * MM * 1.25), fill: "url(#bc)"}));
  }
  layer.appendChild(canvas(shapes));
  parts.beds.appendChild(layer);
  return layer;
}

function makeNumber(n) {
  const layer = div("number");
  layer.dataset.number = String(n);
  const g = el("g", {"class": "glow"}, [numberEl(n, BOARD.order.indexOf(n), 23, 193)]);
  layer.appendChild(canvas([g]));
  parts.nums.appendChild(layer);
  return layer;
}

// Makes the lit beds and numbers agree with `lights`; `struck` flickers on.
function sync(struck) {
  const level = new Map();
  lights.forEach(function (cells) {
    cells.forEach(function (k) { level.set(k, (level.get(k) || 0) + 1); });
  });
  const lit = new Set();
  level.forEach(function (n, k) {
    const m = /:(\d+)$/.exec(k);
    if (m && BOARD.order.indexOf(Number(m[1])) >= 0) lit.add(Number(m[1]));
  });
  beds.forEach(function (layer, k) {
    if (!level.has(k)) { beds.delete(k); retire(layer); }
  });
  numbers.forEach(function (layer, n) {
    if (!lit.has(n)) { numbers.delete(n); retire(layer); }
  });
  level.forEach(function (n, k) {
    let layer = beds.get(k);
    const fresh = !layer;
    if (fresh) {
      layer = makeBed(k, !/_single:/.test(k));
      if (!layer) return;
      beds.set(k, layer);
    }
    const now = String(Math.min(3, n));
    const changed = layer.dataset.level !== now;
    layer.dataset.level = now;
    if (!CALM && struck && struck.indexOf(k) >= 0 && (fresh || changed)) restart(layer, "strike");
  });
  lit.forEach(function (n) {
    if (numbers.has(n)) return;
    const layer = makeNumber(n);
    numbers.set(n, layer);
    if (!CALM && struck) layer.classList.add("struck");
  });
}

// Draws the dart, or draws it again in place when its tail or colours have changed.
function draw(rec, how) {
  const d = rec.dart;
  const pose = dartPose(d, rec.tail, flat);
  if (!pose) return null;
  const colours = rec.colours || WHITE;
  const key = JSON.stringify([pose, colours, !!d.hidden]);
  if (rec.layer && rec.key === key) return pose;
  rec.key = key;
  let layer = rec.layer;
  if (!layer) {
    layer = rec.layer = div("dart");
    layer.dataset.id = String(d.id);
    parts.darts.appendChild(layer);
    if (how === "land" && !CALM) layer.classList.add("fly");
  }
  const a = pose.angle * Math.PI / 180, far = 150 / SIZE * 100;
  layer.style.setProperty("--ox", f(pose.x / SIZE * 100) + "%");
  layer.style.setProperty("--oy", f(pose.y / SIZE * 100) + "%");
  layer.style.setProperty("--dx", f(far * Math.cos(a)) + "%");
  layer.style.setProperty("--dy", f(far * Math.sin(a)) + "%");
  layer.replaceChildren(dartSvg(pose, colours, !!d.hidden));
  return pose;
}

function burst(pose) {
  const ring = el("circle", {"class": "ring", cx: f(pose.x), cy: f(pose.y), r: 6});
  const layer = div("burst");
  layer.appendChild(canvas([ring]));
  parts.fx.appendChild(layer);
  ring.addEventListener("animationend", function () { layer.remove(); });
}

// Sparks running out along wires (their angles in degrees).
function sparks(angles, cls, wait) {
  const layer = div("sparks " + cls);
  const svg = canvas([]);
  ["wide", "thin"].forEach(function (cls) {
    angles.forEach(function (a) {
      svg.appendChild(el("path", {"class": "run " + cls, pathLength: 1,
        d: "M" + xy(polar(BOARD.outerBull, a)) + "L" + xy(polar(SPARK_END_MM, a))}));
    });
  });
  layer.style.setProperty("--wait", wait + "s");
  layer.appendChild(svg);
  layer.addEventListener("animationend", function () { layer.remove(); });
  return layer;
}

// The dart appears: "land" flies it in, "steady" stands it there.
function show(rec, how) {
  if (rec.timer !== null) { clearTimeout(rec.timer); rec.timer = null; }
  rec.shown = true;
  const d = rec.dart;
  const cells = d.miss ? [] : d.cells;
  lights.set(d.id, cells);
  sync(how === "land" ? cells : null);
  const pose = draw(rec, how);
  if (how !== "land" || CALM) return;
  if (pose) burst(pose);
  const bed = cells.length ? /^(\w+):(\d+)$/.exec(cells[0]) : null;
  if (bed) {
    const i = BOARD.order.indexOf(Number(bed[2]));
    if (i >= 0) parts.runs.appendChild(sparks([i * 18 - 9, i * 18 + 9],
                                              bed[1] === "triple" || bed[1] === "double" ? "hot" : "cold", 0.2));
  }
}

function add(d, how) {
  const rec = {dart: d, tail: d.tail || null, colours: goodColours(d.colours) ? d.colours : null,
               timer: null, shown: false, layer: null, key: ""};
  darts.set(d.id, rec);
  // a new dart's tail and colours come a moment after it: fly it in once, with them
  const wait = how === "land" && STILL === null && emptyBoard && flat && d.tip && !(rec.tail && rec.colours);
  if (wait) rec.timer = setTimeout(function () { rec.timer = null; show(rec, "land"); }, BOARD.wait);
  else show(rec, how);
}

// Takes what a new state knows of a dart already there.
function refresh(d) {
  const rec = darts.get(d.id);
  if (!rec) return;
  rec.dart = d;
  if (d.tail) rec.tail = d.tail;
  if (goodColours(d.colours)) rec.colours = d.colours;
  if (rec.shown) draw(rec, "steady");
  else if (rec.tail && rec.colours) show(rec, "land");
}

function drop(id, cls) {
  const rec = darts.get(id);
  if (!rec) return;
  darts.delete(id);
  if (rec.timer !== null) clearTimeout(rec.timer);
  lights.delete(id);
  if (rec.layer) {
    rec.layer.classList.remove("fly");
    leaveWith(rec.layer, CALM ? "fade" : cls);
  }
}

// The total on screen: its layer (the dim, a 180's sparks and the number) and whose it is.
let sum = null;

function everyWire(wait) {
  return sparks(BOARD.order.map(function (n, i) { return i * 18 - 9; }), "all hot", wait);
}

// The layer is faded as a whole, so what is inside fades from wherever it has got to.
function dropTotal() {
  if (!sum) return;
  leaveWith(sum.layer, "fade");
  sum = null;
}

function totalNumber(a) {
  const text = String(a.value), k = a.small ? 6.5 : 9;
  const width = text.length * 10 + (text.length - 1) * 4.5;
  const tubes = ["tube", "wire"].map(function (cls) {
    const g = el("g", {"class": cls});
    Array.from(text).forEach(function (c, j) {
      g.appendChild(el("path", {d: DIGITS[c], transform: "translate(" + j * 14.5 + " 0)"}));
    });
    return g;
  });
  return canvas([el("g", {transform: "translate(" + f(C - width * k / 2) + " " + f(C - 8 * k) +
                                     ") scale(" + k + ")"}, tubes)]);
}

function showTotal(a, ids) {
  // the same round's total, corrected: the dim and the number's layer run on, only the digits change
  if (sum && sum.box && sum.box.parentNode && !a.small && !sum.small &&
      ids.some(function (id) { return sum.ids.indexOf(id) >= 0; })) {
    sum.ids = ids;
    sum.box.dataset.value = String(a.value);
    sum.box.replaceChildren(totalNumber(a));
    if (a.value === 180 && !CALM) sum.layer.appendChild(everyWire(0.2));
    return;
  }
  const wait = a.small ? 0.3 : 1.1;
  // a 180 sends a spark along every wire, over the dimmed board
  const all = a.value === 180 && !CALM ? [everyWire(wait)] : [];
  const layer = div("sum");
  let box = null;
  if (NO_TOTAL) {
    all.forEach(function (e) { layer.appendChild(e); });
  } else {
    box = div("total" + (a.small ? " small" : "") + (CALM ? " calm" : ""));
    box.dataset.value = String(a.value);
    box.appendChild(totalNumber(a));
    const dim = div("dim");
    [dim, box].forEach(function (e) {
      e.style.setProperty("--wait", wait + "s");
      e.addEventListener("animationend", function (ev) { if (ev.target === e) e.remove(); });
    });
    layer.replaceChildren(dim, ...all, box);
  }
  parts.over.replaceChildren(layer);
  sum = {layer: layer, box: box, small: a.small, ids: ids};
}

function apply(state, first) {
  const actions = diffState(prev, state, {first: first, still: STILL !== null});
  prev = state;
  emptyBoard = !!(state.pictures && state.pictures.empty !== null);
  state.round.darts.forEach(refresh);
  actions.forEach(function (a) {
    if (a.kind === "land" || a.kind === "steady") {
      add(a.dart, a.kind);
    } else if (a.kind === "move") {
      const rec = darts.get(a.dart.id);
      if (!rec || !rec.shown) return;
      const cells = a.dart.miss ? [] : a.dart.cells;
      lights.set(a.dart.id, cells);
      sync(cells);
    } else if (a.kind === "gone") {
      drop(a.id, "leave");
      sync(null);
      if (state.round.darts.length < 3) dropTotal();     // a false third dart: no total after all
    } else if (a.kind === "clear") {
      const pulled = a.how === "pulled";
      Array.from(darts.keys()).forEach(function (id) { drop(id, pulled ? "leave" : "fade"); });
      sync(null);
      if (!pulled) dropTotal();
      // never started again while it runs, so it cannot stack flashes
      if (pulled && !CALM && !parts.blackout.classList.contains("power")) parts.blackout.classList.add("power");
    } else if (a.kind === "total") {
      showTotal(a, state.round.darts.map(function (d) { return d.id; }));
    }
  });
}

parts.blackout.addEventListener("animationend", function () { parts.blackout.classList.remove("power"); });

function clearAll() {
  darts.forEach(function (rec) { if (rec.timer !== null) clearTimeout(rec.timer); });
  darts.clear();
  lights.clear();
  beds.clear();
  numbers.clear();
  sum = null;
  [parts.beds, parts.runs, parts.nums, parts.darts, parts.fx, parts.over].forEach(function (e) { e.replaceChildren(); });
  parts.blackout.classList.remove("power");
  prev = null;
}

// The board at rest is one picture, drawn again only when its size on screen changes.
function drawRest() {
  const px = Math.round(parts.stage.clientWidth * (window.devicePixelRatio || 1));
  if (!ready || px < 1 || px === restPx) return;
  restPx = px;
  parts.rest.src = "data:image/svg+xml," + encodeURIComponent(new XMLSerializer().serializeToString(boardSvg(px)));
  restReady = parts.rest.decode ? parts.rest.decode().catch(function () {}) : Promise.resolve();
}
window.addEventListener("resize", drawRest);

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

function setUp(g) {
  const view = g.flat;
  flat = view && view.size > 0 && Array.isArray(view.matrix) && view.matrix.length === 9 ? view : null;
  ready = true;
  parts.stage.classList.add("ready");
  drawRest();
}

parts.defs.appendChild(el("svg", {width: 0, height: 0}, [definitions()]));

if (STILL !== null) {
  // a still is photographed as soon as the page has loaded: waiting for the camera's
  // first picture leaves time for the state and the geometry
  new Image().src = "/overlay/stream.mjpg?c=" + Date.now();
}

let broken = false;

function failed(where, e) {
  console.error("overlay: " + where + " failed: " + (e && e.message ? e.message : e));
  broken = true;
  try { clearAll(); } catch (e2) { /* nothing more to do */ }
}

connect(function (state, first) {
  if (first) {
    session += 1;
    const mine = session;
    clearAll();
    broken = false;
    chain = loadGeometry(mine).then(function (g) {
      if (mine === session && g) setUp(g);
    }).catch(function (e) { failed("set-up", e); });
  }
  const mine = session;
  chain = chain.then(function () {
    if (mine !== session || !ready) return;
    let asFirst = first;
    if (broken) { clearAll(); broken = false; asFirst = true; }
    apply(state, asFirst);
    if (first) afterFirst(restReady);
  }).catch(function (e) { failed("state", e); });
}, function () {
  session += 1;
  clearAll();
  flat = null;
  ready = false;
  restPx = 0;
  parts.stage.classList.remove("ready");
});
"""

_BOARD = {
    "order": list(config.SECTOR_ORDER),
    "bull": config.INNER_BULL_RADIUS,
    "outerBull": config.OUTER_BULL_RADIUS,
    "rings": {
        "inner_single": [config.OUTER_BULL_RADIUS, config.TRIPLE_INNER_RADIUS],
        "triple": [config.TRIPLE_INNER_RADIUS, config.TRIPLE_OUTER_RADIUS],
        "outer_single": [config.TRIPLE_OUTER_RADIUS, config.DOUBLE_INNER_RADIUS],
        "double": [config.DOUBLE_INNER_RADIUS, config.DOUBLE_OUTER_RADIUS],
    },
    "edge": config.OVERLAY_BOARD_EDGE_MM,
    # half the width of the head-on view (see live._flat)
    "half": config.OVERLAY_BOARD_EDGE_MM + config.OVERLAY_EDGE_FEATHER_MM,
    "lean": list(config.CUT_USUAL_LEAN_MM),
    "wait": config.OVERLAY_CUT_WAIT_MS,
}

NEON_SCRIPT = COMMON_JS + NEON_JS.replace("@@BOARD@@", json.dumps(_BOARD))

NEON_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>neon board</title>
<style>@@CSS@@</style>
</head>
<body>
<div id="defs"></div>
<div id="stage">
<div id="board"><img id="rest" alt=""><div id="beds"></div><div id="runs"></div><div id="nums"></div><div id="darts"></div><div id="fx"></div></div>
<div id="blackout"></div>
<div id="over"></div>
</div>
<script>@@SCRIPT@@</script>
</body>
</html>
"""

NEON_PAGE = NEON_HTML.replace("@@CSS@@", NEON_CSS).replace("@@SCRIPT@@", NEON_SCRIPT)
