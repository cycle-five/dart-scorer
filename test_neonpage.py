"""The neon board page: its text, its CSS rules, and its script run in node on a stand-in document."""

import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from dartscorer import config
from dartscorer.board import BoardMapping
from dartscorer.boardfx import cell_polygon_mm, tier_for
from dartscorer.live import build_geometry
from dartscorer.neonpage import NEON_CSS, NEON_PAGE, NEON_SCRIPT

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not installed")

UNITS = 640
HALF_MM = config.OVERLAY_BOARD_EDGE_MM + config.OVERLAY_EDGE_FEATHER_MM
MM = UNITS / (2 * HALF_MM)


# -- a stand-in for the browser -------------------------------------------------

FAKE = r"""
const OPTS = @@OPTS@@;
const log = {timers: [], images: [], sources: [], reloads: 0};
globalThis.location = {search: OPTS.search, origin: "o", reload: function () { log.reloads += 1; }};

function Node(tag, ns) {
  this.tagName = tag; this.ns = ns || null; this.attrs = {}; this.children = []; this.parentNode = null;
  this.listeners = {}; this.classes = []; this.dataset = {}; this.src = "";
  const props = {};
  this.style = {props: props, setProperty: function (k, v) { props[k] = String(v); },
                removeProperty: function (k) { delete props[k]; }};
  const self = this;
  this.classList = {
    add: function () { for (const c of arguments) if (self.classes.indexOf(c) < 0) self.classes.push(c); },
    remove: function () { for (const c of arguments) self.classes = self.classes.filter(function (x) { return x !== c; }); },
    contains: function (c) { return self.classes.indexOf(c) >= 0; },
  };
}
Object.defineProperty(Node.prototype, "className", {
  get: function () { return this.classes.join(" "); },
  set: function (v) { this.classes = String(v).split(/\s+/).filter(Boolean); },
});
Node.prototype.setAttribute = function (k, v) { if (k === "class") this.className = v; else this.attrs[k] = String(v); };
Node.prototype.getAttribute = function (k) { return k === "class" ? this.className : (k in this.attrs ? this.attrs[k] : null); };
Node.prototype.appendChild = function (c) { c.remove(); c.parentNode = this; this.children.push(c); return c; };
Node.prototype.remove = function () {
  const p = this.parentNode;
  if (!p) return;
  p.children.splice(p.children.indexOf(this), 1); this.parentNode = null;
};
Node.prototype.replaceChildren = function () {
  this.children.slice().forEach(function (c) { c.remove(); });
  for (const c of arguments) this.appendChild(c);
};
Node.prototype.addEventListener = function (n, f) { (this.listeners[n] = this.listeners[n] || []).push(f); };
Node.prototype.fire = function (n, target) {
  (this.listeners[n] || []).slice().forEach(function (f) { f({target: target || this}); }, this);
};
Node.prototype.getBoundingClientRect = function () { return {}; };
Node.prototype.decode = function () { return Promise.resolve(); };
Object.defineProperty(Node.prototype, "offsetWidth", {get: function () { return OPTS.width; }});
Object.defineProperty(Node.prototype, "clientWidth", {get: function () { return OPTS.width; }});

const ids = {};
["defs", "stage", "blackout", "rest", "beds", "runs", "nums", "darts", "fx", "over"].forEach(function (id) {
  ids[id] = new Node(id === "rest" ? "img" : "div");
});
globalThis.document = {
  getElementById: function (id) { return ids[id]; },
  createElement: function (t) { return new Node(t); },
  createElementNS: function (ns, t) { return new Node(t, ns); },
  documentElement: new Node("html"),
  getAnimations: function () { return []; },
};
globalThis.XMLSerializer = function () {};
XMLSerializer.prototype.serializeToString = function walk(n) {
  let a = "";
  Object.keys(n.attrs).forEach(function (k) { a += " " + k + '="' + n.attrs[k] + '"'; });
  if (n.classes.length) a += ' class="' + n.className + '"';
  return "<" + n.tagName + a + ">" + n.children.map(walk).join("") + "</" + n.tagName + ">";
};
const winListeners = {};
globalThis.window = {devicePixelRatio: OPTS.ratio,
  addEventListener: function (n, f) { (winListeners[n] = winListeners[n] || []).push(f); }};
window.parent = window;
globalThis.Image = function () { log.images.push(this); };
globalThis.matchMedia = function () { return {matches: OPTS.calm}; };
globalThis.requestAnimationFrame = function (f) { f(); };
globalThis.setTimeout = function (f, ms) { log.timers.push({f: f, ms: ms, live: true}); return log.timers.length; };
globalThis.clearTimeout = function (n) { if (n && log.timers[n - 1]) log.timers[n - 1].live = false; };
globalThis.fetch = function () {
  return Promise.resolve({ok: true, json: function () { return Promise.resolve(OPTS.geometry); }});
};
globalThis.EventSource = function () { this.handlers = {}; log.sources.push(this); };
EventSource.prototype.addEventListener = function (n, f) { this.handlers[n] = f; };
EventSource.prototype.close = function () {};

const settle = async function () { for (let i = 0; i < 6; i++) await new Promise(setImmediate); };
async function send(state) { log.sources[log.sources.length - 1].handlers.state({data: JSON.stringify(state)}); await settle(); }
async function elapse() {
  log.timers.forEach(function (t) { if (t.live) { t.live = false; t.f(); } });
  await settle();
}
function all(node, cls, out) {
  out = out || [];
  if (node.classList.contains(cls)) out.push(node);
  node.children.forEach(function (c) { all(c, cls, out); });
  return out;
}
function tags(node, tag, out) {
  out = out || [];
  if (node.tagName === tag) out.push(node);
  node.children.forEach(function (c) { tags(c, tag, out); });
  return out;
}
function snap() {
  return {
    darts: ids.darts.children.map(function (d) {
      const g = tags(d, "g").filter(function (x) { return (x.attrs.transform || "").indexOf("rotate") >= 0; })[0];
      return {id: Number(d.dataset.id), classes: d.classes.slice(), transform: g && g.attrs.transform,
              svg: new XMLSerializer().serializeToString(d), props: d.style.props};
    }),
    beds: ids.beds.children.map(function (b) {
      return {cell: b.dataset.cell, level: b.dataset.level, classes: b.classes.slice()};
    }),
    nums: ids.nums.children.map(function (n) { return n.dataset.number; }),
    rings: all(ids.fx, "ring").length,
    runs: all(ids.runs, "run").length + all(ids.over, "run").length,
    totals: all(ids.over, "total").map(function (t) { return {classes: t.classes.slice(), value: t.dataset.value,
                                                             wait: t.style.props["--wait"]}; }),
    dim: all(ids.over, "dim").length,
    blackout: ids.blackout.classes.slice(),
    ready: ids.stage.classList.contains("ready"),
    waiting: log.timers.filter(function (t) { return t.live; }).map(function (t) { return t.ms; }),
  };
}
"""


def _page(steps: str, *, calm=False, search="", geometry=None, width=640, ratio=1):
    opts = {"search": search, "calm": calm, "width": width, "ratio": ratio,
            "geometry": _geometry() if geometry is None else geometry}
    script = (FAKE.replace("@@OPTS@@", json.dumps(opts)) + NEON_SCRIPT
              + "\n(async function () { const out = [];\n" + steps
              + "\nconsole.log(JSON.stringify(out)); })().catch(function (e) { console.error(e.stack); process.exit(1); });")
    r = subprocess.run([NODE, "-"], input=script, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert "failed" not in r.stderr, r.stderr
    return json.loads(r.stdout)


def _mapping():
    s = 1 / 1.4
    cx, cy = config.CANONICAL_CENTER
    return BoardMapping(np.array([[s, 0, cx - 316 * s], [0, s, cy - 278 * s], [0, 0, 1.0]]))


def _geometry():
    return build_geometry(_mapping(), 632, 557)


def _px(x_mm, y_mm):
    cx, cy = config.CANONICAL_CENTER
    x, y = _mapping().to_image((cx + x_mm, cy + y_mm))
    return [float(x), float(y)]


def _d(id, cells=("triple:20",), score=60, at=(0.0, -103.0), tail=(95.0, -33.0), colours=("#ff8800", "#ffffff"),
       miss=False, hidden=False, ring="triple"):
    """A dart as the hub sends it; `at` and `tail` in board mm, None for none."""
    return {"id": id, "segment": "T20", "label": "T20", "score": score, "ring": ring, "cells": list(cells),
            "tip": None if at is None else _px(*at), "miss": miss,
            "tail": None if tail is None else _px(*tail),
            "colours": None if colours is None else list(colours), "hidden": hidden}


def _s(darts, ended=None, empty=1, seq=1):
    total = sum(d["score"] for d in darts)
    return {"build": "b", "seq": seq, "session_id": 1,
            "round": {"darts": darts, "total": total, "tier": tier_for(total)},
            "ended": ended, "last_total": None, "warnings": [],
            "pictures": {"empty": empty, "darts": None, "of": []}}


def _ended(how, total, darts):
    return {"how": how, "total": total, "tier": tier_for(total), "darts": darts}


def _send(state):
    return f"await send({json.dumps(state)});\n"


def _numbers(transform):
    return [float(v) for v in re.findall(r"-?\d+(?:\.\d+)?", transform)]


# -- the page as text ------------------------------------------------------------

def test_page_names_no_other_host_no_fonts_and_has_no_timer_loop():
    stripped = NEON_PAGE.replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in stripped and "https://" not in stripped and "@import" not in stripped
    assert "font-family" not in NEON_PAGE and "@font-face" not in NEON_PAGE
    assert "setInterval" not in NEON_SCRIPT and "innerHTML" not in NEON_SCRIPT
    for text in ("/api/overlay/events", "/api/overlay/geometry", '"total"', '"still"'):
        assert text in NEON_PAGE


@needs_node
def test_script_parses(tmp_path):
    f = tmp_path / "neon.js"
    f.write_text(NEON_SCRIPT)
    assert subprocess.run([NODE, "--check", str(f)], capture_output=True).returncode == 0


def test_board_measures_come_from_config():
    board = json.loads(re.search(r"^const BOARD = (\{.*\});$", NEON_SCRIPT, re.M).group(1))
    assert board["order"] == list(config.SECTOR_ORDER)
    assert board["half"] == HALF_MM
    assert board["rings"]["triple"] == [config.TRIPLE_INNER_RADIUS, config.TRIPLE_OUTER_RADIUS]
    assert board["lean"] == list(config.CUT_USUAL_LEAN_MM)
    assert board["wait"] == config.OVERLAY_CUT_WAIT_MS


def _keyframes(name):
    body = re.search(r"@keyframes " + name + r"\s*\{((?:[^{}]*\{[^{}]*\})*)\s*\}", NEON_CSS).group(1)
    out = []
    for stops, rule in re.findall(r"([\d.%,\s]+)\{([^{}]*)\}", body):
        value = float(re.search(r"opacity:\s*([\d.]+)", rule).group(1))
        out += [(float(s.strip().rstrip("%")) / 100, value) for s in stops.split(",")]
    return sorted(out)


def _rises(name, value=lambda v: v):
    """The moments (s) at which `name` begins to make the board brighter."""
    m = re.search(r"animation:\s*" + name + r" ([\d.]+)s ([\w-]+(?:\([^)]*\))?)", NEON_CSS)
    duration, steps = float(m.group(1)), m.group(2).startswith("step")
    frames = [(t, value(v)) for t, v in _keyframes(name)]
    moments, rising = [], False
    for (t0, a), (t1, b) in zip(frames, frames[1:]):
        if b > a + 1e-6:
            if not rising:                        # two steps up with no fall between are one rise
                moments.append(duration * (t1 if steps else t0))
            rising = True
        elif b < a - 1e-6:
            rising = False
    return moments


def test_the_whole_board_flashes_at_most_three_times_in_a_second():
    # what changes the brightness of all of it: the power down and up, and the dim under the total
    on_board = re.findall(r"#blackout[^{}]*\{[^{}]*animation:\s*([\w-]+)", NEON_CSS)
    assert on_board == ["power"] and not re.search(r"#board[^{}]*\{[^{}]*animation", NEON_CSS)
    # rises of the board's light, then (for a picture behind it seen either way) its falls
    for brightness in (lambda v: 1 - v, lambda v: v):
        power = _rises("power", brightness)
        dim = _rises("dim", brightness)
        assert power and dim                        # the test sees the keyframes
        # both start at once when a short round is pulled; try every offset between them too
        for shift in np.arange(-3.0, 3.0, 0.05):
            moments = sorted(power + [t + shift for t in dim])
            for start in moments:
                assert sum(1 for t in moments if start <= t < start + 1.0) <= 3, (shift, moments)


def test_only_cheap_properties_are_animated():
    for name in re.findall(r"@keyframes ([\w-]+)", NEON_CSS):
        body = re.search(r"@keyframes " + name + r"\s*\{((?:[^{}]*\{[^{}]*\})*)\s*\}", NEON_CSS).group(1)
        for rule in re.findall(r"\{([^{}]*)\}", body):
            for prop in re.findall(r"([\w-]+)\s*:", rule):
                assert prop in ("opacity", "transform", "stroke-dashoffset"), (name, prop)
    assert "transition" not in NEON_CSS


def test_obs_file():
    obs = Path(__file__).parent / "obs"
    text = (obs / "neon.html").read_text()
    board = (obs / "board.html").read_text()
    assert 'const PAGE = "/overlay/neon";' in text and "const PORT = 8766;" in text
    assert text.replace('"/overlay/neon"', '"/overlay"').replace(": neon board<", ": board<") == board


def test_route_serves_the_page(tmp_path):
    import threading
    import urllib.request

    from dartscorer.webapp import make_server

    httpd = make_server(0, tmp_path / "r.db", tmp_path / "frames")
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        got = urllib.request.urlopen(f"http://127.0.0.1:{httpd.server_address[1]}/overlay/neon?total=off")
        assert got.status == 200 and got.read().decode() == NEON_PAGE
    finally:
        httpd.shutdown()
        httpd.server_close()


# -- the board's geometry ----------------------------------------------------------

@needs_node
def test_a_picture_point_goes_to_its_place_on_the_board():
    points = [_px(0, 0), _px(0, -170), _px(95, 70)]
    geo = _geometry()
    out = _page(f"out.push({json.dumps(points)}.map(function (p) {{"
                f" return toBoard({json.dumps(geo['flat'])}, p[0], p[1]); }}));")[0]
    want = [(320, 320), (320, 320 - 170 * MM), (320 + 95 * MM, 320 + 70 * MM)]
    for got, exp in zip(out, want):
        assert math.dist(got, exp) < 1.5, (got, exp)


def _tilted_mapping():
    """A camera looking at the board askew: turned, and nearer to one side."""
    cx, cy = config.CANONICAL_CENTER
    a = math.radians(25)
    turn = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
    to_image = (np.array([[1, 0, 316], [0, 1, 278], [0, 0, 1.0]])
                @ np.array([[1, 0, 0], [0, 1, 0], [9e-4, -7e-4, 1.0]])
                @ turn @ np.diag([1.4, 1.4, 1.0])
                @ np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1.0]]))
    return BoardMapping(np.linalg.inv(to_image))


@needs_node
def test_a_point_of_a_tilted_picture_goes_to_its_place_too():
    mapping = _tilted_mapping()
    cx, cy = config.CANONICAL_CENTER
    places = [(0, 0), (0, -170), (170, 0), (0, 170), (-170, 0), (95, 70)]
    points = [[float(v) for v in mapping.to_image((cx + x, cy + y))] for x, y in places]
    geo = build_geometry(mapping, 632, 557)
    assert abs(geo["flat"]["matrix"][6]) > 1e-4 and abs(geo["flat"]["matrix"][1]) > 0.1   # askew indeed
    out = _page(f"out.push({json.dumps(points)}.map(function (p) {{"
                f" return toBoard({json.dumps(geo['flat'])}, p[0], p[1]); }}));")[0]
    for got, (x, y) in zip(out, places):
        assert math.dist(got, (320 + x * MM, 320 + y * MM)) < 1.5, (got, x, y)


@needs_node
def test_bed_paths_match_the_cells_the_board_effects_light():
    keys = [(r, n) for r in ("inner_single", "triple", "outer_single", "double") for n in (20, 6, 3, 11)]
    paths = _page(f"out.push({json.dumps([f'{r}:{n}' for r, n in keys])}"
                  ".map(function (k) { return cellPath(k, 0); }));")[0]
    for (ring, number), path in zip(keys, paths):
        v = _numbers(path)
        # M p0 L p1 A rx ry 0 0 1 p2 L p3 A rx ry 0 0 0 p0
        corners = [v[0:2], v[2:4], v[9:11], v[11:13]]
        mm = cell_polygon_mm(ring, number, 1.0)
        n = len(mm) // 2                     # outer arc forward, inner arc back
        want = [mm[-1], mm[0], mm[n - 1], mm[n]]
        for got, exp in zip(corners, want):
            assert math.dist(got, (320 + exp[0] * MM, 320 + exp[1] * MM)) < 0.05, (ring, number)


@needs_node
def test_bulls():
    bull, outer, nothing = _page('out.push(cellPath("bull", 0), cellPath("outer_bull", 0),'
                                 ' cellPath("nothing:4", 0));')
    r = lambda p: {round(abs(x), 2) for x in _numbers(p)}
    assert round(config.INNER_BULL_RADIUS * MM, 2) in r(bull)
    assert outer.count("M") == 2 and nothing is None


@needs_node
def test_the_numerals():
    out = _page('for (const d of "0123456789") out.push(DIGITS[d]);'
                ' out.push(tags(numberEl(20, 0, 23, 193), "path").map(function (p) { return p.attrs.d; }));')
    assert len(out) == 11 and len(set(out[:10])) == 10
    for path in out[:10]:
        assert path.startswith("M")
        for x, y in re.findall(r"[ML](\d+(?:\.\d+)?) (\d+(?:\.\d+)?)", path):
            assert 0 <= float(x) <= 10 and 0 <= float(y) <= 16
    assert out[10] == [out[2], out[0]]


# -- what the page does ------------------------------------------------------------

@needs_node
def test_a_dart_with_its_colours_lands_at_once():
    s = _page(_send(_s([])) + "out.push(snap());\n" + _send(_s([_d(1)])) + "out.push(snap());")
    before, after = s
    assert before["ready"] and before["darts"] == [] and before["beds"] == []
    [dart] = after["darts"]
    assert "fly" in dart["classes"] and "#ff8800" in dart["svg"]
    assert after["rings"] == 1 and after["runs"] > 0
    assert [(b["cell"], b["level"]) for b in after["beds"]] == [("triple:20", "1")]
    assert "strike" in after["beds"][0]["classes"] and after["nums"] == ["20"]
    x, y, angle = _numbers(dart["transform"])
    assert math.dist((x, y), (320, 320 - 103 * MM)) < 1.5
    assert abs(angle - math.degrees(math.atan2(70, 95))) < 0.5


@needs_node
def test_a_new_dart_waits_for_its_colours_and_flies_once():
    bare = _d(1, tail=None, colours=None)
    s = _page(_send(_s([])) + _send(_s([bare])) + "out.push(snap());\n"
              + _send(_s([_d(1)])) + "out.push(snap());\n"
              + "await elapse(); out.push(snap());\n"
              + _send(_s([_d(1, colours=("#00ff00", "#ffffff"))])) + "out.push(snap());")
    waiting, came, later, recut = s
    assert waiting["darts"] == [] and waiting["beds"] == [] and waiting["waiting"] == [300]
    assert len(came["darts"]) == 1 and came["waiting"] == [] and came["rings"] == 1
    assert len(later["darts"]) == 1 and later["rings"] == 1
    # new colours are painted in place: the same layer, no second flight or ring
    assert len(recut["darts"]) == 1 and recut["rings"] == 1 and "#00ff00" in recut["darts"][0]["svg"]
    assert recut["darts"][0]["classes"] == came["darts"][0]["classes"]


@needs_node
def test_the_wait_ends_with_a_white_dart_on_the_usual_lean():
    bare = _d(1, tail=None, colours=None)
    s = _page(_send(_s([])) + _send(_s([bare])) + "await elapse(); out.push(snap());\n"
              + _send(_s([_d(1, tail=(0.0, 0.0))])) + "out.push(snap());")
    white, late = s
    [dart] = white["darts"]
    assert "#eef4ff" in dart["svg"] and "fly" in dart["classes"]
    assert abs(_numbers(dart["transform"])[2] - math.degrees(math.atan2(70, 95))) < 0.1
    [dart] = late["darts"]                       # the late tail and colours, without flying again
    assert "#ff8800" in dart["svg"] and abs(_numbers(dart["transform"])[2] - 90) < 0.5
    assert late["rings"] == 1


@needs_node
def test_no_wait_without_a_picture_of_the_empty_board():
    s = _page(_send(_s([], empty=None)) + _send(_s([_d(1, tail=None, colours=None)], empty=None))
              + "out.push(snap());")[0]
    assert len(s["darts"]) == 1 and s["waiting"] == []


@needs_node
def test_a_colour_that_is_not_one_is_not_used():
    s = _page(_send(_s([])) + _send(_s([_d(1, colours=('red" onload="x', "#12345"))]))
              + "await elapse(); out.push(snap());")[0]
    assert "onload" not in s["darts"][0]["svg"] and "#eef4ff" in s["darts"][0]["svg"]


@needs_node
def test_dart_length_is_bounded():
    s = _page(_send(_s([])) + _send(_s([_d(1, tail=(1.0, -103.0)), _d(2, at=(-150.0, 0.0), tail=(150.0, 0.0))]))
              + "out.push(snap());")[0]
    lengths = [max(float(v) for v in re.findall(r"M([\d.]+) -20|L([\d.]+) -20", d["svg"])[0] if v)
               for d in s["darts"]]
    assert lengths == [60, 142]


@needs_node
def test_a_lit_bull_is_the_brightest_hit():
    fifty = _d(1, cells=("bull",), score=50, at=(0.0, 0.0), ring="bull")
    outer = _d(2, cells=("outer_bull",), score=25, at=(0.0, 11.0), ring="outer_bull")
    s = _page(_send(_s([])) + _send(_s([fifty, outer])) + """
const bed = function (cell) { return ids.beds.children.filter(function (b) { return b.dataset.cell === cell; })[0]; };
["bull", "outer_bull"].forEach(function (cell) {
  out.push(tags(bed(cell), "circle").map(function (c) {
    return {cls: c.className, r: Number(c.attrs.r), fill: c.attrs.fill || ""}; }));
});""")
    fifty_extra, outer_extra = s
    halo, heart = fifty_extra
    assert (halo["cls"], heart["cls"]) == ("halo", "heart")
    assert halo["r"] > 2 * config.OUTER_BULL_RADIUS * MM and halo["fill"] == "url(#bh)"
    assert heart["r"] >= config.INNER_BULL_RADIUS * MM and heart["fill"] == "url(#bc)"
    assert outer_extra == []                    # the 25 has no halo and no white heart


def test_the_resting_bull_leaves_room_to_be_lit():
    assert 'fill: PINK, "fill-opacity": 0.4' in NEON_PAGE


@needs_node
def test_darts_in_one_bed_brighten_it_and_it_stays_until_the_last_is_gone():
    both = _s([_d(1), _d(2, at=(2.0, -103.0))])
    s = _page(_send(_s([])) + _send(_s([_d(1)])) + _send(both) + "out.push(snap());\n"
              + _send(_s([_d(2, at=(2.0, -103.0))])) + "out.push(snap());\n"
              + _send(_s([])) + "out.push(snap());")
    two, one, none = s
    assert [(b["cell"], b["level"]) for b in two["beds"]] == [("triple:20", "2")]
    assert [b["level"] for b in one["beds"]] == ["1"]
    assert [d["classes"].count("leave") for d in one["darts"]] == [1, 0]        # it flies out
    assert all("out" in b["classes"] for b in none["beds"])


@needs_node
def test_a_correction_moves_the_light_only():
    s = _page(_send(_s([])) + _send(_s([_d(1)])) + "out.push(snap());\n"
              + _send(_s([_d(1, cells=("outer_single:5",), score=5, ring="single")])) + "out.push(snap());")
    before, after = s
    lit = [b for b in after["beds"] if "out" not in b["classes"]]
    assert [b["cell"] for b in lit] == ["outer_single:5"] and "cold" in lit[0]["classes"]
    assert after["darts"][0]["transform"] == before["darts"][0]["transform"]
    assert after["darts"][0]["classes"] == before["darts"][0]["classes"] and after["rings"] == 1


@needs_node
def test_hidden_typed_and_miss():
    darts = [_d(1, hidden=True), _d(2, at=None, tail=None, colours=None),
             _d(3, cells=(), score=0, at=(0.0, -200.0), miss=True, ring="miss")]
    off = _d(4, cells=(), score=0, at=(0.0, -260.0), miss=True, ring="miss")
    s = _page(_send(_s([])) + _send(_s(darts)) + "out.push(snap());\n"
              + _send(_s([])) + _send(_s([off])) + "out.push(snap());")
    first, second = s
    assert [d["id"] for d in first["darts"]] == [1, 3]           # the typed one lights without a dart
    assert "ghost" in first["darts"][0]["svg"] and "ghost" not in first["darts"][1]["svg"]
    assert [b["level"] for b in first["beds"]] == ["2"]
    assert first["waiting"] == []
    assert [d for d in second["darts"] if d["id"] == 4] == []    # not on the board's face


@needs_node
def test_without_a_flat_view_there_are_lights_and_no_darts():
    geo = dict(_geometry(), flat=None)
    s = _page(_send(_s([])) + _send(_s([_d(1)])) + "out.push(snap());", geometry=geo)[0]
    assert s["darts"] == [] and s["rings"] == 0 and len(s["beds"]) == 1


@needs_node
def test_third_dart_shows_the_total_after_it_has_landed():
    two = _s([_d(1), _d(2)])
    s = _page(_send(_s([])) + _send(two) + _send(_s([_d(1), _d(2), _d(3)])) + "out.push(snap());")[0]
    [total] = s["totals"]
    assert total["value"] == "180" and total["wait"] == "1.1s" and s["dim"] == 1
    assert s["runs"] >= 40                     # a 180 sends a spark along all twenty wires


@needs_node
def test_total_off():
    s = _page(_send(_s([])) + _send(_s([_d(1), _d(2), _d(3)])) + "out.push(snap());", search="?total=off")[0]
    assert s["totals"] == [] and s["dim"] == 0 and len(s["darts"]) == 3


def _full(*ids, score=60):
    return _s([_d(i, score=score) for i in ids])


_MARK = ("all(ids.over, 'dim')[0].mark = 'old'; "
         "all(ids.over, 'total').forEach(function (t) { t.mark = 'old'; });\n")
_MARKS = ("out.push([all(ids.over, 'dim').map(function (e) { return e.mark || 'new'; }),"
          " all(ids.over, 'total').map(function (e) { return e.mark || 'new'; })]);\n")
# is the total, or the dim, on its way out
_FADING = ("out.push(['total', 'dim'].map(function (c) { return all(ids.over, c).map(function (e) {"
           " for (; e && e !== ids.over; e = e.parentNode) if (e.classList.contains('fade')) return true;"
           " return false; }); }));\n")


@needs_node
@pytest.mark.parametrize("after", [
    _s([], _ended("reset", 180, 3)),                 # the round was reset
    _full(1, 2),                                     # a false third dart removed
])
def test_the_total_goes_at_once_when_its_round_is_no_longer_full(after):
    s = _page(_send(_s([])) + _send(_full(1, 2, 3)) + _FADING + _send(after) + _FADING
              + "all(ids.over, 'sum')[0].fire('animationend'); out.push(snap());\n"
              + "out.push(all(ids.over, 'run').length);")
    before, now, gone, wires = s
    assert before == [[False], [False]] and now == [[True], [True]]
    assert gone["totals"] == [] and gone["dim"] == 0 and wires == 0    # the 180's sparks go too


@needs_node
def test_a_pulled_round_leaves_its_total_to_finish():
    s = _page(_send(_s([])) + _send(_full(1, 2, 3)) + _send(_s([], _ended("pulled", 180, 3))) + _FADING)[0]
    assert s == [[False], [False]]


@needs_node
def test_a_corrected_total_keeps_the_dim_running():
    s = _page(_send(_s([])) + _send(_full(1, 2, 3, score=20)) + _MARK
              + _send(_s([_d(1, score=20), _d(2, score=20), _d(3, score=5, cells=("outer_single:5",))]))
              + _MARKS + "out.push(snap());")
    marks, now = s
    assert marks == [["old"], ["old"]]               # the same dim and box, neither started again
    assert [t["value"] for t in now["totals"]] == ["45"] and now["dim"] == 1


@needs_node
def test_the_next_rounds_total_is_a_new_one():
    s = _page(_send(_s([])) + _send(_full(1, 2, 3)) + _MARK + _send(_full(4, 5, 6, score=20)) + _MARKS)[0]
    assert s == [["new"], ["new"]]


@needs_node
def test_a_total_after_a_finished_one_is_a_new_one():
    s = _page(_send(_s([])) + _send(_full(1, 2, 3, score=20)) + _MARK
              + "all(ids.over, 'total').concat(all(ids.over, 'dim')).forEach(function (e) { e.fire('animationend'); });\n"
              + _send(_full(1, 2, 3, score=19)) + _MARKS)[0]
    assert s == [["new"], ["new"]]


@needs_node
def test_darts_pulled_fly_out_and_the_board_powers_down_and_up():
    s = _page(_send(_s([])) + _send(_s([_d(1), _d(2)])) + _send(_s([], _ended("pulled", 120, 2)))
              + "out.push(snap());\n"
              + "ids.blackout.fire('animationend'); ids.darts.children.slice().forEach(function (d) {"
              " d.fire('animationend'); }); out.push(snap());")
    now, after = s
    assert all("leave" in d["classes"] for d in now["darts"]) and "power" in now["blackout"]
    assert all("out" in b["classes"] for b in now["beds"])
    assert now["totals"][0]["value"] == "120" and "small" in now["totals"][0]["classes"]
    assert after["darts"] == [] and "power" not in after["blackout"]


@needs_node
def test_a_reset_is_a_plain_fade():
    s = _page(_send(_s([])) + _send(_s([_d(1)])) + _send(_s([], _ended("reset", 60, 1))) + "out.push(snap());")[0]
    assert "fade" in s["darts"][0]["classes"] and "leave" not in s["darts"][0]["classes"]
    assert "power" not in s["blackout"] and s["totals"] == []


@needs_node
def test_a_dart_gone_while_waited_for_never_appears():
    s = _page(_send(_s([])) + _send(_s([_d(1, tail=None, colours=None)])) + _send(_s([]))
              + "await elapse(); out.push(snap());")[0]
    assert s["darts"] == [] and s["beds"] == []


@needs_node
def test_a_connection_in_the_middle_of_a_round_stands_there_at_once():
    s = _page(_send(_s([_d(1), _d(2, tail=None, colours=None)])) + "out.push(snap());")[0]
    assert len(s["darts"]) == 2 and s["waiting"] == [] and s["rings"] == 0 and s["runs"] == 0
    assert all("fly" not in d["classes"] for d in s["darts"]) and s["totals"] == []
    assert all("strike" not in b["classes"] for b in s["beds"])


@needs_node
def test_a_still_does_not_wait():
    s = _page(_send(_s([_d(1, tail=None, colours=None)])) + "out.push(snap());", search="?still=900")[0]
    assert len(s["darts"]) == 1 and s["waiting"] == [] and "fly" in s["darts"][0]["classes"]


@needs_node
def test_reduced_motion_shows_no_flight_flicker_or_sparks():
    s = _page(_send(_s([])) + _send(_s([_d(1), _d(2), _d(3)])) + "out.push(snap());\n"
              + _send(_s([], _ended("pulled", 180, 3))) + "out.push(snap());", calm=True)
    landed, pulled = s
    assert len(landed["darts"]) == 3 and landed["rings"] == 0 and landed["runs"] == 0
    assert all("fly" not in d["classes"] for d in landed["darts"])
    assert all("strike" not in b["classes"] for b in landed["beds"])
    assert "calm" in landed["totals"][0]["classes"]
    assert "power" not in pulled["blackout"]
    assert all("fade" in d["classes"] and "leave" not in d["classes"] for d in pulled["darts"])


@needs_node
def test_the_resting_board_is_one_image_drawn_again_only_for_a_new_size():
    out = _page(_send(_s([])) + "out.push(ids.rest.src.slice(0, 26));\n"
                "out.push(decodeURIComponent(ids.rest.src));\n"
                "ids.rest.src = 'kept'; winListeners.resize.forEach(function (f) { f(); }); out.push(ids.rest.src);\n"
                "OPTS.width = 300; winListeners.resize.forEach(function (f) { f(); });"
                " out.push(decodeURIComponent(ids.rest.src));", width=600, ratio=2)
    head, big, kept, small = out
    assert head == "data:image/svg+xml,%3Csvg%"
    assert 'width="1200"' in big and "filter" in big
    assert kept == "kept" and 'width="600"' in small


@needs_node
def test_a_lost_connection_hides_the_board_and_a_new_one_brings_it_back():
    s = _page(_send(_s([])) + _send(_s([_d(1)])) + "log.sources[0].onerror(); await settle(); out.push(snap());\n"
              + "await elapse(); " + _send(_s([_d(1)])) + "out.push(snap());")
    down, up = s
    assert not down["ready"] and down["darts"] == [] and down["beds"] == []
    assert up["ready"] and len(up["darts"]) == 1 and up["rings"] == 0
