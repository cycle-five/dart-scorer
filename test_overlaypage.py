"""The board page: its text, its script, and the pure diff of states (run in node)."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from dartscorer import config
from dartscorer.boardfx import tier_for
from dartscorer.overlaypage import BOARD_PAGE, BOARD_SCRIPT, COMMON_JS, SCORE_PAGE, SCORE_SCRIPT

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not installed")
STUB = 'globalThis.location = {search: ""}; globalThis.document = {}; globalThis.EventSource = function () {};\n'


def _node(script: str) -> str:
    r = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_board_page_names_the_routes_and_parameters():
    for text in ("/api/overlay/events", "/api/overlay/geometry", "/overlay/stream.mjpg",
                 '"total"', '"points"', '"video"', '"still"', "Fira Sans"):
        assert text in BOARD_PAGE
    assert BOARD_SCRIPT in BOARD_PAGE
    assert "<title>board</title>" in BOARD_PAGE


def test_board_page_can_drop_the_mask():
    assert '"mask"' in BOARD_PAGE and "edge" in BOARD_SCRIPT and "feather" in BOARD_SCRIPT


def test_board_page_asks_nothing_of_the_network():
    stripped = BOARD_PAGE.replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in stripped and "https://" not in stripped and "@import" not in stripped
    assert "color-scheme" not in BOARD_PAGE


def test_board_page_has_no_timer_loops():
    assert "setInterval" not in BOARD_SCRIPT and "requestAnimationFrame(function loop" not in BOARD_SCRIPT


@needs_node
def test_board_script_parses(tmp_path):
    f = tmp_path / "board.js"
    f.write_text(BOARD_SCRIPT)
    assert subprocess.run([NODE, "--check", str(f)], capture_output=True).returncode == 0


def _d(id, label, cells, score, tip=(100.0, 100.0), ring="triple"):
    return {"id": id, "segment": label, "label": label, "score": score, "ring": ring,
            "cells": cells, "tip": None if tip is None else list(tip), "miss": label == "MISS"}


def _s(darts, ended=None):
    total = sum(d["score"] for d in darts)
    return {"build": "b", "seq": 1, "session_id": 1,
            "round": {"darts": darts, "total": total, "tier": tier_for(total)},
            "ended": ended, "last_total": None}


def _ended(how, total, darts):
    return {"how": how, "total": total, "tier": tier_for(total), "darts": darts}


def _diff(prev, nxt, first=False, still=False):
    script = (STUB + COMMON_JS + "\nconsole.log(JSON.stringify(diffState("
              + json.dumps(prev) + ", " + json.dumps(nxt) + ", "
              + json.dumps({"first": first, "still": still}) + ")));")
    return json.loads(_node(script))


def _land_ring(dart):
    script = STUB + COMMON_JS + "\nconsole.log(JSON.stringify(landRingClass(" + json.dumps(dart) + ")));"
    return json.loads(_node(script))


@needs_node
def test_miss_gets_no_ring():
    assert _land_ring(_d(1, "MISS", [], 0, ring="miss")) is None


@needs_node
def test_single_gets_a_cold_ring_and_triple_a_hot_one():
    assert _land_ring(_d(1, "20", ["inner_single:20"], 20, ring="single")) == "cold"
    assert _land_ring(_d(2, "T20", ["triple:20"], 60, ring="triple")) == "hot"
    assert _land_ring(_d(3, "BULL", ["bull"], 50, ring="bull")) == "hot"


def _kinds(actions):
    return [a["kind"] for a in actions]


T20 = _d(1, "T20", ["triple:20"], 60)
S20 = _d(2, "20", ["inner_single:20"], 20)
S5 = _d(3, "5", ["inner_single:5"], 5)


@needs_node
def test_diff_first_dart_lands():
    assert _kinds(_diff(_s([]), _s([T20]))) == ["land"]


@needs_node
def test_diff_third_dart_shows_total():
    a = _diff(_s([T20, S20]), _s([T20, S20, S5]))
    assert _kinds(a) == ["land", "total"]
    assert (a[1]["value"], a[1]["tier"], a[1]["small"]) == (85, "good", False)


@needs_node
def test_diff_nothing_changed():
    assert _diff(_s([T20, S20]), _s([T20, S20])) == []


@needs_node
def test_diff_connect_mid_round_is_steady():
    assert _kinds(_diff(None, _s([T20, S20, S5]), first=True)) == ["steady"] * 3


@needs_node
def test_diff_reconnect_between_rounds():
    assert _diff(None, _s([], _ended("pulled", 85, 3)), first=True) == []


@needs_node
def test_diff_still_treats_first_as_new():
    assert _kinds(_diff(None, _s([T20, S20, S5]), first=True, still=True)) == ["land"] * 3 + ["total"]


@needs_node
def test_diff_still_short_round():
    a = _diff(None, _s([], _ended("pulled", 76, 2)), first=True, still=True)
    assert _kinds(a) == ["total"]
    assert a[0]["small"] is True and a[0]["value"] == 76


@needs_node
def test_diff_correction_moves():
    moved = _d(1, "20", ["inner_single:20"], 20)
    assert _kinds(_diff(_s([T20]), _s([moved]))) == ["move"]


@needs_node
def test_diff_correction_of_full_round():
    moved = _d(1, "5", ["inner_single:5"], 5)
    a = _diff(_s([T20, S20, S5]), _s([moved, S20, S5]))
    assert _kinds(a) == ["move", "total"]
    assert a[1]["value"] == 5 + 20 + 5


@needs_node
def test_diff_deleted_dart():
    a = _diff(_s([T20, S20]), _s([T20]))
    assert _kinds(a) == ["gone"] and a[0]["id"] == 2


@needs_node
def test_diff_emptied_round_is_not_pulled():
    a = _diff(_s([T20]), _s([]))
    assert _kinds(a) == ["gone"]


@needs_node
def test_diff_pulled_full_round():
    a = _diff(_s([T20, S20, S5]), _s([], _ended("pulled", 85, 3)))
    assert _kinds(a) == ["clear"] and a[0]["how"] == "pulled"


@needs_node
def test_diff_pulled_short_round():
    a = _diff(_s([T20, S20]), _s([], _ended("pulled", 76, 2)))
    assert _kinds(a) == ["clear", "total"]
    assert a[1]["small"] is True and a[1]["value"] == 76


@needs_node
def test_diff_reset_shows_no_total():
    a = _diff(_s([T20, S20]), _s([], _ended("reset", 80, 2)))
    assert _kinds(a) == ["clear"] and a[0]["how"] == "reset"


@needs_node
def test_diff_dart_without_tip_still_lands():
    a = _diff(_s([]), _s([_d(9, "20", ["inner_single:20"], 20, tip=None)]))
    assert _kinds(a) == ["land"] and a[0]["dart"]["tip"] is None


@needs_node
def test_diff_cells_only_change_moves():
    moved = _d(1, "T20", ["outer_single:20"], 60)
    assert _kinds(_diff(_s([_d(1, "T20", ["inner_single:20"], 60)]), _s([moved]))) == ["move"]


CONNECT_HARNESS = r"""
globalThis.location = {search: "", reload: function () { log.reloads += 1; }};
globalThis.document = {};
const log = {reloads: 0, states: [], downs: 0, timers: [], sources: []};
globalThis.EventSource = function (url) {
  this.url = url; this.closed = false; this.handlers = {}; this.onerror = null;
  log.sources.push(this);
};
EventSource.prototype.addEventListener = function (n, f) { this.handlers[n] = f; };
EventSource.prototype.close = function () { this.closed = true; };
EventSource.prototype.fire = function (build) {
  this.handlers.state({data: JSON.stringify({build: build})});
};
globalThis.setTimeout = function (f, ms) { log.timers.push({f: f, ms: ms}); };
"""


def _connect(steps: str) -> dict:
    script = (CONNECT_HARNESS + COMMON_JS
              + "\nconnect(function (s, first) { log.states.push([s.build, first]); },"
              + " function () { log.downs += 1; });\n" + steps
              + "\nconsole.log(JSON.stringify({reloads: log.reloads, states: log.states, downs: log.downs,"
              + " timers: log.timers.map(function (t) { return t.ms; }),"
              + " sources: log.sources.map(function (s) { return [s.url, s.closed]; })}));")
    return json.loads(_node(script))


@needs_node
def test_connect_first_state_is_first_then_not():
    r = _connect('log.sources[0].fire("a"); log.sources[0].fire("a");')
    assert r["states"] == [["a", True], ["a", False]]


@needs_node
def test_connect_reloads_on_a_new_build():
    r = _connect('log.sources[0].fire("a"); log.sources[0].fire("b");')
    assert r["reloads"] == 1 and r["states"] == [["a", True]]


@needs_node
def test_connect_retries_after_an_error():
    r = _connect('log.sources[0].onerror(); log.timers[0].f(); log.sources[1].fire("a");')
    assert r["sources"] == [["/api/overlay/events", True], ["/api/overlay/events", False]]
    assert r["downs"] == 1 and r["timers"] == [1000]
    assert r["states"] == [["a", True]]


@needs_node
def test_connect_build_change_across_a_reconnect_reloads():
    r = _connect('log.sources[0].fire("a"); log.sources[0].onerror(); log.timers[0].f();'
                 ' log.sources[1].fire("b");')
    assert r["reloads"] == 1 and r["states"] == [["a", True]]


@needs_node
def test_connect_ignores_a_second_error_on_a_dead_source():
    r = _connect('log.sources[0].onerror(); log.sources[0].onerror();')
    assert r["downs"] == 1 and r["timers"] == [1000]


FRAMED = r"""
log.quiet = [];
location.origin = "here";
globalThis.window = {parent: {location: {origin: "here"}}};
document.hidden = false;
document.addEventListener = function (name, f) { if (name === "visibilitychange") log.seen = f; };
"""


def _framed(setup: str, steps: str) -> dict:
    """Like _connect, inside a frame; `setup` changes the window before connect()."""
    script = (CONNECT_HARNESS + FRAMED + setup + COMMON_JS
              + "\nconnect(function (s, first) { log.states.push([s.build, first]); },"
              + " function (quiet) { log.quiet.push(!!quiet); });\n" + steps
              + "\nconsole.log(JSON.stringify({listens: !!log.seen, states: log.states, quiet: log.quiet,"
              + " timers: log.timers.length, sources: log.sources.map(function (s) { return s.closed; })}));")
    return json.loads(_node(script))


@needs_node
def test_a_hidden_frame_of_our_page_lets_its_connections_go():
    r = _framed("", 'log.sources[0].fire("a"); document.hidden = true; log.seen(); log.seen();'
                    ' document.hidden = false; log.seen(); log.seen(); log.sources[1].fire("a");')
    assert r["sources"] == [True, False] and r["timers"] == 0
    assert r["quiet"] == [True]                    # the page around it is not told of a stop
    assert r["states"] == [["a", True], ["a", True]]


@needs_node
def test_a_hidden_frame_opens_nothing_and_drops_a_waiting_retry():
    r = _framed("document.hidden = true;\n", "")
    assert r["listens"] and r["sources"] == []
    r = _framed("globalThis.clearTimeout = function () { log.timers.length = 0; };\n",
                "log.sources[0].onerror(); document.hidden = true; log.seen();")
    assert r["sources"] == [True] and r["timers"] == 0 and r["quiet"] == [False]


@needs_node
def test_a_page_alone_or_in_a_foreign_frame_stays_connected():
    for setup in ("globalThis.window.parent = globalThis.window;\n",
                  "globalThis.window.parent.location.origin = 'null';\n",
                  "Object.defineProperty(globalThis.window.parent, 'location',"
                  " {get: function () { throw new Error('cross-origin'); }});\n"):
        r = _framed(setup + "document.hidden = true;\n", "")
        assert not r["listens"] and r["sources"] == [False]


def test_score_page_names_its_sources():
    for text in ("/api/overlay/events", "/api/stats?scope=session:", "average", "last round", "Fira Sans"):
        assert text in SCORE_PAGE
    assert SCORE_SCRIPT in SCORE_PAGE and SCORE_SCRIPT.startswith(COMMON_JS)
    assert "<title>scoreboard</title>" in SCORE_PAGE


def test_score_page_asks_nothing_of_the_network():
    stripped = SCORE_PAGE.replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in stripped and "https://" not in stripped and "@import" not in stripped
    assert "color-scheme" not in SCORE_PAGE and "setInterval" not in SCORE_SCRIPT


def test_both_pages_share_one_palette():
    from dartscorer.overlaypage import SHARED_CSS
    assert SHARED_CSS in BOARD_PAGE and SHARED_CSS in SCORE_PAGE
    assert BOARD_PAGE.count("--sisal:") == 1 and SCORE_PAGE.count("--sisal:") == 1


@needs_node
def test_score_script_parses(tmp_path):
    f = tmp_path / "score.js"
    f.write_text(SCORE_SCRIPT)
    assert subprocess.run([NODE, "--check", str(f)], capture_output=True).returncode == 0


def _view(state, average):
    script = (STUB + SCORE_SCRIPT + "\nconsole.log(JSON.stringify(scoreView("
              + json.dumps(state) + ", " + json.dumps(average) + ")));")
    return json.loads(_node(script))


@needs_node
def test_view_empty_round():
    v = _view(_s([]), None)
    assert v == {"slots": [None, None, None], "total": 0, "last": None, "average": "\u2013"}


@needs_node
def test_view_two_darts():
    state = _s([T20, S5])
    state["last_total"] = 100
    v = _view(state, 52.25)
    assert v["slots"] == [{"label": "T20", "points": 60}, {"label": "5", "points": 5}, None]
    assert (v["total"], v["last"], v["average"]) == (65, 100, "52.3")


@needs_node
def test_view_ignores_a_fourth_dart():
    v = _view(_s([T20, S20, S5, _d(4, "1", ["inner_single:1"], 1)]), 40)
    assert len(v["slots"]) == 3 and v["slots"][2]["label"] == "5" and v["average"] == "40.0"


@needs_node
def test_view_miss():
    v = _view(_s([_d(1, "MISS", [], 0, tip=None)]), None)
    assert v["slots"][0] == {"label": "MISS", "points": 0}


OBS = Path(__file__).parent / "obs"


@pytest.mark.parametrize("name,path", [("board.html", "/overlay"), ("scoreboard.html", "/overlay/score")])
def test_obs_shell_files(name, path):
    text = (OBS / name).read_text()
    assert "const PORT = 8766;" in text and "/overlay/ping.gif" in text and "<iframe" in text
    assert f'"{path}"' in text and "location.search" in text
    assert "https://" not in text and "color-scheme" not in text
    assert text.count("http://") == text.count("http://127.0.0.1:")


def test_board_page_fits_the_picture_inside_the_window():
    # a browser source sized for an older crop must show the whole picture, not cut its bottom off
    assert "width: 100vw" not in BOARD_PAGE.split("#stage {")[1].split("}")[0]
    assert "min(100vw, calc(100vh * var(--ar)))" in BOARD_PAGE
    assert 'setProperty("--ar"' in BOARD_SCRIPT


def test_board_page_flattens_the_board_unless_asked_not_to():
    from dartscorer.overlaypage import BOARD_PAGE, BOARD_SCRIPT
    assert 'PARAMS.get("flat") === "off"' in BOARD_SCRIPT and "matrix3d(" in BOARD_SCRIPT
    # the picture and the lights are warped together; marks, numbers and the total are not
    plane = BOARD_PAGE[BOARD_PAGE.index('<div id="plane">'):BOARD_PAGE.index('<svg id="decor">')]
    for inside in ('id="pic"', 'id="tint"', 'id="glow"', 'id="top"'):
        assert inside in plane
    assert 'id="totals"' not in plane and "decor.appendChild(ring)" in BOARD_SCRIPT
    assert "setInterval" not in BOARD_SCRIPT


_WARNING = [{"text": "The camera has moved.", "fix": "Calibrate again."}]


@needs_node
def test_warnings_make_no_action_and_change_no_scoreboard_text():
    pulled = _ended("pulled", 65, 2)
    for state in (_s([T20]), _s([T20, S20, S5]), _s([]), _s([], pulled)):
        state["warnings"] = []
        warned = dict(state, seq=2, warnings=_WARNING)
        assert _diff(state, warned) == []
        assert _view(warned, 40) == _view(state, 40)
    assert "warnings" not in SCORE_SCRIPT and "warnings" not in COMMON_JS


def _tell(window: str, state) -> list:
    fn = re.search(r"^function tellParent\(.*?^}$", BOARD_SCRIPT, re.M | re.S).group(0)
    script = ('globalThis.location = {origin: "http://127.0.0.1:1"}; const sent = [];\n'
              + window + "\n" + fn + "\ntellParent(" + json.dumps(state) + ");"
              + "\nconsole.log(JSON.stringify(sent));")
    return json.loads(_node(script))


_PARENT = 'globalThis.window = {parent: {postMessage: function (m, o) { sent.push([m, o]); }}};'


@needs_node
def test_board_page_tells_a_framing_page_of_its_own_origin():
    for state in ({"seq": 3}, None):
        assert _tell(_PARENT, state) == [
            [{"source": "dartscorer-board", "state": state}, "http://127.0.0.1:1"]]


@needs_node
def test_board_page_tells_nobody_when_not_framed_and_swallows_an_error():
    alone = ('globalThis.window = {postMessage: function (m) { sent.push(m); }};'
             ' window.parent = window;')
    assert _tell(alone, {"seq": 1}) == []
    broken = 'globalThis.window = {parent: {postMessage: function () { throw new Error("no"); }}};'
    assert _tell(broken, {"seq": 1}) == []


def test_board_page_sends_on_every_state_and_when_the_connection_goes_down():
    assert "location.origin" in BOARD_SCRIPT
    assert "tellParent(state);" in BOARD_SCRIPT and "tellParent(null);" in BOARD_SCRIPT
    assert "postMessage" not in SCORE_SCRIPT


# -- the still picture under the darts ---------------------------------------
# The whole board script, run against a stand-in document, pictures and timers.

PAGE_HARNESS = r"""
const log = {images: [], streams: [], timers: new Map(), next: 1, sources: [], reloads: 0};
class El {
  constructor(tag, id) {
    this.tag = tag; this.id = id || ""; this.kids = []; this.parent = null; this.handlers = {};
    this.attrs = {}; this.dataset = {}; this.textContent = ""; this.clientWidth = 640;
    const names = new Set(); this.names = names;
    this.classList = {add: (...c) => c.forEach(n => names.add(n)), remove: (...c) => c.forEach(n => names.delete(n)),
      contains: n => names.has(n), toggle: (n, on) => { on ? names.add(n) : names.delete(n); }};
    const style = new Map(); this.styles = style;
    this.style = {setProperty: (k, v) => style.set(k, v), removeProperty: k => style.delete(k)};
  }
  set className(v) { this.names.clear(); v.split(" ").filter(Boolean).forEach(n => this.names.add(n)); }
  get className() { return Array.from(this.names).join(" "); }
  get tagName() { return this.tag; }
  get children() { return this.kids.slice(); }
  set src(v) { this.attrs.src = v; if (v.indexOf("stream.mjpg") >= 0) log.streams.push(v); }
  get src() { return this.attrs.src || ""; }
  setAttribute(k, v) { if (k === "class") this.className = String(v); else this.attrs[k] = String(v); }
  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
  removeAttribute(k) { delete this.attrs[k]; }
  appendChild(c) { c.parent = this; this.kids.push(c); return c; }
  replaceChildren(...c) { this.kids = []; c.forEach(e => this.appendChild(e)); }
  remove() { if (this.parent) this.parent.kids.splice(this.parent.kids.indexOf(this), 1); this.parent = null; }
  replaceWith(n) { const p = this.parent; n.parent = p; p.kids[p.kids.indexOf(this)] = n; this.parent = null; }
  getBoundingClientRect() { return {}; }
  addEventListener(n, f) { (this.handlers[n] = this.handlers[n] || []).push(f); }
  fire(n) { const l = this.handlers[n] || []; this.handlers[n] = []; l.forEach(f => f({target: this})); }
}
const root = new El("body");
const ids = {};
["stage", "plane", "decor", "totals"].forEach(id => { ids[id] = root.appendChild(new El("div", id)); });
["pic", "empty", "tint", "glow", "top", "cut"].forEach(id => {
  const e = new El(id === "pic" || id === "empty" || id === "cut" ? "img" : "svg", id);
  if (id === "pic" || id === "empty" || id === "cut") e.className = "off";
  ids.plane.appendChild(e);
});
function byId(e, id) { if (e.id === id) return e; for (const k of e.kids) { const f = byId(k, id); if (f) return f; } return null; }
globalThis.location = {search: SEARCH, origin: "http://x", reload: () => { log.reloads += 1; }};
globalThis.document = {getElementById: id => byId(root, id), createElement: t => new El(t),
  createElementNS: (ns, t) => new El(t), getAnimations: () => [], documentElement: new El("html")};
globalThis.window = {addEventListener: () => {}}; window.parent = window;
globalThis.requestAnimationFrame = f => f();
globalThis.Image = class extends El {
  constructor() { super("img"); log.images.push(this); }
  decode() { return new Promise((ok, no) => { this.ok = ok; this.no = no; }); }
};
globalThis.EventSource = function () { this.handlers = {}; this.close = () => {}; log.sources.push(this); };
EventSource.prototype.addEventListener = function (n, f) { this.handlers[n] = f; };
globalThis.setTimeout = (f, ms) => { const id = log.next++; log.timers.set(id, {f: f, ms: ms}); return id; };
globalThis.clearTimeout = id => { log.timers.delete(id); };
const GEO = {width: 100, height: 100, edge: "M0 0H10V10Z", feather: 1, flat: {size: 640, matrix: [1,0,0,0,1,0,0,0,1]},
  cells: {"triple:20": "M0 0", "inner_single:20": "M1 1", "inner_single:5": "M2 2"}};
globalThis.fetch = () => Promise.resolve({ok: true, json: () => Promise.resolve(GEO)});
"""

PAGE_STEPS = r"""
const tick = () => new Promise(r => setImmediate(r));
async function settle() { for (let i = 0; i < 20; i++) await tick(); }
async function send(state) {
  log.sources[log.sources.length - 1].handlers.state({data: JSON.stringify(state)}); await settle();
}
const image = n => log.images.filter(i => i.src.indexOf(n) >= 0).pop();
async function load(n) { image(n).ok(); await settle(); }
async function fail(n) { image(n).no(new Error("no")); await settle(); }
async function run(ms) {
  for (const [id, t] of Array.from(log.timers)) if (ms === undefined || t.ms === ms) { log.timers.delete(id); t.f(); }
  await settle();
}
const el = id => document.getElementById(id);
function seen() {
  const shown = id => !el(id).classList.contains("off") && !!el(id).getAttribute("src");
  return {pic: shown("pic"), open: !!el("pic").getAttribute("src"), empty: shown("empty") && el("empty").src,
    cut: shown("cut") && el("cut").src, lit: Array.from(new Set(el("tint").children.filter(c => !c.classList.contains("out")).map(c => c.dataset.cell))).sort(),
    rings: el("decor").children.filter(c => c.tag === "circle").length,
    points: el("decor").children.filter(c => c.tag === "text").length,
    total: el("totals").children.length};
}
const out = [];
"""


def _page(steps: str, search: str = "") -> list:
    script = ("const SEARCH = " + json.dumps(search) + ";\n" + PAGE_HARNESS + BOARD_SCRIPT + PAGE_STEPS
              + "(async function () {\nawait settle();\n" + steps + "\nconsole.log(JSON.stringify(out));\n})();")
    return json.loads(_node(script))


def _pics(darts, empty=1, cut=None, of=(), ended=None):
    s = _s(darts, ended)
    s["pictures"] = {"empty": empty, "darts": cut, "of": list(of)}
    return "await send(" + json.dumps(s) + ");"


T20a = _d(1, "T20", ["triple:20"], 60)
S20a = _d(2, "20", ["inner_single:20"], 20)
S5a = _d(3, "5", ["inner_single:5"], 5)
TYPED = _d(2, "20", ["inner_single:20"], 20, tip=None)
STILL_ON = _pics([], empty=1) + 'await load("empty.jpg?v=1");'
NOTE = "out.push(seen());"


def _empty_src(n):
    return f"/overlay/empty.jpg?v={n}"


def _cut_src(n):
    return f"/overlay/darts.png?v={n}"


def test_board_page_lays_the_cut_on_the_lights_and_the_empty_board_under_them():
    plane = BOARD_PAGE[BOARD_PAGE.index('<div id="plane">'):BOARD_PAGE.index('<svg id="decor">')]
    order = [plane.index(f'id="{i}"') for i in ("pic", "empty", "tint", "glow", "top", "cut")]
    assert order == sorted(order)
    assert 'PARAMS.get("under") === "off"' in BOARD_SCRIPT and "setInterval" not in BOARD_SCRIPT
    assert f"const CUT_WAIT_MS = {config.OVERLAY_CUT_WAIT_MS};" in BOARD_SCRIPT
    assert "#empty.off" in BOARD_PAGE and "#cut.off" in BOARD_PAGE


@needs_node
@pytest.mark.parametrize("search", ["?under=off", "?video=off"])
def test_under_off_and_video_off_ask_for_no_picture(search):
    r = _page(_pics([T20a], cut=2, of=[1]) + NOTE + "out.push(log.images.length);", search)
    assert r[0]["pic"] is (search == "?under=off") and not r[0]["empty"] and not r[0]["cut"]
    assert r[0]["lit"] == ["triple:20"] and r[1] == 0


@needs_node
def test_without_an_empty_picture_the_page_is_todays():
    r = _page(_pics([], empty=None) + _pics([T20a], empty=None) + NOTE + "out.push(log.images.length);")
    assert r[0]["pic"] and not r[0]["empty"] and r[0]["lit"] == ["triple:20"] and r[0]["rings"] == 1
    assert r[1] == 0


@needs_node
def test_the_first_empty_picture_switches_and_closes_the_stream():
    r = _page(_pics([], empty=None) + _pics([], empty=1) + NOTE + 'await load("empty.jpg?v=1");' + NOTE
              + "out.push(el('empty').styles.get('mask-image') === el('pic').styles.get('mask-image'),"
              + " !!el('cut').styles.get('mask-image'));")
    assert r[0]["pic"] and r[0]["open"] and not r[0]["empty"]          # still live while it loads
    assert not r[1]["pic"] and not r[1]["open"] and r[1]["empty"] == _empty_src(1)
    assert r[2] is True and r[3] is True


@needs_node
def test_the_switch_waits_for_the_cut_of_darts_that_stand():
    r = _page(_pics([T20a], cut=2, of=[1]) + 'await load("empty.jpg?v=1");'
              + f"await run({config.OVERLAY_CUT_WAIT_MS});" + NOTE + 'await load("darts.png?v=2");' + NOTE)
    assert r[0]["pic"] and not r[0]["empty"] and r[0]["lit"] == ["triple:20"]
    assert not r[1]["open"] and r[1]["cut"] == _cut_src(2) and r[1]["empty"]
    assert r[0]["rings"] == 0                  # joined mid-round: they stand, no landing


@needs_node
def test_a_dart_waits_for_its_cut():
    r = _page(STILL_ON + _pics([T20a]) + NOTE + _pics([T20a], cut=2, of=[1]) + NOTE
              + 'await load("darts.png?v=2");' + NOTE)
    for waiting in r[:2]:
        assert waiting["lit"] == [] and waiting["rings"] == 0 and waiting["points"] == 0
    assert r[2]["cut"] == _cut_src(2) and r[2]["lit"] == ["triple:20"] and r[2]["rings"] == 1 and r[2]["points"] == 1


@needs_node
def test_a_late_cut_comes_after_its_light():
    r = _page(STILL_ON + _pics([T20a]) + f"await run({config.OVERLAY_CUT_WAIT_MS});" + NOTE
              + _pics([T20a], cut=2, of=[1]) + 'await load("darts.png?v=2");' + NOTE)
    assert r[0]["lit"] == ["triple:20"] and r[0]["rings"] == 1 and not r[0]["cut"]
    assert r[1]["cut"] == _cut_src(2) and r[1]["rings"] == 1          # no second landing


@needs_node
def test_darts_that_stand_stay_while_the_next_one_waits():
    one = STILL_ON + _pics([T20a], cut=2, of=[1]) + 'await load("darts.png?v=2");'
    r = _page(one + _pics([T20a, S5a], cut=2, of=[1]) + NOTE)
    assert r[0]["lit"] == ["triple:20"] and r[0]["cut"] == _cut_src(2)


@needs_node
def test_a_typed_dart_is_not_waited_for():
    r = _page(STILL_ON + _pics([TYPED]) + NOTE)
    assert r[0]["lit"] == ["inner_single:20"]


@needs_node
def test_the_total_waits_with_the_third_dart():
    two = STILL_ON + _pics([T20a, S20a], cut=2, of=[1, 2]) + 'await load("darts.png?v=2");'
    r = _page(two + _pics([T20a, S20a, S5a], cut=2, of=[1, 2]) + NOTE
              + _pics([T20a, S20a, S5a], cut=3, of=[1, 2, 3]) + 'await load("darts.png?v=3");' + NOTE)
    assert r[0]["total"] == 0 and "inner_single:5" not in r[0]["lit"]
    assert r[1]["total"] == 1 and "inner_single:5" in r[1]["lit"]


@needs_node
@pytest.mark.parametrize("after", [_pics([]), _pics([], ended=_ended("pulled", 60, 1))])
def test_a_waiting_dart_that_goes_never_appears(after):
    r = _page(STILL_ON + _pics([T20a]) + after + "await run();" + NOTE)
    assert r[0]["lit"] == [] and r[0]["rings"] == 0 and r[0]["points"] == 0


@needs_node
def test_a_held_total_is_dropped_with_its_round():
    two = STILL_ON + _pics([T20a, S20a], cut=2, of=[1, 2]) + 'await load("darts.png?v=2");'
    r = _page(two + _pics([T20a, S20a, S5a], cut=2, of=[1, 2]) + _pics([T20a, S20a], cut=2, of=[1, 2])
              + "await run();" + NOTE)
    assert r[0]["total"] == 0 and "inner_single:5" not in r[0]["lit"]


@needs_node
def test_a_dropped_total_does_not_come_back_with_a_later_dart():
    two = STILL_ON + _pics([T20a, S20a], cut=2, of=[1, 2]) + 'await load("darts.png?v=2");'
    r = _page(two + _pics([T20a, S20a, S5a], cut=2, of=[1, 2]) + _pics([T20a], cut=2, of=[1, 2])
              + _pics([T20a, _d(4, "5", ["inner_single:5"], 5)], cut=2, of=[1, 2]) + "await run();" + NOTE)
    assert r[0]["total"] == 0 and "inner_single:5" in r[0]["lit"]


@needs_node
def test_a_waiting_dart_is_shown_at_once_when_the_still_goes():
    r = _page(STILL_ON + _pics([T20a]) + NOTE + _pics([T20a], empty=None) + NOTE)
    assert r[0]["lit"] == [] and r[1]["lit"] == ["triple:20"] and r[1]["rings"] == 1


@needs_node
def test_a_newer_picture_overtakes_an_older_one():
    r = _page(STILL_ON + _pics([T20a], cut=2, of=[1]) + _pics([T20a, S5a], cut=3, of=[1, 3])
              + 'await load("darts.png?v=3"); await load("darts.png?v=2");' + NOTE)
    assert r[0]["cut"] == _cut_src(3)


@needs_node
def test_a_picture_that_fails_leaves_what_is_there_and_is_asked_again():
    r = _page(STILL_ON + _pics([T20a], cut=2, of=[1]) + 'await load("darts.png?v=2");'
              + _pics([T20a, S5a], cut=3, of=[1, 3]) + 'await fail("darts.png?v=3");' + NOTE
              + "out.push(log.images.length);"
              + _pics([T20a, S5a], cut=3, of=[1, 3]) + "out.push(log.images.length);"
              + 'await load("darts.png?v=3");' + NOTE)
    assert r[0]["cut"] == _cut_src(2) and r[2] == r[1] + 1 and r[3]["cut"] == _cut_src(3)


@needs_node
def test_a_failed_empty_picture_stays_live():
    r = _page(_pics([]) + 'await fail("empty.jpg?v=1");' + NOTE)
    assert r[0]["pic"] and not r[0]["empty"]


@needs_node
def test_a_cleared_round_fades_the_cut_and_a_new_empty_replaces_the_old_when_loaded():
    one = STILL_ON + _pics([T20a], cut=2, of=[1]) + 'await load("darts.png?v=2");'
    r = _page(one + _pics([], ended=_ended("pulled", 60, 1)) + "out.push(el('cut').className);"
              + "el('cut').fire('animationend');" + NOTE
              + _pics([], empty=4) + NOTE + 'await load("empty.jpg?v=4");' + NOTE)
    assert "out" in r[0].split()
    assert not r[1]["cut"] and r[1]["lit"] == []
    assert r[2]["empty"] == _empty_src(1) and r[3]["empty"] == _empty_src(4) and not r[3]["open"]


@needs_node
def test_a_removed_last_dart_takes_its_cut_down_at_once():
    one = STILL_ON + _pics([T20a], cut=2, of=[1]) + 'await load("darts.png?v=2");'
    r = _page(one + _pics([]) + NOTE)
    assert not r[0]["cut"]


@needs_node
def test_losing_the_empty_picture_goes_live_without_a_bare_moment():
    one = STILL_ON + _pics([T20a], cut=2, of=[1]) + 'await load("darts.png?v=2");'
    r = _page(one + _pics([T20a, S5a], empty=None) + NOTE + "el('pic').fire('load'); await settle();" + NOTE)
    assert r[0]["open"] and r[0]["empty"] and r[0]["cut"]             # the still until the stream is there
    assert r[0]["lit"] == ["inner_single:5", "triple:20"]             # no wait without a still
    assert r[1]["pic"] and not r[1]["empty"] and not r[1]["cut"]


@needs_node
def test_a_still_that_comes_back_while_the_stream_loads_stays():
    r = _page(STILL_ON + _pics([], empty=None) + _pics([], empty=4) + 'await load("empty.jpg?v=4");'
              + "el('pic').fire('load'); await run(); " + NOTE)
    assert not r[0]["open"] and r[0]["empty"] == _empty_src(4)


# away and back again before the stream has loaded: the old still must not stay over the live picture
AWAY_AND_BACK = STILL_ON + _pics([], empty=None) + _pics([], empty=4)
STREAM_UP = "el('pic').fire('load'); await run(); "


@needs_node
def test_a_slow_new_still_does_not_leave_the_old_one_over_the_stream():
    r = _page(AWAY_AND_BACK + STREAM_UP + NOTE + 'await load("empty.jpg?v=4");' + NOTE)
    assert r[0]["pic"] and not r[0]["empty"]
    assert r[1]["empty"] == _empty_src(4) and not r[1]["open"]        # the load was not thrown away


@needs_node
def test_a_failing_new_still_does_not_leave_the_old_one_over_the_stream():
    r = _page(AWAY_AND_BACK + 'await fail("empty.jpg?v=4");' + STREAM_UP + NOTE)
    assert r[0]["pic"] and not r[0]["empty"]


@needs_node
def test_a_new_empty_board_still_waiting_for_its_cut_is_kept():
    r = _page(STILL_ON + _pics([], empty=None) + _pics([T20a], empty=4, cut=5, of=[1])
              + 'await load("empty.jpg?v=4");' + STREAM_UP + NOTE + 'await load("darts.png?v=5");' + NOTE)
    assert r[0]["pic"] and not r[0]["empty"]
    assert r[1]["empty"] == _empty_src(4) and r[1]["cut"] == _cut_src(5) and not r[1]["open"]


@needs_node
def test_reconnect_in_the_middle_of_a_round():
    one = STILL_ON + _pics([T20a], cut=2, of=[1]) + 'await load("darts.png?v=2");'
    r = _page(one + "log.sources[0].onerror(); await settle();" + NOTE + "await run(1000);"
              + _pics([T20a], cut=2, of=[1]) + 'await load("empty.jpg?v=1"); await load("darts.png?v=2");' + NOTE)
    assert not r[0]["open"] and not r[0]["empty"] and not r[0]["cut"]
    assert r[1]["cut"] == _cut_src(2) and r[1]["lit"] == ["triple:20"] and r[1]["rings"] == 0 and not r[1]["open"]


@needs_node
def test_points_off_holds_in_the_still_too():
    r = _page(STILL_ON + _pics([T20a]) + 'await run(); ' + NOTE, "?points=off&mask=off&flat=off")
    assert r[0]["points"] == 0 and r[0]["rings"] == 1 and r[0]["empty"]


@needs_node
def test_a_still_shot_loads_the_pictures_before_the_darts_and_waits_for_none():
    r = _page(_pics([T20a], cut=2, of=[1]) + NOTE + 'await load("empty.jpg?v=1"); await load("darts.png?v=2");'
              + NOTE, "?still=900")
    assert r[0]["lit"] == []                          # not before the pictures
    assert r[1]["lit"] == ["triple:20"] and r[1]["cut"] == _cut_src(2) and r[1]["rings"] == 1
