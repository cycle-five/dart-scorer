"""The board page: its text, its script, and the pure diff of states (run in node)."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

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
