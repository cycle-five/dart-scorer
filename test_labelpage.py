"""The label page: its text, and its pure helpers (run in node)."""

import json
import shutil
import subprocess

import pytest

from dartscorer.labelpage import LABEL_JS, LABEL_PAGE, LABEL_SCRIPT

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not installed")


def _node(script: str) -> str:
    r = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return r.stdout


def _call(expr: str):
    return json.loads(_node(LABEL_JS + "\nconsole.log(JSON.stringify(" + expr + "));"))


def test_page_is_self_contained():
    assert LABEL_SCRIPT in LABEL_PAGE
    assert "<title>Label</title>" in LABEL_PAGE
    stripped = LABEL_PAGE.replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in stripped and "https://" not in stripped and "@import" not in stripped
    assert "setInterval" not in LABEL_PAGE


def test_page_names_the_click_convention():
    assert "where the steel point enters the board" in LABEL_PAGE


@needs_node
def test_script_parses(tmp_path):
    f = tmp_path / "label.js"
    f.write_text(LABEL_SCRIPT)
    assert subprocess.run([NODE, "--check", str(f)], capture_output=True).returncode == 0


RECT = {"left": 10, "top": 20, "width": 1264, "height": 1114}


@needs_node
def test_to_picture_scales_and_rounds():
    def tp(x, y):
        return _call(f"toPicture({x}, {y}, {json.dumps(RECT)}, 632, 557)")

    assert tp(10, 20) == [0, 0]
    assert tp(642, 577) == [316, 278.5]
    assert tp(11, 20) == [0.5, 0]
    assert tp(9, 20) is None
    assert tp(1274, 20) is None


@needs_node
def test_nearest_tip():
    tips = [[10, 10], [50, 50]]
    assert _call(f"nearestTip({tips}, 12, 11, 5)") == 0
    assert _call(f"nearestTip({tips}, 30, 30, 5)") == -1
    assert _call(f"nearestTip({tips}, 49, 49, 5)") == 1
    assert _call("nearestTip([], 1, 1, 5)") == -1


def _lab(state, tips=()):
    return {"state": state, "tips": [list(t) for t in tips], "check": None}


def _fr(label=None, expected=None):
    return {"label": label, "expected": expected}


@needs_node
def test_start_tips_prefers_own_label_then_carries_forward():
    frames = [_fr(_lab("labelled", [(1, 1)])), _fr(), _fr(_lab("excluded")), _fr()]
    js = json.dumps(frames)
    assert _call(f"startTips({js}, 0)") == {"tips": [[1, 1]], "carried": False}
    assert _call(f"startTips({js}, 1)") == {"tips": [[1, 1]], "carried": True}
    assert _call(f"startTips({js}, 3)") == {"tips": [[1, 1]], "carried": True}
    assert _call(f"startTips({json.dumps([_fr()])}, 0)") == {"tips": [], "carried": False}
    # the returned tips are a copy
    script = (LABEL_JS + f"\nconst f = {js}; const r = startTips(f, 1); r.tips[0][0] = 99;"
              "console.log(JSON.stringify(f[0].label.tips));")
    assert json.loads(_node(script)) == [[1, 1]]


@needs_node
def test_needs_save():
    def ns(frame, tips):
        return _call(f"needsSave({json.dumps(frame)}, {json.dumps(tips)})")

    assert ns(_fr(), []) is True
    assert ns(_fr(_lab("labelled", [(1, 1)])), [[1, 1]]) is False
    assert ns(_fr(_lab("labelled", [(1, 1)])), [[1, 2]]) is True
    assert ns(_fr(_lab("labelled", [(1, 1)])), []) is True
    assert ns(_fr(_lab("excluded")), []) is False
    assert ns(_fr(_lab("excluded")), [[1, 1]]) is True


@needs_node
def test_enter_action():
    def ea(frame, tips, last=False, confirmed=False):
        return _call(f"enterAction({json.dumps(frame)}, {json.dumps(tips)}, "
                     f"{json.dumps(last)}, {json.dumps(confirmed)})")

    assert ea(_fr(expected=2), [[1, 1]]) == "confirm"
    assert ea(_fr(expected=2), [[1, 1]], confirmed=True) == "save"
    assert ea(_fr(expected=2), [[1, 1], [2, 2]]) == "save"
    assert ea(_fr(expected=None), []) == "confirm"
    assert ea(_fr(expected=None), [], confirmed=True) == "save"
    assert ea(_fr(expected=None), [[1, 1]]) == "save"
    assert ea(_fr(expected=0), []) == "confirm"
    assert ea(_fr(expected=1), [[1, 1], [2, 2], [3, 3]]) == "save"
    done = _fr(_lab("labelled", [(1, 1)]), expected=1)
    assert ea(done, [[1, 1]]) == "next-frame"
    assert ea(done, [[1, 1]], last=True) == "next-round"


@needs_node
def test_row_notes():
    def rn(label, positions=None):
        return _call(f"rowNotes({json.dumps(label)}, {json.dumps(positions)})")

    def dart(i, seg, err_mm, agrees=True, click=(5, 5), click_seg=None):
        return {"dart_id": i, "name": seg, "segment": seg, "model": [4, 4],
                "click": None if click is None else list(click), "error_px": 3.2 if click else None,
                "error_mm": err_mm, "click_segment": click_seg or seg, "agrees": agrees}

    def lab(darts, calibrated=True, tips=2, expected=2):
        return {"state": "labelled", "tips": [], "check": {
            "calibrated": calibrated, "tips": tips, "expected": expected, "darts": darts, "extra": []}}

    pos = {"11": 1, "12": 2}
    assert rn(lab([dart(11, "S8", 0.8), dart(12, "S5", 2.1)]), pos) == [{"kind": "ok", "text": "2 tips · worst 2.1 mm"}]
    px = rn(lab([dart(11, "S8", None, agrees=None)], calibrated=False, tips=1, expected=1))
    assert px[0]["kind"] == "ok" and px[0]["text"].endswith("worst 3.2 px") and len(px) == 1
    bad = rn(lab([dart(11, "S20", 4.0, agrees=False, click_seg="S1"), dart(12, "S5", 2.0)]), pos)
    assert bad[1] == {"kind": "warn", "text": "dart 1: click is in S1, the record says S20"}
    none = rn(lab([dart(11, "S8", 1.0), dart(12, "S5", None, agrees=None, click=None)]), pos)
    assert {"kind": "warn", "text": "no click near dart 2 (S5)"} in none
    count = rn(lab([dart(11, "S8", 1.0), dart(12, "S5", 1.0)], tips=3, expected=2), pos)
    assert {"kind": "warn", "text": "3 tips, the record expects 2"} in count
    # a dart missing from the map (or with no position) falls back to the bed alone
    assert rn(lab([dart(11, "S20", 4.0, agrees=False, click_seg="S1")]), {})[1]["text"] == "click is in S1, the record says S20"
    assert rn(lab([dart(11, "S20", 4.0, agrees=False, click_seg="S1")]), {"11": None})[1]["text"] == "click is in S1, the record says S20"
    assert rn(lab([dart(11, "S5", None, agrees=None, click=None)]), {})[1]["text"] == "no click near the S5 dart"
    assert rn({"state": "excluded", "tips": [], "check": None}) == [{"kind": "ok", "text": "skipped"}]
    assert rn(None) == []


@needs_node
def test_flag_words():
    assert _call('[flagWords("?"), flagWords("~"), flagWords("!geo")]') == [
        "very unsure", "unsure", "geometry disagreed"]


# --- keys and buttons ----------------------------------------------------------
# A keyboard-navigation browser extension (Vimium and the like) takes the letter
# keys before the page sees them: x closes the tab. Every action therefore has a
# button, and the main flow has keys such extensions leave alone.

@needs_node
def test_key_action_maps_letters_and_extension_safe_keys():
    keys = ["Enter", " ", "x", "Delete", "z", "Backspace", "u", "j", "ArrowDown", "ArrowRight",
            "k", "ArrowUp", "ArrowLeft", "n", "PageDown", "p", "PageUp", "o", "h", "s", "Escape", "q", "X"]
    assert _call(json.dumps(keys) + ".map(keyAction)") == [
        "act", "act", "skip", "skip", "undo", "undo", "clear", "next-frame", "next-frame", "next-frame",
        "prev-frame", "prev-frame", "prev-frame", "next-round", "next-round", "prev-round", "prev-round",
        "open", "history", "stats", "escape", None, None]


@needs_node
def test_actions_that_never_repeat_on_a_held_key():
    assert sorted(_call("ONCE_ACTIONS")) == ["act", "clear", "skip"]


def test_every_action_has_a_button():
    for action in ("act", "skip", "undo", "clear", "prev-frame", "next-frame", "prev-round", "next-round", "open"):
        assert f'data-act="{action}"' in LABEL_PAGE, action


def test_hint_names_the_extension_safe_keys():
    for word in ("Delete", "Backspace", "PageDown"):
        assert word in LABEL_PAGE
