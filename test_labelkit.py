"""The label kit: its text, and its pure helpers (run in node)."""

import json
import re
import shutil
import subprocess

import pytest

from dartscorer.labelkit import KIT_CSS, KIT_JS, KIT_PAGE, KIT_SCRIPT, KIT_UI_JS

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not installed")


def _node(script: str) -> str:
    r = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return r.stdout


def _call(expr: str, setup: str = ""):
    return json.loads(_node(KIT_JS + "\n" + setup + "\nconsole.log(JSON.stringify(" + expr + "));"))


def _pt(x, y, seen=True):
    return {"x": x, "y": y, "seen": seen}


def _pdart(dart_id, from_=None, tip=None, tail=None, name="Single 9"):
    return {"dart_id": dart_id, "from": from_, "state": "labelled" if from_ is not None else None,
            "tip": tip, "tail": tail, "legacy": False, "name": name, "own": from_ is not None,
            "model": None, "check": None}


def _picture(pid, darts, phantom=False, state=None, position=None):
    return {"picture": pid, "phantom": phantom, "position": position or pid, "state": state,
            "old": False, "darts": darts}


# -- the text ------------------------------------------------------------------

def test_kit_is_self_contained():
    text = KIT_SCRIPT + KIT_CSS + KIT_PAGE
    stripped = text.replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in stripped and "https://" not in stripped and "@import" not in stripped
    assert "setInterval" not in text
    assert "position: fixed" not in KIT_CSS and "position:fixed" not in KIT_CSS
    assert "window.confirm" not in text and "alert(" not in text


def test_every_css_selector_is_under_lk():
    sels = re.findall(r"(?m)^([^{}@\n][^{}\n]*)\{", KIT_CSS)
    assert sels
    for group in sels:
        for sel in group.split(","):
            assert sel.strip().startswith(".lk-"), sel


def test_page_mounts_the_kit_and_names_the_click_convention():
    assert KIT_SCRIPT in KIT_PAGE
    assert "LabelKit.mount" in KIT_PAGE
    assert "where the steel point enters the board" in KIT_UI_JS
    assert "back of the flight" in KIT_UI_JS


@needs_node
def test_script_parses(tmp_path):
    f = tmp_path / "kit.js"
    f.write_text(KIT_SCRIPT)
    assert subprocess.run([NODE, "--check", str(f)], capture_output=True).returncode == 0


def test_every_key_action_has_a_button():
    actions = set(_call("Object.values(KEY_ACTIONS)"))
    assert actions
    for a in actions:
        assert f'act: "{a}"' in KIT_UI_JS, a
    assert 'act: "clear"' in KIT_UI_JS   # a button with no key


@needs_node
def test_no_letter_or_digit_key():
    for k in ["x", "g", "1", "u", "z", "j", "n", "a", "Shift"]:
        assert _call(f"keyAction({json.dumps(k)})") is None
    assert _call("Object.keys(KEY_ACTIONS).filter(k => k.length === 1 && /[A-Za-z0-9]/.test(k))") == []
    assert _call('keyAction(" ")') == "notail"
    assert _call('keyAction("Enter")') == "act"
    assert _call('keyAction("Backspace")') == "undo"
    assert _call('keyAction("Delete")') == "exclude"
    assert _call('keyAction("Escape")') == "close"
    assert _call('keyAction("ArrowRight")') == "next-picture"
    assert _call('keyAction("PageUp")') == "prev-round"
    assert _call('keyAction("constructor")') is None


@needs_node
def test_once_actions():
    assert _call("ONCE_ACTIONS") == ["act", "exclude", "clear", "notail"]


# -- the helpers ------------------------------------------------------------------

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


def _draft(picture):
    return _call(f"draftFor({json.dumps(picture)})")


@needs_node
def test_draft_for_marks_own_and_inherited():
    pic = _picture(2, [_pdart(1, 1, _pt(5, 5), _pt(9, 9)), _pdart(2)])
    d = _draft(pic)
    assert [(e["dart_id"], e["own"], e["inherited"], e["dirty"]) for e in d] == [(1, False, True, False), (2, True, False, False)]
    assert d[0]["tip"] == _pt(5, 5) and d[0]["from"] == 1


def _js(draft):
    return json.dumps(draft)


@needs_node
def test_active_dart_prefers_own_and_skips_inherited_and_finished():
    two = _picture(2, [_pdart(1), _pdart(2)])        # nothing labelled: own (2) first
    assert _call(f"activeDart(draftFor({json.dumps(two)}))") == 1
    inh = _picture(2, [_pdart(1, 1, _pt(5, 5), None), _pdart(2)])   # 1 is inherited: not asked for
    assert _call(f"activeDart(draftFor({json.dumps(inh)}))") == 1
    done = _picture(2, [_pdart(1, 1, _pt(5, 5), _pt(6, 6)), _pdart(2, 2, _pt(7, 7), {"none": True})])
    assert _call(f"activeDart(draftFor({json.dumps(done)}))") == -1
    other = _picture(2, [_pdart(1), _pdart(2, 2, _pt(7, 7), {"none": True})])   # own is done: dart 1 next
    assert _call(f"activeDart(draftFor({json.dumps(other)}))") == 0
    assert _call("activeDart([])") == -1


@needs_node
def test_place_point_tip_then_tail_then_next_dart():
    pic = _picture(2, [_pdart(1), _pdart(2)])
    setup = f"let d = draftFor({json.dumps(pic)});"
    out = _call(
        "(function(){ let r = []; "
        "d = placePoint(d, activeDart(d), 10.5, 20, true); r.push(activeDart(d)); "
        "d = placePoint(d, activeDart(d), 30, 40, true); r.push(activeDart(d)); "
        "d = placePoint(d, activeDart(d), 50, 60, true); r.push(activeDart(d)); "
        "return {r: r, d: d}; })()", setup)
    assert out["r"] == [1, 0, 0]                      # tail of dart 2, then dart 1, still dart 1 (tail)
    d2, d1 = out["d"][1], out["d"][0]
    assert d2["tip"] == _pt(10.5, 20) and d2["tail"] == _pt(30, 40) and d2["dirty"]
    assert d1["tip"] == _pt(50, 60) and d1["tail"] is None
    # a third click on a finished dart changes nothing
    same = _call("placePoint(d, 1, 1, 1, true) === d", setup + "d = placePoint(placePoint(d, 1, 1, 2, true), 1, 3, 4, true);")
    assert same is True


@needs_node
def test_place_point_guess_and_immutability():
    pic = _picture(1, [_pdart(1)])
    setup = f"const d0 = draftFor({json.dumps(pic)}); const d1 = placePoint(d0, 0, 5, 6, false);"
    assert _call("d1[0].tip", setup) == _pt(5, 6, False)
    assert _call("d0[0].tip", setup) is None
    assert _call("d0[0].dirty", setup) is False


@needs_node
def test_inherited_dart_untouched_until_moved():
    pic = _picture(2, [_pdart(1, 1, _pt(5, 5), _pt(6, 6)), _pdart(2)])
    setup = f"const d0 = draftFor({json.dumps(pic)});"
    assert _call("placePoint(d0, 0, 9, 9, true) === d0", setup) is True
    assert _call("setNoTail(d0, 0) === d0", setup) is True
    assert _call("removePoint(d0, 0, 'tip') === d0", setup) is True
    moved = _call("(function(){ const m = markMoved(d0, 0); return {e: m[0], a: activeDart(m)}; })()", setup)
    assert moved["e"]["tip"] is None and moved["e"]["tail"] is None
    assert moved["e"]["inherited"] is False and moved["e"]["moved"] is True and moved["e"]["dirty"] is False
    assert moved["a"] == 1                              # own dart still first
    placed = _call("placePoint(markMoved(d0, 0), 0, 9, 9, true)[0]", setup)
    assert placed["tip"] == _pt(9, 9) and placed["dirty"] is True


@needs_node
def test_no_tail_gone_and_remove_point():
    pic = _picture(1, [_pdart(1)])
    setup = f"let d = draftFor({json.dumps(pic)});"
    assert _call("setNoTail(d, 0) === d", setup) is True          # no tip yet
    setup += "d = placePoint(d, 0, 5, 6, true);"
    assert _call("setNoTail(d, 0)[0].tail", setup) == {"none": True}
    assert _call("activeDart(setNoTail(d, 0))", setup) == -1
    assert _call("removePoint(placePoint(d, 0, 7, 8, true), 0, 'tail')[0].tail", setup) is None
    assert _call("removePoint(d, 0, 'tip')[0].tip", setup) is None
    g = _call("markGone(d, 0)[0]", setup)
    assert g["state"] == "gone" and g["tip"] is None and g["dirty"] is True
    assert _call("activeDart(markGone(d, 0))", setup) == -1
    assert _call("placePoint(markGone(d, 0), 0, 1, 1, true)[0].tip", setup) is None


@needs_node
def test_nearest_point():
    pic = _picture(2, [_pdart(1, 1, _pt(5, 5), _pt(50, 50)), _pdart(2, 2, _pt(100, 100), {"none": True})])
    setup = f"const d = draftFor({json.dumps(pic)});"
    assert _call("nearestPoint(d, 101, 99, 6)", setup) == {"index": 1, "which": "tip"}   # not the inherited dart
    assert _call("nearestPoint(d, 49, 49, 6)", setup) is None                            # inherited tail
    assert _call("nearestPoint(d, 300, 300, 6)", setup) is None


@needs_node
def test_undo_history():
    pic = _picture(1, [_pdart(1)])
    setup = (f"let d = draftFor({json.dumps(pic)}); let h = [];"
             "h = pushHistory(h, d); d = placePoint(d, 0, 1, 2, true);"
             "h = pushHistory(h, d); d = placePoint(d, 0, 3, 4, true);")
    assert _call("d[0].tail", setup)["x"] == 3
    u = _call("undo(h)", setup)
    assert u["draft"][0]["tip"] == _pt(1, 2) and u["draft"][0]["tail"] is None and len(u["history"]) == 1
    u2 = _call("undo(undo(h).history)", setup)
    assert u2["draft"][0]["tip"] is None and u2["draft"][0]["dirty"] is False and u2["history"] == []
    assert _call("undo([])", setup) is None
    assert _call("hasUnsaved(d)", setup) is True
    assert _call("hasUnsaved(undo(undo(h).history).draft)", setup) is False


@needs_node
def test_save_body_only_dirty_darts():
    pic = _picture(2, [_pdart(1, 1, _pt(5, 5), _pt(6, 6)), _pdart(2), _pdart(3, 2, _pt(1, 1), {"none": True})])
    setup = (f"const pic = {json.dumps(pic)}; let d = draftFor(pic);"
             "d = placePoint(d, 1, 10, 11, false); d = placePoint(d, 1, 12, 13, true);")
    b = _call("saveBody(pic, d, 593, 570, null)", setup)
    assert b == {"width": 593, "height": 570, "picture": None, "darts": [
        {"dart_id": 2, "state": "labelled", "tip": [10, 11, False], "tail": [12, 13, True]}]}
    # tip only -> tail null; no tail -> "none"; gone
    b = _call("saveBody(pic, setNoTail(placePoint(draftFor(pic), 1, 3, 4, true), 1), 593, 570, null).darts[0].tail", setup)
    assert b == "none"
    b = _call("saveBody(pic, placePoint(draftFor(pic), 1, 3, 4, true), 593, 570, null).darts[0].tail", setup)
    assert b is None
    b = _call("saveBody(pic, markGone(draftFor(pic), 0), 593, 570, null).darts", setup)
    assert b == [{"dart_id": 1, "state": "gone"}]
    # a moved dart that was not clicked is not sent
    assert _call("saveBody(pic, markMoved(draftFor(pic), 0), 593, 570, null).darts", setup) == []


@needs_node
def test_save_body_phantom_is_checked():
    phantom = _picture(5, [_pdart(1, 1, _pt(5, 5), _pt(6, 6))], phantom=True)
    setup = f"const pic = {json.dumps(phantom)}; const d = draftFor(pic);"
    b = _call("saveBody(pic, d, 100, 80, null)", setup)
    assert b["picture"] == "checked" and b["darts"] == []
    assert _call("saveBody(pic, d, 100, 80, 'excluded').picture", setup) == "excluded"
    own = _picture(1, [_pdart(1)])
    assert _call(f"saveBody({json.dumps(own)}, draftFor({json.dumps(own)}), 1, 1, null).picture") is None
    assert _call(f"excludeBody({json.dumps(own)}, 9, 8)") == {"width": 9, "height": 8, "darts": [], "picture": "excluded"}


@needs_node
def test_clear_body_lists_own_lines_and_gone_ids():
    pic = _picture(2, [_pdart(1, 1, _pt(5, 5), None), _pdart(2, 2, _pt(7, 7), None), _pdart(3)])
    b = _call(f"clearBody({json.dumps(pic)}, 10, 10, [9, 2])")
    assert b["picture"] == "cleared"
    assert b["darts"] == [{"dart_id": 2, "state": "cleared"}, {"dart_id": 9, "state": "cleared"}]


@needs_node
def test_enter_action():
    def ea(pic, setup_draft, last=False, confirmed=False):
        return _call(f"enterAction({json.dumps(pic)}, d, {str(last).lower()}, {str(confirmed).lower()})",
                     f"let d = draftFor({json.dumps(pic)});" + setup_draft)

    live = _picture(1, [_pdart(1)])
    assert ea(live, "") == "next"                                    # clean picture moves on
    assert ea(live, "d = placePoint(d, 0, 1, 1, true);") == "save"   # unsaved points save
    assert ea(live, "d = markGone(d, 0);") == "save"
    assert ea(live, "d = removePoint(placePoint(d, 0, 1, 1, true), 0, 'tip');") == "incomplete"
    empty = _picture(5, [], phantom=True)
    assert ea(empty, "") == "confirm-empty"
    assert ea(empty, "", confirmed=True) == "save"
    assert ea(_picture(5, [], phantom=True, state="checked"), "") == "next"
    full = _picture(5, [_pdart(1, 1, _pt(5, 5), _pt(6, 6))], phantom=True)
    assert ea(full, "") == "save"                                    # an unchecked phantom whose darts all have tips
    assert ea(_picture(5, [_pdart(1)], phantom=True), "") == "next"
    assert _call("enterAction(null, [], false, false)") == "nothing"


@needs_node
def test_words():
    assert _call('statusWord("unlabelled")') == "not labelled"
    assert _call('statusWord("tip")') == "tip only"
    assert _call('statusWord("partial")') == "partly labelled"
    assert _call('statusWord("labelled")') == "labelled"
    assert _call('statusWord("no_picture")') == "no picture"
    assert _call('statusWord("toString")') == "toString"
    pic = _picture(2, [_pdart(1, 1, _pt(5, 5), _pt(6, 6)), _pdart(2), _pdart(3, 2, _pt(1, 1), None)])
    setup = f"const d = draftFor({json.dumps(pic)}); const o = {{1: 1, 2: 2}};"
    assert _call("d.map(e => dartWord(e, o))", setup) == ["from picture 1", "not labelled", "tip only"]
    assert _call("dartWord(placePoint(d, 1, 1, 1, true)[1], o)", setup) == "unsaved, tip only"
    assert _call("dartWord(markGone(d, 1)[1], o)", setup) == "gone (not saved)"
    assert _call("dartWord(markMoved(d, 0)[0], o)", setup) == "moved: click its tip"
    assert _call(f"pictureWord({json.dumps(_picture(2, [_pdart(2, 2, _pt(1, 1), None)]))})") == "tip"
    assert _call(f"pictureWord({json.dumps(_picture(2, [_pdart(2, 1, _pt(1, 1), _pt(2, 2))]))})") == "unlabelled"
    assert _call(f"pictureWord({json.dumps(_picture(2, [], state='excluded'))})") == "skipped"


@needs_node
def test_check_note_and_gone_and_start_picture():
    assert _call('checkNote({error_px: 4.2, error_mm: 1.5, agrees: true, click_segment: "S9"}, "S9", true)') == "model 1.5 mm off"
    assert _call('checkNote({error_px: 4.2, error_mm: null, agrees: null, click_segment: null}, "S9", false)') == "model 4.2 px off"
    assert "click is in T20, the record says S9" in _call('checkNote({error_px: 4, error_mm: 1, agrees: false, click_segment: "T20"}, "S9", true)')
    assert _call('checkNote(null, "S9", true)') == ""
    view = {"darts": [{"dart_id": 1, "position": 1, "home": 1, "name": "a"}, {"dart_id": 2, "position": 2, "home": 2, "name": "b"},
                      {"dart_id": 3, "position": 3, "home": None, "name": "c"}],
            "pictures": [_picture(1, [_pdart(1, 1, _pt(1, 1), _pt(2, 2))]),
                         _picture(2, [_pdart(2)], position=2)]}
    gp = dict(view["pictures"][1], gone=[{"dart_id": 1, "name": "a", "since": 2}])
    assert _call(f"goneList({json.dumps(gp)})") == gp["gone"]
    assert _call(f"goneList({json.dumps(view['pictures'][0])})") == []
    assert _call(f"startPicture({json.dumps(view)}, null)") == 1          # the first picture whose own dart is not labelled
    assert _call(f"startPicture({json.dumps(view)}, 1)") == 0
    assert _call(f"startPicture({json.dumps({'darts': [], 'pictures': []})}, null)") == 0


def test_test_hooks_live_only_on_the_bare_page():
    assert "URLSearchParams" not in KIT_SCRIPT and "demo" not in KIT_SCRIPT
    assert 'q.get("demo")' in KIT_PAGE and 'q.get("still")' in KIT_PAGE


@needs_node
def test_to_picture_never_reaches_the_far_edge():
    rect = {"left": 0, "top": 0, "width": 1000, "height": 1000}

    def tp(x, y):
        return _call(f"toPicture({x}, {y}, {json.dumps(rect)}, 593, 570)")

    assert tp(999.99, 999.99) == [592.99, 569.99]
    assert tp(999.99, 0) == [592.99, 0]
    assert tp(0, 0) == [0, 0]
    assert tp(1000, 5) is None and tp(-0.1, 5) is None
    assert tp(500, 500) == [296.5, 285]


@needs_node
def test_the_picked_dart_keeps_its_clicks_before_the_own_dart():
    # picture 3: dart 1 and 2 inherited, own dart 3 unfinished; "Moved" on dart 1 picks it
    pic = _picture(3, [_pdart(1, 1, _pt(5, 5), _pt(6, 6)), _pdart(2, 2, _pt(7, 7), _pt(8, 8)), _pdart(3)])
    setup = (f"let d = markMoved(draftFor({json.dumps(pic)}), 0); const pick = 0;"
             "const seq = [];"
             "seq.push(nextActive(d, pick)); d = placePoint(d, nextActive(d, pick), 10, 11, true);"
             "seq.push(nextActive(d, pick)); d = placePoint(d, nextActive(d, pick), 12, 13, true);"
             "seq.push(nextActive(d, pick));")
    out = _call("{seq: seq, d: d}", setup)
    assert out["seq"] == [0, 0, 2]                    # tip and tail for dart 1, then the own dart 3
    assert out["d"][0]["tip"] == _pt(10, 11) and out["d"][0]["tail"] == _pt(12, 13)
    assert out["d"][2]["tip"] is None                 # dart 3 got nothing
    assert _call("nextActive(d, null)", "let d = draftFor(" + json.dumps(pic) + ");") == 2
    assert _call("nextActive(d, 0)", "let d = draftFor(" + json.dumps(pic) + ");") == 2   # an inherited pick is not unfinished


def test_a_host_can_ask_the_kit_before_it_changes_the_round_itself():
    assert "leave: function (go) { if (!S.destroyed) leave(go); }" in KIT_UI_JS


def test_kit_fix_round_text():
    assert "canNextRound()" in KIT_UI_JS and "opts.canPrevRound && !opts.canPrevRound()" in KIT_UI_JS
    assert 'if (S.saving && ["close", "next-round", "prev-round", "next-picture", "prev-picture"]' in KIT_UI_JS
    assert "if (S.destroyed) { if (opts.onSaved) opts.onSaved(r.round); return null; }" in KIT_UI_JS


def test_discard_forgets_the_points_before_going():
    assert 'run: () => { S.confirm = null; if (picture()) { S.draft = draftFor(picture()); S.history = []; } go(); }' in KIT_UI_JS


# -- final review fix wave: No tail, Gone at home, a refused save ----------------------

@needs_node
def test_no_tail_on_a_finished_picture_changes_nothing():
    # the review's sequence: every dart on the picture has its tip and tail, none is active
    pic = _picture(3, [_pdart(1, 1, _pt(1, 1), _pt(5, 5)), _pdart(3, 3, _pt(9, 9), _pt(20, 20))])
    setup = f"const d0 = draftFor({json.dumps(pic)});"
    assert _call("nextActive(d0, null)", setup) == -1
    assert _call("noTailNotice(d0, -1)", setup) == "No dart here is waiting for its tail."
    # even when pointed at a finished dart, its tail is not replaced
    assert _call("setNoTail(d0, 1) === d0", setup) is True
    assert _call("noTailNotice(d0, 1)", setup) == "No dart here is waiting for its tail."


@needs_node
def test_no_tail_applies_only_to_a_dart_with_a_tip_and_no_tail():
    pic = _picture(1, [_pdart(1)])
    setup = f"let d = draftFor({json.dumps(pic)});"
    assert _call("noTailNotice(d, 0)", setup) == "Place the tip first."
    setup += "d = placePoint(d, 0, 5, 6, true);"
    assert _call("noTailNotice(d, 0)", setup) is None
    assert _call("noTailNotice(setNoTail(d, 0), 0)", setup) == "No dart here is waiting for its tail."


@needs_node
def test_gone_is_not_offered_on_a_darts_home_picture():
    view = {"darts": [{"dart_id": 1, "home": 1}, {"dart_id": 2, "home": 2}]}
    pic2 = _picture(2, [_pdart(1, 1, _pt(1, 1)), _pdart(2)])
    setup = f"const view = {json.dumps(view)}; const p = {json.dumps(pic2)};"
    assert _call("canGone(view, p, 1)", setup) is True
    assert _call("canGone(view, p, 2)", setup) is False


@needs_node
def test_a_refused_save_reloads_and_a_network_failure_retries():
    assert _call("saveFailure({status: 400, message: 'dart 2 is not in this picture'})")["reload"] is True
    msg = _call("saveFailure({status: 400, message: 'dart 2 is not in this picture'})")["message"]
    assert "dart 2 is not in this picture" in msg and "round changed" in msg
    assert _call("saveFailure({offline: true, message: 'cannot reach the server'})")["reload"] is False
    assert _call("saveFailure({status: 500, message: 'HTTP 500'})")["reload"] is False


def test_the_kit_uses_these_helpers():
    assert "noTailNotice(S.draft, i)" in KIT_UI_JS
    assert "canGone(S.view, p, e.dart_id)" in KIT_UI_JS
    assert "saveFailure(e)" in KIT_UI_JS


# -- an end for the host, and a refresh that keeps unsaved points ----------------------

def _carry(old_js, new_picture):
    return _call(f"carryDraft(old, draftFor({json.dumps(new_picture)}))", old_js)


@needs_node
def test_carry_keeps_unsaved_points_and_takes_saved_values_from_the_new_view():
    pic = _picture(3, [_pdart(1), _pdart(2), _pdart(3)])
    old = f"let old = placePoint(draftFor({json.dumps(pic)}), 0, 5, 6, true);"
    # dart 2 was removed, dart 3 was renamed, dart 4 landed, dart 1 has saved values elsewhere now
    new = _picture(3, [_pdart(1, name="Triple 20"), _pdart(3, 3, _pt(8, 8), _pt(9, 9), name="Bull"), _pdart(4)])
    d = _carry(old, new)
    assert [e["dart_id"] for e in d] == [1, 3, 4]
    assert d[0]["tip"] == _pt(5, 6) and d[0]["dirty"] is True and d[0]["state"] == "labelled"
    assert d[0]["name"] == "Triple 20"                                  # what the record says is new
    assert d[1]["tip"] == _pt(8, 8) and d[1]["dirty"] is False          # nothing unsaved: the new view's
    assert d[2]["tip"] is None and d[2]["dirty"] is False


@needs_node
def test_carry_drops_the_unsaved_points_of_a_dart_no_longer_in_the_picture():
    pic = _picture(3, [_pdart(1), _pdart(3)])
    old = f"let old = placePoint(draftFor({json.dumps(pic)}), 0, 5, 6, true);"
    d = _carry(old, _picture(3, [_pdart(3)]))
    assert [e["dart_id"] for e in d] == [3]
    assert _call("hasUnsaved(carryDraft(old, draftFor(" + json.dumps(_picture(3, [_pdart(3)])) + ")))", old) is False


@needs_node
def test_carry_keeps_a_moved_and_a_gone_mark():
    pic = _picture(3, [_pdart(1, 1, _pt(1, 1), _pt(2, 2)), _pdart(2, 2, _pt(3, 3), _pt(4, 4)), _pdart(3)])
    old = f"let old = markGone(markMoved(draftFor({json.dumps(pic)}), 0), 1);"
    d = _carry(old, pic)
    assert d[0]["moved"] is True and d[0]["tip"] is None and d[0]["inherited"] is False and d[0]["from"] is None
    assert d[1]["state"] == "gone" and d[1]["dirty"] is True
    assert d[2]["moved"] is False and d[2]["dirty"] is False


@needs_node
def test_the_words_of_the_main_button():
    def word(action, checking=False, last=False, next_round=False, label=None):
        return _call(f"enterWord({json.dumps(action)}, {json.dumps(checking)}, {json.dumps(last)}, "
                     f"{json.dumps(next_round)}, {json.dumps(label)})")

    # without a last label, as before
    assert word("save") == "Save and next"
    assert word("save", last=True) == "Save"
    assert word("save", last=True, next_round=True) == "Save, next round"
    assert word("save", checking=True, last=True) == "Mark checked"
    assert word("next") == "Next" and word("next", last=True) == "Done"
    assert word("next", last=True, next_round=True) == "Next"
    assert word("incomplete") == "Save"
    assert word("confirm-empty", last=True) == "Mark empty (2 presses)"
    # a last label names the button on the last picture only, saving or not
    for action in ["save", "next", "incomplete"]:
        assert word(action, last=True, label="Back to the board") == "Back to the board"
    assert word("save", checking=True, last=True, label="Back") == "Back"
    assert word("save", label="Back") == "Save and next" and word("next", label="Back") == "Next"
    assert word("confirm-empty", last=True, label="Back") == "Mark empty (2 presses)"


def test_the_handle_can_be_told_the_round_changed():
    assert "roundChanged: function ()" in KIT_UI_JS
    assert "carryDraft(" in KIT_UI_JS and "enterWord(" in KIT_UI_JS
    assert "opts.onDone" in KIT_UI_JS and "opts.lastLabel" in KIT_UI_JS


@needs_node
def test_a_refused_save_that_kept_points_says_so():
    msg = _call("saveFailure({status: 400, message: 'dart 2 is not in this picture'}, true)")["message"]
    assert "round changed" in msg and "kept" in msg and "dropped" not in msg


# -- another dart here ----------------------------------------------------------------

def _view(*darts):
    return {"darts": [{"dart_id": i, "position": n, "name": name} for i, n, name in darts]}


def _missed(view, pid):
    return _call(f"missedDart({json.dumps(view)}, {json.dumps(_picture(pid, []))})")


@needs_node
def test_another_dart_goes_before_the_pictures_own_dart():
    got = _missed(_view((7, 1, "Single 15"), (8, 2, "Single 1")), 8)
    assert got["why"] is None and got["before"] == 8
    assert got["text"] == "Another dart is up in this picture. It is added before dart 2 (Single 1)."
    assert got["note"] == "If an earlier picture of the round shows it too, add it there."


@needs_node
def test_another_dart_warns_when_the_round_has_a_later_one():
    got = _missed(_view((7, 1, "Single 15"), (8, 2, "Single 1")), 7)
    assert got["why"] is None and got["before"] == 7
    assert got["note"] == ("The round already has dart 2 (Single 1) after this one. "
                           "If that is the dart you see, do not add it: press Skip picture.")


@needs_node
def test_another_dart_is_refused_with_a_reason():
    full = _view((7, 1, "Single 15"), (8, 2, "Single 1"), (9, 3, "Miss"))
    assert _missed(full, 8)["why"] == ("This round already has three darts. If one of them is not a dart, "
                                       "remove it in History first.")
    assert _missed(_view((7, 1, "Single 15")), 5)["why"] == (
        "This picture belongs to a dart that was deleted. Add the missed dart on another picture, or in History.")


def test_the_kit_offers_another_dart():
    assert '{act: "missed", label: "Another dart here", key: null, edit: true}' in KIT_UI_JS
    assert "missedDart(S.view, p)" in KIT_UI_JS


# -- a hidden tip guessed long after the throw ------------------------------------------

@needs_node
def test_a_late_guess_is_told_that_it_will_not_count():
    pic = {**_picture(1, []), "guess_until": 1000.0}
    assert _call(f"lateNotice({json.dumps(pic)}, 1000)") == ""
    said = _call(f"lateNotice({json.dumps(pic)}, 1000.1)")
    assert "only be known while you are throwing" in said and "Skip picture" in said
    assert _call(f"lateNotice({json.dumps(_picture(1, []))}, 5)") == ""
    late = _picture(1, [{**_pdart(1, 1, _pt(1, 1, False)), "late": True}, _pdart(2)])
    assert _call(f"draftFor({json.dumps(late)}).map(e => e.late)") == [True, False]


def test_the_kit_shows_a_late_guess():
    assert "lateNotice(picture(), Date.now() / 1000)" in KIT_UI_JS
    assert 'if (e.late && !e.dirty) row.appendChild(el("div", "lk-dnote", LATE_GUESS));' in KIT_UI_JS
