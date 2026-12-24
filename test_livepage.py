"""The live page: what it shows (its pure script, run in node) and what it is made of."""

import json
import shutil
import subprocess

import pytest

from dartscorer import live
from dartscorer.labelkit import KIT_CSS, KIT_SCRIPT
from dartscorer.livepage import LIVE_JS, LIVE_PAGE
from dartscorer.roundforms import FORMS_JS, ROUND_JS

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")


def run_node(script):
    out = subprocess.run([shutil.which("node"), "-e", script],
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def call(expression):
    return run_node(ROUND_JS + LIVE_JS + f"\nconsole.log(JSON.stringify({expression}));")


def dart(i, segment="S20", status="unreviewed", **more):
    return {"id": i, "segment": segment, "status": status, "needs_review": False, **more}


def round_(rid, number, *darts, label=None):
    r = {"id": rid, "number": number, "darts": list(darts)}
    if label:
        r["label"] = {"round": label, "labelled": 0, "of": len(darts)}
    return r


def session(*rounds):
    """Newest first, as the server sends them."""
    return {"id": 7, "rounds": list(rounds)}


def hub_state(*darts, sid=7):
    return {"session_id": sid, "round": {"darts": list(darts)}, "ended": None}


def view(sess, state, opened=()):
    got = call(f"liveRounds({json.dumps(sess)}, {json.dumps(state)}, {json.dumps(list(opened))})")
    return {"top": got["top"] and got["top"]["number"], "earlier": [r["number"] for r in got["earlier"]],
            "pulled": got["pulled"], "waiting": got["waiting"]}


@needs_node
def test_no_session_waits():
    assert view(None, None) == {"top": None, "earlier": [], "pulled": False, "waiting": True}
    assert view(session(), hub_state()) == {"top": None, "earlier": [], "pulled": False, "waiting": True}


@needs_node
def test_the_top_round_is_the_newest_with_a_dart():
    s = session(round_(3, 3, dart(9)), round_(2, 2, dart(5)), round_(1, 1, dart(1)))
    assert view(s, hub_state({"id": 9})) == {"top": 3, "earlier": [2, 1], "pulled": False, "waiting": False}


@needs_node
def test_pulled_when_the_scorer_has_no_dart_any_more():
    s = session(round_(2, 2, dart(5)))
    assert view(s, hub_state())["pulled"] is True
    assert view(s, hub_state({"id": 5}))["pulled"] is False
    assert view(s, None)["pulled"] is False                    # no scorer
    assert view(s, hub_state(sid=8))["pulled"] is False        # another session's state


@needs_node
def test_an_emptied_round_stays_on_top_and_is_not_an_earlier_round():
    emptied = round_(2, 2, dart(5, status="deleted"))
    assert view(session(emptied, round_(1, 1, dart(1))), hub_state()) == {
        "top": 2, "earlier": [1], "pulled": False, "waiting": False}
    later = session(round_(3, 3, dart(9)), emptied, round_(1, 1, dart(1)))
    assert view(later, hub_state({"id": 9}))["earlier"] == [1]


@needs_node
def test_an_open_form_keeps_its_round_in_the_list():
    s = session(round_(3, 3, dart(9)), round_(2, 2, dart(5, status="deleted")), round_(1, 1, dart(1)))
    assert view(s, None, opened=[2])["earlier"] == [2, 1]


@needs_node
def test_a_four_dart_round_is_the_top_like_any_other():
    s = session(round_(1, 1, dart(1), dart(2), dart(3), dart(4)))
    assert call(f"liveRounds({json.dumps(s)}, null, []).top.darts.length") == 4


def row(d):
    return call(f"rowView({json.dumps(d)})")


@needs_node
def test_row_words_and_tones():
    assert row(dart(1, "S20")) == {"name": "20", "tone": "plain", "word": ""}
    assert row(dart(1, "S_BULL", label="labelled")) == {"name": "25", "tone": "plain", "word": "labelled"}
    assert row(dart(1, "D16", needs_review=True)) == {"name": "D16", "tone": "unsure", "word": "unsure"}
    for status in ("confirmed", "corrected", "added"):
        assert row(dart(1, "T20", status)) == {"name": "T20", "tone": "ok", "word": "\u2713"}
    assert row(dart(1, "D_BULL", "confirmed", label="labelled")) == {
        "name": "BULL", "tone": "ok", "word": "\u2713 labelled"}
    assert row(dart(1, "MISS", label="tip")) == {"name": "MISS", "tone": "plain", "word": ""}


@needs_node
def test_a_label_that_disagrees_says_so():
    d = dart(1, "S1", "confirmed", click={"segment": "S5", "name": "Single 5"})
    assert row(d) == {"name": "1", "tone": "differs", "word": "label says 5"}


@needs_node
def test_an_unsure_dart_that_disagrees_keeps_the_amber_number():
    d = dart(1, "S1", needs_review=True, click={"segment": "S5", "name": "Single 5"})
    assert row(d) == {"name": "1", "tone": "unsure", "word": "label says 5"}


@needs_node
def test_row_names_are_the_overlays():
    every = [r + str(n) for r in "SDT" for n in range(1, 21)] + ["S_BULL", "D_BULL", "MISS"]
    got = call(f"{json.dumps(every)}.map(s => rowView({{segment: s, status: 'unreviewed'}}).name)")
    assert got == [live.short_label(s) for s in every]


@needs_node
def test_left_to_label():
    rounds = [round_(i, i, dart(i), label=s) for i, s in
              enumerate(("labelled", "none", "unlabelled", "partial"), start=1)]
    assert call(f"leftToLabel({json.dumps(rounds)})") == 2
    assert call(f"leftToLabel({json.dumps([round_(9, 9, dart(9))])})") == 0    # status unknown
    assert call("leftToLabel([])") == 0


@needs_node
def test_all_labelled_only_when_every_status_is_known():
    def words(*statuses):
        rounds = [round_(i, i, dart(i), label=s) for i, s in enumerate(statuses, start=1)]
        return call(f"leftWords({json.dumps(rounds)})")

    assert words("labelled", "none") == "all labelled"
    assert words("labelled", "partial", None) == "1 to label"
    assert words("labelled", None) == ""
    assert words() == ""


@needs_node
def test_session_step():
    cases = [(None, None, False), (None, 3, False), (3, 3, True), (3, 4, False), (3, 4, True), (3, None, False)]
    got = call(f"{json.dumps(cases)}.map(c => sessionStep(c[0], c[1], c[2]))")
    assert got == ["stay", "move", "stay", "move", "tell", "stay"]


@needs_node
def test_the_label_buttons_words():
    def button(status):
        label = None if status is None else {"round": status, "labelled": 0, "of": 1}
        return call(f"labelButtonView({json.dumps(label)})")

    for status in ("unlabelled", "partial"):
        assert button(status) == {"words": "Label this round", "left": True}
    assert button("labelled") == {"words": "Label again", "left": False}
    for status in ("none", None):
        assert button(status) == {"words": "Label this round", "left": False}


@needs_node
def test_an_enter_soon_after_one_in_a_side_field_is_swallowed():
    cases = [(100, False), (499, False), (500, False), (100, True), (None, False)]
    got = call(f"{json.dumps(cases)}.map(c => swallowsEnter(c[0] === null ? Infinity : c[0], c[1]))")
    assert got == [True, True, False, False, False]


@needs_node
def test_a_rounds_dart_mark_changes_with_its_darts():
    def mark(*darts):
        return call(f"dartsMark({json.dumps(round_(1, 1, *darts))})")

    assert mark(dart(1), dart(2)) == mark(dart(1, "T5"), dart(2))
    assert mark(dart(1), dart(2)) != mark(dart(1), dart(2, status="deleted"))
    assert mark(dart(1)) != mark(dart(1), dart(2))


def test_the_page_labels_in_the_boards_place():
    assert "LabelKit.mount(" in LIVE_PAGE
    assert 'lastLabel: "Save, back to the live board"' in LIVE_PAGE
    assert "onDone: closeKit" in LIVE_PAGE and "onClose: closeKit" in LIVE_PAGE
    assert ".roundChanged()" in LIVE_PAGE and ".leave(" in LIVE_PAGE
    assert "board.inert = true" in LIVE_PAGE and "board.inert = false" in LIVE_PAGE


def test_the_page_guards_unsaved_work():
    assert '"beforeunload"' in LIVE_PAGE and "location.reload()" in LIVE_PAGE
    assert "the scorer started a new session" in LIVE_PAGE and '"go to it"' in LIVE_PAGE


def test_the_page_is_self_contained_and_has_one_board():
    assert LIVE_PAGE.startswith("<!doctype html>")
    assert LIVE_PAGE.count("<iframe") == 1 and 'src="/overlay"' in LIVE_PAGE
    stripped = LIVE_PAGE.replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in stripped and "https://" not in stripped
    assert "setInterval" not in LIVE_PAGE
    assert "@@" not in LIVE_PAGE
    for part in (ROUND_JS, FORMS_JS, LIVE_JS, KIT_SCRIPT, KIT_CSS):
        assert LIVE_PAGE.count(part) == 1


def test_the_page_trusts_only_its_own_frame():
    assert "ev.origin !== location.origin" in LIVE_PAGE
    assert "ev.source !== board.contentWindow" in LIVE_PAGE
    assert '"dartscorer-board"' in LIVE_PAGE


def test_the_tabs():
    at = [LIVE_PAGE.index(t) for t in (">Live<", ">History<", ">Stats<", ">Label<")]
    assert at == sorted(at)


@needs_node
def test_the_whole_script_parses(tmp_path):
    scripts = [s.split("</script>")[0] for s in LIVE_PAGE.split("<script>")[1:]]
    assert len(scripts) == 2
    for i, text in enumerate(scripts):
        path = tmp_path / f"{i}.js"
        path.write_text(text)
        out = subprocess.run([shutil.which("node"), "--check", str(path)],
                             capture_output=True, text=True, timeout=30)
        assert out.returncode == 0, out.stderr
