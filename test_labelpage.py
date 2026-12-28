"""The label page: its text, and its page script (run in node)."""

import json
import re
import shutil
import subprocess

import pytest

from dartscorer.labelkit import KIT_CSS, KIT_JS, KIT_SCRIPT
from dartscorer.labelpage import LABEL_PAGE, LABEL_PAGE_JS, LABEL_SCRIPT

NODE = shutil.which("node")
needs_node = pytest.mark.skipif(NODE is None, reason="node not installed")


def test_page_is_self_contained():
    assert LABEL_SCRIPT in LABEL_PAGE
    assert "<title>Label</title>" in LABEL_PAGE
    stripped = LABEL_PAGE.replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in stripped and "https://" not in stripped and "@import" not in stripped
    assert "setInterval" not in LABEL_PAGE


def test_page_names_the_click_convention():
    assert "where the steel point enters the board" in LABEL_PAGE


def test_page_holds_the_kit_once_and_nothing_of_the_old_editor():
    assert LABEL_PAGE.count(KIT_SCRIPT) == 1 and LABEL_PAGE.count(KIT_CSS) == 1
    for gone in ("startTips", "needsSave", "rowNotes", "nearestTip", "flagWords", "/api/label/frames",
                 "/api/label/rounds/", 'id="marks"', 'id="lens"'):
        assert gone not in LABEL_PAGE, gone
    assert "LabelKit.mount" in LABEL_PAGE


def test_page_offers_the_unlabelled_filter_and_a_to_do_button():
    assert '["unlabelled", "Unlabelled"]' in LABEL_PAGE
    assert '"To do"' in LABEL_PAGE and "to do only" not in LABEL_PAGE


def test_page_takes_no_key_of_its_own():
    # the kit owns every key; the page adds no listener, and nothing for a letter key
    assert "keydown" not in LABEL_PAGE_JS and "keyup" not in LABEL_PAGE_JS and "keypress" not in LABEL_PAGE_JS


def test_page_hands_round_changes_to_the_queue_and_leaves_close_out():
    mount = LABEL_PAGE_JS[LABEL_PAGE_JS.index("LabelKit.mount"):]
    mount = mount[:mount.index("});")]
    assert "onNextRound" in mount and "onPrevRound" in mount and "onSaved" in mount
    assert "onClose" not in mount


def test_page_does_not_use_the_legacy_queue_keys():
    for legacy in (".frames", ".done", "counts.excluded", "counts.frames"):
        assert legacy not in LABEL_PAGE_JS, legacy


@needs_node
def test_script_parses(tmp_path):
    f = tmp_path / "label.js"
    f.write_text(LABEL_SCRIPT)
    assert subprocess.run([NODE, "--check", str(f)], capture_output=True).returncode == 0


@needs_node
def test_page_script_names_do_not_collide_with_the_kit(tmp_path):
    # a top-level name declared twice would stop the whole page
    def names(src):
        return set(re.findall(r"^(?:function|const|let|var)\s+(\w+)", src, re.M))

    assert names(LABEL_PAGE_JS) & names(KIT_SCRIPT) == set()


@needs_node
def test_every_kit_key_has_a_button_on_the_page():
    # the page's keys are the kit's: each action has a button the kit draws
    out = subprocess.run([NODE, "-e", KIT_JS + "\nconsole.log(JSON.stringify(Object.values(KEY_ACTIONS)))"],
                         capture_output=True, text=True, timeout=30)
    actions = set(json.loads(out.stdout))
    assert actions
    for action in actions:
        assert f'act: "{action}"' in KIT_SCRIPT, action


def test_open_in_history_and_navigation_guards():
    assert '"Open in History"' in LABEL_PAGE_JS and "navigate(openInHistory)" in LABEL_PAGE_JS
    assert '"/?session=" + r.session_id + "&round=" + r.number' in LABEL_PAGE_JS
    assert "if (S.loading) return;" in LABEL_PAGE_JS            # nothing while a queue load is in flight
    assert "navigate(S.offline)" in LABEL_PAGE_JS               # retry asks about unsaved points too
    assert "canNextRound" in LABEL_PAGE_JS and "canPrevRound" in LABEL_PAGE_JS


# -- the list of rounds worth a look --------------------------------------------

# enough of a document for the page to draw its bar and queue; the kit is not mounted
_DOM = r"""
function node(tag) {
  const n = {tag, className: "", text: "", id: "", value: "", style: {}, children: [], on: {},
    appendChild(c) { this.children.push(c); return c; },
    replaceChildren(...c) { this.children = c; },
    setAttribute() {}, blur() {}, scrollIntoView() {}, querySelector() { return null; },
    addEventListener(name, fn) { this.on[name] = fn; },
    get textContent() { return this.text + this.children.map(c => c.textContent).join(""); },
    set textContent(t) { this.text = String(t); this.children = []; }};
  return n;
}
const statics = {bar: node("div"), queue: node("nav"), empty: node("div"), kitbox: node("div")};
function find(n, id) {
  if (n.id === id) return n;
  for (const c of n.children) { const got = find(c, id); if (got) return got; }
  return null;
}
globalThis.document = {createElement: node,
  getElementById: id => statics[id] || Object.values(statics).map(n => find(n, id)).find(Boolean) || null};
globalThis.window = {addEventListener() {}};
const asked = [], mounted = [];
globalThis.fetch = async path => {
  asked.push(path);
  const data = path === "/api/sessions" ? {sessions: []} : ANSWER;
  return {ok: true, status: 200, json: async () => data};
};
"""

_REPORT = r"""
setTimeout(() => {
  const chips = statics.bar.children.find(c => c.className === "chips").children;
  console.log(JSON.stringify({asked, mounted,
    chips: chips.map(c => c.textContent), on: chips.filter(c => c.className === "on").map(c => c.textContent),
    rows: statics.queue.children.map(r => r.tag === "button" ? r.children.map(c => c.textContent) : r.textContent)}));
}, 20);
"""


def _run_page(tmp_path, search, rounds=(), needs_you=0, more=None, covered=0, then=""):
    answer = {"filter": "x", "rounds": list(rounds),
              "counts": {"rounds": len(rounds), "darts": 0, "labelled": 0, "needs_you": needs_you,
                         "covered": covered}}
    if more is not None:
        answer["more"] = more
    f = tmp_path / "page.js"
    f.write_text("const ANSWER = " + json.dumps(answer) + ";\n"
                 + "globalThis.location = " + json.dumps({"search": search}) + ";\n"
                 + _DOM + KIT_SCRIPT
                 + "\nLabelKit.mount = (box, o) => { mounted.push(o.roundId); "
                   "return {destroy() {}, leave: go => go(), hasUnsaved: () => false}; };\n"
                 + LABEL_PAGE_JS + "\nsetTimeout(() => {" + then + "}, 10);\n" + _REPORT)
    out = subprocess.run([NODE, str(f)], capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


@needs_node
@pytest.mark.parametrize("search, name, chip", [
    ("?filter=needs_you", "needs_you", "Worth a look"),
    ("?session=3&filter=wrong&x=1", "wrong", "Model was wrong"),
    ("?filter=nope", "all", "Everything"),
    ("?filter=constructor", "all", "Everything"),
    ("", "all", "Everything"),
])
def test_page_reads_the_filter_from_the_address(tmp_path, search, name, chip):
    got = _run_page(tmp_path, search)
    assert got["asked"][-1] == f"/api/label/rounds?filter={name}&session=all"
    assert got["on"] == [chip]


def _row(number, status="unlabelled", **more):
    return {"id": number, "session_id": 1, "number": number, "pictures": 3, "labelled": 0,
            "of": 3, "status": status, **more}


@needs_node
def test_page_lists_why_each_round_is_worth_a_look(tmp_path):
    rows = [_row(13, reason="record"), _row(18, reason="hidden"),
            _row(20, status="labelled", reason="hidden")]
    got = _run_page(tmp_path, "?filter=needs_you", rows, needs_you=9, more=41)
    assert got["chips"][-1] == "Worth a look 9"
    assert got["rows"] == [
        ["round 13", "the record does not match the picture", "0 / 3"],
        ["round 18", "a hidden tip", "0 / 3"],
        ["round 20", "labelled", "0 / 3"],
        "and 41 more"]
    assert got["mounted"] == [13]


@needs_node
def test_page_says_what_each_covered_dart_needs(tmp_path):
    def left(i, position, label, check):
        return {"id": i, "position": position, "label": label, "check": check}
    rows = [_row(33, covered=[left(1, 3, True, True)]),
            _row(29, covered=[left(2, 2, False, True), left(3, 3, True, False)])]
    got = _run_page(tmp_path, "?filter=covered", rows, covered=35)
    assert got["on"] == ["Covered tips 35"]
    assert got["rows"] == [
        ["round 33", "dart 3: label it, check the score", "0 / 3"],
        ["round 29", "dart 2: check the score; dart 3: label it", "0 / 3"]]


@needs_node
def test_a_saved_label_leaves_only_the_score_to_check(tmp_path):
    rows = [_row(33, covered=[{"id": 1, "position": 3, "label": True, "check": True}])]
    after = """
onSaved({id: 33, status: {round: "partial", labelled: 1, of: 3, darts: {1: "labelled"}}});
"""
    got = _run_page(tmp_path, "?filter=covered", rows, covered=1, then=after)
    assert got["rows"] == [["round 33", "dart 3: check the score", "1 / 3"]]


@needs_node
def test_page_shows_no_count_and_no_more_when_there_is_neither(tmp_path):
    got = _run_page(tmp_path, "?filter=needs_you", [_row(1, reason="hidden")], more=0)
    assert got["chips"][-1] == "Worth a look" and len(got["rows"]) == 1
    got = _run_page(tmp_path, "", [_row(1)])
    assert got["rows"] == [["round 1", "not labelled", "0 / 3"]]
