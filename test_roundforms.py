"""The controls for a round's darts that History and the live page share (run in node)."""

import json
import shutil
import subprocess

import pytest

from dartscorer import live
from dartscorer.roundforms import FORMS_CSS, FORMS_JS, ROUND_JS
from dartscorer.webpage import PAGE

needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")

LAST_HINT = "thrown before a dart that was scored? choose its place instead"
PLACE_HINT = "it will be labelled on the picture of the dart after it"


def run_node(script):
    out = subprocess.run([shutil.which("node"), "-e", script],
                         capture_output=True, text=True, timeout=30)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_history_page_holds_the_shared_part_once():
    for part in (ROUND_JS, FORMS_JS, FORMS_CSS):
        assert PAGE.count(part) == 1


@needs_node
def test_short_segment_matches_the_overlay():
    every = [r + str(n) for r in "SDT" for n in range(1, 21)] + ["S_BULL", "D_BULL", "MISS"]
    got = run_node(ROUND_JS + f"\nconsole.log(JSON.stringify({json.dumps(every)}.map(shortSegment)));")
    assert got == [live.short_label(s) for s in every]


@needs_node
def test_add_plan():
    base = {"picture": True, "last": True, "live": 1, "shown": "1.2", "failed": False,
            "tick": True, "sending": False}
    cases = [{}, {"live": 0}, {"tick": False}, {"last": False}, {"picture": False, "shown": None},
             {"shown": None}, {"shown": None, "tick": False}, {"shown": None, "failed": True},
             {"sending": True}]
    plans = run_node(ROUND_JS + "\nconsole.log(JSON.stringify("
                     + json.dumps([base | c for c in cases]) + ".map(addPlan)));")
    got = [(p["send"], p["allowed"], p["status"], p["hint"]) for p in plans]
    loading = "loading the picture\u2026"
    assert got == [
        ("1.2", True, None, LAST_HINT),
        ("1.2", True, None, None),
        (None, True, None, LAST_HINT),
        (None, True, None, PLACE_HINT),
        (None, True, None, None),
        (None, False, loading, LAST_HINT),
        (None, True, loading, LAST_HINT),
        (None, True, "the picture could not be loaded: the dart is added without it", LAST_HINT),
        ("1.2", False, None, LAST_HINT),
    ]


@needs_node
def test_a_dart_with_a_note_needs_review():
    click = {"segment": "S12", "name": "Single 12"}
    rounds = [{"darts": [{"needs_review": True}, {"needs_review": False, "click": click}]},
              {"darts": [{"needs_review": False}, {"needs_review": True, "click": click}]}]
    got = run_node(ROUND_JS + "\nconst r = " + json.dumps(rounds)
                   + ";\nconsole.log(JSON.stringify([reviewCount(r), r[0].darts.map(toReview),"
                     " r[1].darts.map(toReview)]));")
    assert got == [3, [True, True], [False, True]]


# -- the forms, on a page made of plain objects ------------------------------

HARNESS = r"""
const images = [], log = [], waiting = [];
let ok = true;
function node(tag, cls, text) {
  return {
    tag, className: cls || "", textContent: text === undefined || text === null ? "" : String(text),
    dataset: {}, children: [], on: {}, value: "",
    appendChild(c) {
      if (this.tag === "select" && (!this.children.length || c.selected)) this.value = c.value;
      this.children.push(c); return c;
    },
    append(...c) { for (const x of c) this.appendChild(x); },
    addEventListener(t, f) { this.on[t] = f; },
    blur() { log.push("blur"); },
  };
}
globalThis.document = { activeElement: null };
globalThis.Image = class { set src(v) { this.url = v; images.push(this); } };
const host = {
  el: node,
  post(key, path, body, done) {
    log.push(["post", key, path, body]);
    return new Promise(resolve => waiting.push(() => { if (ok && done) done(); resolve(ok); }));
  },
  render() { log.push("render"); },
  refresh() { log.push("refresh"); return Promise.resolve(); },
  renderSoon() { log.push("renderSoon"); },
  closeFix(d) { log.push(["closeFix", d.id]); },
  closeAdd(r) { log.push(["closeAdd", r.id]); },
  focus(k) { log.push(["focus", k]); },
};
async function answer(good) {
  ok = good;
  waiting.splice(0).forEach(f => f());
  await new Promise(r => setTimeout(r, 0));
}
function all(n) { return [n, ...(n.children || []).filter(c => typeof c === "object").flatMap(all)]; }
const button = (n, text) => all(n).find(c => c.tag === "button" && c.textContent === text);
const buttons = n => all(n).filter(c => c.tag === "button").map(c => c.textContent);
const input = n => all(n).find(c => c.tag === "input" && c.type === "text");
const select = n => all(n).find(c => c.tag === "select");
const posts = () => log.filter(e => e[0] === "post").map(e => e.slice(1));
const press = (n, k) => n.on.keydown({ key: k, preventDefault() {} });
const type = (n, t) => { n.value = t; n.on.input(); };
const forms = RoundForms(host);
"""


def forms_run(body):
    return run_node(ROUND_JS + FORMS_JS + HARNESS
                    + "\n(async () => {\n" + body + "\n})();")


@needs_node
def test_fix_controls_send_once_while_in_flight():
    got = forms_run(r"""
  const dart = { id: 7 }, other = { id: 8 };
  const form = { text: "" };
  const box = forms.fix(dart, form), second = forms.fix(other, { text: "" });
  type(input(box), " t20 ");
  press(input(box), "Enter"); press(input(box), "Enter");
  button(box, "correct").on.click(); button(box, "right").on.click(); button(box, "not a dart").on.click();
  button(second, "right").on.click();          // another dart is not held up
  const first = posts().slice();
  await answer(true);
  button(box, "not a dart").on.click();        // free again
  console.log(JSON.stringify({ first, later: posts().slice(first.length), form, key: input(box).dataset.fk,
    fk: forms.fixKey(dart), buttons: buttons(box), closed: log.filter(e => e[0] === "closeFix") }));
""")
    assert got["first"] == [["d7", "/api/darts/7/correct", {"segment": "t20"}],
                            ["d8", "/api/darts/8/confirm", {}]]
    assert got["later"] == [["d7", "/api/darts/7/delete", {}]]
    assert got["form"] == {"text": " t20 "}
    assert got["key"] == got["fk"] == "edit-7"
    assert got["buttons"] == ["correct", "right", "not a dart"]
    assert got["closed"] == [["closeFix", 7], ["closeFix", 8]]


@needs_node
def test_fix_offers_the_clicked_segment_and_escape_closes():
    got = forms_run(r"""
  const dart = { id: 1, click: { segment: "S_BULL", name: "Single Bull" } };
  const box = forms.fix(dart, { text: "" });
  const without = buttons(forms.fix(dart, { text: "" }, { use: false }));
  button(box, "use 25").on.click();
  await answer(false);                          // refused: nothing closes
  const closedOnFailure = log.filter(e => e[0] === "closeFix");
  document.activeElement = input(box);
  press(input(box), "Escape");
  console.log(JSON.stringify({ buttons: buttons(box), without, posts: posts(), closedOnFailure,
    after: log.slice(1) }));
""")
    assert got["buttons"] == ["correct", "right", "not a dart", "use 25"]
    assert got["without"] == ["correct", "right", "not a dart"]
    assert got["posts"] == [["d1", "/api/darts/1/correct", {"segment": "S_BULL"}]]
    assert got["closedOnFailure"] == []
    assert got["after"] == [["closeFix", 1], ["focus", None], "render", "blur"]


@needs_node
def test_restore_is_a_button_that_does_not_click_its_row():
    got = forms_run(r"""
  let stopped = 0;
  const b = forms.restore({ id: 3 });
  b.on.click({ stopPropagation() { stopped++; } });
  b.on.click({ stopPropagation() { stopped++; } });
  console.log(JSON.stringify({ text: b.textContent, stopped, posts: posts() }));
""")
    assert got == {"text": "restore", "stopped": 2, "posts": [["d3", "/api/darts/3/restore", {}]]}


@needs_node
def test_two_add_forms_keep_their_own_pictures_and_sends():
    got = forms_run(r"""
  const a = { id: 1, picture: "s1", darts: [{ status: "added" }, { status: "deleted" }] };
  const b = { id: 2, picture: "s2", darts: [] };
  const fa = forms.openAdd(a), fb = forms.openAdd(b);
  forms.add(a, fa); forms.add(b, fb);
  images[0].onload(); images[1].onload();
  const boxA = forms.add(a, fa), boxB = forms.add(b, fb);      // a redraw: nothing is fetched again
  type(input(boxA), "t5"); type(input(boxB), "d16");
  press(input(boxA), "Enter"); press(input(boxA), "Enter"); button(boxA, "add").on.click();
  button(boxB, "add").on.click();
  const sent = posts().slice();
  await answer(true);
  console.log(JSON.stringify({ urls: images.map(i => i.url), sent, form: fa,
    places: all(select(boxA)).slice(1).map(o => o.value), buttons: buttons(boxA),
    same: all(forms.add(a, fa)).includes(images[0]), key: forms.addKey(a),
    closed: log.filter(e => e[0] === "closeAdd"), refreshed: log.includes("refresh") }));
""")
    assert got["urls"] == ["/api/rounds/1/picture?v=s1", "/api/rounds/2/picture?v=s2"]
    assert got["sent"] == [
        ["r1", "/api/rounds/1/darts", {"segment": "t5", "picture": "s1"}],
        ["r2", "/api/rounds/2/darts", {"segment": "d16", "picture": "s2"}]]
    assert got["form"] == {"text": "t5", "pos": "last", "tick": True}
    assert got["places"] == ["last", "1", "2"]
    assert got["buttons"] == ["add", "cancel"]
    assert got["same"] is True
    assert got["key"] == "add-1"
    assert got["closed"] == [["closeAdd", 1], ["closeAdd", 2]]
    assert got["refreshed"] is False


@needs_node
def test_add_form_place_tick_refusal_and_a_failed_picture():
    got = forms_run(r"""
  const round = { id: 4, picture: "s1", darts: [{ status: "unreviewed" }] };
  const form = forms.openAdd(round);
  let box = forms.add(round, form);
  type(input(box), "s5");
  press(input(box), "Enter");                       // still loading, ticked: not sent
  const early = posts().length;
  select(box).value = "1";
  select(box).on.change();
  const changed = log.slice(-4);
  box = forms.add(round, form);
  press(input(box), "Enter");                       // another place: no picture, no wait
  const second = posts().slice(-1)[0];
  await answer(false);
  const refreshedWithout = log.includes("refresh");
  form.pos = "last";
  images[0].onload();
  box = forms.add(round, form);
  press(input(box), "Enter");
  await answer(false);                              // refused with a picture: read again
  const refreshed = log.includes("refresh");
  round.picture = "s2";
  forms.add(round, form);
  images[1].onerror();
  forms.openAdd(round);
  forms.add(round, form);                           // opened again: the failed one is tried again
  console.log(JSON.stringify({ early, changed, form, second, refreshedWithout, refreshed,
    urls: images.map(i => i.url) }));
""")
    assert got["early"] == 0
    assert got["changed"][-3:] == ["blur", ["focus", "add-4"], "render"]
    assert got["second"] == ["r4", "/api/rounds/4/darts", {"segment": "s5", "position": 1}]
    assert got["refreshedWithout"] is False and got["refreshed"] is True
    assert got["form"]["pos"] == "last"
    assert got["urls"] == ["/api/rounds/4/picture?v=s1"] + ["/api/rounds/4/picture?v=s2"] * 2


@needs_node
def test_a_post_that_throws_leaves_no_lock_behind():
    script = ROUND_JS + FORMS_JS + """
let calls = 0;
const forms = RoundForms({el: () => null, closeFix: () => {},
  post: () => { calls += 1; if (calls === 1) throw new Error("at once"); return Promise.resolve(true); }});
try { forms.right({id: 1}); } catch (e) { /* the host's mistake */ }
forms.right({id: 1}).then(worked => console.log(JSON.stringify([calls, worked])));
"""
    assert run_node(script) == [2, True]
