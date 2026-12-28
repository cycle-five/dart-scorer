"""Tests for `uv run autolabel` (autolabelcli.py), with a fake Claude and fake proposals."""

import base64
import fcntl
import json
import os
import socket
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import PIL.Image  # noqa: E402
import pytest  # noqa: E402

from dartscorer import autocheck, autolabelcli as cli, autolabels, autolabeltest, config  # noqa: E402
from dartscorer import dartlabels, record  # noqa: E402

WIDTH, HEIGHT = 200, 160
TIPS = [(40, 40), (90, 60), (140, 80)]
# a drawn "tip": its colour is what the fake Claude says about the spot
RED, BLUE, GREEN = (0, 0, 255), (255, 0, 0), (0, 255, 0)


@pytest.fixture(autouse=True)
def _never_the_real_thing(tmp_path_factory, monkeypatch):
    """No test may reach Claude, the real record or the real weights."""
    def no_client():
        raise AssertionError("a test made a real Claude client")

    monkeypatch.setattr(autocheck, "ClaudeClient", no_client)
    nowhere = tmp_path_factory.mktemp("nowhere")
    monkeypatch.setattr(config, "RECORD_DB_PATH", nowhere / "record.db")
    monkeypatch.setattr(config, "TIP_WEIGHTS_PATH", nowhere / "best.pt")


def _decode(block):
    data = np.frombuffer(base64.standard_b64decode(block["source"]["data"]), np.uint8)
    return cv2.imdecode(data, cv2.IMREAD_COLOR)


def _blob(image, colour):
    """The centre of the blob of `colour` nearest the middle of `image`, or None."""
    b, g, r = (image[..., i].astype(int) for i in range(3))
    channel = {RED: (r, g, b), BLUE: (b, g, r), GREEN: (g, r, b)}[colour]
    mask = ((channel[0] > 150) & (channel[1] < 110) & (channel[2] < 110)).astype(np.uint8)
    n, _, stats, centres = cv2.connectedComponentsWithStats(mask)
    middle = np.array([image.shape[1] / 2, image.shape[0] / 2])
    found = [centres[i] for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] > 20]
    return min(found, key=lambda c: np.linalg.norm(c - middle), default=None)


class FakeClient:
    """Answers from the pictures it is sent: the colour of the dot in the enlargement."""

    def __init__(self):
        self.calls = []  # "tip" or "count"
        self.count_says = lambda image: (True, True)  # every dart marked, every ring has one
        self.fail = None  # fail(kind, number) may raise
        self._lock = threading.Lock()

    def ask(self, model, max_tokens, schema, content):
        kind = "count" if "every_dart_marked" in schema["properties"] else "tip"
        with self._lock:
            self.calls.append(kind)
            number = self.calls.count(kind)
        if self.fail:
            self.fail(kind, number)
        images = [_decode(c) for c in content if c["type"] == "image"]
        if kind == "count":
            marked, rings = self.count_says(images[0])
            answer = {"darts": "some", "every_dart_marked": marked,
                      "every_ring_has_a_dart": rings, "unmarked_x": 0, "unmarked_y": 0}
        else:
            answer = {"what_is_there": "?", "is_dart_tip": False, "tip_visible": False,
                      "x": 0, "y": 0}
            close = images[1]
            found = {c: _blob(close, c) for c in (RED, BLUE, GREEN)}
            found = {c: p for c, p in found.items() if p is not None}
            if found:
                middle = np.array([280, 280])
                colour = min(found, key=lambda c: np.linalg.norm(found[c] - middle))
                x, y = (int(round(float(v))) for v in found[colour])
                if colour != GREEN:
                    answer.update(is_dart_tip=True, tip_visible=colour == RED, x=x, y=y)
        return autocheck.Reply(json.dumps(answer), "end_turn", 1000, 100)


def _unpictured(rec, rid):
    """A recorded dart that no picture shows."""
    rec.add_scored_dart(rid, segment="S20", tip=(5, 5), yolo_confidence=0.9,
                        geo_confidence=1.0, geo_agrees=True, frame_path=None)


class Run:
    """A record in `tmp_path` with drawn pictures, and `main` on it."""

    def __init__(self, tmp_path):
        self.dir = tmp_path
        self.db = tmp_path / "dartscorer.db"
        self.weights = tmp_path / "tip.pt"
        self.weights.write_bytes(b"weights")
        self.client = FakeClient()
        self.proposals = {}  # picture file name -> [(x, y, conf)]
        self.proposed = []  # the names each call of `propose` was given
        self.text = []
        self.rec = record.Record(self.db)
        self.session = self.rec.start_session("w.pt", "tip")
        self.frames = tmp_path / "frames" / str(self.session)
        self.frames.mkdir(parents=True)
        self.rec._db.close()

    def round(self, tips=TIPS, colours=None, full=True):
        """One round; picture i shows darts 0..i. Returns the dart ids.

        `full` makes up the record's three with darts no picture shows, recorded
        ones thrown after the others."""
        rec = record.Record(self.db)
        rid = rec.start_round(self.session)
        ids = []
        colours = colours or [RED] * len(tips)
        for i, tip in enumerate(tips):
            name = f"r{rid}_d{i}.png"
            self.draw(name, list(zip(tips[:i + 1], colours)))
            self.proposals[name] = [(*t, 0.9) for t in tips[:i + 1]]
            ids.append(rec.add_scored_dart(
                rid, segment="S20", tip=tip, yolo_confidence=0.9, geo_confidence=1.0,
                geo_agrees=True, frame_path=f"frames/{self.session}/{name}")["id"])
        for _ in range(len(tips), 3 if full else 0):
            _unpictured(rec, rid)
        rec._db.close()
        return ids

    def draw(self, name, dots, over=()):
        """A grey picture with a dot on each tip, and a yellow square over each `over`."""
        image = np.full((HEIGHT, WIDTH, 3), 90, np.uint8)
        for (x, y), colour in dots:
            image[y - 2:y + 3, x - 2:x + 3] = colour
        for x, y in over:
            image[y - 10:y + 11, x - 10:x + 11] = (0, 255, 255)
        assert cv2.imwrite(str(self.frames / name), image)

    def names(self, round_id=1):
        return [f"r{round_id}_d{i}.png" for i in range(3)]

    def propose(self, paths, weights):
        self.proposed.append([p.name for p in paths])
        return [[list(self.proposals.get(p.name, []))] for p in paths]

    def __call__(self, *argv, ask=lambda _: "y", client=None, scorer_running=None):
        self.text = []
        return cli.main(
            ["--db", str(self.db), "--weights", str(self.weights), *argv],
            client=client or self.client, propose=self.propose, out=self.text.append,
            ask=ask, scorer_running=scorer_running or (lambda port: False))

    @property
    def said(self):
        return "\n".join(self.text)

    def lines(self):
        return autolabels.read(self.dir / "auto_labels.jsonl")

    def answers(self):
        path = self.dir / "auto_answers.jsonl"
        if not path.exists():
            return []
        return [json.loads(x) for x in path.read_text().splitlines()]

    def click(self, picture, dart_id, point, seen=True):
        """Save the owner's own label of one dart on one picture."""
        round_ = next(r for r in record.read_label_rounds(self.db)
                      if any(d["id"] == picture for d in r["darts"]))
        body = {"width": WIDTH, "height": HEIGHT, "picture": None,
                "darts": [{"dart_id": dart_id, "state": "labelled",
                           "tip": [*point, seen], "tail": None}]}
        dartlabels.save(self.dir / "dart_labels.jsonl", round_, picture, body)


@pytest.fixture
def run(tmp_path):
    return Run(tmp_path)


def _xy(line):
    return sorted((round(t["x"]), round(t["y"])) for t in line["tips"])


# -- a run --------------------------------------------------------------------

def test_a_round_of_three_is_labelled_and_written(run):
    ids = run.round()
    assert run() == 0, run.said
    lines = run.lines()
    assert [lines[i]["state"] for i in ids] == ["labelled"] * 3
    assert [_xy(lines[i]) for i in ids] == [TIPS[:1], TIPS[:2], TIPS[:3]]
    assert [t["by"] for t in lines[ids[2]]["tips"]] == ["haiku"] * 3
    assert lines[ids[0]]["weights"] == [cli.file_sha256(run.weights)]
    assert run.client.calls.count("tip") == 3 and run.client.calls.count("count") == 3
    assert "3 new pictures, about 3 spots to check" in run.said
    assert "3 pictures labelled automatically, less than $0.01 spent" in run.said
    assert "Traceback" not in run.said
    assert "needs_you" not in run.said  # nothing to look at, so no address


def test_the_question_names_the_money_and_the_limit(run):
    run.round()
    asked = []
    assert run("--limit", "2", ask=lambda q: asked.append(q) or "y") == 0
    assert asked == ["about $0.01, limit $2.00. Go ahead? [y/N] "]


def test_yes_skips_the_question(run):
    run.round()
    assert run("--yes", ask=lambda q: pytest.fail("asked")) == 0
    assert len(run.lines()) == 3


def test_nothing_is_asked_without_a_yes(run):
    run.round()
    assert run(ask=lambda _: "n") == 0 and not run.client.calls
    assert run.lines() == {} and run.answers() == []


def test_dry_run_estimates_and_writes_nothing(run):
    run.round()
    before = sorted(p.name for p in run.dir.iterdir())
    assert run("--dry-run", ask=lambda q: pytest.fail("asked")) == 0
    assert "3 new pictures, about 3 spots to check" in run.said and "limit $5.00" in run.said
    assert not run.client.calls
    assert sorted(p.name for p in run.dir.iterdir()) == sorted(before + [config.AUTO_LOCK_NAME])


def test_dry_run_writes_nothing_when_every_answer_is_stored(run):
    run.round()
    assert run() == 0
    (run.dir / "auto_labels.jsonl").unlink()
    assert run("--dry-run") == 0
    assert not (run.dir / "auto_labels.jsonl").exists()


def test_a_second_run_asks_nothing_and_writes_nothing(run):
    run.round()
    assert run() == 0
    labels = (run.dir / "auto_labels.jsonl").read_bytes()
    answers = (run.dir / "auto_answers.jsonl").read_bytes()
    run.client.calls.clear()
    run.proposed.clear()
    assert run(ask=lambda q: pytest.fail("asked")) == 0
    assert not run.client.calls and not run.proposed
    assert (run.dir / "auto_labels.jsonl").read_bytes() == labels
    assert (run.dir / "auto_answers.jsonl").read_bytes() == answers
    assert "Nothing new to label." in run.said


def test_labels_lost_from_the_file_cost_nothing_again(run):
    run.round()
    assert run() == 0
    (run.dir / "auto_labels.jsonl").unlink()
    run.client.calls.clear()
    assert run(ask=lambda q: pytest.fail("asked")) == 0
    assert not run.client.calls and len(run.lines()) == 3


def test_newest_rounds_come_first(run):
    run.round()
    run.round(tips=[(40, 120), (90, 130), (140, 140)])
    assert run() == 0
    assert run.proposed == [run.names(2) + run.names(1)]


def test_open_pictures_are_tried_again_free_of_charge(run):
    # dart 0's tip is hidden: no model can settle it
    ids = run.round(tips=TIPS[:2], colours=[BLUE, RED])
    assert run() == 0
    assert [run.lines()[i]["state"] for i in ids] == ["open", "open"]
    assert run.lines()[ids[0]]["reasons"] == ["record", "hidden"]
    # nothing for the owner: long after the throw a hidden tip is anybody's guess
    assert "0 pictures labelled automatically, 2 pictures left out, less than" in run.said
    assert "needs_you" not in run.said
    run.click(ids[0], ids[0], TIPS[0], seen=False)       # made while throwing: it counts
    run.client.calls.clear()
    assert run() == 0
    line = run.lines()[ids[1]]
    assert line["state"] == "labelled" and _xy(line) == TIPS[:2]
    assert "tip" not in run.client.calls


def test_a_later_click_on_an_earlier_picture_has_the_later_ones_decided_again(run):
    ids = run.round()
    assert run() == 0
    moved = (TIPS[0][0] + 10, TIPS[0][1])
    run.click(ids[0], ids[0], moved)
    run.client.calls.clear()
    assert run() == 0, run.said
    for picture in ids[1:]:
        line = run.lines()[picture]
        assert [t for t in line["tips"] if t["by"] == "click"][0]["x"] == moved[0], line


def test_a_dart_said_to_be_gone_leaves_the_later_pictures_open_and_quiet(run):
    ids = run.round()
    assert run() == 0
    round_ = record.read_label_rounds(run.db)[0]
    dartlabels.save(run.dir / "dart_labels.jsonl", round_, ids[1],
                    {"width": WIDTH, "height": HEIGHT, "picture": None,
                     "darts": [{"dart_id": ids[0], "state": "gone"}]})
    run.client.calls.clear()
    assert run() == 0, run.said
    line = run.lines()[ids[2]]
    assert (line["state"], line["reasons"]) == ("open", ["unsure"])
    assert "worth a look" not in run.said and "count" not in run.client.calls


def test_a_short_round_is_counted_but_not_labelled_until_the_dart_is_added(run):
    ids = run.round(tips=TIPS[:2], full=False)
    assert run() == 0, run.said
    assert [(run.lines()[i]["state"], run.lines()[i]["reasons"]) for i in ids] == [
        ("open", ["short"])] * 2
    assert run.client.calls.count("count") == 2
    assert "worth a look" not in run.said
    rec = record.Record(run.db)
    rec.add_missed_dart(1, "s20", position=2)          # thrown between the two
    rec._db.close()
    run.client.calls.clear()
    assert run(ask=lambda q: pytest.fail("asked")) == 0, run.said
    # the first picture was taken before it; the second expects it and shows two tips
    assert [(run.lines()[i]["state"], run.lines()[i]["reasons"]) for i in ids] == [
        ("open", ["short"]), ("open", ["record"])]
    assert not run.client.calls


def test_a_guess_made_long_after_the_throw_settles_nothing(run):
    ids = run.round(tips=TIPS[:2], colours=[BLUE, RED])
    run.click(ids[0], ids[0], TIPS[0], seen=False)
    path = run.dir / "dart_labels.jsonl"
    line = json.loads(path.read_text())

    def guessed(seconds_after):
        path.write_text(json.dumps({**line, "timestamp": line["taken_at"] + seconds_after}) + "\n")

    guessed(60)
    assert run() == 0
    made = run.lines()[ids[1]]
    assert made["state"] == "labelled" and [t["by"] for t in made["tips"]].count("click") == 1
    guessed(6000)                                        # the line built on it no longer stands
    round_ = record.read_label_rounds(run.db)[0]
    said = autolabels.person_says(round_, dartlabels.read(path), {})
    assert not autolabels.stands(round_, made, said)
    assert run() == 0
    assert run.lines()[ids[1]]["state"] == "open"


def test_the_address_comes_last_also_without_the_sample_sheet(run):
    ids = run.round()
    name = run.names()[2]                                # the record has a third dart, the picture has not
    run.draw(name, [(TIPS[0], RED), (TIPS[1], RED)])
    run.proposals[name] = [(*TIPS[0], 0.9), (*TIPS[1], 0.9)]
    (run.dir / "auto_sample.jpg").mkdir()
    assert run() == 0
    assert run.lines()[ids[2]]["reasons"] == ["record"]
    assert run.text[-1] == "http://127.0.0.1:8766/label?filter=needs_you"


def test_pictures_a_person_spoke_for_are_left_alone(run):
    ids = run.round()
    run.click(ids[0], ids[0], TIPS[0])
    run.click(ids[2], ids[2], TIPS[2])
    assert run() == 0
    assert list(run.lines()) == [ids[1]]
    assert run.proposed == [[run.names()[1]]]
    assert run.lines()[ids[1]]["tips"][0]["by"] == "click"


def test_a_covered_tip_is_carried_and_marked(run):
    ids = run.round()
    name = run.names()[2]
    run.draw(name, [(TIPS[1], RED), (TIPS[2], RED)], over=[TIPS[0]])
    run.proposals[name] = [(*TIPS[1], 0.9), (*TIPS[2], 0.9)]
    assert run() == 0
    line = run.lines()[ids[2]]
    assert line["state"] == "labelled" and _xy(line) == TIPS
    assert {(t["x"], t["y"]): t["covered"] for t in line["tips"]} == {
        TIPS[0]: True, TIPS[1]: False, TIPS[2]: False}


def test_a_dart_pulled_between_pictures_leaves_the_picture_open(run):
    ids = run.round()
    name = run.names()[2]
    run.draw(name, [(TIPS[1], RED), (TIPS[2], RED)])  # dart 0 is gone
    run.proposals[name] = [(*TIPS[1], 0.9), (*TIPS[2], 0.9)]
    x, y = TIPS[0]

    def count(image):  # twice the size: is there a dot where ring 1 sits?
        third = image[2 * TIPS[2][1], 2 * TIPS[2][0]]
        pulled = third[2] > 150 and third[1] < 110 and image[2 * y, 2 * x][2] < 150
        return True, not pulled

    run.client.count_says = count
    assert run() == 0
    lines = run.lines()
    assert [lines[i]["state"] for i in ids] == ["labelled", "labelled", "open"]
    assert lines[ids[2]]["reasons"] == ["unsure"]
    # merely unsure: not listed, only counted
    assert "2 pictures labelled automatically, 1 picture left out, less than" in run.said
    assert "worth a look" not in run.said


def test_the_record_withholds_a_label_until_its_false_dart_is_deleted(run):
    ids = run.round()
    name = run.names()[2]            # the third dart of the record is not there
    run.draw(name, [(TIPS[0], RED), (TIPS[1], RED)])
    run.proposals[name] = [(*TIPS[0], 0.9), (*TIPS[1], 0.9)]
    assert run() == 0, run.said
    lines = run.lines()
    assert [lines[i]["state"] for i in ids] == ["labelled", "labelled", "open"]
    assert lines[ids[2]]["reasons"] == ["record"]
    assert run.client.calls.count("count") == 2 and "1 round worth a look" in run.said

    rec = record.Record(run.db)
    rec.delete(ids[2])
    _unpictured(rec, 1)                                # the third throw
    rec._db.close()
    run.client.calls.clear()
    assert run() == 0, run.said
    line = run.lines()[ids[2]]
    assert line["state"] == "labelled" and _xy(line) == TIPS[:2]
    assert run.client.calls == ["count"]


def test_a_picture_the_record_withholds_is_not_estimated(run):
    run.round()
    run.proposals = {}
    assert run("--dry-run") == 0
    assert "0 new pictures" in run.said or "Nothing new to ask about." in run.said


def _one_picture(run, monkeypatch, tips, recorded):
    """A record of `recorded` darts whose last picture shows and proposes `tips`.

    Every spot is settled: the fake cannot tell two dots a few px apart.
    """
    monkeypatch.setattr(autolabels, "read_answer", lambda *a: "yes")
    ids = run.round(tips=tips[:recorded])
    name = run.names()[recorded - 1]
    run.draw(name, [(t, RED) for t in tips])
    run.proposals[name] = [(*t, 0.9) for t in tips]
    assert run() == 0, run.said
    return run.lines()[ids[-1]]


def test_one_dart_with_two_close_tips_is_left_open_and_not_counted(run, monkeypatch):
    line = _one_picture(run, monkeypatch, [(60, 60), (69, 60)], recorded=1)
    assert line["state"] == "open" and line["reasons"] == ["record", "unsure"]
    assert len(line["tips"]) == 2 and "count" not in run.client.calls


def test_two_close_tips_that_the_record_knows_are_labelled(run, monkeypatch):
    line = _one_picture(run, monkeypatch, [(60, 60), (69, 60)], recorded=2)
    assert line["state"] == "labelled" and len(line["tips"]) == 2


def test_tips_the_record_has_no_dart_for_hold_the_label_back(run, monkeypatch):
    line = _one_picture(run, monkeypatch, TIPS, recorded=1)           # far apart
    assert line["state"] == "open" and line["reasons"] == ["record"]
    assert _xy(line) == TIPS and "count" not in run.client.calls


def _usable(run):
    nothing = dartlabels.read(run.dir / "none"), {}
    return [line["picture"] for r in record.read_label_rounds(run.db)
            for line in autolabels.usable(r, run.lines(), set(),
                                          autolabels.person_says(r, *nothing))]


def test_a_label_the_record_later_contradicts_is_decided_again(run):
    ids = run.round(tips=TIPS[:2])
    assert run() == 0 and _usable(run) == ids
    rec = record.Record(run.db)
    filler = ids[-1] + 1
    rec.delete(filler)
    missed = rec.add_missed_dart(1, "s20", position=1)["id"]     # both pictures had it
    rec._db.close()
    assert _usable(run) == []
    run.client.calls.clear()
    assert run() == 0, run.said
    assert [(run.lines()[i]["state"], run.lines()[i]["reasons"]) for i in ids] == [
        ("open", ["record"])] * 2
    assert not run.client.calls

    rec = record.Record(run.db)
    rec.delete(missed)
    rec.restore(filler)
    rec._db.close()
    assert run() == 0, run.said
    assert _usable(run) == ids and not run.client.calls


def test_a_tip_the_second_look_settled_says_sonnet(run):
    ids = run.round(tips=TIPS[:1])
    ask = run.client.ask

    def first_says_no(model, max_tokens, schema, content):
        reply = ask(model, max_tokens, schema, content)
        if model == config.AUTO_FIRST_MODEL and "is_dart_tip" in schema["properties"]:
            no = {"what_is_there": "?", "is_dart_tip": False, "tip_visible": False,
                  "x": 0, "y": 0}
            return autocheck.Reply(json.dumps(no), "end_turn", 1000, 100)
        return reply

    run.client.ask = first_says_no
    assert run() == 0, run.said
    assert [t["by"] for t in run.lines()[ids[0]]["tips"]] == ["sonnet"]


def test_a_tip_counts_as_covered_where_a_picture_cannot_be_read(tmp_path):
    good, bad = tmp_path / "good.png", tmp_path / "bad.png"
    assert cv2.imwrite(str(good), np.full((HEIGHT, WIDTH, 3), 90, np.uint8))
    bad.write_bytes(b"not a picture")
    for paths in ({2: good}, {1: bad, 2: good}, {1: good}, {1: good, 2: bad}):
        work = cli._Round({}, [1, 2], {}, paths, {}, [], set(), {})
        assert cli._covered(work)((50, 50), 1, 2) is True, paths


def _locked(run):
    held = open(run.dir / config.AUTO_LOCK_NAME, "a")
    fcntl.flock(held, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return held


@pytest.mark.parametrize("argv", [(), ("--dry-run",), ("--test", "3")])
def test_a_second_run_at_the_same_time_is_refused(run, argv):
    run.round()
    with _locked(run):
        assert run(*argv) == 1
    assert run.said == "Another autolabel run is going."
    assert not run.client.calls and not run.answers() and not run.lines()


def test_the_lock_goes_with_the_run_however_it_ends(run):
    run.round()

    def stop(kind, number):
        raise KeyboardInterrupt

    run.client.fail = stop
    assert run() == 1
    with _locked(run):
        pass
    run.client.fail = None
    assert run() == 0, run.said
    with _locked(run):
        pass


def test_a_picture_opencv_cannot_work_on_gives_one_plain_line(run, monkeypatch):
    run.round()

    def broken(*args):
        raise cv2.error("resize failed")

    monkeypatch.setattr(autocheck, "count_image", broken)
    assert run() == 1
    assert run.text[-1] == ("OpenCV could not work on a picture; the answers so far are kept. "
                            "Run it again to go on.")
    assert [e["q"] for e in run.answers()] == ["tip"] * 3


# -- stopping -----------------------------------------------------------------

def test_stopping_at_the_limit_keeps_answers_and_says_so(run):
    run.round()
    # room for the three looks (fake: $0.00015 each), not for any count
    assert run("--limit", "0.0038") == 1, run.said
    assert "spending limit" in run.said
    assert [e["q"] for e in run.answers()] == ["tip"] * 3
    assert all(line["state"] != "labelled" for line in run.lines().values())
    run.client.calls.clear()
    assert run() == 0
    assert run.client.calls == ["count"] * 3 and len(run.lines()) == 3


def test_ctrl_c_keeps_what_was_answered(run):
    ids = run.round()

    def interrupt(kind, number):
        if kind == "count":
            raise KeyboardInterrupt

    run.client.fail = interrupt
    assert run() == 1
    assert "Stopped; run it again to go on." in run.said
    assert [e["q"] for e in run.answers()] == ["tip"] * 3
    assert run.lines() == {}
    run.client.fail = None
    run.client.calls.clear()
    assert run() == 0
    assert run.client.calls == ["count"] * 3 and sorted(run.lines()) == ids


def test_ctrl_c_writes_the_lines_the_answers_decide(run):
    ids = run.round()
    assert run() == 0
    (run.dir / "auto_labels.jsonl").unlink()
    (run.dir / "auto_answers.jsonl").write_text("".join(
        json.dumps(e) + "\n" for e in run.answers()
        if not (e["q"] == "count" and len(e["tips"]) == 3)))

    def interrupt(kind, number):
        raise KeyboardInterrupt

    run.client.fail = interrupt
    assert run() == 1 and "Stopped; run it again to go on." in run.said
    assert sorted(run.lines()) == ids[:2]


def test_ctrl_c_before_anything_is_asked(run):
    run.round()

    def stop(question):
        raise KeyboardInterrupt

    assert run(ask=stop) == 1
    assert "Stopped; run it again to go on." in run.said and not run.client.calls


def test_an_unanswered_picture_gets_no_line_and_is_counted(run):
    ids = run.round()

    def fail(kind, number):
        if kind == "count" and number == 1:
            raise autocheck.AskError("Claude did not answer: overloaded")

    run.client.fail = fail
    assert run() == 1
    assert len(run.lines()) == 2 and set(run.lines()) < set(ids)
    assert "1 picture is not done yet" in run.said
    assert "Why: Claude did not answer: overloaded" in run.said


def test_one_failed_round_says_why_and_exits_1(run):
    run.round(tips=TIPS[:1])

    def fail(kind, number):
        raise autocheck.AskError("Could not reach Claude: check the network.")

    run.client.fail = fail
    assert run() == 1
    assert "Why: Could not reach Claude: check the network." in run.said


def test_an_answer_that_is_no_use_is_said_so(run):
    run.round(tips=TIPS[:1])
    ask = run.client.ask
    run.client.ask = lambda *a: ask(*a)._replace(text=None, stop="refusal")
    assert run() == 1 and run.lines() == {}
    assert "Why: Claude gave no usable answer." in run.said


@pytest.mark.parametrize("model, colour", [
    (config.AUTO_FIRST_MODEL, GREEN),  # the first look at the stray spot never answers
    (config.AUTO_SECOND_MODEL, BLUE),  # it says hidden, and the second look never answers
])
def test_no_label_rests_on_a_missing_answer_under_a_covered_tip(run, model, colour):
    ids = run.round()
    name = run.names()[2]
    stray = (TIPS[0][0] + 14, TIPS[0][1])
    run.draw(name, [(TIPS[1], RED), (TIPS[2], RED), (stray, colour)], over=[TIPS[0]])
    run.proposals[name] = [(*TIPS[1], 0.9), (*TIPS[2], 0.9), (*stray, 0.9)]
    ask, refused = run.client.ask, []

    def refuse(asked, max_tokens, schema, content):
        first = _decode([c for c in content if c["type"] == "image"][0])
        middle = first[first.shape[0] // 2, first.shape[1] // 2]  # the spot asked about
        if asked == model and np.abs(middle.astype(int) - colour).max() < 100:
            refused.append(asked)
            raise autocheck.AskError("Claude did not answer: overloaded")
        return ask(asked, max_tokens, schema, content)

    run.client.ask = refuse
    assert run() == 1, run.said
    assert refused == [model]
    assert ids[2] not in run.lines() and "1 picture is not done yet" in run.said


def test_an_older_line_stays_while_a_picture_is_unanswered(run):
    ids = run.round(tips=TIPS[:1], colours=[BLUE])
    assert run() == 0
    before = (run.dir / "auto_labels.jsonl").read_bytes()
    (run.dir / "auto_answers.jsonl").unlink()

    def fail(kind, number):
        raise autocheck.AskError("Claude did not answer: overloaded")

    run.client.fail = fail
    assert run() == 1 and "1 picture is not done yet" in run.said
    assert (run.dir / "auto_labels.jsonl").read_bytes() == before
    assert run.lines()[ids[0]]["state"] == "open"


# -- what is said -------------------------------------------------------------

def test_a_line_is_printed_before_the_pictures_are_loaded(run, monkeypatch):
    run.round()
    said = []
    real = cv2.imread
    monkeypatch.setattr(cli.cv2, "imread",
                        lambda *a: said.append(list(run.text)) or real(*a))
    assert run("--dry-run") == 0
    assert any("Reading the pictures" in line for line in said[0])


def test_no_one_to_say_yes(run):
    run.round()

    def nobody(question):
        raise EOFError

    assert run(ask=nobody) == 1
    assert "Nothing was asked: there is no one to say yes. Use --yes." in run.said
    assert not run.client.calls and run.lines() == {}


def test_a_sample_sheet_that_cannot_be_written_is_said(run):
    run.round()
    (run.dir / "auto_sample.jpg").mkdir()
    assert run() == 0 and len(run.lines()) == 3
    assert f"Could not write the sample sheet {run.dir / 'auto_sample.jpg'}." in run.said
    assert "random example" not in run.said


# -- refusals -----------------------------------------------------------------

def test_refuses_while_the_scorer_runs(run):
    run.round()
    assert run(scorer_running=lambda port: True) == 1 and "close the scorer" in run.said
    assert not run.proposed and not run.client.calls


def test_no_sign_in_gives_one_plain_line(run):
    run.round()

    def refuse(kind, number):
        raise autocheck.AskError(autocheck._SIGN_IN, fatal=True)

    run.client.fail = refuse
    assert run() == 1
    assert run.said.count("ant auth login") == 1 and "Traceback" not in run.said


def test_a_client_that_cannot_be_made_gives_one_plain_line(run, monkeypatch):
    run.round()

    def refuse():
        raise autocheck.AskError(autocheck._SIGN_IN, fatal=True)

    monkeypatch.setattr(autocheck, "ClaudeClient", refuse)
    text = []
    assert cli.main(["--db", str(run.db), "--weights", str(run.weights), "--yes"],
                    propose=run.propose, out=text.append,
                    scorer_running=lambda port: False) == 1
    assert "\n".join(text).count("ant auth login") == 1


def test_missing_weights(run):
    run.round()
    run.weights.unlink()
    assert run() == 2
    assert len(run.text) == 1 and str(run.weights) in run.said


@pytest.mark.parametrize("limit", ["0", "-1", "nan", "inf", "much"])
def test_a_limit_must_be_above_zero(run, limit):
    run.round()
    assert run("--limit", limit) == 2
    assert not run.proposed and not run.client.calls


def test_a_session_that_does_not_exist(run):
    run.round()
    assert run("--session", "7") == 2
    assert len(run.text) == 1 and "7" in run.said and not run.proposed


def test_one_session_only(run):
    run.round()
    rec = record.Record(run.db)
    other = rec.start_session("w.pt", "tip")
    rec._db.close()
    first, run.session = run.session, other
    run.frames = run.dir / "frames" / str(other)
    run.frames.mkdir(parents=True)
    ids = run.round()
    assert run("--session", str(other)) == 0
    assert sorted(run.lines()) == ids and first != other


def test_no_record_and_a_record_that_cannot_be_read(run):
    run.db.write_bytes(b"not a database" * 100)
    assert run() == 1 and "stop the scorer" in run.said.lower()
    run.db.unlink()
    assert run() == 1 and len(run.text) == 1


# -- pictures -----------------------------------------------------------------

def test_a_missing_or_unreadable_picture_is_skipped_and_counted(run):
    ids = run.round()
    (run.frames / run.names()[0]).unlink()
    (run.frames / run.names()[1]).write_bytes(b"not a picture")
    assert run() == 0, run.said
    assert "2 pictures could not be read and were skipped" in run.said
    assert list(run.lines()) == [ids[2]] and run.proposed == [[run.names()[2]]]


# -- the sample sheet ---------------------------------------------------------

def test_the_sample_sheet_names_session_and_round(run, monkeypatch):
    run.round()
    run.round(tips=[(40, 120), (90, 130), (140, 140)])
    written = []
    real = cv2.putText
    monkeypatch.setattr(cli.cv2, "putText",
                        lambda image, text, *a, **k: written.append(text) or real(image, text, *a, **k))
    monkeypatch.setattr(config, "AUTO_SAMPLE_COUNT", 5)
    assert run() == 0
    sheet = run.dir / "auto_sample.jpg"
    image = cv2.imread(str(sheet))
    assert image is not None
    names = [t for t in written if t.startswith("s")]
    assert len(names) == 5 and set(names) <= {f"s{run.session} r1", f"s{run.session} r2"}
    assert image.shape[1] == 5 * cli.TILE[0] and image.shape[0] == cli.TILE[1]
    assert f"5 random examples: {sheet}" in run.said


def test_covered_tips_have_their_own_ring_colour(run):
    line = {"tips": [{"x": 40, "y": 40, "covered": False, "by": "haiku"},
                     {"x": 90, "y": 60, "covered": True, "by": "haiku"}]}
    tile = cli._tile(np.full((HEIGHT, WIDTH, 3), 90, np.uint8), line, "s1 r1")
    assert tile.shape == (cli.TILE[1], cli.TILE[0], 3)
    ring = cli._RING
    assert tuple(tile[40, 40 + ring]) == cli._PLAIN and tuple(tile[60, 90 + ring]) == cli._COVERED


def test_no_sheet_without_a_labelled_picture(run):
    run.round(tips=TIPS[:1], colours=[BLUE])
    assert run() == 0
    assert not (run.dir / "auto_sample.jpg").exists() and "examples" not in run.said


# -- what is never touched ----------------------------------------------------

def test_the_record_and_the_owners_files_are_untouched(run):
    ids = run.round()
    run.click(ids[0], ids[0], TIPS[0])
    (run.dir / "play_labels.jsonl").write_text('{"dart_id": 99}\n')
    owned = [run.db, run.dir / "dart_labels.jsonl", run.dir / "play_labels.jsonl"]
    before = [p.read_bytes() for p in owned]
    assert run() == 0 and run.lines()
    assert [p.read_bytes() for p in owned] == before
    assert not list(run.dir.glob("*-wal")) and not list(run.dir.glob("*-shm"))


# -- money and the two defaults -----------------------------------------------

def test_money():
    assert cli._money(0) == "$0.00" and cli._money(0.004) == "less than $0.01"
    assert cli._money(0.2) == "$0.20" and cli._money(5) == "$5.00"


def test_the_default_proposals_go_one_model_at_a_time_in_batches(tmp_path, monkeypatch):
    seen = []

    class YOLO:
        def __init__(self, path):
            self.path = path

        def predict(self, sources, **kw):
            assert all(isinstance(s, np.ndarray) for s in sources)
            seen.append((self.path, len(sources), kw["conf"], kw["iou"]))
            box = types.SimpleNamespace(xyxy=np.array([[10, 20, 30, 40]]),
                                        conf=np.array([0.5]))
            return [types.SimpleNamespace(boxes=[box], keypoints=None) for _ in sources]

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=YOLO))
    monkeypatch.setattr(cli.cv2, "imread", lambda *a: np.zeros((4, 4, 3), np.uint8))
    paths = [tmp_path / f"{i}.jpg" for i in range(1100)]
    said = []
    found = cli._propose(paths, [tmp_path / "a.pt", tmp_path / "b.pt"], said.append)
    assert len(found) == 1100 and found[0] == [[(20.0, 30.0, 0.5)], [(20.0, 30.0, 0.5)]]
    assert max(n for _, n, _, _ in seen) <= 32
    assert {(c, i) for _, _, c, i in seen} == {(config.AUTO_PROPOSE_CONF, config.TIP_NMS_IOU)}
    models = [p for p, *_ in seen]
    assert models == sorted(models)  # all pictures with one model, then the next
    assert len(said) >= 2 and all("1100" in s for s in said)


def _truncate(path):
    """Cut a JPEG in half: OpenCV still reads it, PIL does not."""
    data = path.read_bytes()
    path.write_bytes(data[:len(data) // 2])
    with pytest.raises(OSError), PIL.Image.open(path) as image:
        image.load()
    assert cv2.imread(str(path)) is not None


def test_a_truncated_or_unreadable_picture_does_not_stop_the_proposals(tmp_path, monkeypatch):
    class YOLO:
        def __init__(self, path):
            pass

        def predict(self, sources, **kw):
            out = []
            for source in sources:
                if not isinstance(source, np.ndarray):  # ultralytics opens a path with PIL
                    with PIL.Image.open(source) as image:
                        image.load()
                    source = cv2.imread(source)
                box = types.SimpleNamespace(
                    xyxy=np.array([[source.shape[1], 0, source.shape[1], 0]]),
                    conf=np.array([0.5]))
                out.append(types.SimpleNamespace(boxes=[box], keypoints=None))
            return out

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=YOLO))
    noise = np.random.default_rng(1).integers(0, 255, (120, 160, 3), np.uint8)
    paths = [tmp_path / f"{i}.jpg" for i in range(4)]
    for i, path in enumerate(paths):
        assert cv2.imwrite(str(path), noise[:, :100 + 10 * i])
    _truncate(paths[1])
    paths[2].write_bytes(b"not a picture")
    found = cli._propose(paths, [tmp_path / "a.pt"], lambda text: None)
    assert [[[p[0] for p in model] for model in picture] for picture in found] == [
        [[100.0]], [[110.0]], [[]], [[130.0]]]


def test_something_else_on_the_port_is_not_a_scorer():
    listener = socket.create_server(("127.0.0.1", 0))

    def answer():
        connection, _ = listener.accept()
        with connection:
            connection.recv(1000)
            connection.sendall(b"hello, this is not HTTP\r\n")

    thread = threading.Thread(target=answer, daemon=True)
    thread.start()
    with listener:
        assert cli._scorer_running(listener.getsockname()[1]) is False
        thread.join(5)


@pytest.mark.parametrize("status, body, running", [
    (200, {"width": 1}, True),
    (503, {"error": "no picture yet"}, True),
    (503, {"error": "overlay not running"}, False),
    (404, {"error": "not found"}, True),
])
def test_scorer_running(status, body, running):
    paths = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            paths.append(self.path)
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert cli._scorer_running(server.server_address[1]) is running
    finally:
        server.shutdown()
        server.server_close()
    assert paths == ["/api/overlay/geometry"]
    assert cli._scorer_running(server.server_address[1]) is False


# -- measuring itself ---------------------------------------------------------

def _line(picture, tips, state="labelled", covered=()):
    return {"picture": picture, "round_id": 7, "session_id": 3, "state": state,
            "tips": [{"x": x, "y": y, "covered": i in covered, "by": "haiku"}
                     for i, (x, y) in enumerate(tips)],
            "reasons": ["unsure"] if state == "open" else []}


def test_score_counts_exact_missed_extra_and_far():
    truth = {1: [(40, 40), (90, 60)], 2: [(40, 40), (90, 60)], 3: [(40, 40)],
             4: [(40, 40)], 5: [(40, 40)]}
    lines = [_line(1, [(91, 60), (40, 43)], covered=(0, 1)),  # exact
             _line(2, [(40, 40)], covered=(0,)),  # one missed
             _line(3, [(40, 40), (140, 80)], covered=(1,)),  # one extra
             _line(4, [(47, 40)], covered=(0,)),  # too far
             _line(5, [], state="open")]
    result = autolabeltest.score(lines, truth, {7: 11})
    assert (result["pictures"], result["labelled"], result["exact"]) == (5, 4, 1)
    assert (result["covered"], result["covered_exact"]) == (5, 3)
    assert sorted(result["errors_px"]) == [0, 0, 1, 3]
    assert result["wrong"] == [(3, 11, 2), (3, 11, 3), (3, 11, 4)]
    assert result["open"] == {"unsure": 1}


def test_score_keeps_hidden_tips_out_of_the_figures():
    truth = {i: [(40, 40)] for i in range(1, 6)} | {6: []}
    lines = [_line(1, [(40, 40)]), _line(2, [(40, 40)], covered=(0,)),
             _line(3, [], state="open"), _line(4, [], state="no_darts"),
             _line(5, [], state="no_darts"), _line(6, [], state="no_darts")]
    result = autolabeltest.score(lines, truth, {7: 11}, {2, 3, 4})
    assert (result["pictures"], result["labelled"], result["exact"]) == (3, 1, 1)
    assert result["covered"] == 0 and result["errors_px"] == [0] and result["open"] == {}
    # no darts where the owner clicked one is wrong; where they clicked none it is not
    assert (result["no_darts"], result["no_darts_wrong"]) == (2, 1)
    assert result["wrong"] == [(3, 11, 5)]
    assert result["hidden"] == {"pictures": 3, "open": 1, "labelled": [(3, 11, 2)],
                                "no_darts": [(3, 11, 4)]}


def test_differences_name_the_points_and_mark_the_covered_ones():
    line = _line(1, [(40, 40), (90, 75), (141, 80)], covered=(1,))
    assert autolabeltest.differences(line, [(40, 40), (90, 60)]) == (
        "3 tips, you clicked 2; 1 missing (90, 60), 2 extra (90, 75) covered (141, 80), "
        "largest distance 15.0 px")
    assert autolabeltest.differences(_line(1, []), [(40.4, 39.6)]) == (
        "0 tips, you clicked 1; 1 missing (40, 40), 0 extra")


def test_two_tips_on_one_click_are_not_both_right():
    result = autolabeltest.score([_line(1, [(40, 40), (41, 40)], covered=(0, 1))],
                                 {1: [(40, 40)]}, {7: 1})
    assert result["exact"] == 0 and result["covered_exact"] == 1 and result["errors_px"] == [0]


def _label(run, ids, tips=TIPS, seen=True):
    """The owner labels every picture of a round: dart i on its own picture."""
    for i, dart in enumerate(ids):
        run.click(dart, dart, tips[i], seen)


def _files(run):
    return {p.name: p.read_bytes() for p in run.dir.iterdir()
            if p.is_file() and p.name != config.AUTO_LOCK_NAME}


def test_test_mode_writes_no_labels_but_keeps_the_answers(run):
    _label(run, run.round())
    before = _files(run)
    assert run("--test", "3") == 0, run.said
    after = _files(run)
    assert after.pop("auto_answers.jsonl")
    assert after == before  # no labels file, no sheet, the record and the clicks as they were
    assert len(run.answers()) == 6
    assert "3 pictures from 1 round you have labelled, as if nobody had labelled them" in run.said
    assert ("(the dart record was used too, with your corrections in it: in rounds you have "
            "not looked at, a few more pictures may be left open or be wrong)") in run.said
    assert "(the tip model may have been trained on these pictures)" in run.said
    assert "labelled automatically: 3 of 3" in run.said
    assert "exactly right: 3 of 3 (100.0%)" in run.said
    assert "covered tips: 0" in run.said
    assert "distance from your click: middle " in run.said
    assert "left open: 0\n" in run.said
    assert "wrong:" not in run.said
    assert run.said.endswith(" spent")


def test_test_mode_does_not_see_the_owners_clicks(run):
    ids = run.round()
    _label(run, ids)
    run.proposals = {}  # the tip model finds nothing
    assert run("--test", "3") == 0, run.said
    assert run.proposed == [run.names()]
    assert "tip" not in run.client.calls
    assert "labelled automatically: 0 of 3" in run.said
    assert "exactly right: 0 of 0\n" in run.said
    # the record has darts there, so none is taken for an empty board
    assert "left open: 3 (record 3)\n" in run.said
    assert "count" not in run.client.calls and "no darts found" not in run.said
    assert "distance from your click" not in run.said


def test_test_mode_reports_each_wrong_picture_and_why_others_stayed_open(run):
    ids = run.round()
    _label(run, ids)
    # the model puts dart 1 far from the click from the second picture on, and
    # the third round of looks finds a blue (hidden) dot
    moved = (90, 71)     # within the record's 12 px, so the picture is not withheld
    run.draw(run.names()[1], [(TIPS[0], RED), (moved, RED)])
    run.proposals[run.names()[1]] = [(*TIPS[0], 0.9), (*moved, 0.9)]
    run.draw(run.names()[2], [(TIPS[0], RED), (TIPS[1], RED), (TIPS[2], BLUE)])
    assert run("--test", "3") == 0, run.said
    assert "labelled automatically: 2 of 3" in run.said
    assert "exactly right: 1 of 2 (50.0%)" in run.said
    assert "left open: 1 (record 1)" in run.said
    assert ("wrong: session 1 round 1, picture 2 of 3, /?label=1: 2 tips, you clicked 2; "
            "1 missing (90, 60), 1 extra (90, 71), largest distance 11.0 px") in run.said


def test_test_mode_uses_only_rounds_whose_every_picture_is_labelled(run):
    whole = run.round()
    _label(run, whole)
    part = run.round()
    _label(run, part[:2])
    guessed = run.round()
    _label(run, guessed[:2])
    run.click(guessed[2], guessed[2], TIPS[2], seen=False)
    run.round()  # nothing clicked
    assert run("--test", "100") == 0, run.said
    assert run.proposed == [run.names(3) + run.names(1)]  # not the part or the unclicked one
    assert "6 pictures from 2 rounds you have labelled" in run.said
    assert "rounds with your clicks left out: 1 (a picture not labelled 1)\n" in run.said


def test_test_mode_takes_rounds_with_a_covered_tip_first(run):
    for _ in range(6):
        _label(run, run.round())
    ids = run.round()
    name = run.names(7)[2]
    run.draw(name, [(TIPS[1], RED), (TIPS[2], RED)], over=[TIPS[0]])
    run.proposals[name] = [(*TIPS[1], 0.9), (*TIPS[2], 0.9)]
    _label(run, ids)
    assert run("--test", "6") == 0, run.said
    assert len(run.proposed[0]) == 6 and set(run.names(7)) <= set(run.proposed[0])
    assert "covered tips: 1, right: 1" in run.said


def test_test_mode_takes_covered_rounds_for_half_only(run):
    for _ in range(4):
        ids = run.round()
        name = run.names(ids[0] // 3 + 1)[2]
        run.draw(name, [(TIPS[1], RED), (TIPS[2], RED)], over=[TIPS[0]])
        _label(run, ids)
    plain = run.round()
    _label(run, plain)
    assert run("--test", "6", "--dry-run") == 0, run.said
    assert set(run.names(5)) <= set(run.proposed[0]) and len(run.proposed[0]) == 6


def test_test_mode_fills_up_with_covered_rounds_when_there_is_nothing_else(run):
    for round_id in (1, 2):
        ids = run.round()
        name = run.names(round_id)[2]
        run.draw(name, [(TIPS[1], RED), (TIPS[2], RED)], over=[TIPS[0]])
        _label(run, ids)
    assert run("--test", "6", "--dry-run") == 0, run.said
    assert len(run.proposed[0]) == 6


def test_test_mode_asks_before_spending_and_keeps_to_the_limit(run):
    _label(run, run.round())
    asked = []
    assert run("--test", "3", "--limit", "2", ask=lambda q: asked.append(q) or "n") == 0
    assert asked == ["about $0.01, limit $2.00. Go ahead? [y/N] "] and not run.client.calls
    assert "exactly right" not in run.said
    assert run("--test", "3", "--limit", "0.0038") == 1, run.said
    assert "spending limit" in run.said
    assert "labelled automatically: 0 of 0" in run.said
    assert "3 pictures got no answer and are not counted" in run.said


def _guessed_round(run, colour):
    """A labelled round whose third tip the owner could only guess; `colour` is its dot."""
    ids = run.round(colours=[RED, RED, colour])
    for i, dart in enumerate(ids):
        run.draw(run.names(ids[0] // 3 + 1)[i], list(zip(TIPS[:i + 1], [RED, RED, colour])))
    _label(run, ids[:2])
    run.click(ids[2], ids[2], TIPS[2], seen=False)
    return ids


def test_test_mode_runs_guessed_rounds_on_top_and_reports_them_apart(run):
    _label(run, run.round())
    _label(run, run.round())
    _guessed_round(run, BLUE)
    assert run("--test", "1") == 0, run.said
    assert len(run.proposed[0]) == 6 and set(run.names(3)) <= set(run.proposed[0])
    assert "6 pictures from 2 rounds you have labelled" in run.said
    # the guessed round's two earlier pictures are ordinary ones
    assert "labelled automatically: 5 of 5" in run.said
    assert "exactly right: 5 of 5 (100.0%)" in run.said
    assert "left open: 0\n" in run.said
    assert ("tips that were never visible: 1 picture; left open (right): 1; "
            "labelled anyway: 0\n") in run.said
    assert "wrong:" not in run.said
    assert "rounds with your clicks left out" not in run.said


def test_test_mode_lists_a_hidden_tip_labelled_anyway(run):
    _guessed_round(run, RED)  # the fake Claude takes it for visible
    assert run("--test", "3") == 0, run.said
    assert "labelled automatically: 2 of 2" in run.said
    assert ("tips that were never visible: 1 picture; left open (right): 0; "
            "labelled anyway: 1\n"
            "  session 1 round 1, picture 3 of 3, /?label=1: 3 tips, you clicked 3; "
            "0 missing, 0 extra, largest distance ") in run.said
    assert "; you guessed (140, 80)\n" in run.said


def test_test_mode_says_why_rounds_were_left_out(run):
    skipped = run.round()
    _label(run, skipped)
    round_ = record.read_label_rounds(run.db)[-1]
    dartlabels.save(run.dir / "dart_labels.jsonl", round_, skipped[1],
                    {"width": WIDTH, "height": HEIGHT, "darts": [], "picture": "excluded"})
    part = run.round()
    _label(run, part[:1])
    run.round()  # nothing clicked: not a round with clicks
    assert run("--test", "3") == 0, run.said
    assert ("rounds with your clicks left out: 2 (a picture not labelled 1, "
            "a picture skipped 1)") in run.said
    assert "nothing to measure on" in run.said and not run.proposed


def test_test_mode_says_the_figures_are_partial_after_a_stop(run):
    _label(run, run.round())
    assert run("--test", "3", "--limit", "0.0038") == 1, run.said
    assert "these figures are partial" in run.said
    assert run("--test", "3") == 0, run.said
    assert "partial" not in run.said


def test_test_mode_says_covered_rounds_were_picked(run):
    _label(run, run.round())
    assert run("--test", "3") == 0, run.said
    assert "rounds with a covered tip were picked on purpose, up to half" in run.said
    assert "not the rate to expect over all pictures" in run.said


def test_test_mode_measures_pictures_that_already_have_an_automatic_label(run):
    _label(run, run.round())
    ids = run.round()
    assert run() == 0, run.said  # labels the unclicked round
    _label(run, ids)
    before = run.lines()
    assert set(before) == set(ids)
    run.proposed.clear()
    assert run("--test", "100") == 0, run.said
    assert run.proposed == [run.names(2) + run.names(1)]
    assert "labelled automatically: 6 of 6" in run.said
    assert run.lines() == before


def test_test_mode_counts_a_picture_that_cannot_be_read(run):
    ids = run.round()
    _label(run, ids)
    (run.frames / run.names()[0]).write_bytes(b"broken")
    assert run("--test", "3") == 0, run.said
    assert "labelled automatically: 2 of 2" in run.said
    assert "1 picture could not be read and is not counted" in run.said


def test_test_mode_with_nothing_labelled(run):
    run.round()
    assert run("--test", "3") == 0
    assert "No round has every picture labelled by you" in run.said
    assert not run.client.calls and not run.proposed


def test_test_and_session_do_not_go_together(run):
    run.round()
    assert run("--test", "3", "--session", str(run.session)) == 2
    assert run.text == ["--test cannot be used together with --session."]
    assert not run.proposed


@pytest.mark.parametrize("n", ["0", "-1", "two"])
def test_test_needs_at_least_one_picture(run, n):
    assert run("--test", n) == 2
    assert not run.proposed
