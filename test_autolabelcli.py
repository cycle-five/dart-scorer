"""Tests for `uv run autolabel` (autolabelcli.py), with a fake Claude and fake proposals."""

import base64
import json
import os
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from dartscorer import autocheck, autolabelcli as cli, autolabels, config, dartlabels, record  # noqa: E402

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

    def round(self, tips=TIPS, colours=None):
        """One round; picture i shows darts 0..i. Returns the dart ids."""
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
    assert "3 pictures labelled automatically, 0 rounds need you, " in run.said
    assert "Traceback" not in run.said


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
    assert sorted(p.name for p in run.dir.iterdir()) == before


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
    assert run.lines()[ids[0]]["reasons"] == ["hidden"]
    assert "0 pictures labelled automatically, 1 round needs you" in run.said
    run.click(ids[0], ids[0], TIPS[0], seen=False)
    run.client.calls.clear()
    assert run() == 0
    line = run.lines()[ids[1]]
    assert line["state"] == "labelled" and _xy(line) == TIPS[:2]
    assert "tip" not in run.client.calls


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
    assert "1 round needs you" in run.said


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
    assert run() == 0
    assert len(run.lines()) == 2 and set(run.lines()) < set(ids)
    assert "1 picture is not done yet" in run.said


def test_an_older_line_stays_while_a_picture_is_unanswered(run):
    ids = run.round(tips=TIPS[:1], colours=[BLUE])
    assert run() == 0
    before = (run.dir / "auto_labels.jsonl").read_bytes()
    (run.dir / "auto_answers.jsonl").unlink()

    def fail(kind, number):
        raise autocheck.AskError("Claude did not answer: overloaded")

    run.client.fail = fail
    assert run() == 0
    assert (run.dir / "auto_labels.jsonl").read_bytes() == before and ids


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
            seen.append((self.path, len(sources), kw["conf"], kw["iou"]))
            box = types.SimpleNamespace(xyxy=np.array([[10, 20, 30, 40]]),
                                        conf=np.array([0.5]))
            return [types.SimpleNamespace(boxes=[box], keypoints=None) for _ in sources]

    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=YOLO))
    paths = [tmp_path / f"{i}.jpg" for i in range(1100)]
    said = []
    found = cli._propose(paths, [tmp_path / "a.pt", tmp_path / "b.pt"], said.append)
    assert len(found) == 1100 and found[0] == [[(20.0, 30.0, 0.5)], [(20.0, 30.0, 0.5)]]
    assert max(n for _, n, _, _ in seen) <= 32
    assert {(c, i) for _, _, c, i in seen} == {(config.AUTO_PROPOSE_CONF, config.TIP_NMS_IOU)}
    models = [p for p, *_ in seen]
    assert models == sorted(models)  # all pictures with one model, then the next
    assert len(said) >= 2 and all("1100" in s for s in said)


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
