"""Tests for the scorer: the pure helpers, and the camera loop with nothing real behind it."""

import json
import os
import sys
import webbrowser
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from dartscorer import board, calibrate, conditions, config, picturecheck, recorder  # noqa: E402
from dartscorer import scorer, webapp, yolo_detector  # noqa: E402
from dartscorer.record import Record  # noqa: E402


def test_ends_on_empty_only_when_the_model_found_a_dart():
    assert not scorer.ends_on_empty(0, False)
    assert not scorer.ends_on_empty(2, False)     # forced darts only
    assert scorer.ends_on_empty(1, True)
    assert not scorer.ends_on_empty(0, False, True)       # pulled, but nothing to end
    assert scorer.ends_on_empty(2, False, True)           # forced only, owner pulled them
    assert not scorer.ends_on_empty(2, False, False)


def test_space_cooldown_and_held_key():
    assert scorer.space_allowed(0.0, None)
    assert not scorer.space_allowed(0.1, 0.0)
    last, t = 0.0, 0.0
    for _ in range(100):                  # auto-repeat every 0.1 s refreshes the time
        t += 0.1
        assert not scorer.space_allowed(t, last)
        last = t
    assert scorer.space_allowed(last + 1.6, last)


def test_typed_det_has_no_tip_and_the_typed_segment():
    d = scorer.typed_det("t20")
    assert d["segment"] == "T20" and d["score"] == 60 and d["tip"] is None
    assert d["yolo_confidence"] == 0.0
    assert scorer.typed_det("m")["score"] == 0
    assert scorer.typed_det("zz") is None


def test_force_refusal_reasons():
    assert scorer.force_refusal(True, 0, False) is None
    assert scorer.force_refusal(True, 2, False) is None
    assert scorer.force_refusal(True, 3, False)
    assert scorer.force_refusal(False, 3, False)
    assert scorer.force_refusal(False, 1, False)
    assert scorer.force_refusal(True, 1, True)


def test_log_detection_takes_a_dart_with_no_tip(tmp_path, monkeypatch):
    monkeypatch.setattr(scorer.config, "LOG_FILE", tmp_path / "log.csv")
    d = scorer.typed_det("d16")
    d["ordinal"] = 1
    scorer.log_detection(d)
    assert "D16" in (tmp_path / "log.csv").read_text()


def test_force_refusal_names_the_pull_key_when_darts_wait():
    assert "p = darts pulled" in scorer.force_refusal(False, 1, False)


# -- removing a dart ------------------------------------------------------

def test_state_after_edit():
    assert scorer.state_after_edit(2, False) == scorer.State.WAITING
    assert scorer.state_after_edit(3, False) == scorer.State.WAITING_FOR_REMOVAL
    assert scorer.state_after_edit(2, True) == scorer.State.WAITING_FOR_REMOVAL
    assert scorer.state_after_edit(0, False) == scorer.State.WAITING


def test_removal_prompt_lists_the_round():
    confirmed = {1: {"segment": "S20"}, 2: {"segment": "S13"}, 3: {"segment": "S5"}}
    assert scorer.removal_prompt(confirmed) == (
        "remove which dart?  1=S20  2=S13  3=S5   ESC=cancel")


def test_replace_round_rewrites_the_tail_of_the_game():
    game = scorer.GameTracker(501)
    for points in (60, 60, 60, 20, 13, 5):
        game.add_score(points)
    assert game.replace_round(3, [20, 5]) == 296 and game.darts_thrown == 5
    assert game.replace_round(2, [20, 5, 4]) == 292 and game.darts_thrown == 6


def test_replace_round_of_an_empty_round_appends():
    game = scorer.GameTracker(501)
    game.add_score(60)
    assert game.replace_round(0, [4]) == 437 and game.history == [60, 4]


# -- the camera loop ------------------------------------------------------

END = 40            # frames in a scripted run; confirming a dart takes 6
ENTER, ESC = 13, 27


def seen(segment, x):
    """A detection of a dart at (x, 200)."""
    return {"tip": (x, 200), "tip_f": (float(x), 200.0), "segment": segment,
            "score": int(segment[1:]), "label": segment, "confidence": 0.9,
            "yolo_confidence": 0.9, "geo_agrees": True, "classification": None,
            "yolo_class": "dart"}


S20, S13, S5, S4 = seen("S20", 100), seen("S13", 200), seen("S5", 300), seen("S4", 400)


def three_then_a_fourth(i):
    """S13 is a ghost. The S4 shows only once the round is full."""
    return [S20, S13, S5] + ([S4] if i >= 6 else [])


class StandIns:
    """Made-up answers of the two models, for the real detector in run_loop.

    tips(i) lists (x, y, conf, bbox) and darts(i) lists (tip, tail, conf, bbox)
    in frame i (see test_two_models.py). `second` says what stands at
    tmp_path / "whole.pt": "pose" a whole-dart model, "detect" some other
    model, None nothing. run_loop fills in `loaded` (the model files asked
    for) and `opened` (the camera was opened).
    """

    def __init__(self, tips, darts, second="pose"):
        self.tips, self.darts, self.second = tips, darts, second
        self.loaded = []
        self.opened = False


def stand_in_models(tmp_path, monkeypatch, models, now):
    """Put `models` where ultralytics would load the two weights files."""
    import ultralytics
    from test_two_models import MAPPING, Model

    class Playing(Model):
        def __init__(self, at, pose):
            super().__init__(pose=pose)
            self.at = at

        def predict(self, frame, **kwargs):
            self.found = self.at(now[0])
            return super().predict(frame, **kwargs)

    def load(path):
        name = str(path).rsplit("/", 1)[-1]
        models.loaded.append(name)
        if name == "whole.pt":
            return Playing(models.darts, pose=models.second == "pose")
        return Playing(models.tips, pose=False)

    monkeypatch.setattr(ultralytics, "YOLO", load)
    (tmp_path / "w.pt").write_bytes(b"x")
    if models.second is not None:
        (tmp_path / "whole.pt").write_bytes(b"x")
    mapping = board.BoardMapping(MAPPING)
    monkeypatch.setattr(board, "load_board_mapping", lambda *a: mapping)


def run_loop(tmp_path, monkeypatch, frames, keys, extra_args=(), on_frame=None,
             end=END, refresh=0, pixels=None, check=None, hubs=None, browser=None,
             models=None, mapping=None):
    """Drive the real scorer.main() with nothing real behind it.

    frames(i) lists the detections in frame i, keys maps a frame number to the
    key pressed on it (a character or a code), on_frame(i, edit) runs before
    frame i is read; pixels(i) is the camera picture (black without it) and a
    round picture is kept without waiting; edit(fn) calls fn(record, round_id) on a second
    connection, as History does. With `hubs` (a list) the scorer makes its real
    LiveHub, which is appended to it (no server is started), and `check` stands
    in for the picture check (None: --no-picture-check). `browser` (a list, with
    `hubs`) lets the scorer open the browser and collects the addresses. With
    `models` (a StandIns) the real YOLODartDetector runs on its two stand-in
    models and a board mapping, and `frames` is not used. `mapping` is the board
    calibration the scorer loads without `models` (none by default). Returns
    (the record's rounds, oldest first, and the texts drawn on the window).
    """
    keys = {i: ord(k) if isinstance(k, str) else k for i, k in keys.items()}
    texts, now = [], [-1]

    def edit(fn):
        record = Record(config.RECORD_DB_PATH)
        session_id = record.list_sessions()[0]["id"]
        fn(record, record.get_session(session_id)["rounds"][0]["id"])
        record.close()

    class Camera:
        def __init__(self):
            if models is not None:
                models.opened = True

        def read(self):
            now[0] += 1
            if now[0] >= end:
                return False, None
            if on_frame is not None:
                on_frame(now[0], edit)
            if pixels is not None:
                return True, pixels(now[0])
            return True, np.zeros((480, 640, 3), np.uint8)

        def release(self):
            pass

    class Detector(yolo_detector.YOLODartDetector):
        def __init__(self, **kwargs):
            self.tracker = yolo_detector.DartTracker()
            self.tip_model = False
            self.weights = tmp_path / "w.pt"
            self.homography = self.board_center = None    # for the debug drawing

        def process_frame(self, frame):
            return [{"bbox": (d["tip"][0] - 5, d["tip"][1] - 5, d["tip"][0] + 5, d["tip"][1] + 5), **d}
                    for d in frames(now[0])]

        def force_dart(self, frame):
            return None

    def forbidden(*args, **kwargs):
        raise AssertionError("the test reached for something real")

    for name, value in (("RECORD_DB_PATH", tmp_path / "r.db"),
                        ("RECORD_FRAMES_DIR", tmp_path / "frames"),
                        ("LOG_FILE", tmp_path / "log.csv"),
                        ("FX_REFRESH_SECONDS", refresh),
                        ("ROUND_PICTURE_STILL_SECONDS", 0.0)):
        monkeypatch.setattr(config, name, value)
    if models is None:
        monkeypatch.setattr(board, "load_board_mapping", lambda *a: mapping)
        monkeypatch.setattr(scorer, "YOLODartDetector", Detector)
    else:
        stand_in_models(tmp_path, monkeypatch, models, now)
    monkeypatch.setattr(calibrate, "open_camera", Camera)
    monkeypatch.setattr(calibrate, "load_crop_roi", lambda: None)
    monkeypatch.setattr(calibrate, "load_crop_rotation", lambda: 0)
    monkeypatch.setattr(calibrate, "apply_crop", lambda frame, *a: frame)
    monkeypatch.setattr(yolo_detector, "find_best_weights", lambda: tmp_path / "w.pt")
    monkeypatch.setattr(scorer.cv2, "VideoCapture", forbidden)
    monkeypatch.setattr(webapp, "start_in_thread", forbidden)
    monkeypatch.setattr(webbrowser, "open", forbidden)
    monkeypatch.setattr(scorer.cv2, "namedWindow", lambda *a: None)
    monkeypatch.setattr(scorer.cv2, "imshow", lambda *a: None)
    monkeypatch.setattr(scorer.cv2, "destroyAllWindows", lambda: None)
    monkeypatch.setattr(scorer.cv2, "putText", lambda img, text, *a: texts.append(text))
    monkeypatch.setattr(scorer.cv2, "waitKey", lambda *a: keys.get(now[0], -1))
    web = ["--no-web"]
    if hubs is not None:
        def served(port, live=None, **kwargs):
            hubs.append(live)
            return SimpleNamespace(server_address=("127.0.0.1", port))

        web = ["--no-browser"]
        monkeypatch.setattr(webapp, "start_in_thread", served)
        if browser is not None:
            web = []
            monkeypatch.setattr(webbrowser, "open", browser.append)
    if check is None:
        web.append("--no-picture-check")
    else:
        monkeypatch.setattr(conditions, "load_baseline", lambda *a: None)
        monkeypatch.setattr(picturecheck, "PictureCheck", lambda *a, **k: check)
    monkeypatch.setattr(sys, "argv", ["scorer", *web, "--no-fx", *extra_args])
    for path in (config.RECORD_DB_PATH, config.RECORD_FRAMES_DIR, config.LOG_FILE):
        assert path.is_relative_to(tmp_path)

    scorer.main()

    assert now[0] == end        # the script ran out: nothing quit early
    record = Record(config.RECORD_DB_PATH)
    sessions = record.list_sessions()      # none when the record is off
    rounds = record.get_session(sessions[0]["id"])["rounds"] if sessions else []
    record.close()
    return rounds[::-1], texts


def live(round_):
    return [(d["position"], d["segment"]) for d in round_["darts"] if d["status"] != "deleted"]


def gone(round_):
    return [d["segment"] for d in round_["darts"] if d["status"] == "deleted"]


def delete_s13(record, round_id):
    record.delete(next(d["id"] for d in record.round_darts(round_id) if d["segment"] == "S13"))


def test_x_removes_the_false_dart_and_the_fourth_is_scored(tmp_path, monkeypatch, capsys):
    rounds, texts = run_loop(tmp_path, monkeypatch, three_then_a_fourth, {10: "x", 11: "2"})
    assert len(rounds) == 1
    assert live(rounds[0]) == [(1, "S20"), (2, "S5"), (3, "S4")]
    assert gone(rounds[0]) == ["S13"]
    assert rounds[0]["darts"][2]["frame_path"]
    assert "remove which dart?  1=S20  2=S13  3=S5   ESC=cancel" in texts
    assert "removed S13" in texts
    out = capsys.readouterr().out
    assert out.count("    removed S13\n") == 1
    assert "looking again: SPACE records the dart if it is not found" in out


def test_deleting_in_history_does_the_same(tmp_path, monkeypatch):
    def history(i, edit):
        if i == 10:
            edit(delete_s13)

    rounds, texts = run_loop(tmp_path, monkeypatch, three_then_a_fourth, {}, on_frame=history)
    assert len(rounds) == 1
    assert live(rounds[0]) == [(1, "S20"), (2, "S5"), (3, "S4")]
    assert gone(rounds[0]) == ["S13"] and rounds[0]["darts"][2]["frame_path"]
    assert "removed S13" in texts


def test_dart_added_in_history_is_not_scored_twice(tmp_path, monkeypatch):
    def history(i, edit):
        if i == 10:
            edit(delete_s13)
            edit(lambda record, round_id: record.add_missed_dart(round_id, "s4"))

    rounds, texts = run_loop(tmp_path, monkeypatch, three_then_a_fourth, {}, on_frame=history)
    assert len(rounds) == 1
    assert live(rounds[0]) == [(1, "S20"), (2, "S5"), (3, "S4")]
    assert "added in History: S4" in texts


def test_a_correction_in_history_reaches_the_game(tmp_path, monkeypatch):
    def history(i, edit):
        if i == 10:
            edit(lambda record, round_id: record.correct(record.round_darts(round_id)[0]["id"], "t5"))

    rounds, texts = run_loop(tmp_path, monkeypatch, lambda i: [S20], {},
                             extra_args=("--game", "501"), on_frame=history)
    assert live(rounds[0]) == [(1, "T5")]
    assert "now T5" in texts
    assert [t for t in texts if t.startswith("Remaining")][-1].startswith("Remaining: 486")


def test_x_ignores_a_missing_number_and_esc_cancels(tmp_path, monkeypatch, capsys):
    rounds, texts = run_loop(tmp_path, monkeypatch, lambda i: [S20, S13],
                             {10: "x", 11: "3", 12: "q", 14: "x", 15: ESC, 16: "1"})
    assert live(rounds[0]) == [(1, "S20"), (2, "S13")]
    assert "removed" not in capsys.readouterr().out


def test_x_with_no_dart_says_so(tmp_path, monkeypatch, capsys):
    def late(i):
        return [S20] if i >= 10 else []

    rounds, texts = run_loop(tmp_path, monkeypatch, late, {2: "x", 3: "1"})
    assert live(rounds[0]) == [(1, "S20")]
    assert "    x: no dart to remove\n" in capsys.readouterr().out
    assert not [t for t in texts if t.startswith("remove which")]


def test_removed_dart_under_correction_closes_the_prompt(tmp_path, monkeypatch):
    def history(i, edit):
        if i == 12:
            edit(lambda record, round_id: record.delete(record.round_darts(round_id)[0]["id"]))

    rounds, texts = run_loop(tmp_path, monkeypatch, lambda i: [S20],
                             {10: "n", 14: "t", 15: "2", 16: "0", 17: ENTER}, on_frame=history)
    assert len(rounds) == 1
    assert [(d["segment"], d["status"]) for d in rounds[0]["darts"]] == [("S20", "deleted")]
    assert "really: _   ENTER=apply ESC=cancel" in texts
    assert "really: t_   ENTER=apply ESC=cancel" not in texts


def test_x_in_a_501_game(tmp_path, monkeypatch):
    rounds, texts = run_loop(tmp_path, monkeypatch, three_then_a_fourth, {10: "x", 11: "2"},
                             extra_args=("--game", "501"))
    assert [t for t in texts if t.startswith("Remaining")][-1].startswith("Remaining: 472")


def test_a_correction_after_x_in_a_501_game_matches_the_darts_shown(tmp_path, monkeypatch):
    rounds, texts = run_loop(tmp_path, monkeypatch, three_then_a_fourth,
                             {10: "x", 11: "2", 25: "n", 26: "t", 27: "2", 28: "0", 29: ENTER},
                             extra_args=("--game", "501"))
    assert live(rounds[0]) == [(1, "S20"), (2, "S5"), (3, "T20")]
    assert [t for t in texts if t.startswith("Remaining")][-1].startswith("Remaining: 416")


def test_removing_the_last_dart_after_p_still_ends_the_round(tmp_path, monkeypatch):
    def frames(i):
        if i < 10:
            return [S20]
        return [] if i < 25 else [S5]      # pulled, then the next throw

    rounds, texts = run_loop(tmp_path, monkeypatch, frames, {7: "p", 8: "x", 9: "1"})
    assert [live(r) for r in rounds] == [[], [(1, "S5")]]


def test_a_failing_follow_prints_one_line_and_x_still_works(tmp_path, monkeypatch, capsys):
    def broken(self, rows):
        raise ValueError("boom")

    monkeypatch.setattr(yolo_detector.DartTracker, "follow", broken)
    rounds, texts = run_loop(tmp_path, monkeypatch, three_then_a_fourth, {10: "x", 11: "2"})
    assert live(rounds[0]) == [(1, "S20"), (2, "S5"), (3, "S4")]
    assert capsys.readouterr().out.count(
        "record: could not follow the round (boom), scoring continues") == 1


@pytest.mark.parametrize("keys", [{10: "x", 11: "2"}, {10: "x", 11: "2", 13: "p"}],
                         ids=["by itself", "after p"])
def test_a_removed_box_still_seen_does_not_hold_the_round_open(tmp_path, monkeypatch, capsys,
                                                              keys):
    last = 15 + config.IGNORED_BOX_REMOVAL_FRAMES - 1    # the frame that ends the round
    printed = {}

    def frames(i):
        if i < 15:
            return [S20, S13, S5]
        return [S13] if i < 115 else [S13, S4]     # pulled; only the ghost stays

    def watch(i, edit):
        if i in (last, last + 1):                  # what was printed before frame i
            printed[i] = "Darts removed" in capsys.readouterr().out

    rounds, texts = run_loop(tmp_path, monkeypatch, frames, keys, on_frame=watch, end=135)
    assert printed == {last: False, last + 1: True}
    assert len(rounds) == 2
    assert live(rounds[0]) == [(1, "S20"), (2, "S5")]
    assert "S4" in [segment for _, segment in live(rounds[1])]


# A second box 11 px from the S20: closer than SCORER_MATCH_RADIUS_PX.
GHOST = seen("S1", 111)


def history_at(frame, *edits):
    def on_frame(i, edit):
        if i == frame:
            for fn in edits:
                edit(fn)
    return on_frame


def delete(segment):
    def fn(record, round_id):
        record.delete(next(d["id"] for d in record.round_darts(round_id)
                           if d["segment"] == segment))
    return fn


def add(segment):
    return lambda record, round_id: record.add_missed_dart(round_id, segment)


def remaining(texts):
    return [t for t in texts if t.startswith("Remaining")][-1].split()[1]


@pytest.mark.parametrize("by", ["x", "History"])
def test_removing_a_box_beside_a_dart_leaves_that_dart_on_the_board(tmp_path, monkeypatch, by):
    keys, history = ({10: "x", 11: "2"}, None) if by == "x" else ({}, history_at(10, delete("S1")))
    rounds, texts = run_loop(tmp_path, monkeypatch, lambda i: [S20, GHOST], keys,
                             extra_args=("--game", "501"), on_frame=history, end=150)
    assert [live(r) for r in rounds] == [[(1, "S20")]]
    assert remaining(texts) == "481"


def test_the_dart_beside_a_removed_box_pulled_last(tmp_path, monkeypatch):
    def frames(i):
        if i < 30:
            return [S20, GHOST, S5, S4]
        return [S20, GHOST] if i < 140 else []

    rounds, texts = run_loop(tmp_path, monkeypatch, frames, {10: "x", 11: "2"},
                             extra_args=("--game", "501"), end=170)
    assert [live(r) for r in rounds] == [[(1, "S20"), (2, "S5"), (3, "S4")]]
    assert remaining(texts) == "472"


def test_a_dart_replaced_in_history_and_pulled_last_is_not_a_new_round(tmp_path, monkeypatch):
    def frames(i):
        if i < 16:
            return [S20, S13, S5]
        return [S5] if i < 60 else []

    rounds, texts = run_loop(tmp_path, monkeypatch, frames, {},
                             on_frame=history_at(10, delete("S5"), add("t5")), end=100)
    assert [live(r) for r in rounds] == [[(1, "S20"), (2, "S13"), (3, "T5")]]


def test_a_round_replaced_whole_in_history_still_ends(tmp_path, monkeypatch):
    def frames(i):
        if i < 14:
            return [S20, S13, S5]
        return [] if i < 30 else [seen("S1", 150), seen("S2", 250), seen("S3", 350)]

    rounds, texts = run_loop(
        tmp_path, monkeypatch, frames, {}, end=60,
        on_frame=history_at(10, delete("S20"), delete("S13"), delete("S5"),
                            add("t20"), add("t1"), add("t5")))
    assert [live(r) for r in rounds] == [[(1, "T20"), (2, "T1"), (3, "T5")],
                                         [(1, "S1"), (2, "S2"), (3, "S3")]]


def test_x_takes_the_number_of_a_fourth_dart(tmp_path, monkeypatch):
    # A dart added in History and one the model confirms before the next read.
    rounds, texts = run_loop(tmp_path, monkeypatch,
                             lambda i: [S20, S13] + ([S5] if i >= 8 else []),
                             {20: "x", 21: "4"}, on_frame=history_at(10, add("t1")),
                             refresh=1e9)
    assert "remove which dart?  1=S20  2=S13  3=T1  4=S5   ESC=cancel" in texts
    assert [live(r) for r in rounds] == [[(1, "S20"), (2, "S13"), (3, "T1")]]
    assert gone(rounds[0]) == ["S5"]


def test_x_with_the_record_off(tmp_path, monkeypatch):
    def broken(*args, **kwargs):
        raise OSError("no disk")

    monkeypatch.setattr(recorder, "Record", broken)
    rounds, texts = run_loop(tmp_path, monkeypatch, three_then_a_fourth, {10: "x", 11: "2"})
    assert rounds == []
    assert "removed S13" in texts
    assert "dart 3: S4" in texts


def test_a_missed_dart_prompt_stays_open_across_a_history_edit(tmp_path, monkeypatch):
    def history(i, edit):
        if i == 12:
            edit(delete_s13)

    rounds, texts = run_loop(tmp_path, monkeypatch, lambda i: [S20, S13],
                             {10: " ", 14: "s", 15: "4", 16: ENTER}, on_frame=history)
    assert "removed S13" in texts
    assert "missed dart: s4_   ENTER=record ESC=cancel" in texts
    assert live(rounds[0]) == [(1, "S20"), (2, "S4")]


# -- the round's picture ----------------------------------------------------

BARS = [(60, 100), (200, 300), (360, 100), (500, 350)]      # away from the tips


def camera_picture(*bars):
    frame = np.full((480, 640, 3), 128, np.uint8)
    for n in bars:
        x, y = BARS[n]
        frame[y:y + 10, x:x + 40] = 20
    return frame


def bars_in(round_, tmp_path):
    (path,) = (tmp_path / "frames").glob(f"*/round_{round_['id']}.jpg")
    image = cv2.imread(str(path))
    for x, y in ((100, 200), (200, 200), (300, 200)):    # where markers are drawn
        assert abs(image[y - 10:y + 11, x - 10:x + 11].astype(int) - 128).max() < 8
    return [n for n, (x, y) in enumerate(BARS) if image[y + 5, x + 20].mean() < 60]


def test_the_round_picture_shows_a_dart_the_model_missed(tmp_path, monkeypatch):
    def frames(i):
        return [S20] if i < 30 else []

    def pixels(i):
        if i >= 30:
            return camera_picture()
        return camera_picture(0, 1) if i >= 15 else camera_picture(0)

    end = 40 + config.EMPTY_FRAME_REMOVAL_THRESHOLD
    rounds, _ = run_loop(tmp_path, monkeypatch, frames, {}, end=end, pixels=pixels)
    assert [live(r) for r in rounds] == [[(1, "S20")]]
    assert bars_in(rounds[0], tmp_path) == [0, 1]


def test_darts_pulled_one_by_one_keep_the_full_picture(tmp_path, monkeypatch):
    def left(i):
        return 3 if i < 15 else 2 if i < 20 else 1 if i < 25 else 0

    end = 40 + config.EMPTY_FRAME_REMOVAL_THRESHOLD
    rounds, _ = run_loop(tmp_path, monkeypatch, lambda i: [S20, S13, S5][:left(i)], {},
                         end=end, pixels=lambda i: camera_picture(*range(left(i))))
    assert [live(r) for r in rounds] == [[(1, "S20"), (2, "S13"), (3, "S5")]]
    assert bars_in(rounds[0], tmp_path) == [0, 1, 2]


def test_reset_leaves_the_round_picture_alone(tmp_path, monkeypatch):
    rounds, _ = run_loop(tmp_path, monkeypatch, lambda i: [S20] if i < 12 else [], {12: "r"},
                         pixels=lambda i: camera_picture(0) if i < 12 else camera_picture(1))
    assert bars_in(rounds[0], tmp_path) == [0]


def test_a_typed_dart_keeps_the_picture_taken_at_space(tmp_path, monkeypatch):
    # The darts are being pulled as ENTER is pressed; the third bar is the missed one.
    def frames(i):
        if i < 16:
            return [S20, S13]
        return [S20] if i < 20 else []

    def pixels(i):
        if i < 16:
            return camera_picture(0, 1, 2)
        return camera_picture(0, 2) if i < 20 else camera_picture()

    rounds, _ = run_loop(tmp_path, monkeypatch, frames,
                         {10: " ", 13: "s", 14: "4", 16: ENTER}, pixels=pixels)
    assert live(rounds[0]) == [(1, "S20"), (2, "S13"), (3, "S4")]
    assert bars_in(rounds[0], tmp_path) == [0, 1, 2]


def test_a_darts_frame_and_the_round_picture_of_it_are_the_same_bytes(tmp_path, monkeypatch):
    # History tells by this that a missed dart was already up when a dart was scored
    rounds, _ = run_loop(tmp_path, monkeypatch, lambda i: [S20], {},
                         pixels=lambda i: camera_picture(0, 1))
    (dart,) = rounds[0]["darts"]
    (picture,) = (tmp_path / "frames").glob(f"*/round_{rounds[0]['id']}.jpg")
    assert (tmp_path / dart["frame_path"]).read_bytes() == picture.read_bytes()


# -- picture warnings on the live state ----------------------------------

class FakeCheck:
    def __init__(self):
        self.showing = [SimpleNamespace(text="moved", fix="recalibrate")]
        self.dismissed = 0

    def frame(self, image):
        pass

    def problems(self):
        return list(self.showing)

    def dismiss(self):
        self.dismissed += 1
        self.showing = []

    def draw(self, display):
        pass

    def close(self):
        pass


def test_a_warning_reaches_the_hub_and_a_dismissal_the_check(tmp_path, monkeypatch):
    check, hubs, seen = FakeCheck(), [], {}

    def on_frame(i, edit):
        def warnings():
            return json.loads(hubs[0].wait_state(0, 0)[1])["warnings"]

        if i == 5:
            seen["before"] = warnings()
            seen["ok"] = hubs[0].dismiss_warnings()
            seen["at once"] = warnings()
        elif i == 10:
            seen["later"] = warnings()

    run_loop(tmp_path, monkeypatch, lambda i: [], {}, on_frame=on_frame, check=check, hubs=hubs)
    assert seen == {"before": [{"text": "moved", "fix": "recalibrate"}], "ok": True,
                    "at once": [], "later": []}
    assert check.dismissed == 1


def test_without_a_picture_check_there_is_nothing_to_dismiss(tmp_path, monkeypatch):
    hubs, seen = [], {}

    def on_frame(i, edit):
        if i == 5:
            seen["ok"] = hubs[0].dismiss_warnings()
            seen["warnings"] = json.loads(hubs[0].wait_state(0, 0)[1])["warnings"]

    run_loop(tmp_path, monkeypatch, lambda i: [], {}, on_frame=on_frame, hubs=hubs)
    assert seen == {"ok": False, "warnings": []}


def test_the_scorer_opens_the_live_page(tmp_path, monkeypatch, capsys):
    opened = []
    run_loop(tmp_path, monkeypatch, lambda i: [], {}, end=3, hubs=[], browser=opened)
    url = f"http://127.0.0.1:{config.WEB_PORT}/"
    assert opened == [url + "live"]
    out = capsys.readouterr().out
    assert f"Live: {url}live" in out and f"History: {url}" in out


def test_the_start_up_lines_name_every_overlay_page(tmp_path, monkeypatch, capsys):
    run_loop(tmp_path, monkeypatch, lambda i: [], {}, end=3, hubs=[])
    url = f"http://127.0.0.1:{config.WEB_PORT}/"
    lines = capsys.readouterr().out.splitlines()
    assert f"Overlay: {url}overlay   scoreboard: {url}overlay/score" in lines
    assert f"Neon board: {url}overlay/neon" in lines


@pytest.mark.parametrize("wires, line", [
    (np.zeros((20, 2)), "Number wires: as measured on the board."),
    (None, "Number wires: evenly spaced (uv run calibrate --auto measures them)."),
])
def test_start_up_says_which_number_wires_are_used(tmp_path, monkeypatch, capsys, wires, line):
    mapping = board.BoardMapping(np.eye(3), wires=wires)
    run_loop(tmp_path, monkeypatch, lambda i: [], {}, end=1, mapping=mapping)
    assert f"{line}\n" in capsys.readouterr().out
