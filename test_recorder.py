"""Tests for the scorer's write-only view of the record."""

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from dartscorer import config  # noqa: E402
from dartscorer.record import Record  # noqa: E402
from dartscorer.recorder import SessionRecorder  # noqa: E402

FRAME = np.zeros((40, 60, 3), np.uint8)


def det(seg="S9", tip=(100.4, 50.6), yolo=0.9, geo=1.0):
    return {"segment": seg, "tip": (int(tip[0]), int(tip[1])), "tip_f": tip,
            "yolo_confidence": yolo, "confidence": geo}


def make(tmp_path, **kw):
    out = []
    rec = SessionRecorder(tmp_path / "r.db", tmp_path / "frames", out=out.append, **kw)
    return rec, out


def peek(tmp_path):
    return Record(tmp_path / "r.db")


def test_start_closes_stale_session_and_opens_new(tmp_path):
    r = Record(tmp_path / "r.db")
    old = r.start_session("old.pt", "tip")
    r.close()
    rec, out = make(tmp_path)
    sid = rec.start("w.pt", "tip")
    assert sid is not None and sid != old and rec.session_id == sid
    p = peek(tmp_path)
    sessions = {s["id"]: s for s in p.list_sessions()}
    p.close()
    assert sessions[old]["ended_at"] is not None
    assert sessions[sid]["ended_at"] is None
    assert out == []


def test_three_darts_make_one_round_then_round_over_starts_another(tmp_path):
    rec, _ = make(tmp_path)
    sid = rec.start("w.pt", "tip")
    for _ in range(3):
        assert rec.dart_scored(det(), FRAME) is not None
    rec.round_over()
    rec.round_over()          # no darts since: must not create an empty round
    assert rec.dart_scored(det("S5"), FRAME) is not None
    p = peek(tmp_path)
    s = p.get_session(sid)
    p.close()
    assert [r["number"] for r in s["rounds"]] == [2, 1]
    assert sorted(len(r["darts"]) for r in s["rounds"]) == [1, 3]


def test_dart_fields_and_frame_saved(tmp_path):
    rec, _ = make(tmp_path)
    sid = rec.start("w.pt", "tip")
    did = rec.dart_scored({**det(), "geo_agrees": False}, FRAME)
    p = peek(tmp_path)
    d = p.get_dart(did)
    p.close()
    assert d["tip_x"] == 100.4 and d["tip_y"] == 50.6
    assert d["model_segment"] == "S9" and d["geo_agrees"] in (0, False)
    assert d["frame_path"].startswith("frames/") and "\\" not in d["frame_path"]
    assert (tmp_path / d["frame_path"]).is_file()
    assert (tmp_path / "frames" / str(sid)).is_dir()


def test_tip_used_when_no_tip_f(tmp_path):
    rec, _ = make(tmp_path)
    rec.start("w.pt", "tip")
    d = det()
    del d["tip_f"]
    did = rec.dart_scored(d, None)
    p = peek(tmp_path)
    got = p.get_dart(did)
    p.close()
    assert got["tip_x"] == 100 and got["frame_path"] is None


def test_frame_none_or_unwritable_still_records_dart(tmp_path):
    (tmp_path / "afile").write_text("x")
    rec, out = make(tmp_path)
    rec._frames_dir = tmp_path / "afile"
    rec.start("w.pt", "tip")
    did = rec.dart_scored(det(), FRAME)
    assert did is not None
    p = peek(tmp_path)
    assert p.get_dart(did)["frame_path"] is None
    p.close()
    assert rec.dart_scored(det(), None) is not None
    assert rec.dart_scored(det(), FRAME) is not None     # still enabled
    assert out == []


def test_confirm_last_and_correct_last(tmp_path):
    rec, _ = make(tmp_path)
    rec.start("w.pt", "tip")
    did = rec.dart_scored(det(), FRAME)
    assert rec.confirm_last() is True
    p = peek(tmp_path)
    assert p.get_dart(did)["status"] == "confirmed"
    assert rec.correct_last("s12") is True
    d = p.get_dart(did)
    p.close()
    assert d["status"] == "corrected" and d["segment"] == "S12" and d["model_segment"] == "S9"


def test_refusal_prints_one_line_and_keeps_working(tmp_path):
    rec, out = make(tmp_path)
    rec.start("w.pt", "tip")
    rec.dart_scored(det(), FRAME)
    assert rec.correct_last("zz") is False
    assert len(out) == 1 and out[0].startswith("record: ")
    assert rec.dart_scored(det("S5"), FRAME) is not None
    assert len(out) == 1


def test_confirm_last_refused_after_page_corrected_it(tmp_path):
    rec, out = make(tmp_path)
    rec.start("w.pt", "tip")
    did = rec.dart_scored(det(), FRAME)
    other = peek(tmp_path)
    other.correct(did, "t20")
    other.close()
    assert rec.confirm_last() is False
    assert len(out) == 1 and out[0].startswith("record: ")


def test_last_dart_survives_round_over(tmp_path):
    rec, _ = make(tmp_path)
    rec.start("w.pt", "tip")
    did = rec.dart_scored(det(), FRAME)
    rec.round_over()
    assert rec.last_dart_id == did
    assert rec.confirm_last() is True


def test_nothing_to_confirm_is_silent(tmp_path):
    rec, out = make(tmp_path)
    rec.start("w.pt", "tip")
    assert rec.confirm_last() is False and rec.correct_last("t20") is False
    assert out == []


def test_database_failure_disables_quietly(tmp_path):
    (tmp_path / "blocker").write_text("x")
    out = []
    rec = SessionRecorder(tmp_path / "blocker" / "r.db", tmp_path / "frames", out=out.append)
    assert rec.start("w.pt", "tip") is None
    assert len(out) == 1 and out[0].startswith("record: disabled (")
    assert out[0].endswith(") — scoring continues")
    assert rec.dart_scored(det(), FRAME) is None
    assert rec.confirm_last() is False
    rec.round_over()
    rec.end()
    assert len(out) == 1


def test_end_sets_ended_at_and_is_idempotent(tmp_path):
    rec, out = make(tmp_path)
    sid = rec.start("w.pt", "tip")
    rec.end()
    rec.end()
    p = peek(tmp_path)
    ended = [s for s in p.list_sessions() if s["id"] == sid][0]["ended_at"]
    p.close()
    assert ended is not None and out == []


def test_scorer_no_longer_has_log_verdict():
    from dartscorer import scorer
    assert not hasattr(scorer, "log_verdict")
    assert not hasattr(config, "VERIFIED_LOG")
    assert not hasattr(config, "VERIFIED_FRAMES_DIR")


def test_unscoreable_dart_is_refused_without_side_effects(tmp_path):
    rec, out = make(tmp_path)
    rec.start("w.pt", "tip")
    assert rec.dart_scored(det("unknown"), FRAME) is None
    assert len(out) == 1 and out[0].startswith("record: ")
    assert rec.last_dart_id is None
    db = peek(tmp_path)
    assert db.get_session(rec.session_id)["rounds"] == []
    assert rec.dart_scored(det("S9"), FRAME) is not None
    assert len(out) == 1
    session = peek(tmp_path).get_session(rec.session_id)
    assert [r["number"] for r in session["rounds"]] == [1]


def test_confirm_after_refused_dart_does_not_touch_previous_dart(tmp_path):
    rec, out = make(tmp_path)
    rec.start("w.pt", "tip")
    first = rec.dart_scored(det("S9"), FRAME)
    rec.dart_scored(det("unknown"), FRAME)
    assert rec.confirm_last() is False
    assert peek(tmp_path).get_dart(first)["status"] == "unreviewed"


# -- board position -----------------------------------------------------------

from dartscorer.recorder import board_position  # noqa: E402


def test_board_position_from_mapping():
    cx, cy = config.CANONICAL_CENTER
    assert board_position((cx + 10, cy - 103), np.eye(3)) == (10.0, -103.0)


def test_board_position_none_without_mapping_or_on_error():
    class Broken:
        def to_board(self, point):
            raise RuntimeError("boom")
    assert board_position((1, 2), None) is None
    assert board_position((1, 2), Broken()) is None


@pytest.mark.parametrize("out", [(float("nan"), 1.0), (1.0, float("inf")), (float("-inf"), float("nan"))])
def test_board_position_none_unless_finite(monkeypatch, out):
    import dartscorer.recorder as recorder_mod
    monkeypatch.setattr(recorder_mod, "apply_homography", lambda tip, mapping: out)
    assert board_position((1, 2), np.eye(3)) is None


def test_dart_scored_stores_board_position(tmp_path):
    cx, cy = config.CANONICAL_CENTER
    rec, _ = make(tmp_path, mapping=np.eye(3))
    rec.start("w.pt", "tip")
    rec.dart_scored(det(tip=(cx + 10.0, cy - 103.0)), FRAME)
    rec.end()
    dart = peek(tmp_path).get_dart(1)
    assert (dart["board_x_mm"], dart["board_y_mm"]) == (10.0, -103.0)


def test_dart_recorded_with_null_board_when_mapping_missing(tmp_path):
    rec, _ = make(tmp_path)
    rec.start("w.pt", "tip")
    rec.dart_scored(det(), FRAME)
    rec.end()
    dart = peek(tmp_path).get_dart(1)
    assert dart["board_x_mm"] is None and dart["board_y_mm"] is None


def test_current_round_darts_follows_the_round(tmp_path):
    rec, out = make(tmp_path)
    rec.start("w.pt", "tip")
    assert rec.current_round_darts() == []
    rec.dart_scored(det("S9"), FRAME)
    rec.dart_scored(det("T20"), FRAME)
    assert [d["segment"] for d in rec.current_round_darts()] == ["S9", "T20"]
    other = peek(tmp_path)
    other.correct(rec.last_dart_id, "d16")
    other.close()
    assert [d["segment"] for d in rec.current_round_darts()] == ["S9", "D16"]
    rec.round_over()
    assert rec.current_round_darts() == []
    assert out == []


def test_current_round_darts_is_none_when_disabled(tmp_path):
    rec = SessionRecorder(tmp_path / "no" / "x" / "r.db", tmp_path / "frames", out=lambda s: None)
    rec._disabled = True
    out = []
    rec._out = out.append
    assert rec.current_round_darts() is None
    assert out == []


def test_read_failure_does_not_disable_writing(tmp_path, monkeypatch):
    rec, out = make(tmp_path)
    rec.start("w.pt", "tip")
    rec.dart_scored(det("S9"), FRAME)
    calls = {"n": 0}
    real = Record.round_darts

    def flaky(self, round_id):
        calls["n"] += 1
        raise RuntimeError("disk on fire")

    monkeypatch.setattr(Record, "round_darts", flaky)
    assert rec.current_round_darts() is None
    assert rec.current_round_darts() is None
    assert len([o for o in out if o.startswith("record: ")]) == 1
    monkeypatch.setattr(Record, "round_darts", real)
    assert rec.dart_scored(det("S5"), FRAME) is not None
    assert [d["segment"] for d in rec.current_round_darts()] == ["S9", "S5"]


def test_dart_typed_records_an_added_dart_with_its_frame(tmp_path):
    rec, out = make(tmp_path)
    rec.start("w.pt", "tip")
    rec.dart_scored(det("S9"), FRAME)
    did = rec.dart_typed("t20", FRAME)
    assert did is not None and rec.last_dart_id == did and out == []
    darts = rec.current_round_darts()
    assert [d["segment"] for d in darts] == ["S9", "T20"]
    assert darts[1]["status"] == "added" and darts[1]["tip_x"] is None
    assert (tmp_path / darts[1]["frame_path"]).exists()


def test_dart_typed_starts_the_round_when_it_is_the_first_dart(tmp_path):
    rec, out = make(tmp_path)
    rec.start("w.pt", "tip")
    assert rec.dart_typed("m", FRAME) is not None
    assert [d["segment"] for d in rec.current_round_darts()] == ["MISS"]


def test_dart_typed_refusal_prints_one_line_and_leaves_no_dart_to_confirm(tmp_path):
    rec, out = make(tmp_path)
    rec.start("w.pt", "tip")
    rec.dart_scored(det("S9"), FRAME)
    assert rec.dart_typed("zz", FRAME) is None
    assert len(out) == 1 and out[0].startswith("record: ")
    assert rec.last_dart_id is None
    assert rec.confirm_last() is False      # y must not touch the previous dart
    assert len(rec.current_round_darts()) == 1
    assert rec.dart_typed("d16", FRAME) is not None     # still working


def test_dart_typed_refused_as_first_dart_opens_no_round(tmp_path):
    rec, out = make(tmp_path)
    rec.start("w.pt", "tip")
    assert rec.dart_typed("zz", FRAME) is None
    assert rec.current_round_darts() == []
    assert not list((tmp_path / "frames").rglob("*.jpg"))


def test_dart_typed_is_silent_when_the_record_is_disabled(tmp_path):
    rec, out = make(tmp_path)
    assert rec.dart_typed("t20", FRAME) is None          # never started


def test_delete_dart_removes_it_from_the_round(tmp_path):
    rec, out = make(tmp_path)
    rec.start("w.pt", "tip")
    first = rec.dart_scored(det("S20"), FRAME)
    second = rec.dart_scored(det("S13"), FRAME)
    assert rec.delete_dart(first) is True
    assert [d["id"] for d in rec.current_round_darts()] == [second]
    assert rec.last_dart_id == second and out == []


def test_delete_dart_twice_prints_one_line_and_scoring_continues(tmp_path):
    rec, out = make(tmp_path)
    rec.start("w.pt", "tip")
    did = rec.dart_scored(det(), FRAME)
    assert rec.delete_dart(did) is True
    assert rec.delete_dart(did) is False
    assert len(out) == 1 and out[0].startswith("record: ")
    assert rec.dart_scored(det("S5"), FRAME) is not None


def test_delete_last_dart_leaves_nothing_to_confirm(tmp_path):
    rec, out = make(tmp_path)
    rec.start("w.pt", "tip")
    did = rec.dart_scored(det(), FRAME)
    rec.delete_dart(did)
    assert rec.last_dart_id is None
    assert rec.confirm_last() is False and rec.correct_last("t20") is False
    rec.last_dart_id = did                  # a refusal clears it too
    assert rec.delete_dart(did) is False and rec.last_dart_id is None


def test_delete_dart_none_is_false_and_silent(tmp_path):
    rec, out = make(tmp_path)
    assert rec.delete_dart(1) is False      # not started: no record
    rec.start("w.pt", "tip")
    assert rec.delete_dart(None) is False and out == []


# -- the round's picture ----------------------------------------------------

def round_file(tmp_path, rec):
    return tmp_path / "frames" / str(rec.session_id) / f"round_{rec._round_id}.jpg"


def test_round_picture_is_saved_and_replaced(tmp_path):
    rec, out = make(tmp_path)
    rec.start("w.pt", "tip")
    rec.dart_scored(det(), FRAME)
    assert rec.save_round_picture(FRAME) is True
    path = round_file(tmp_path, rec)
    assert cv2.imread(str(path)).shape == FRAME.shape
    assert rec.save_round_picture(np.full((30, 50, 3), 200, np.uint8)) is True
    assert cv2.imread(str(path)).shape == (30, 50, 3)
    assert [p.name for p in path.parent.iterdir() if not p.name.startswith("r1_")] == [path.name]
    assert out == []


def test_round_picture_needs_an_open_round(tmp_path):
    rec, _ = make(tmp_path)
    assert rec.save_round_picture(FRAME) is False
    rec.start("w.pt", "tip")
    assert rec.save_round_picture(FRAME) is False
    rec.dart_scored(det(), FRAME)
    rec.round_over()
    assert rec.save_round_picture(FRAME) is False


def test_round_picture_failure_is_raised_and_the_record_goes_on(tmp_path):
    (tmp_path / "frames").write_text("in the way")
    rec, out = make(tmp_path)
    rec.start("w.pt", "tip")
    rec.dart_scored(det(), FRAME)
    with pytest.raises(OSError):
        rec.save_round_picture(FRAME)
    assert rec.dart_scored(det("S5"), FRAME) is not None and out == []
