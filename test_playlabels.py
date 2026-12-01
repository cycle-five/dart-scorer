"""Tests for the play-frame label store, filters, queue and check."""

import json

import numpy as np
import pytest

from dartscorer import config, playlabels
from dartscorer.playlabels import LabelError
from dartscorer.record import NotFound


def dart(**kw):
    d = {"id": 1, "round_id": 1, "session_id": 1, "round_number": 1, "position": 1,
         "status": "unreviewed", "segment": "S20", "model_segment": "S20", "name": "Single 20",
         "model_name": "Single 20", "geo_confidence": 1.0, "geo_agrees": True,
         "flag": None, "tip_x": None, "tip_y": None, "frame_path": "frames/1/a.jpg",
         "created_at": 500.0, "has_frame": True}
    d.update(kw)
    return d


def round_of(*darts, started=100.0):
    return {"id": 1, "session_id": 1, "number": 1, "started_at": 110.0,
            "session_started_at": started, "darts": list(darts)}


# -- the file ---------------------------------------------------------

def test_read_labels_newest_wins_and_cleared_drops(tmp_path):
    p = tmp_path / "l.jsonl"
    playlabels.append_label(p, {"dart_id": 7, "state": "labelled", "tips": []})
    playlabels.append_label(p, {"dart_id": 7, "state": "excluded", "tips": []})
    assert playlabels.read_labels(p)[7]["state"] == "excluded"
    playlabels.append_label(p, {"dart_id": 7, "state": "cleared", "tips": []})
    assert playlabels.read_labels(p) == {}


def test_read_labels_skips_bad_lines(tmp_path):
    p = tmp_path / "l.jsonl"
    p.write_text('{"dart_id": 1, "state": "labelled", "tips": [], "width": 10, "height": 8, '
                 '"frame": "f.jpg", "taken_at": 1.5, "round_id": 1}\nnot json\n'
                 '{"no": "id"}\n{"dart_id": 2, "sta')
    assert set(playlabels.read_labels(p)) == {1}


def test_read_labels_without_a_file_is_empty(tmp_path):
    assert playlabels.read_labels(tmp_path / "none.jsonl") == {}


def test_append_label_creates_the_directory_and_one_line(tmp_path):
    p = tmp_path / "deep" / "l.jsonl"
    playlabels.append_label(p, {"dart_id": 1, "state": "excluded", "tips": []})
    lines = p.read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["dart_id"] == 1


def test_append_after_a_torn_line_keeps_the_new_line_whole(tmp_path):
    p = tmp_path / "l.jsonl"
    p.write_text('{"dart_id": 2, "sta')
    playlabels.append_label(p, {"dart_id": 3, "state": "excluded", "tips": []})
    assert set(playlabels.read_labels(p)) == {3}


def test_labels_path_for_sits_beside_the_database(tmp_path):
    assert playlabels.labels_path_for(tmp_path / "x.db") == tmp_path / config.RECORD_LABELS_NAME


# -- filters ----------------------------------------------------------

@pytest.mark.parametrize("name, status, geo, agrees, want", [
    ("all", "unreviewed", 1.0, True, True),
    ("reviewed", "unreviewed", 1.0, True, False), ("reviewed", "confirmed", 1.0, True, True),
    ("wrong", "confirmed", 0.1, True, False), ("wrong", "corrected", 1.0, True, True),
    ("wrong", "deleted", 1.0, True, True), ("wrong", "added", None, None, True),
    ("unsure", "unreviewed", 0.5, True, True), ("unsure", "unreviewed", 1.0, False, True),
    ("unsure", "unreviewed", 1.0, True, False), ("unsure", "added", None, None, False),
    ("unsure_right", "confirmed", 0.5, True, True), ("unsure_right", "corrected", 0.5, True, False),
    ("unsure_wrong", "corrected", 0.5, True, True), ("unsure_wrong", "deleted", 1.0, False, True),
    ("unsure_wrong", "confirmed", 0.5, True, False), ("unsure_wrong", "added", None, None, False),
])
def test_matches(name, status, geo, agrees, want):
    d = dart(status=status, geo_confidence=geo, geo_agrees=agrees)
    assert playlabels.matches(name, d) is want


def test_matches_unknown_filter_raises():
    with pytest.raises(LabelError):
        playlabels.matches("nope", dart())


def test_queue_lists_whole_rounds_that_hold_a_match():
    rows = [
        dart(id=5, round_id=3, round_number=3, status="corrected", has_frame=False),
        dart(id=4, round_id=2, round_number=2, status="unreviewed"),
        dart(id=2, round_id=1, round_number=1, status="corrected"),
        dart(id=1, round_id=1, round_number=1, status="unreviewed"),
    ]
    q = playlabels.queue(rows, {}, "wrong")
    assert q["filter"] == "wrong"
    assert q["rounds"] == [{"id": 1, "session_id": 1, "number": 1, "frames": 2, "done": 0}]
    f = "frames/1/a.jpg"
    labels = {2: {"state": "labelled", "frame": f}, 1: {"state": "excluded", "frame": f}}
    q = playlabels.queue(rows, labels, "wrong")
    assert q["rounds"][0]["done"] == 2
    assert q["counts"] == {"rounds": 1, "frames": 2, "labelled": 1, "excluded": 1}
    # a line written for another picture does not count, in the list or the counts
    stale = {2: {"state": "labelled", "frame": "frames/9/old.jpg"}, 1: {"state": "excluded", "frame": f}}
    q = playlabels.queue(rows, stale, "wrong")
    assert q["rounds"][0]["done"] == 1
    assert q["counts"] == {"rounds": 1, "frames": 2, "labelled": 0, "excluded": 1}
    assert [r["id"] for r in playlabels.queue(rows, {}, "all")["rounds"]] == [2, 1]
    with pytest.raises(LabelError):
        playlabels.queue([], {}, "nope")


# -- parse_save -------------------------------------------------------

@pytest.mark.parametrize("body", [
    {}, {"state": "nope"}, {"state": "labelled", "tips": [], "width": 0, "height": 5},
    {"state": "labelled", "tips": [], "width": True, "height": 5},
    {"state": "labelled", "tips": [[1, 2, 3]], "width": 10, "height": 10},
    {"state": "labelled", "tips": [[10, 2]], "width": 10, "height": 10},
    {"state": "labelled", "tips": [[float("nan"), 2]], "width": 10, "height": 10},
    {"state": "labelled", "tips": [["1", 2]], "width": 10, "height": 10},
    {"state": "labelled", "tips": [[1, 1]] * 13, "width": 10, "height": 10},
    {"state": "labelled", "tips": "x", "width": 10, "height": 10},
    {"state": "labelled", "tips": [[-1, 2]], "width": 10, "height": 10},
    {"state": "labelled", "tips": [], "width": 10001, "height": 10},
    [],
])
def test_parse_save_rejects(body):
    with pytest.raises(LabelError):
        playlabels.parse_save(body)


def test_parse_save_accepts_an_empty_labelled_frame_and_excluded():
    assert playlabels.parse_save({"state": "labelled", "tips": [], "width": 10, "height": 8}) == {
        "state": "labelled", "tips": [], "width": 10, "height": 8}
    out = playlabels.parse_save({"state": "labelled", "tips": [[1.5, 2], [9, 7.9]],
                                 "width": 10, "height": 8})
    assert out["tips"] == [(1.5, 2.0), (9.0, 7.9)]
    for state in ("excluded", "cleared"):
        assert playlabels.parse_save({"state": state}) == {
            "state": state, "tips": [], "width": None, "height": None}


# -- check ------------------------------------------------------------

def test_check_pairs_clicks_with_model_tips_nearest_first():
    d1 = dart(id=1, tip_x=100, tip_y=100)
    d2 = dart(id=2, tip_x=500, tip_y=500, position=2)
    d3 = dart(id=3, tip_x=900, tip_y=900, position=3)
    d4 = dart(id=4, tip_x=300, tip_y=300, status="deleted")
    out = playlabels.check(d2, [d1, d2, d3, d4], [(503, 504), (101, 100), (700, 700)], 1000)
    assert out["calibrated"] is False and out["tips"] == 3 and out["expected"] == 2
    assert [x["dart_id"] for x in out["darts"]] == [1, 2]
    assert out["darts"][0]["click"] == [101, 100] and out["darts"][0]["error_px"] == 1.0
    assert out["darts"][1]["click"] == [503, 504] and out["darts"][1]["error_px"] == 5.0
    assert out["darts"][0]["model"] == [100, 100]
    assert out["extra"] == [[700, 700]]
    for x in out["darts"]:
        assert x["error_mm"] is None and x["click_segment"] is None and x["agrees"] is None


def test_check_reports_a_dart_with_no_click_near_it():
    d1 = dart(id=1, tip_x=100, tip_y=100)
    out = playlabels.check(d1, [d1], [(400, 400)], 1000)
    assert out["darts"][0]["click"] is None and out["darts"][0]["error_px"] is None
    assert out["extra"] == [[400, 400]]


def test_check_expected_is_none_for_a_deleted_frame_dart():
    d = dart(id=1, tip_x=1, tip_y=1, status="deleted")
    assert playlabels.check(d, [d], [], 100)["expected"] is None


def test_check_with_a_mapping_gives_mm_and_the_bed():
    from dartscorer.board import BoardMapping
    cx, cy = config.CANONICAL_CENTER
    d = dart(id=1, tip_x=cx, tip_y=cy - 103, segment="S20")
    m = BoardMapping(np.eye(3))
    out = playlabels.check(d, [d], [(cx, cy - 100)], 1000, mapping=m)
    row = out["darts"][0]
    assert out["calibrated"] is True
    assert row["click_segment"] == "T20" and row["agrees"] is False
    assert row["error_mm"] == pytest.approx(3.0)
    near = dart(id=1, tip_x=cx, tip_y=cy - 5, segment="S_BULL")
    out = playlabels.check(near, [near], [(cx, cy)], 1000, mapping=m)
    assert out["darts"][0]["click_segment"] == "D_BULL"


def test_check_survives_a_mapping_that_raises():
    d = dart(id=1, tip_x=100, tip_y=100)
    out = playlabels.check(d, [d], [(101, 100)], 1000, mapping=object())
    assert out["calibrated"] is False
    assert out["darts"][0]["error_px"] == 1.0 and out["darts"][0]["error_mm"] is None


# -- round_view -------------------------------------------------------

def _mixed_round(**kw):
    return round_of(
        dart(id=1, status="confirmed", position=1, tip_x=1, tip_y=2),
        dart(id=2, status="deleted", position=None, tip_x=3, tip_y=4),
        dart(id=3, status="added", position=2, frame_path=None, has_frame=False),
        dart(id=4, status="unreviewed", position=3, tip_x=5, tip_y=6), **kw)


def test_round_view_with_deleted_and_added_darts():
    v = playlabels.round_view(_mixed_round(), {})
    assert [f["dart_id"] for f in v["frames"]] == [1, 2, 4]
    assert [f["expected"] for f in v["frames"]] == [1, None, 3]
    assert [f["dart_id"] for f in v["frameless"]] == [3]
    assert v["frameless"][0]["position"] == 2
    assert set(v["frameless"][0]) == {"dart_id", "position", "name", "status"}
    for f in v["frames"]:
        assert "tip_x" not in f and "tip_y" not in f and f["label"] is None
    assert set(v) == {"id", "session_id", "number", "started_at", "calibrated",
                      "frames", "frameless"}


def test_round_view_calibrated_only_for_sessions_after_the_calibration():
    from dartscorer.board import BoardMapping
    m = BoardMapping(np.eye(3))
    r = round_of(dart(), started=100.0)
    assert playlabels.round_view(r, {}, m, 50.0)["calibrated"] is True
    assert playlabels.round_view(r, {}, m, 150.0)["calibrated"] is False
    assert playlabels.round_view(r, {}, m, None)["calibrated"] is False
    assert playlabels.round_view(r, {}, None, 50.0)["calibrated"] is False


def test_round_view_attaches_a_label_with_a_check_only_when_labelled():
    r = round_of(dart(id=1, tip_x=10, tip_y=10), dart(id=2, position=2, tip_x=50, tip_y=50))
    labels = {1: {"dart_id": 1, "state": "labelled", "frame": "frames/1/a.jpg", "width": 100, "height": 100, "timestamp": 9.0,
                  "tips": [{"x": 11, "y": 10, "segment": None}]},
              2: {"dart_id": 2, "state": "excluded", "frame": "frames/1/a.jpg", "width": None, "height": None,
                  "timestamp": 9.5, "tips": []}}
    v = playlabels.round_view(r, labels)
    a, b = v["frames"]
    assert a["label"]["state"] == "labelled" and a["label"]["tips"] == [[11, 10]]
    assert a["label"]["timestamp"] == 9.0 and a["label"]["check"]["tips"] == 1
    assert b["label"]["state"] == "excluded" and b["label"]["check"] is None


def test_round_view_ignores_a_line_for_another_picture():
    r = round_of(dart(id=1, tip_x=10, tip_y=10))
    labels = {1: {"dart_id": 1, "state": "labelled", "frame": "frames/7/other.jpg", "width": 100,
                  "height": 100, "timestamp": 9.0, "tips": [{"x": 11, "y": 10, "segment": None}]}}
    assert playlabels.round_view(r, labels)["frames"][0]["label"] is None


# -- save -------------------------------------------------------------

def test_save_writes_one_line_and_returns_the_entry(tmp_path):
    p = tmp_path / "l.jsonl"
    r = round_of(
        dart(id=1, status="confirmed", segment="S20", tip_x=100, tip_y=100, created_at=400.0),
        dart(id=2, position=2, status="unreviewed", segment="S5", tip_x=500, tip_y=500,
             created_at=500.5, frame_path="frames/1/b.jpg"))
    entry = playlabels.save(
        p, r, 2, {"state": "labelled", "tips": [[101, 100], [503, 504]], "width": 1000,
                  "height": 800}, now=lambda: 777.0)
    lines = p.read_text().splitlines()
    assert len(lines) == 1
    line = json.loads(lines[0])
    assert line["source"] == "click" and line["state"] == "labelled"
    assert line["frame"] == "frames/1/b.jpg" and line["taken_at"] == 500.5
    assert (line["width"], line["height"]) == (1000, 800)
    assert (line["dart_id"], line["round_id"], line["session_id"]) == (2, 1, 1)
    assert line["tips"][0]["segment"] == "S20"
    assert line["tips"][1]["segment"] is None
    assert line["timestamp"] == 777.0
    assert entry["dart_id"] == 2 and entry["label"]["check"]["tips"] == 2
    assert "tip_x" not in entry
    assert playlabels.read_labels(p)[2]["state"] == "labelled"


def test_save_excluded_then_cleared(tmp_path):
    p = tmp_path / "l.jsonl"
    r = round_of(dart(id=1))
    e = playlabels.save(p, r, 1, {"state": "excluded"})
    assert e["label"]["state"] == "excluded" and e["label"]["check"] is None
    line = json.loads(p.read_text().splitlines()[0])
    assert line["tips"] == [] and line["width"] is None and line["height"] is None
    e = playlabels.save(p, r, 1, {"state": "cleared"})
    assert e["label"] is None
    assert playlabels.read_labels(p) == {}


def test_save_unknown_dart_or_frameless_dart_is_not_found(tmp_path):
    p = tmp_path / "l.jsonl"
    r = round_of(dart(id=1), dart(id=2, frame_path=None, has_frame=False))
    with pytest.raises(NotFound):
        playlabels.save(p, r, 9, {"state": "excluded"})
    with pytest.raises(NotFound):
        playlabels.save(p, r, 2, {"state": "excluded"})
    assert not p.exists()


def test_save_bad_body_writes_nothing(tmp_path):
    p = tmp_path / "l.jsonl"
    with pytest.raises(LabelError):
        playlabels.save(p, round_of(dart(id=1)), 1, {"state": "labelled", "tips": [[99, 1]],
                                                      "width": 10, "height": 10})
    assert not p.exists()


def test_load_calibration_never_raises(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "BOARD_HOMOGRAPHY_PATH", tmp_path / "missing.npz")
    assert playlabels.load_calibration() == (None, None)
    bad = tmp_path / "bad.npz"
    bad.write_bytes(b"not an npz")
    monkeypatch.setattr(config, "BOARD_HOMOGRAPHY_PATH", bad)
    assert playlabels.load_calibration() == (None, None)
    good = tmp_path / "good.npz"
    np.savez(good, homography=np.eye(3))
    monkeypatch.setattr(config, "BOARD_HOMOGRAPHY_PATH", good)
    mapping, mtime = playlabels.load_calibration()
    assert mapping is not None and mtime == good.stat().st_mtime


def test_read_labels_skips_mangled_lines_and_round_view_survives(tmp_path):
    p = tmp_path / "l.jsonl"
    good = {"dart_id": 1, "state": "labelled", "width": 100, "height": 100, "frame": "frames/1/a.jpg",
            "taken_at": 500.0, "round_id": 1, "tips": [{"x": 5, "y": 6, "segment": None}], "timestamp": 1.0}
    lines = [good,
             {**good, "tips": [{"x": "a"}], "timestamp": 2.0},
             {**good, "dart_id": 2, "width": None},
             {**good, "dart_id": 2, "tips": "x"},
             {**good, "dart_id": 3, "frame": None},
             {**good, "dart_id": 4, "taken_at": "soon"},
             {**good, "dart_id": 5, "round_id": 1.5},
             {k: v for k, v in {**good, "dart_id": 6}.items() if k != "round_id"}]
    p.write_text("".join(json.dumps(x) + "\n" for x in lines))
    labels = playlabels.read_labels(p)
    assert set(labels) == {1} and labels[1]["timestamp"] == 1.0
    r = round_of(dart(id=1, tip_x=5, tip_y=6), dart(id=2, position=2))
    v = playlabels.round_view(r, labels)
    assert v["frames"][0]["label"]["tips"] == [[5, 6]] and v["frames"][1]["label"] is None


def test_check_with_a_broken_mapping_and_no_pairs_is_not_calibrated():
    d = dart(id=1, tip_x=100, tip_y=100)
    assert playlabels.check(d, [d], [], 1000, mapping=object())["calibrated"] is False
    assert playlabels.check(d, [d], [(900, 900)], 1000, mapping=object())["calibrated"] is False
