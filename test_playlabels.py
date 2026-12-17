"""Tests for the play-frame label store, filters, queue and check."""

import json

import numpy as np
import pytest

from dartscorer import config, playlabels
from dartscorer.playlabels import LabelError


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
    playlabels.append_labels(p, [{"dart_id": 7, "state": "labelled", "tips": []}])
    playlabels.append_labels(p, [{"dart_id": 7, "state": "excluded", "tips": []}])
    assert playlabels.read_labels(p)[7]["state"] == "excluded"
    playlabels.append_labels(p, [{"dart_id": 7, "state": "cleared", "tips": []}])
    assert playlabels.read_labels(p) == {}


def test_read_labels_skips_bad_lines(tmp_path):
    p = tmp_path / "l.jsonl"
    p.write_text('{"dart_id": 1, "state": "labelled", "tips": [], "width": 10, "height": 8, '
                 '"frame": "f.jpg", "taken_at": 1.5, "round_id": 1}\nnot json\n'
                 '{"no": "id"}\n{"dart_id": 2, "sta')
    assert set(playlabels.read_labels(p)) == {1}


def test_read_labels_without_a_file_is_empty(tmp_path):
    assert playlabels.read_labels(tmp_path / "none.jsonl") == {}


def test_append_labels_creates_the_directory_and_one_line(tmp_path):
    p = tmp_path / "deep" / "l.jsonl"
    playlabels.append_labels(p, [{"dart_id": 1, "state": "excluded", "tips": []}])
    lines = p.read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["dart_id"] == 1


def test_append_after_a_torn_line_keeps_the_new_line_whole(tmp_path):
    p = tmp_path / "l.jsonl"
    p.write_text('{"dart_id": 2, "sta')
    playlabels.append_labels(p, [{"dart_id": 3, "state": "excluded", "tips": []}])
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


def test_read_labels_skips_mangled_lines(tmp_path):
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


def test_pair_matches_nearest_first_and_leaves_far_clicks_unpaired():
    cands = [dart(id=1, tip_x=10, tip_y=10), dart(id=2, tip_x=50, tip_y=50)]
    got = playlabels._pair(cands, [(52, 50), (11, 10), (900, 900)], 100)
    assert set(got) == {0, 1} and got[0][0] == 1 and got[1][0] == 0
    assert playlabels._pair(cands, [(900, 900)], 100) == {}


def test_is_calibrated_needs_a_mapping_and_a_session_after_the_calibration():
    r = round_of(started=100.0)
    assert playlabels._is_calibrated(r, object(), 50.0) is True
    assert playlabels._is_calibrated(r, object(), 150.0) is False
    assert playlabels._is_calibrated(r, None, 50.0) is False
    assert playlabels._is_calibrated(r, object(), None) is False
