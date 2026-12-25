import json
import re
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from dartscorer import config
from dartscorer.live import LiveHub, build_geometry, round_state, short_label


def _dart(id, segment, score, xy=(0.0, -100.0), tip=(50.0, 60.0)):
    return {"id": id, "segment": segment, "score": score,
            "board_x_mm": xy[0], "board_y_mm": xy[1], "tip_x": tip[0], "tip_y": tip[1]}


def _state(hub):
    return json.loads(hub.wait_state(0, 0)[1])


def test_short_labels():
    assert [short_label(s) for s in ("T20", "D16", "S5", "D_BULL", "S_BULL", "MISS")] == \
        ["T20", "D16", "5", "BULL", "25", "MISS"]


def test_round_state_fields():
    s = round_state([_dart(7, "T20", 60, xy=(0.0, -103.0), tip=(301.23, 140.77))])
    assert s == {"darts": [{"id": 7, "segment": "T20", "label": "T20", "score": 60,
                            "ring": "triple", "cells": ["triple:20"],
                            "tip": [301.2, 140.8], "miss": False,
                            "tail": None, "colours": None, "hidden": False}],
                 "total": 60, "tier": "good"}


def test_round_state_total_and_tier():
    s = round_state([_dart(1, "T20", 60), _dart(2, "T20", 60), _dart(3, "T20", 60)])
    assert (s["total"], s["tier"]) == (180, "max")
    assert round_state([]) == {"darts": [], "total": 0, "tier": "low"}


def test_dart_without_position():
    d = {"id": 1, "segment": "S20", "score": 20, "board_x_mm": None, "board_y_mm": None,
         "tip_x": None, "tip_y": None}
    out = round_state([d])["darts"][0]
    assert out["tip"] is None
    assert out["cells"] == ["inner_single:20", "outer_single:20"]


def test_bulls_and_miss():
    darts = round_state([_dart(1, "D_BULL", 50), _dart(2, "S_BULL", 25), _dart(3, "MISS", 0)])["darts"]
    assert [d["cells"] for d in darts] == [["bull"], ["outer_bull"], []]
    assert [d["miss"] for d in darts] == [False, False, True]
    assert [d["ring"] for d in darts] == ["bull", "outer_bull", "miss"]


def test_bad_segment_is_left_out():
    assert round_state([_dart(1, "X99", 0)])["darts"] == []


def test_geometry_has_every_cell():
    g = build_geometry(np.eye(3), 340, 340)
    assert (g["width"], g["height"]) == (340, 340)
    assert len(g["cells"]) == 82
    assert g["centre"] == pytest.approx(list(config.CANONICAL_CENTER))
    assert g["px_per_mm"] == pytest.approx(1.0)
    assert g["cells"]["triple:20"].startswith("M") and g["cells"]["triple:20"].endswith("Z")
    assert g["cells"]["outer_bull"].count("M") == 2 and g["cells"]["bull"].count("M") == 1


def test_geometry_without_mapping():
    assert build_geometry(None, 64, 48) == {"width": 64, "height": 48, "centre": None,
                                            "px_per_mm": None, "cells": {},
                                            "edge": None, "feather": None, "flat": None}


def test_geometry_has_the_board_edge():
    g = build_geometry(np.eye(3), 340, 340)
    assert g["edge"].startswith("M") and g["edge"].endswith("Z") and g["edge"].count("M") == 1
    nums = [float(v) for v in re.findall(r"-?\d+\.?\d*", g["edge"])]
    pts = np.array(nums).reshape(-1, 2)
    assert len(pts) >= 120
    r = np.hypot(pts[:, 0] - 170.0, pts[:, 1] - 170.0)
    assert np.allclose(r, config.OVERLAY_BOARD_EDGE_MM, atol=0.02)
    assert pts.min() < 0 and pts.max() > 340          # runs past the picture, unclipped
    assert g["feather"] == pytest.approx(config.OVERLAY_EDGE_FEATHER_MM)


def test_geometry_edge_scales_with_the_picture():
    g = build_geometry(np.diag([0.5, 0.5, 1.0]), 680, 680)   # 2 px per mm
    assert g["feather"] == pytest.approx(2 * config.OVERLAY_EDGE_FEATHER_MM)


def test_initial_state():
    hub = LiveHub(build="b1")
    assert _state(hub) == {"build": "b1", "seq": 1, "session_id": None,
                           "round": {"darts": [], "total": 0, "tier": "low"},
                           "ended": None, "last_total": None, "warnings": [],
                           "pictures": {"empty": None, "darts": None, "of": []}}
    assert b"\n" not in hub.wait_state(0, 0)[1]


def test_set_round_publishes_only_changes():
    hub = LiveHub()
    hub.set_round([_dart(1, "T20", 60)])
    assert _state(hub)["seq"] == 2
    hub.set_round([_dart(1, "T20", 60)])
    assert _state(hub)["seq"] == 2
    hub.set_round([_dart(1, "S20", 20)])  # a correction
    assert _state(hub)["seq"] == 3 and _state(hub)["round"]["total"] == 20


def test_none_round_is_ignored():
    hub = LiveHub()
    hub.set_round([_dart(1, "T20", 60)])
    hub.set_round(None)
    assert len(_state(hub)["round"]["darts"]) == 1 and _state(hub)["seq"] == 2


def test_round_pulled():
    hub = LiveHub()
    hub.set_round([_dart(1, "T20", 60), _dart(2, "S5", 5)])
    hub.round_ended()
    s = _state(hub)
    assert s["round"]["darts"] == []
    assert s["ended"] == {"how": "pulled", "total": 65, "tier": "good", "darts": 2}
    assert s["last_total"] == 65
    hub.set_round([])  # the scorer keeps reading an empty round
    assert _state(hub)["ended"]["how"] == "pulled" and _state(hub)["seq"] == s["seq"]
    hub.set_round([_dart(3, "S1", 1)])
    assert _state(hub)["ended"] is None and _state(hub)["last_total"] == 65


def test_round_reset_keeps_last_total():
    hub = LiveHub()
    hub.set_round([_dart(1, "T20", 60)])
    hub.round_ended()
    hub.set_round([_dart(2, "S5", 5)])
    hub.round_ended(flash=False)
    s = _state(hub)
    assert s["ended"]["how"] == "reset" and s["last_total"] == 60


def test_round_ended_with_no_darts_changes_nothing():
    hub = LiveHub()
    seq = _state(hub)["seq"]
    hub.round_ended()
    assert _state(hub)["seq"] == seq and _state(hub)["ended"] is None


def test_emptied_round_is_not_ended():
    hub = LiveHub()
    hub.set_round([_dart(1, "T20", 60)])
    hub.set_round([])
    s = _state(hub)
    assert s["round"]["darts"] == [] and s["ended"] is None and s["last_total"] is None


def test_set_session():
    hub = LiveHub()
    hub.set_session(4)
    assert _state(hub)["session_id"] == 4


def test_frames_encoded_only_for_viewers():
    hub = LiveHub(out=lambda *_: None)
    hub.frame(np.zeros((40, 60, 3), np.uint8))
    assert hub.wait_frame(0, 0) == (0, None)
    assert hub.geometry()["width"] == 60
    with hub.viewer():
        assert hub.viewers == 1
        hub.frame(np.zeros((40, 60, 3), np.uint8))
        seq, jpeg = hub.wait_frame(0, 0)
        assert seq == 1 and jpeg[:2] == b"\xff\xd8"
    assert hub.viewers == 0


def test_first_frame_prints_the_obs_size():
    lines = []
    hub = LiveHub(out=lines.append)
    hub.frame(np.zeros((557, 632, 3), np.uint8))
    hub.frame(np.zeros((557, 632, 3), np.uint8))
    assert lines == ["overlay: picture 632x557, OBS browser source size 1264x1114"]


def test_geometry_none_before_first_frame():
    assert LiveHub().geometry() is None


def test_wait_state_wakes_on_change():
    hub = LiveHub()
    threading.Timer(0.05, lambda: hub.set_session(9)).start()
    seq, data = hub.wait_state(1, 2.0)
    assert seq == 2 and json.loads(data)["session_id"] == 9


def test_wait_times_out_with_the_current_state():
    hub = LiveHub()
    t = time.monotonic()
    assert hub.wait_state(1, 0.05)[0] == 1 and time.monotonic() - t < 1.0


def test_close_wakes_waiters():
    hub = LiveHub()
    threading.Timer(0.05, hub.close).start()
    t = time.monotonic()
    hub.wait_state(1, 5.0)
    assert hub.closed and time.monotonic() - t < 2.0


def test_never_raises_and_disables_once():
    lines = []
    hub = LiveHub(out=lines.append)
    hub.set_round([{"no": "id"}])
    hub.set_round([{"no": "id"}])
    hub.frame("not a frame")
    assert hub.enabled is False
    assert len(lines) == 1 and lines[0].startswith("overlay: disabled (")


def test_bad_mapping_keeps_the_picture():
    lines = []
    hub = LiveHub(mapping="nonsense", out=lines.append)
    hub.frame(np.zeros((40, 60, 3), np.uint8))
    hub.frame(np.zeros((40, 60, 3), np.uint8))
    assert hub.enabled and hub.geometry()["cells"] == {}
    assert len([l for l in lines if l.startswith("overlay: no cell outlines (")]) == 1


def test_no_mapping_prints_no_outline_warning():
    lines = []
    hub = LiveHub(mapping=None, out=lines.append)
    hub.frame(np.zeros((40, 60, 3), np.uint8))
    assert not [l for l in lines if "no cell outlines" in l]


def test_frame_never_raises():
    lines = []
    hub = LiveHub(out=lines.append)
    hub.frame("not a frame")
    hub.frame(None)
    assert hub.enabled is False
    assert len([l for l in lines if l.startswith("overlay: disabled (")]) == 1


def test_failure_closes_the_hub_and_wakes_waiters():
    hub = LiveHub(out=lambda *_: None)
    seq = hub.wait_state(0, 0)[0]
    got = {}

    def wait():
        t = time.monotonic()
        hub.wait_state(seq, 5.0)
        got["dt"] = time.monotonic() - t

    th = threading.Thread(target=wait)
    th.start()
    time.sleep(0.2)
    hub.set_round([{"no": "id"}])
    th.join(3)
    assert not th.is_alive() and got["dt"] < 2.0
    assert hub.closed is True


def _flat_points(g, pts):
    m = np.array(g["flat"]["matrix"]).reshape(3, 3)
    x = np.c_[np.asarray(pts, dtype=float), np.ones(len(pts))] @ m.T
    return x[:, :2] / x[:, 2:3]


def test_geometry_flat_puts_the_bull_in_the_middle_and_20_up():
    from dartscorer.board import BoardMapping
    # a tilted, rotated camera with a lens term: board mm (+170) from picture pixels
    h = np.array([[0.9, 0.25, -60.0], [-0.2, 1.3, -150.0], [0.0004, 0.0009, 1.0]])
    mapping = BoardMapping(h, k1=-0.1, lens_center=(300.0, 280.0))
    g = build_geometry(mapping, 600, 560)
    size = g["flat"]["size"]
    half = config.OVERLAY_BOARD_EDGE_MM + config.OVERLAY_EDGE_FEATHER_MM
    assert size == round(2 * half * g["px_per_mm"]) and len(g["flat"]["matrix"]) == 9
    c = np.array(config.CANONICAL_CENTER, dtype=float)
    mm = np.array([[0.0, 0.0], [0.0, -170.0], [170.0, 0.0], [0.0, 170.0], [-170.0, 0.0]])
    got = _flat_points(g, mapping.to_image_many(mm + c))
    want = (mm + half) * (size / (2 * half))
    # one matrix cannot undo the lens term: allow 3 mm
    assert np.abs(got - want).max() < 3 * size / (2 * half)
    assert got[1][1] < got[0][1] and abs(got[1][0] - got[0][0]) < 0.02 * size   # 20 straight up


def test_geometry_flat_is_exact_without_a_lens_term():
    g = build_geometry(np.diag([0.5, 0.5, 1.0]), 680, 680)   # 2 px per mm
    half = config.OVERLAY_BOARD_EDGE_MM + config.OVERLAY_EDGE_FEATHER_MM
    assert g["flat"]["size"] == round(4 * half)
    bull = _flat_points(g, [[340.0, 340.0]])[0]
    assert bull == pytest.approx([g["flat"]["size"] / 2] * 2, abs=0.01)


def test_geometry_keeps_the_cells_when_flat_fails(monkeypatch):
    from dartscorer import live
    monkeypatch.setattr(live, "_flat", lambda *a: 1 / 0)
    g = build_geometry(np.eye(3), 340, 340)
    assert g["flat"] is None and g["cells"] and g["edge"]


# -- picture warnings ----------------------------------------------------

def _problem(text="moved", fix="recalibrate"):
    return SimpleNamespace(kind="moved", text=text, fix=fix)


def test_warnings_are_published_once_per_change():
    hub = LiveHub()
    hub.set_warnings([])                       # nothing to say: nothing published
    assert _state(hub)["seq"] == 1
    hub.set_warnings([_problem()])
    assert _state(hub)["warnings"] == [{"text": "moved", "fix": "recalibrate"}]
    assert _state(hub)["seq"] == 2
    hub.set_warnings([_problem()])             # the same again, a new object
    assert _state(hub)["seq"] == 2
    hub.set_warnings([_problem("dim", "light")])
    assert _state(hub)["seq"] == 3
    hub.set_warnings([])
    assert _state(hub)["warnings"] == [] and _state(hub)["seq"] == 4


def test_set_warnings_never_raises():
    lines = []
    hub = LiveHub(out=lines.append)
    hub.set_warnings([object()])
    hub.set_warnings(None)
    assert hub.enabled is False
    assert len(lines) == 1 and lines[0].startswith("overlay: disabled (")


def test_dismiss_calls_the_check_and_clears_at_once():
    hub = LiveHub()
    calls = []
    hub.set_warnings([_problem()])
    assert hub.on_dismiss is None and hub.dismiss_warnings() is False
    assert _state(hub)["warnings"]             # nobody to tell: the warning stays
    hub.on_dismiss = lambda: calls.append(1)
    assert hub.dismiss_warnings() is True
    assert calls == [1] and _state(hub)["warnings"] == []


def test_dismiss_on_a_closed_hub_or_a_failing_callback_is_false():
    hub = LiveHub()
    hub.set_warnings([_problem()])

    def boom():
        raise RuntimeError("no")

    hub.on_dismiss = boom
    assert hub.dismiss_warnings() is False and hub.enabled and _state(hub)["warnings"]
    calls = []
    hub.on_dismiss = lambda: calls.append(1)
    hub.close()
    assert hub.dismiss_warnings() is False and calls == []


def test_a_new_viewer_after_a_gap_gets_no_old_picture():
    hub = LiveHub(None, out=lambda *_: None)
    with hub.viewer():
        hub.frame(np.zeros((8, 8, 3), np.uint8))
        assert hub.wait_frame(0, 0)[1] is not None
    with hub.viewer():
        assert hub.wait_frame(0, 0) == (0, None)
        hub.frame(np.zeros((8, 8, 3), np.uint8))
        assert hub.wait_frame(0, 0)[1] is not None
