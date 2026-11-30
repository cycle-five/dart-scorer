"""Tests for the board effects overlay (cell polygons and lights)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np
import pytest

from dartscorer import boardfx, config
from dartscorer.boardfx import BoardFX, cell_polygon_mm, cell_polygon_px, cells_for

C = 170


def mapping():
    return np.eye(3)


def frame():
    return np.zeros((340, 340, 3), np.uint8)


class FakeClock:
    def __init__(self, t=100.0):
        self.t = t

    def __call__(self):
        return self.t


def dart(id, seg, xy=None, tip=None, score=None):
    d = {"id": id, "segment": seg, "score": score}
    d["board_x_mm"], d["board_y_mm"] = xy if xy is not None else (None, None)
    d["tip_x"], d["tip_y"] = tip if tip is not None else (None, None)
    return d


def px(x, y):
    return (C + x, C + y)


def lit(img, x, y):
    px_, py = px(x, y)
    return int(img[int(round(py)), int(round(px_))].sum()) > 0


def val(img, x, y):
    px_, py = px(x, y)
    return int(img[int(round(py)), int(round(px_))].sum())


def pol(angle_deg, r):
    a = np.radians(angle_deg)
    return (r * np.sin(a), -r * np.cos(a))


def make(clock=None, out=None):
    clock = clock or FakeClock()
    lines = [] if out is None else out
    fx = BoardFX(mapping(), clock=clock, out=lines.append)
    return fx, clock, lines


def settled(fx, clock, darts):
    fx.set_round(darts)
    clock.t += 5.0
    img = fx.draw(frame())
    return img


def test_cells_for_each_ring():
    assert cells_for("T20", None) == [("triple", 20)]
    assert cells_for("D16", None) == [("double", 16)]
    assert cells_for("S_BULL", None) == [("outer_bull", None)]
    assert cells_for("D_BULL", None) == [("bull", None)]
    assert cells_for("S5", (0.0, 60.0)) == [("inner_single", 5)]
    assert cells_for("S5", (0.0, 135.0)) == [("outer_single", 5)]


def test_cells_for_single_without_position_lights_both():
    assert cells_for("S5", None) == [("inner_single", 5), ("outer_single", 5)]


@pytest.mark.parametrize("seg", ["MISS", "unknown", "", "T21", None])
def test_cells_for_miss_and_garbage_are_empty(seg):
    assert cells_for(seg, None) == []


def test_cells_for_corrected_dart_uses_segment_wedge():
    # position is in the S5 wedge (angle 342 deg), but the segment says S20
    x, y = pol(-18.0, 135.0)
    assert cells_for("S20", (x, y)) == [("outer_single", 20)]


def test_polygon_contains_its_bed_and_not_neighbours():
    poly = cell_polygon_mm("triple", 20).astype(np.float32)

    def inside(p):
        return cv2.pointPolygonTest(poly.reshape(-1, 1, 2), (float(p[0]), float(p[1])), False) >= 0

    assert inside((0, -103))
    assert not inside((0, -130))
    assert not inside((0, -95))
    assert not inside(pol(18.0, 103))  # T1 bed centre


def test_bull_polygons():
    fx, clock, _ = make()
    img = settled(fx, clock, [dart(1, "D_BULL", xy=(0, 0))])
    # the halo spills a few mm past the wires, so "outside" means much dimmer
    assert lit(img, 0, 0) and val(img, 0, 10) < val(img, 0, 0) / 2
    assert not lit(img, 0, 40)
    fx, clock, _ = make()
    img = settled(fx, clock, [dart(1, "S_BULL", xy=(0, 10))])
    assert lit(img, 0, 10) and val(img, 0, 0) < val(img, 0, 10) / 2
    assert cell_polygon_px(mapping(), "bull", None).dtype == np.int32


def test_one_dart_lights_only_its_cell():
    fx, clock, _ = make()
    img = settled(fx, clock, [dart(1, "T20", xy=(0, -103))])
    assert lit(img, 0, -103)
    assert not lit(img, 0, -130)
    assert not lit(img, *pol(18.0, 103))
    assert not lit(img, 0, 103)


def test_second_dart_in_same_cell_is_brighter():
    fx, clock, _ = make()
    one = settled(fx, clock, [dart(1, "T20", xy=(0, -103))])
    fx, clock, _ = make()
    two = settled(fx, clock, [dart(1, "T20", xy=(0, -103)), dart(2, "T20", xy=(0, -103))])
    assert val(two, 0, -103) > val(one, 0, -103)


def test_third_dart_is_brighter_still_and_fourth_is_no_brighter():
    def n_darts(n):
        fx, clock, _ = make()
        return val(settled(fx, clock, [dart(i, "T20", xy=(0, -103)) for i in range(n)]), 0, -103)

    assert n_darts(1) < n_darts(2) < n_darts(3)
    assert n_darts(4) == n_darts(3)


def test_pulse_fades():
    fx, clock, _ = make()
    fx.set_round([dart(1, "T20", xy=(0, -103))])
    clock.t += 0.05
    early = val(fx.draw(frame()), 0, -103)
    clock.t += 0.95
    late = val(fx.draw(frame()), 0, -103)
    clock.t += 4.0
    later = val(fx.draw(frame()), 0, -103)
    assert early > late
    assert late == later


def test_deleted_dart_loses_its_light_and_corrected_dart_moves():
    fx, clock, _ = make()
    fx.set_round([dart(1, "T20", xy=(0, -103))])
    clock.t += 5.0
    settled_val = val(fx.draw(frame()), 0, -103)
    fx.set_round([])
    assert not lit(fx.draw(frame()), 0, -103)

    fx, clock, _ = make()
    fx.set_round([dart(1, "T20", xy=(0, -103))])
    clock.t += 5.0
    fx.set_round([dart(1, "T1", xy=pol(18.0, 103))])
    img = fx.draw(frame())
    assert not lit(img, 0, -103)
    assert lit(img, *pol(18.0, 103))
    assert val(img, *pol(18.0, 103)) <= settled_val  # no re-pulse


def test_set_round_none_keeps_lights():
    fx, clock, _ = make()
    fx.set_round([dart(1, "T20", xy=(0, -103))])
    clock.t += 5.0
    fx.set_round(None)
    assert lit(fx.draw(frame()), 0, -103)


def test_miss_lights_nothing_and_labels_the_tip():
    fx, clock, _ = make()
    fx.set_round([dart(1, "MISS", xy=(200, 0), tip=(300, 40))])
    clock.t += 5.0
    img = fx.draw(frame())
    ys, xs = np.nonzero(img.sum(axis=2))
    assert len(xs) > 0
    assert xs.min() >= 300 and ys.min() >= 20 and ys.max() <= 60


def test_board_partly_off_frame_does_not_raise():
    m = np.array([[1.0, 0, -150], [0, 1.0, 0], [0, 0, 1.0]])  # shifts the board left
    fx = BoardFX(m, clock=FakeClock(), out=lambda s: None)
    fx.set_round([dart(1, "T20", xy=(0, -103)), dart(2, "D6", xy=(160, 0))])
    img = frame()
    out = fx.draw(img)
    assert out.shape == (340, 340, 3)
    assert fx.enabled


def test_no_mapping_is_a_noop():
    fx = BoardFX(None)
    assert fx.enabled is False
    fx.set_round([dart(1, "T20", xy=(0, -103))])
    assert not fx.draw(frame()).any()


class Raising:
    def to_image_many(self, pts):
        raise RuntimeError("boom")


class NaNMap:
    def to_image_many(self, pts):
        return np.full((len(pts), 2), np.nan)


def test_mapping_that_raises_disables_once():
    lines = []
    fx = BoardFX(Raising(), clock=FakeClock(), out=lines.append)
    fx.set_round([dart(1, "T20", xy=(0, -103))])
    img = fx.draw(frame())
    assert not img.any()
    assert len(lines) == 1 and lines[0].startswith("board effects: disabled")
    fx.draw(frame())
    assert len(lines) == 1
    assert fx.enabled is False


def test_nan_from_mapping_is_skipped():
    lines = []
    fx = BoardFX(NaNMap(), clock=FakeClock(), out=lines.append)
    fx.set_round([dart(1, "T20", xy=(0, -103))])
    assert not fx.draw(frame()).any()


def test_draw_returns_same_array_object():
    fx, clock, _ = make()
    fx.set_round([dart(1, "T20", xy=(0, -103))])
    img = frame()
    assert fx.draw(img) is img


def test_miss_with_non_finite_tip_skips_label_but_stays_enabled():
    for bad in (float("nan"), float("inf")):
        fx, clock, lines = make()
        fx.set_round([dart(1, "MISS", xy=(200, 0), tip=(bad, 40)), dart(2, "T20", xy=(0, -103))])
        clock.t += 5.0
        img = fx.draw(frame())
        assert fx.enabled and lines == []
        assert lit(img, 0, -103)


def test_constructor_failure_prints_one_disabled_line():
    lines = []
    fx = BoardFX(object(), clock=FakeClock(), out=lines.append)  # as_mapping raises
    assert fx.enabled is False
    assert len(lines) == 1 and lines[0].startswith("board effects: disabled")
    fx.set_round([dart(1, "T20", xy=(0, -103))])
    assert not fx.draw(frame()).any()
    assert len(lines) == 1


def test_off_axis_wedge_lights_in_the_right_place_through_draw():
    fx, clock, _ = make()
    img = settled(fx, clock, [dart(1, "S6", xy=(135.0, 0.0))])  # S6 is at 3 o'clock
    assert lit(img, 135, 0)
    assert not lit(img, -135, 0) and not lit(img, 0, -135) and not lit(img, 0, 135)


def test_inner_and_outer_single_light_different_regions_through_draw():
    fx, clock, _ = make()
    inner = settled(fx, clock, [dart(1, "S20", xy=(0.0, -60.0))])
    fx, clock, _ = make()
    outer = settled(fx, clock, [dart(1, "S20", xy=(0.0, -135.0))])
    assert lit(inner, 0, -60) and not lit(inner, 0, -135)
    assert lit(outer, 0, -135) and not lit(outer, 0, -60)


def test_lights_are_cached_not_rebuilt_per_frame(monkeypatch):
    fx, clock, _ = make()
    fx.set_round([dart(1, "T20", xy=(0, -103))])
    calls = []
    real = cv2.GaussianBlur
    monkeypatch.setattr(cv2, "GaussianBlur", lambda *a, **k: calls.append(1) or real(*a, **k))
    for _ in range(10):
        fx.draw(frame())
    assert len(calls) == 1
