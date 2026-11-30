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


# ---------------------------------------------------------------------------
# Round-total flash
# ---------------------------------------------------------------------------

def three(total_scores=(60, 20, 5), ids=(1, 2, 3)):
    segs = [("T20", (0, -103)), ("S20", (0, -135)), ("S5", (-42.0, -128.0))]
    return [dart(i, s, xy=xy, score=sc) for i, sc, (s, xy) in zip(ids, total_scores, segs)]


def box(img):
    return img[140:200, 100:240].astype(np.int32)


def flash_energy(fx, clock, t):
    clock.t = t
    return int(np.abs(box(fx.draw(frame()))).sum())


def test_tier_boundaries():
    for total, tier in [(0, "low"), (59, "low"), (60, "good"), (99, "good"), (100, "ton"),
                        (139, "ton"), (140, "high"), (179, "high"), (180, "max")]:
        assert boardfx.tier_for(total) == tier


def test_render_text_is_bgra_with_visible_pixels():
    img = boardfx.render_text("85", 60, (120, 230, 120))
    assert img.ndim == 3 and img.shape[2] == 4 and img.dtype == np.uint8
    assert img[..., 3].max() == 255
    assert 0.9 * 60 <= img.shape[0] <= 1.9 * 60


def test_render_text_without_any_font_path(monkeypatch):
    monkeypatch.setattr(boardfx, "find_font_path", lambda: None)
    assert boardfx.render_text("180!", 50, (60, 60, 255)).shape[2] == 4
    img = boardfx.render_text("85", 50, (60, 60, 255), font_path="/nonexistent/font.ttf")
    assert img.shape[2] == 4 and img[..., 3].max() == 255


def test_find_font_path_survives_missing_fc_match(monkeypatch):
    monkeypatch.setattr(config, "FX_FONT_PATH", None)

    def boom(*a, **k):
        raise FileNotFoundError("fc-match")

    monkeypatch.setattr(boardfx.subprocess, "run", boom)
    assert boardfx.find_font_path() is None


def test_find_font_path_config_override(monkeypatch):
    monkeypatch.setattr(config, "FX_FONT_PATH", "/some/font.ttf")
    assert boardfx.find_font_path() == "/some/font.ttf"


def test_flash_starts_on_third_dart_with_the_total():
    fx, clock, _ = make()
    fx.set_round(three()[:2])
    assert fx.flash is None
    fx.set_round(three())
    assert fx.flash["text"] == "85" and fx.flash["tier"] == "good"
    assert fx.flash["started"] == clock.t


def test_180_is_special():
    fx, clock, _ = make()
    fx.set_round(three((60, 60, 60)))
    assert fx.flash["text"] == "180!" and fx.flash["tier"] == "max"


def test_flash_draws_then_ends():
    fx, clock, _ = make()
    t0 = clock.t
    fx.set_round(three())
    assert flash_energy(fx, clock, t0 + 1.0) > 0
    assert flash_energy(fx, clock, t0 + config.FX_FLASH_SECONDS + 0.1) == 0
    assert fx.flash is None


def test_flash_scales_in_and_fades_out():
    fx, clock, _ = make()
    t0 = clock.t
    fx.set_round(three())

    def text_pixels(t):
        clock.t = t
        return int((box(fx.draw(frame())).sum(axis=2) > 0).sum())

    assert text_pixels(t0 + 0.05) < text_pixels(t0 + 1.0)
    held = flash_energy(fx, clock, t0 + 1.0)
    assert flash_energy(fx, clock, t0 + config.FX_FLASH_SECONDS - 0.1) < held


def test_same_total_does_not_restart_but_new_total_does():
    fx, clock, _ = make()
    fx.set_round(three())
    started = fx.flash["started"]
    clock.t += 0.3
    fx.set_round(three())
    assert fx.flash["started"] == started
    clock.t += 0.3
    fx.set_round(three((60, 20, 1)))  # correction
    assert fx.flash["text"] == "81" and fx.flash["started"] == clock.t
    clock.t += 0.3
    fourth = three((60, 20, 1)) + [dart(4, "S1", xy=(0, -60), score=1)]
    fx.set_round(fourth)
    assert fx.flash["text"] == "82" and fx.flash["started"] == clock.t
    clock.t += 0.3
    fx.set_round(three((60, 20, 1)))  # fourth deleted
    assert fx.flash["text"] == "81" and fx.flash["started"] == clock.t
    # a changed total restarts even after the old flash has ended
    clock.t += 10.0
    fx.set_round(three((60, 20, 5)))
    assert fx.flash["text"] == "85" and fx.flash["started"] == clock.t


def test_short_round_flashes_smaller_when_darts_are_pulled(monkeypatch):
    heights = []
    real = boardfx.render_text

    def spy(text, height_px, *a, **k):
        heights.append((text, height_px))
        return real(text, height_px, *a, **k)

    monkeypatch.setattr(boardfx, "render_text", spy)
    fx, clock, _ = make()
    fx.set_round(three()[:2])
    fx.round_ended()
    assert fx.flash["text"] == "80" and fx.flash["tier"] == "good"
    clock.t += 1.0
    img = fx.draw(frame())
    assert not lit(img, 0, -103)  # lights gone
    assert box(img).sum() > 0
    frac = config.FX_TIERS["good"][0]
    assert heights[-1] == ("80", int(round(0.7 * frac * 340)))


def test_round_ended_after_a_full_round_clears_lights_but_not_the_flash():
    fx, clock, _ = make()
    t0 = clock.t
    fx.set_round(three())
    started = fx.flash["started"]
    clock.t = t0 + 1.0
    fx.round_ended()
    assert fx.flash is not None and fx.flash["started"] == started
    img = fx.draw(frame())
    assert not lit(img, 0, -103)
    assert box(img).sum() > 0


def test_round_ended_with_no_darts_does_nothing():
    fx, clock, _ = make()
    fx.round_ended()
    assert fx.flash is None
    fx.set_round([])
    fx.round_ended()
    assert fx.flash is None


def test_new_round_is_recognised_by_new_ids():
    fx, clock, _ = make()
    fx.set_round(three())
    clock.t += 5.0
    fx.round_ended()
    new = three((60, 20, 5), ids=(11, 12, 13))
    clock.t += 0.1
    fx.set_round(new[:1])
    assert not lit(fx.draw(frame()), 0, -135)  # old lights are gone
    # same total as the previous round, but a new round: it flashes
    clock.t += 10.0
    fx.set_round(new)
    assert fx.flash["started"] == clock.t

    # without round_ended: all-new ids also start fresh
    fx, clock, _ = make()
    fx.set_round(three())
    clock.t += 10.0
    fx.set_round(three(ids=(21, 22, 23)))
    assert fx.flash["started"] == clock.t
    # and a short new round is not blocked by the old round's flash
    fx, clock, _ = make()
    fx.set_round(three())
    fx.set_round(three(ids=(31, 32, 33))[:2])
    fx.round_ended()
    assert fx.flash["text"] == "80"


def test_flash_never_exceeds_frame_width_or_raises_off_frame():
    m = np.array([[1.0, 0, 5000], [0, 1.0, 5000], [0, 0, 1.0]])  # board centre far off frame
    fx = BoardFX(m, clock=FakeClock(), out=lambda s: None)
    fx.set_round(three((60, 60, 60)))
    small = np.zeros((90, 120, 3), np.uint8)
    for t in (100.0, 100.1, 101.0, 102.5):
        fx._clock.t = t
        out = fx.draw(small.copy())
        assert out.shape == (90, 120, 3)
    fx._clock.t = 101.0
    out = fx.draw(small.copy())
    ys, xs = np.nonzero(out.sum(axis=2))
    assert len(xs) and fx.enabled
    assert xs.min() >= 0 and xs.max() < 120
    assert abs((xs.min() + xs.max()) / 2 - 60) < 4  # drawn at the frame centre


def test_text_is_rendered_once_per_flash(monkeypatch):
    calls = []
    real = boardfx.render_text
    monkeypatch.setattr(boardfx, "render_text", lambda *a, **k: calls.append(a) or real(*a, **k))
    fx, clock, _ = make()
    t0 = clock.t
    fx.set_round(three())
    for i in range(30):
        clock.t = t0 + 0.05 + i * 0.05
        fx.draw(frame())
    assert len(calls) == 1


# ---------------------------------------------------------------------------
# Final-review fixes
# ---------------------------------------------------------------------------

def test_font_is_resolved_at_construction_not_on_the_first_flash(monkeypatch):
    fx, clock, lines = make()

    def boom():
        raise AssertionError("find_font_path ran after construction")

    monkeypatch.setattr(boardfx, "find_font_path", boom)
    fx.set_round(three())
    clock.t += 1.0
    img = fx.draw(frame())
    assert box(img).sum() > 0
    assert fx.enabled and lines == []


def test_deleting_down_from_three_darts_stops_the_old_flash():
    fx, clock, _ = make()
    fx.set_round(three())
    assert fx.flash["text"] == "85"
    clock.t += 0.5
    fx.set_round(three()[:2])
    assert fx.flash is None


def test_short_round_after_a_deletion_flashes_its_real_total_small(monkeypatch):
    heights = []
    real = boardfx.render_text

    def spy(text, height_px, *a, **k):
        heights.append((text, height_px))
        return real(text, height_px, *a, **k)

    monkeypatch.setattr(boardfx, "render_text", spy)
    fx, clock, _ = make()
    fx.set_round(three())
    fx.set_round(three()[:2])
    fx.round_ended()
    assert fx.flash["text"] == "80"
    clock.t += 1.0
    fx.draw(frame())
    frac = config.FX_TIERS["good"][0]
    assert heights[-1] == ("80", int(round(0.7 * frac * 340)))


def test_new_third_dart_after_a_deletion_flashes_the_new_total():
    fx, clock, _ = make()
    fx.set_round(three())
    fx.set_round(three()[:2])
    clock.t += 1.0
    new = three()[:2] + [dart(4, "S20", xy=(0, -135), score=20)]
    fx.set_round(new)
    assert fx.flash["text"] == "100" and fx.flash["started"] == clock.t


def test_round_ended_without_flash_clears_lights_and_starts_none():
    fx, clock, _ = make()
    fx.set_round(three()[:2])
    fx.round_ended(flash=False)
    assert fx.flash is None
    clock.t += 1.0
    assert not lit(fx.draw(frame()), 0, -103)
    new = three(ids=(11, 12, 13))
    fx.set_round(new)
    assert fx.flash["text"] == "85"
    fx.round_ended(flash=False)  # a running flash keeps running
    assert fx.flash is not None
