"""Tests for PictureCheck: strikes, dismissal, the never-raises rule, the band."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dataclasses import replace

import numpy as np

from dartscorer import config
from dartscorer.conditions import Baseline, Conditions
from dartscorer.picturecheck import PictureCheck

BASE = Baseline(brightness=100.0, contrast=50.0, colour=24.0, sharpness=1500.0,
                ring_points=860, crop=None, crop_rotation=0, crop_known=True,
                image_size=(640, 540), lens_center=None)
GOOD = Conditions(100, 50, 24, 1500, 0.3, 860)
MOVED = replace(GOOD, ring_error_mm=2.3)
DIM = replace(GOOD, brightness=60)
IMG = np.zeros((540, 640, 3), np.uint8)
AMBER = (0, 170, 255)


def make(results, crop_roi=None, mapping=object(), baseline=BASE):
    t = [0.0]
    lines = []
    queue = list(results)
    calls = []

    def measure(image, mapping):
        calls.append(1)
        r = queue.pop(0)
        if isinstance(r, Exception):
            raise r
        return r

    pc = PictureCheck(mapping, baseline, crop_roi, 0, clock=lambda: t[0],
                      out=lines.append, measure=measure)

    def step():
        t[0] += config.PICTURE_CHECK_SECONDS
        pc.frame(IMG)
    return pc, step, lines, calls, t


def kinds(pc):
    return [p.kind for p in pc.problems()]


def test_a_warning_needs_three_bad_measurements_in_a_row():
    pc, step, *_ = make([MOVED, MOVED, GOOD, MOVED, MOVED, MOVED])
    for _ in range(5):
        step()
        assert kinds(pc) == []
    step()
    assert kinds(pc) == ["moved"]


def test_measures_only_every_picture_check_seconds():
    pc, step, lines, calls, t = make([GOOD, GOOD, GOOD])
    for _ in range(10):
        pc.frame(IMG)
    assert len(calls) == 1
    t[0] += 5.0
    for _ in range(10):
        pc.frame(IMG)
    assert len(calls) == 2


def test_a_changed_crop_shows_at_once():
    pc, step, *_ = make([GOOD], crop_roi=(1, 2, 3, 4))
    step()
    assert kinds(pc) == ["crop"]


def test_a_warning_clears_after_three_clean_measurements():
    pc, step, *_ = make([MOVED] * 3 + [GOOD] * 3)
    for _ in range(3):
        step()
    assert kinds(pc) == ["moved"]
    step()
    step()
    assert kinds(pc) == ["moved"]
    step()
    assert kinds(pc) == []


def test_a_showing_warning_follows_the_newest_text():
    worse = replace(GOOD, ring_error_mm=3.1)
    pc, step, *_ = make([MOVED] * 3 + [worse])
    for _ in range(4):
        step()
    assert "3.1 mm" in pc.problems()[0].text


def test_dismiss_hides_until_a_new_object():
    pc, step, lines, *_ = make([MOVED] * 3 + [GOOD] * 3 + [MOVED] * 3)
    for _ in range(3):
        step()
    assert kinds(pc) == ["moved"]
    pc.dismiss()
    assert kinds(pc) == []
    for _ in range(6):
        step()
        assert kinds(pc) == []
    assert len(lines) == 1  # the dismissed kind prints nothing more
    pc2, step2, *_ = make([MOVED] * 3)
    for _ in range(3):
        step2()
    assert kinds(pc2) == ["moved"]


def test_dismiss_does_not_hide_a_kind_that_was_not_showing():
    pc, step, *_ = make([MOVED] * 3 + [DIM] * 3)
    for _ in range(3):
        step()
    pc.dismiss()
    for _ in range(3):
        step()
    assert "light" in kinds(pc)


def test_a_new_warning_is_printed_once():
    pc, step, lines, *_ = make([MOVED] * 5)
    for _ in range(5):
        step()
    assert len(lines) == 1
    assert lines[0].startswith("picture: The board has moved 2.3 mm")


def test_at_most_three_problems_worst_first():
    bad = Conditions(60, 50, 5, 100, 2.3, 860)
    pc, step, *_ = make([bad] * 3)
    for _ in range(3):
        step()
    assert kinds(pc) == ["moved", "light", "colour"]


def test_a_measure_that_raises_disables_the_check_and_says_so_once():
    pc, step, lines, calls, t = make([RuntimeError("boom"), GOOD])
    assert pc.frame(IMG) is None
    assert lines == ["picture check: disabled (boom)"]
    t[0] += 100
    assert pc.frame(IMG) is None
    assert pc.draw(IMG.copy()) is None
    assert pc.dismiss() is None
    assert pc.problems() == []
    assert lines == ["picture check: disabled (boom)"]
    assert len(calls) == 1


def test_no_mapping_or_no_baseline_is_a_no_op():
    for kw in ({"mapping": None}, {"baseline": None}):
        pc, step, lines, calls, _ = make([GOOD], **kw)
        step()
        pc.draw(IMG.copy())
        pc.dismiss()
        assert calls == [] and pc.problems() == [] and lines == []


def showing(n_kinds, shape):
    bad = Conditions(60, 50, 5, 100, 2.3, 860)
    pc, step, *_ = make([bad] * 3)
    for _ in range(3):
        step()
    return pc, np.full(shape, 90, np.uint8)


def test_draw_leaves_the_picture_alone_without_problems():
    pc, step, *_ = make([GOOD])
    step()
    d = np.full((540, 640, 3), 90, np.uint8)
    before = d.tobytes()
    pc.draw(d)
    assert d.tobytes() == before


def test_draw_paints_a_band_at_the_bottom_and_keeps_the_state_line():
    pc, d = showing(3, (540, 640, 3))
    before = d.copy()
    pc.draw(d)
    changed = np.any(d != before, axis=2)
    rows = np.flatnonzero(changed.any(axis=1))
    assert rows.max() < 540 - 22
    assert (d[540 - 22:] == before[540 - 22:]).all()
    assert (d[: rows.min()] == before[: rows.min()]).all()
    assert (d == np.array(AMBER, np.uint8)).all(axis=2).any()


def test_the_band_fits_a_narrow_window():
    pc, d = showing(3, (300, 400, 3))
    pc.draw(d)
    assert d.shape == (300, 400, 3)
    amber = (d == np.array(AMBER, np.uint8)).all(axis=2)
    band_rows = amber.any(axis=1)
    top, bottom = np.flatnonzero(band_rows).min(), np.flatnonzero(band_rows).max()
    right = d[top:bottom + 1, 395:]
    assert (right == np.array(AMBER, np.uint8)).all()


def test_draw_never_raises():
    pc, step, lines, *_ = make([GOOD])
    assert pc.draw(None) is None
    assert pc.draw(None) is None
    assert lines and lines[0].startswith("picture check: disabled")
    assert len(lines) == 1


# --- fix round 1 ---

import threading
import time


def test_size_shows_at_once():
    pc, step, *_ = make([GOOD])
    pc2 = PictureCheck(object(), replace(BASE, image_size=(320, 200)), None, 0,
                       clock=lambda: 0.0, out=lambda s: None, measure=lambda i, m: GOOD)
    pc2.frame(IMG)
    assert [p.kind for p in pc2.problems()] == ["size"]


def test_a_kind_that_alternates_never_shows():
    pc, step, *_ = make([MOVED, GOOD] * 6)
    for _ in range(12):
        step()
        assert kinds(pc) == []


def test_a_raising_out_does_not_escape():
    def bad_out(s):
        raise OSError("closed")
    pc = PictureCheck(object(), BASE, None, 0, clock=lambda: 0.0, out=bad_out,
                      measure=lambda i, m: (_ for _ in ()).throw(RuntimeError("boom")))
    assert pc.frame(IMG) is None
    assert pc.problems() == []


def test_a_tiny_display_is_left_untouched():
    pc, d = showing(3, (10, 640, 3))
    before = d.copy()
    pc.draw(d)
    assert (d == before).all()


def bg(measure, out=None, t=None):
    t = t if t is not None else [0.0]
    lines = [] if out is None else out
    pc = PictureCheck(object(), BASE, None, 0, clock=lambda: t[0], out=lines.append,
                      measure=measure, background=True)
    return pc, lines, t


def wait_for(cond, limit=2.0):
    end = time.monotonic() + limit
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.005)
    return cond()


def test_background_frame_returns_while_measure_is_blocked_and_never_piles_up():
    gate, started, calls = threading.Event(), threading.Event(), []

    def measure(image, mapping):
        calls.append(1)
        started.set()
        gate.wait(5)
        return MOVED

    pc, lines, t = bg(measure)
    t0 = time.monotonic()
    assert pc.frame(IMG) is None
    assert time.monotonic() - t0 < 0.5
    assert started.wait(2)
    t[0] += 50.0
    pc.frame(IMG)
    t[0] += 50.0
    pc.frame(IMG)
    assert len(calls) == 1
    gate.set()
    for _ in range(3):  # three strikes needed: feed two more measurements
        assert wait_for(lambda: not pc._busy)
        t[0] += 50.0
        pc.frame(IMG)
    assert wait_for(lambda: kinds(pc) == ["moved"])
    pc.close()


def test_background_measures_a_copy():
    gate, seen = threading.Event(), []

    def measure(image, mapping):
        gate.wait(5)
        seen.append(int(image.max()))
        return GOOD

    pc, lines, t = bg(measure)
    img = np.zeros((540, 640, 3), np.uint8)
    pc.frame(img)
    img[:] = 200
    gate.set()
    assert wait_for(lambda: seen)
    assert seen == [0]
    pc.close()


def test_background_crop_applies_after_release():
    pc = PictureCheck(object(), BASE, (1, 2, 3, 4), 0, clock=lambda: 0.0,
                      out=lambda s: None, measure=lambda i, m: GOOD, background=True)
    pc.frame(IMG)
    assert wait_for(lambda: kinds(pc) == ["crop"])
    pc.close()


def test_background_measure_that_raises_disables_once():
    def measure(image, mapping):
        raise RuntimeError("boom")

    pc, lines, t = bg(measure)
    pc.frame(IMG)
    assert wait_for(lambda: lines == ["picture check: disabled (boom)"])
    t[0] += 100
    pc.frame(IMG)
    assert pc.problems() == [] and pc.dismiss() is None
    assert lines == ["picture check: disabled (boom)"]
    pc.close()


def test_close_twice_does_not_raise():
    pc, lines, t = bg(lambda i, m: GOOD)
    pc.frame(IMG)
    assert pc.close() is None
    assert pc.close() is None
