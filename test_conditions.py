"""Tests for the picture check: measure, baseline, compare."""

import cv2
import numpy as np

from dartscorer import conditions
from dartscorer.conditions import compare, measure
from test_boardfit import true_mapping, render_board, SIZE, LENS_CENTER

FRAME = (640, 540)  # (w, h), as SIZE is (h, w)


def kinds(problems):
    return [p.kind for p in problems]


def base_for(img, m, path, crop=None, rot=0, lens_center=LENS_CENTER):
    """Round-trip the baseline through an npz, as calibration will."""
    np.savez(path, homography=m.H, lens_k1=m.k1, lens_center=np.array(lens_center),
             **conditions.baseline_fields(img, m, crop, rot))
    return conditions.load_baseline(path)


def setup(tmp_path, **kw):
    m = true_mapping()
    img = render_board(m)
    return m, img, base_for(img, m, tmp_path / "b.npz", **kw)


def test_measure_on_a_painted_board():
    m = true_mapping()
    c = measure(render_board(m), m)
    assert c.ring_error_mm < 0.3 and c.ring_points > 400
    assert 0 < c.brightness < 255 and c.colour > 0 and c.sharpness > 0


def test_measure_without_a_mapping_uses_the_whole_picture():
    c = measure(render_board(true_mapping()))
    assert c.ring_error_mm is None and c.ring_points is None
    assert c.brightness > 0 and c.sharpness > 0


def test_a_shifted_board_reads_as_moved(tmp_path):
    m, img, base = setup(tmp_path)
    shifted = np.roll(img, 8, axis=1)
    problems = compare(measure(shifted, m), base, None, 0, FRAME)
    assert kinds(problems) == ["moved"]
    assert " mm since calibration" in problems[0].text


def test_a_dim_picture_is_light_and_not_moved(tmp_path):
    m, img, base = setup(tmp_path)
    dim = (img * 0.5).astype(np.uint8)
    problems = compare(measure(dim, m), base, None, 0, FRAME)
    assert "light" in kinds(problems) and "moved" not in kinds(problems)
    assert "darker" in [p for p in problems if p.kind == "light"][0].text


def test_a_bright_picture_says_brighter(tmp_path):
    m, img, base = setup(tmp_path)
    bright = cv2.convertScaleAbs(img, alpha=1.5)
    problems = compare(measure(bright, m), base, None, 0, FRAME)
    assert "brighter" in [p for p in problems if p.kind == "light"][0].text


def test_a_blurred_picture_is_focus(tmp_path):
    m, img, base = setup(tmp_path)
    blurred = cv2.GaussianBlur(img, (0, 0), 6)
    assert "focus" in kinds(compare(measure(blurred, m), base, None, 0, FRAME))


def test_washed_out_colours(tmp_path):
    m, img, base = setup(tmp_path)
    grey = cv2.cvtColor(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    washed = cv2.addWeighted(img, 0.5, grey, 0.5, 0)
    assert "colour" in kinds(compare(measure(washed, m), base, None, 0, FRAME))


def test_the_same_picture_has_no_problems(tmp_path):
    m, img, base = setup(tmp_path)
    assert compare(measure(img, m), base, None, 0, FRAME) == []


def test_a_changed_crop_reports_only_the_crop(tmp_path):
    m, img, base = setup(tmp_path, crop=(89, 0, 632, 557))
    shifted = np.roll(img, 8, axis=1)
    problems = compare(measure(shifted, m), base, (106, 1, 631, 561), 0, FRAME)
    assert kinds(problems) == ["crop"]


def test_an_unchanged_crop_is_fine(tmp_path):
    m, img, base = setup(tmp_path, crop=(89, 0, 632, 557))
    assert compare(measure(img, m), base, (89, 0, 632, 557), 0, FRAME) == []


def test_a_changed_size_reports_only_the_size(tmp_path):
    m, img, base = setup(tmp_path)
    problems = compare(measure(np.roll(img, 8, axis=1), m), base, None, 0, (631, 561))
    assert kinds(problems) == ["size"]
    assert "631x561" in problems[0].text and "640x540" in problems[0].text


def test_an_old_calibration_checks_crop_by_lens_centre_and_movement_only(tmp_path):
    m = true_mapping()
    img = render_board(m)
    path = tmp_path / "old.npz"
    np.savez(path, homography=m.H, lens_k1=m.k1, lens_center=np.array([423.0, 288.0]))
    b = conditions.load_baseline(path)
    assert b.brightness is None and not b.crop_known
    dim = (img * 0.5).astype(np.uint8)
    shifted = np.roll(img, 8, axis=1)
    assert compare(measure(dim, m), b, (89, 0, 632, 557), 0, FRAME) == []
    assert kinds(compare(measure(img, m), b, (106, 1, 631, 561), 0, FRAME)) == ["crop"]
    assert kinds(compare(measure(shifted, m), b, (89, 0, 632, 557), 0, FRAME)) == ["moved"]


def test_an_old_calibration_without_a_lens_centre_skips_the_crop_check(tmp_path):
    m = true_mapping()
    img = render_board(m)
    path = tmp_path / "old.npz"
    np.savez(path, homography=m.H)
    b = conditions.load_baseline(path)
    assert b.lens_center is None
    assert compare(measure(img, m), b, (106, 1, 631, 561), 0, FRAME) == []


def test_no_board_in_the_picture_is_moved_by_points(tmp_path):
    m, img, base = setup(tmp_path)
    blank = np.full((540, 640, 3), round(base.brightness), np.uint8)
    c = measure(blank, m)
    assert c.ring_error_mm is None
    problems = compare(c, base, None, 0, FRAME)
    assert "moved" in kinds(problems)
    assert "edge points found" in [p for p in problems if p.kind == "moved"][0].text


def test_load_baseline_missing_file_is_none(tmp_path):
    assert conditions.load_baseline(tmp_path / "nope.npz") is None


def test_problems_come_worst_first(tmp_path):
    m, img, base = setup(tmp_path)
    bad = cv2.GaussianBlur((img * 0.5).astype(np.uint8), (0, 0), 6)
    ks = kinds(compare(measure(bad, m), base, None, 0, FRAME))
    assert "light" in ks and "focus" in ks
    assert ks == sorted(ks, key=conditions.KINDS.index)


def test_a_loose_calibration_is_not_moved_on_its_own_picture(tmp_path):
    m = true_mapping()
    loose = np.roll(render_board(m), 3, axis=1)
    assert 1.0 < measure(loose, m).ring_error_mm < 2.0
    base = base_for(loose, m, tmp_path / "b.npz")
    assert base.ring_error_mm > 1.0
    assert "moved" not in kinds(compare(measure(loose, m), base, None, 0, FRAME))
    further = np.roll(loose, 8, axis=1)
    assert "moved" in kinds(compare(measure(further, m), base, None, 0, FRAME))


def test_an_old_baseline_without_a_ring_error_uses_the_plain_limit(tmp_path):
    m = true_mapping()
    loose = np.roll(render_board(m), 3, axis=1)
    fields = conditions.baseline_fields(loose, m, None, 0)
    del fields["baseline_ring_error_mm"]
    path = tmp_path / "old.npz"
    np.savez(path, homography=m.H, lens_k1=m.k1, lens_center=np.array(LENS_CENTER), **fields)
    base = conditions.load_baseline(path)
    assert base.ring_error_mm is None
    assert "moved" in kinds(compare(measure(loose, m), base, None, 0, FRAME))


def test_a_shifted_and_dim_picture_is_moved_and_light(tmp_path):
    m, img, base = setup(tmp_path)
    bumped = (np.roll(img, 8, axis=1) * 0.5).astype(np.uint8)
    assert measure(bumped, m).ring_error_mm is not None
    got = kinds(compare(measure(bumped, m), base, None, 0, FRAME))
    assert "moved" in got and "light" in got
