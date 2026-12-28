"""The board's own number wires (spec 2026-12-28-number-wires-design.md)."""

import math
import re
import zipfile

import cv2
import numpy as np
import pytest

from dartscorer import board, boardfit, boardfx, calibrate, config, live
from test_boardfit import click_calibration, render_board, true_mapping

C = np.array(config.CANONICAL_CENTER, dtype=float)
PROBE_R = (20.0, 60.0, 103.0, 135.0, 166.0)


def uneven_wires():
    """Wires close to the measured board: they meet 1.8 mm below the bull, and
    are a little uneven besides."""
    rng = np.random.default_rng(4)
    wires = np.zeros((20, 2))
    for i in range(20):
        wires[i, 0] = 1.8 * math.sin(math.radians(9 + 18 * i)) + rng.uniform(-0.3, 0.3)
        wires[i, 1] = rng.uniform(-0.006, 0.006)
    return wires


def wired(wires=None):
    m = true_mapping()
    return board.BoardMapping(m.H, m.k1, m.lens_center,
                              wires=uneven_wires() if wires is None else wires)


def at(r, theta_deg):
    """Board point at radius r mm, theta degrees clockwise from the top."""
    t = math.radians(theta_deg)
    return C + r * np.array([math.sin(t), -math.cos(t)])


def beside_wire(i, r, mm):
    """The true place `mm` clockwise of the real wire i at radius r."""
    c, a = uneven_wires()[i]
    return at(r, 9 + 18 * i + math.degrees((c + a * r + mm) / r))


def random_points(n=5000, seed=1):
    rng = np.random.default_rng(seed)
    r = rng.uniform(0.0, 225.0, n)
    t = rng.uniform(0.0, 2 * np.pi, n)
    return C + r[:, None] * np.c_[np.sin(t), -np.cos(t)]


def radius(pts):
    return np.linalg.norm(pts - C, axis=1)


def test_there_and_back_is_the_same_point():
    m = wired()
    pts = random_points()
    back = m.to_board_many(m.to_image_many(pts))
    assert np.abs(back - pts).max() < 1e-6


def test_the_radius_never_changes():
    m = wired()
    img = m.without_wires().to_image_many(random_points())
    turned = m.to_board_many(img)
    plain = m.without_wires().to_board_many(img)
    assert np.abs(turned - plain).max() > 1.0  # the wires do turn points
    assert np.abs(radius(turned) - radius(plain)).max() < 1e-9


@pytest.mark.parametrize("i", range(20))
def test_a_dart_is_scored_by_the_real_wire(i):
    m = wired()
    for r in PROBE_R:
        for mm, number in ((-0.3, config.SECTOR_ORDER[i]),
                           (0.3, config.SECTOR_ORDER[(i + 1) % 20])):
            pixel = m.without_wires().to_image(beside_wire(i, r, mm))
            got = board.classify_from_camera(pixel, m)
            assert got["sector"] == number, (i, r, mm, got["segment"])


def test_twenty_across_the_top():
    m = wired()
    for r in (60.0, 135.0):
        for theta in (355.0, 359.9, 0.0, 5.0):
            pixel = m.without_wires().to_image(at(r, theta))
            assert board.classify_from_camera(pixel, m)["sector"] == 20, (r, theta)


def _ring_at(r):
    if r < config.TRIPLE_INNER_RADIUS:
        return "inner_single"
    if r < config.TRIPLE_OUTER_RADIUS:
        return "triple"
    if r < config.DOUBLE_INNER_RADIUS:
        return "outer_single"
    return "double"


@pytest.mark.parametrize("i", range(20))
def test_the_light_covers_the_scored_bed(i):
    m = wired()
    before, after = config.SECTOR_ORDER[i], config.SECTOR_ORDER[(i + 1) % 20]
    for r in PROBE_R:
        for mm, mine, other in ((-0.5, before, after), (0.5, after, before)):
            pixel = m.without_wires().to_image(beside_wire(i, r, mm))
            for number, inside in ((mine, True), (other, False)):
                cell = boardfx._polygon_float(m, _ring_at(r), number).astype(np.float32)
                got = cv2.pointPolygonTest(cell, pixel, False)
                assert (got >= 0) is inside, (i, r, mm, number)


def test_no_wires_changes_nothing():
    plain = true_mapping()
    zero = wired(np.zeros((20, 2)))
    assert plain.wires is None
    assert plain.without_wires() is plain
    pts = random_points()
    img = plain.to_image_many(pts)
    assert np.abs(zero.to_image_many(pts) - img).max() < 1e-9
    assert np.abs(zero.to_board_many(img) - plain.to_board_many(img)).max() < 1e-9


def test_without_wires_keeps_the_rest():
    m = wired()
    bare = m.without_wires()
    assert bare.wires is None
    assert np.array_equal(bare.H, m.H)
    assert (bare.k1, bare.lens_center) == (m.k1, m.lens_center)


def test_the_wires_are_copied():
    wires = uneven_wires()
    m = wired(wires)
    wires[0, 0] += 50.0
    assert np.array_equal(m.wires, uneven_wires())


def test_bad_wires_are_refused():
    nan = uneven_wires()
    nan[7, 1] = np.nan
    crossed = np.zeros((20, 2))
    crossed[3, 0], crossed[4, 0] = 3.0, -3.0  # cross at 15.9 mm, not at 170
    for bad in (np.zeros((3, 2)), nan, crossed):
        with pytest.raises(ValueError):
            wired(bad)


def test_files_with_and_without_wires_load(tmp_path):
    m = true_mapping()
    base = dict(homography=m.H, lens_k1=m.k1, lens_center=np.array(m.lens_center))
    nan = uneven_wires()
    nan[0, 0] = np.nan
    crossed = np.zeros((20, 2))
    crossed[3, 0], crossed[4, 0] = 3.0, -3.0
    cases = {"good": uneven_wires(), "none": None, "shape": np.zeros((3, 2)), "nan": nan,
             "crossed": crossed}
    for name, wires in cases.items():
        path = tmp_path / f"{name}.npz"
        extra = {} if wires is None else {"wire_offsets": wires}
        np.savez(str(path), **base, **extra)
        got = board.load_board_mapping(path)
        assert np.array_equal(got.H, m.H) and got.k1 == m.k1
        if name == "good":
            assert np.array_equal(got.wires, wires)
        else:
            assert got.wires is None, name


def test_the_head_on_view_ignores_wires():
    m = wired()
    assert live._flat(m, 1.5) == live._flat(m.without_wires(), 1.5)


# --- measuring the wires ----------------------------------------------------

PROBES = np.array(boardfit.WIRE_PROBE_RADII_MM, dtype=float)


def painted(wires):
    """A mapping to paint with. The wires are set unchecked, so a test can paint
    a board that the mapping itself would refuse (they cross inside the bull)."""
    m = true_mapping()
    m.wires = np.asarray(wires, dtype=float)
    return m


def offsets_mm(wires):
    return wires[:, :1] + wires[:, 1:] * PROBES


def wire_name(i):
    return f"{config.SECTOR_ORDER[i]}/{config.SECTOR_ORDER[(i + 1) % 20]}"


def measure(img):
    return boardfit.measure_wires(img, true_mapping())


def paint_where(img, mask_of, grey):
    """Paint grey the pixels whose true board (radius, angle) pass `mask_of`."""
    h, w = img.shape[:2]
    ys, xs = np.mgrid[0:h, 0:w]
    b = true_mapping().to_board_many(np.c_[xs.ravel(), ys.ravel()].astype(float))
    theta = np.degrees(np.arctan2(b[:, 0] - C[0], -(b[:, 1] - C[1]))) % 360
    img[mask_of(radius(b), theta).reshape(h, w)] = grey


def test_wires_are_measured():
    truth = uneven_wires()
    wires, rep = measure(render_board(wired()))
    assert rep["ok"] and rep["reason"] == ""
    error = np.abs(offsets_mm(wires) - offsets_mm(truth))
    assert error.max() < 0.3
    assert 0 <= rep["rms_mm"] < 0.3
    worst = int(np.abs(offsets_mm(truth)).max(axis=1).argmax())
    assert rep["largest_wire"] == wire_name(worst)
    largest = offsets_mm(truth)[worst]
    assert rep["largest_mm"] == pytest.approx(largest[np.abs(largest).argmax()], abs=0.3)


def test_an_even_board_measures_even():
    wires, rep = measure(render_board(true_mapping()))
    assert rep["ok"], rep["reason"]
    assert np.abs(offsets_mm(wires)).max() < 0.3


def test_measuring_ignores_wires_already_there():
    img = render_board(wired())
    plain, _ = boardfit.measure_wires(img, true_mapping())
    again, _ = boardfit.measure_wires(img, wired())
    assert np.array_equal(plain, again)


def test_a_smudge_does_not_pull_a_wire():
    truth = uneven_wires()
    m = wired()
    img = render_board(m)
    centre = m.without_wires().to_image(beside_wire(5, 115.0, 1.5))
    edge = m.without_wires().to_image(beside_wire(5, 115.0, 4.5))
    cv2.circle(img, tuple(int(round(v)) for v in centre),
               int(round(math.dist(centre, edge))), (120, 120, 120), -1)
    wires, rep = measure(img)
    assert rep["ok"], rep["reason"]
    assert np.abs(offsets_mm(wires) - offsets_mm(truth))[5].max() < 0.3


def one_wire_moved():
    wires = np.zeros((20, 2))
    wires[14, 0] = 6.0
    return render_board(painted(wires)), r"8/11: [\d.]+ mm from its even place"


def one_wire_leaning():
    # 5.8 mm out at the double ring, but the beds beside it change by only 2 degrees.
    wires = np.zeros((20, 2))
    wires[14, 1] = 0.034
    return render_board(painted(wires)), r"8/11: 5\.[6-9] mm from its even place"


def thin_bed():
    wires = np.zeros((20, 2))
    wires[3, 0], wires[4, 0] = 2.6, -2.6
    return render_board(painted(wires)), r"bed 13: only [\d.]+ degrees wide"


def flat_wedge():
    img = render_board(true_mapping())
    paint_where(img, lambda r, t: (r < 170) & (np.abs(t - (9 + 18 * 16)) < 8), (120, 120, 120))
    return img, r"14/9: only 0 of 10 points"


def faint_wire():
    # The right way round and in the right place, but too faint to count.
    img = render_board(true_mapping())
    for side, grey in ((-1, 110), (1, 130)):
        paint_where(img, lambda r, t: (r < 170) & (np.abs(t - (297 + 4 * side)) <= 4), (grey,) * 3)
    return img, r"14/9: only 0 of 10 points"


def half_a_wire():
    img = render_board(true_mapping())
    paint_where(img, lambda r, t: (r < 102) & (np.abs(t - 297) < 8), (120, 120, 120))
    return img, r"14/9: only 5 of 10 points"


def no_black():
    img = render_board(true_mapping())
    img[(img == (40, 40, 40)).all(axis=2)] = (190, 215, 225)
    return img, r"20/1: only 0 of 10 points"


@pytest.mark.parametrize("case", [flat_wedge, faint_wire, half_a_wire, no_black,
                                  one_wire_moved, one_wire_leaning, thin_bed])
def test_refused_and_named(case):
    img, reason = case()
    wires, rep = measure(img)
    assert wires is None and not rep["ok"]
    assert re.fullmatch(reason, rep["reason"]), rep["reason"]


def test_a_wire_that_is_not_straight_is_refused(monkeypatch):
    real = boardfit._wire_points

    def bent(gray, mapping, i):
        radii, offsets = real(gray, mapping, i)
        if i == 14:  # every point 0.6 mm off: too little to be dropped
            offsets = offsets + 0.6 * (-1.0) ** np.arange(len(offsets))
        return radii, offsets

    monkeypatch.setattr(boardfit, "_wire_points", bent)
    wires, rep = measure(render_board(true_mapping()))
    assert wires is None
    assert re.fullmatch(r"8/11: points 0\.[67] mm off a straight line", rep["reason"]), rep["reason"]


def test_a_point_far_off_is_dropped():
    offsets = 1.0 + 0.01 * PROBES
    offsets[4] += 4.0
    line, left = boardfit._fit_wire(PROBES, offsets)
    assert line == pytest.approx([1.0, 0.01], abs=1e-3)
    assert len(left) == 9 and np.abs(left).max() < 0.01


def test_too_many_points_far_off_give_no_line():
    offsets = 1.0 + 0.01 * PROBES
    offsets[[1, 3, 5, 7, 9]] += [4.0, -4.0, 6.0, -5.0, 3.5]
    line, left = boardfit._fit_wire(PROBES, offsets)
    assert line is None and len(left) == 5


def blotted():
    """An even board with something dark over wire 6/10 at two of the probe radii."""
    img = render_board(true_mapping())
    paint_where(img, lambda r, t: (r > 130) & (r < 150) & (np.abs(t - (9 + 18 * 5)) < 8), (10, 10, 10))
    return img


def test_a_clean_board_has_no_weak_wires(capsys):
    _, rep = measure(render_board(true_mapping()))
    assert rep["weak"] == []
    assert calibrate._wire_fields(render_board(true_mapping()), true_mapping())
    assert "not all points" not in capsys.readouterr().out


def test_wires_short_of_points_are_named(capsys):
    _, rep = measure(blotted())
    assert rep["ok"] and rep["weak"] == ["6/10"]
    fields = calibrate._wire_fields(blotted(), true_mapping())
    assert fields["wire_offsets"].shape == (20, 2)  # still saved
    measured, warning = capsys.readouterr().out.splitlines()
    assert measured.startswith("Number wires: measured, ")
    assert warning == ("Number wires: not all points found at 6/10. "
                       "Was the board empty? If not, calibrate again.")


def test_beds_of_the_wrong_colour_are_refused():
    # One bed round: every step runs the other way.
    wires, rep = boardfit.measure_wires(render_board(true_mapping()),
                                        boardfit._rotated(true_mapping(), 18.0))
    assert wires is None and rep["reason"] == "20/1: only 0 of 10 points"


def damaged_file(tmp_path, member):
    """A calibration with one byte of `member`'s data changed."""
    m = true_mapping()
    arrays = dict(homography=np.ascontiguousarray(m.H), lens_k1=m.k1,
                  lens_center=np.array(m.lens_center), wire_offsets=uneven_wires())
    path = tmp_path / "damaged.npz"
    np.savez(str(path), **arrays)
    raw = bytearray(path.read_bytes())
    start = raw.find(arrays[member].tobytes())
    assert start > 0
    raw[start + 3] ^= 0xFF
    path.write_bytes(bytes(raw))
    return path


def test_a_damaged_wire_byte_loads_without_wires(tmp_path):
    got = board.load_board_mapping(damaged_file(tmp_path, "wire_offsets"))
    assert got.wires is None
    assert np.array_equal(got.H, true_mapping().H)


def test_a_damaged_homography_still_raises(tmp_path):
    with pytest.raises(zipfile.BadZipFile):
        board.load_board_mapping(damaged_file(tmp_path, "homography"))


# --- calibration saves them --------------------------------------------------

@pytest.fixture
def calibration_path(tmp_path, monkeypatch):
    path = tmp_path / "board_homography.npz"
    monkeypatch.setattr(config, "BOARD_HOMOGRAPHY_PATH", path)
    monkeypatch.setattr(calibrate, "load_crop_roi", lambda: None)
    monkeypatch.setattr(calibrate, "load_crop_rotation", lambda: 0)
    return path


def write_click_calibration(path, **extra):
    clicks, _, H = click_calibration(true_mapping(), noise_px=2.0)
    np.savez(path, homography=H, click_points=clicks, scale_factor=1.0, **extra)


def auto(path, img, **extra):
    np.savez(path, homography=np.eye(3), **extra)
    return calibrate.auto_calibrate_board(img)


def refine(path, img, **extra):
    write_click_calibration(path, **extra)
    return calibrate.refine_saved_calibration(img)


def check_saved_wires(path, out):
    assert "Number wires: measured, largest offset" in out
    data = np.load(path)
    assert data["wire_offsets"].shape == (20, 2) and float(data["wire_rms_mm"]) < 0.3
    loaded = board.load_board_mapping(path)
    bare = true_mapping()
    for i in range(20):
        true_points = np.array([beside_wire(i, r, 0.0) for r in PROBES])
        even = np.array([at(r, 9 + 18 * i) for r in PROBES])
        found = loaded.to_board_many(bare.to_image_many(true_points))
        assert np.linalg.norm(found - even, axis=1).max() < 0.4, wire_name(i)


def test_auto_calibration_saves_the_wires(calibration_path, capsys):
    assert auto(calibration_path, render_board(wired()))
    check_saved_wires(calibration_path, capsys.readouterr().out)


def test_refine_saves_the_wires(calibration_path, capsys):
    assert refine(calibration_path, render_board(wired()))
    check_saved_wires(calibration_path, capsys.readouterr().out)


OLD_WIRES = dict(wire_offsets=np.ones((20, 2)), wire_rms_mm=0.1)


@pytest.mark.parametrize("calibration", [auto, refine])
def test_old_wires_are_not_kept(calibration_path, monkeypatch, capsys, calibration):
    refusal = {"ok": False, "reason": "14/9: only 4 of 10 points"}
    monkeypatch.setattr(boardfit, "measure_wires", lambda *a: (None, refusal))
    assert calibration(calibration_path, render_board(wired()), **OLD_WIRES)
    assert not {"wire_offsets", "wire_rms_mm"} & set(np.load(calibration_path).files)
    assert ("Number wires: not measured (14/9: only 4 of 10 points). "
            "Evenly spaced wires are used.\n") in capsys.readouterr().out


@pytest.mark.parametrize("calibration", [auto, refine])
def test_a_crash_while_measuring_does_not_lose_the_calibration(
        calibration_path, monkeypatch, capsys, calibration):
    def boom(*args):
        raise RuntimeError("boom")
    monkeypatch.setattr(boardfit, "measure_wires", boom)
    assert calibration(calibration_path, render_board(wired()), **OLD_WIRES)
    assert not {"wire_offsets", "wire_rms_mm"} & set(np.load(calibration_path).files)
    assert board.load_board_mapping(calibration_path).wires is None
    assert ("Number wires: not measured (boom). Evenly spaced wires are used."
            in capsys.readouterr().out)
