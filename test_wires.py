"""The board's own number wires (spec 2026-12-28-number-wires-design.md)."""

import math

import cv2
import numpy as np
import pytest

from dartscorer import board, boardfit, boardfx, config, live
from test_boardfit import true_mapping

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
    cases = {"good": uneven_wires(), "none": None, "shape": np.zeros((3, 2)), "nan": nan}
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
