"""Tests for the lens-aware board mapping and ring-edge calibration refinement."""

import numpy as np
import pytest

from dartscorer import board, boardfit, config

C = np.array(config.CANONICAL_CENTER, dtype=float)
SIZE = (540, 640)  # h, w
LENS_CENTER = (420.0, 288.0)


def true_mapping(k1=-0.10):
    """A tilted camera view of the board with some lens distortion."""
    import cv2
    src = np.float32([[60, 40], [600, 70], [570, 520], [80, 500]])
    dst = np.float32([[-20, -20], [360, -20], [360, 360], [-20, 360]])
    return board.BoardMapping(cv2.getPerspectiveTransform(src, dst), k1, LENS_CENTER)


def render_board(mapping):
    """Paint an image whose ring colours follow `mapping` exactly."""
    h, w = SIZE
    ys, xs = np.mgrid[0:h, 0:w]
    b = mapping.to_board_many(np.c_[xs.ravel(), ys.ravel()].astype(float))
    r = np.linalg.norm(b - C, axis=1)
    theta = np.degrees(np.arctan2(b[:, 0] - C[0], -(b[:, 1] - C[1]))) % 360
    sector = ((theta + 9) // 18).astype(int) % 2
    ring = ((r >= 99) & (r < 107)) | ((r >= 162) & (r < 170))
    img = np.zeros((h * w, 3), np.uint8)
    img[(r < 170) & (sector == 0)] = (40, 40, 40)        # black segments
    img[(r < 170) & (sector == 1)] = (190, 215, 225)     # cream segments
    img[ring & (sector == 0)] = (60, 50, 220)            # red
    img[ring & (sector == 1)] = (80, 160, 40)            # green
    img[r >= 170] = (30, 30, 30)
    return img.reshape(h, w, 3)


def click_calibration(mapping, noise_px, seed=0):
    """Simulate the 21-click calibration with clicking error."""
    import cv2
    from dartscorer.calibrate import _compute_canonical_destinations
    targets = np.array(_compute_canonical_destinations(1.0))
    rng = np.random.default_rng(seed)
    clicks = mapping.to_image_many(targets) + rng.normal(0, noise_px, targets.shape)
    H, _ = cv2.findHomography(clicks.astype(np.float32), targets.astype(np.float32), 0)
    return clicks, targets, H


# --- BoardMapping -----------------------------------------------------------

def test_mapping_round_trips_with_lens_term():
    m = true_mapping()
    pts = np.array([[100.0, 80.0], [320.0, 270.0], [600.0, 500.0]])
    assert m.to_image_many(m.to_board_many(pts)) == pytest.approx(pts, abs=1e-6)
    assert m.to_image(m.to_board((333, 222))) == pytest.approx((333, 222), abs=1e-6)


def test_mapping_without_lens_term_equals_plain_homography():
    m = true_mapping(k1=0.0)
    assert board.apply_homography((200, 300), m) == pytest.approx(
        board.apply_homography((200, 300), m.H), abs=1e-3)
    assert board.image_from_board((170, 170), m.H) == pytest.approx(m.to_image((170, 170)))


def test_lens_term_moves_points_more_at_the_edge():
    m = true_mapping(k1=-0.10)
    near = np.linalg.norm(m.undistort([[430, 290]]) - [[430, 290]])
    far = np.linalg.norm(m.undistort([[40, 40]]) - [[40, 40]])
    assert far > 10 * near


def test_old_calibration_files_load_as_plain_homography(tmp_path):
    p = tmp_path / "h.npz"
    np.savez(p, homography=np.eye(3))
    m = board.load_board_mapping(p)
    assert m.k1 == 0.0 and m.to_board((5, 7)) == pytest.approx((5, 7))
    np.savez(p, homography=np.eye(3), lens_k1=-0.05, lens_center=np.array([10.0, 20.0]))
    m = board.load_board_mapping(p)
    assert m.k1 == -0.05 and m.lens_center == (10.0, 20.0)
    assert board.load_board_mapping(tmp_path / "missing.npz") is None


# --- refinement -------------------------------------------------------------

def test_refinement_recovers_rings_from_a_sloppy_click_calibration():
    truth = true_mapping(k1=-0.10)
    img = render_board(truth)
    clicks, targets, H = click_calibration(truth, noise_px=2.0)

    mapping, rep = boardfit.refine_mapping(img, H, clicks, targets, LENS_CENTER)

    assert rep["ok"]
    assert rep["rms_before"] > 1.0          # the click fit really was off
    assert rep["rms_after"] < 0.35
    assert rep["worst_after"] < 1.0
    # and it is right about real points on the board, not just the edges it fitted
    probe = np.array([[C[0] + r * np.sin(t), C[1] - r * np.cos(t)]
                      for r in (60, 103, 135, 166) for t in np.radians([10, 100, 190, 280])])
    err = np.linalg.norm(mapping.to_board_many(truth.to_image_many(probe)) - probe, axis=1)
    before = np.linalg.norm(board.BoardMapping(H).to_board_many(truth.to_image_many(probe)) - probe, axis=1)
    assert err.max() < 1.0 < before.max()


def test_refinement_keeps_rotation_from_the_clicks():
    truth = true_mapping(k1=-0.08)
    clicks, targets, H = click_calibration(truth, noise_px=1.0, seed=3)
    mapping, rep = boardfit.refine_mapping(render_board(truth), H, clicks, targets, LENS_CENTER)
    assert rep["ok"]
    top = mapping.to_board(truth.to_image((C[0], C[1] - 135)))   # middle of the 20 segment
    assert abs(np.degrees(np.arctan2(top[0] - C[0], -(top[1] - C[1])))) < 1.0


def test_refinement_refuses_an_image_without_rings():
    truth = true_mapping()
    clicks, targets, H = click_calibration(truth, noise_px=1.0)
    blank = np.full((*SIZE, 3), 90, np.uint8)
    mapping, rep = boardfit.refine_mapping(blank, H, clicks, targets, LENS_CENTER)
    assert not rep["ok"] and "ring edge points" in rep["reason"]
    assert mapping.k1 == 0.0 and np.allclose(mapping.H, H)


def test_lens_center_follows_the_crop():
    w, h = config.CAMERA_WIDTH, config.CAMERA_HEIGHT
    assert boardfit.lens_center_in_crop(None) == (w / 2, h / 2)
    assert boardfit.lens_center_in_crop((92, 0, 640, 541)) == (w / 2 - 92, h / 2)
    assert boardfit.lens_center_in_crop((92, 0, 640, 541), rotation=90) == (320.0, 270.5)


# --- automatic calibration (no clicks) --------------------------------------

def _rolled(mapping, deg):
    """The same camera view with the board turned by `deg` in its own plane."""
    return boardfit._rotated(mapping, deg)


def _max_error_mm(found, truth):
    probe = np.array([[C[0] + r * np.sin(t), C[1] - r * np.cos(t)]
                      for r in (0, 60, 103, 135, 166, 170) for t in np.radians(np.arange(0, 360, 18))])
    return np.linalg.norm(found.to_board_many(truth.to_image_many(probe)) - probe, axis=1).max()


@pytest.mark.parametrize("roll", [0.0, 6.0, -11.0])
def test_auto_calibration_matches_the_true_board_without_clicks(roll):
    truth = _rolled(true_mapping(k1=-0.10), roll)
    found, rep = boardfit.auto_calibrate(render_board(truth), LENS_CENTER)
    assert rep["ok"], rep["reason"]
    assert rep["rms_after"] < 0.35
    assert _max_error_mm(found, truth) < 0.8
    assert found.k1 == pytest.approx(-0.10, abs=0.02)


def test_sector_phase_reads_rotation_from_the_colours():
    truth = true_mapping(k1=0.0)
    img = render_board(truth)
    delta, strength = boardfit.sector_phase(img, truth)
    assert min(delta, 36 - delta) < 0.3 and strength > 0.8
    delta, _ = boardfit.sector_phase(img, _rolled(truth, 5.0))
    assert delta == pytest.approx(5.0, abs=0.3)


def test_auto_calibration_refuses_a_badly_rotated_picture():
    truth = _rolled(true_mapping(k1=-0.05), 18.0)   # a cream sector is now on top
    found, rep = boardfit.auto_calibrate(render_board(truth), LENS_CENTER)
    # 18 degrees is exactly ambiguous: it must not silently return a board
    # that is one sector out.
    assert found is None or _max_error_mm(found, truth) < 0.8


def test_auto_calibration_fails_cleanly_without_a_board():
    found, rep = boardfit.auto_calibrate(np.full((*SIZE, 3), 90, np.uint8), LENS_CENTER)
    assert found is None and not rep["ok"] and rep["reason"]


def test_auto_calibrate_board_writes_a_loadable_file(tmp_path, monkeypatch):
    from dartscorer import calibrate
    path = tmp_path / "board_homography.npz"
    monkeypatch.setattr(config, "BOARD_HOMOGRAPHY_PATH", path)
    monkeypatch.setattr(calibrate, "load_crop_roi", lambda: None)
    monkeypatch.setattr(calibrate, "load_crop_rotation", lambda: 0)
    truth = true_mapping(k1=0.0)
    np.savez(path, homography=np.eye(3))                      # an older calibration
    assert calibrate.auto_calibrate_board(render_board(truth))
    assert len(list(tmp_path.glob("board_homography.2*.npz"))) == 1   # old one kept
    assert _max_error_mm(board.load_board_mapping(path), truth) < 1.0
    # a failed attempt must leave the file alone
    before = path.read_bytes()
    assert not calibrate.auto_calibrate_board(np.full((*SIZE, 3), 90, np.uint8))
    assert path.read_bytes() == before


def test_a_dart_across_the_double_ring_is_named_in_the_refusal():
    import cv2
    truth = true_mapping(k1=-0.05)
    img = render_board(truth)
    # a dart lying across the double ring: a dark bar from outside the board inwards
    a = truth.to_image(C + [-190.0, 0.0])
    b = truth.to_image(C + [-130.0, 0.0])
    cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (35, 35, 35), 14)
    found, rep = boardfit.auto_calibrate(img, LENS_CENTER)
    assert found is None and not rep["ok"]
    assert "darts" in rep["reason"] and "empty" in rep["reason"]


def test_saving_a_new_crop_keeps_the_old_one(tmp_path, monkeypatch, capsys):
    from dartscorer import calibrate
    path = tmp_path / "crop_roi.npz"
    monkeypatch.setattr(config, "CROP_ROI_PATH", path)

    assert calibrate.save_crop_roi((89, 0, 632, 557), 0) is None      # nothing to keep yet
    assert calibrate.load_crop_roi() == (89, 0, 632, 557)

    assert calibrate.save_crop_roi((89, 0, 632, 557), 0) is None      # unchanged: no copy
    assert list(tmp_path.glob("crop_roi.2*.npz")) == []

    backup = calibrate.save_crop_roi((106, 1, 631, 561), 90)
    assert backup is not None and backup.exists()
    assert list(tmp_path.glob("crop_roi.2*.npz")) == [backup]
    assert tuple(int(v) for v in np.load(backup)["crop_roi"]) == (89, 0, 632, 557)
    assert calibrate.load_crop_roi() == (106, 1, 631, 561)
    assert calibrate.load_crop_rotation() == 90
    out = capsys.readouterr().out
    assert "(89, 0) 632x557" in out and backup.name in out


def test_auto_calibration_saves_a_picture_baseline(tmp_path, monkeypatch):
    from dartscorer import calibrate, conditions
    path = tmp_path / "board_homography.npz"
    monkeypatch.setattr(config, "BOARD_HOMOGRAPHY_PATH", path)
    monkeypatch.setattr(calibrate, "load_crop_roi", lambda: (89, 0, 632, 557))
    monkeypatch.setattr(calibrate, "load_crop_rotation", lambda: 0)
    img = render_board(true_mapping(k1=0.0))
    assert calibrate.auto_calibrate_board(img)
    b = conditions.load_baseline(path)
    assert b.crop_known and b.crop == (89, 0, 632, 557) and b.crop_rotation == 0
    assert b.image_size == (640, 540) and b.brightness > 0 and b.ring_points > 400
    assert conditions.compare(conditions.measure(img, board.load_board_mapping(path)), b,
                              (89, 0, 632, 557), 0, (640, 540)) == []


def test_refining_saves_a_picture_baseline(tmp_path, monkeypatch):
    from dartscorer import calibrate, conditions
    path = tmp_path / "board_homography.npz"
    monkeypatch.setattr(config, "BOARD_HOMOGRAPHY_PATH", path)
    monkeypatch.setattr(calibrate, "load_crop_roi", lambda: None)
    monkeypatch.setattr(calibrate, "load_crop_rotation", lambda: 0)
    truth = true_mapping(k1=-0.10)
    clicks, targets, H = click_calibration(truth, noise_px=2.0)
    np.savez(path, homography=H, click_points=clicks, scale_factor=1.0,
             baseline_brightness=np.float64(1.0))               # a stale baseline
    assert calibrate.refine_saved_calibration(render_board(truth))
    b = conditions.load_baseline(path)
    assert b.brightness is not None and b.brightness > 1.0 and b.image_size == (640, 540)


def test_a_failing_baseline_does_not_fail_the_calibration(tmp_path, monkeypatch, capsys):
    from dartscorer import calibrate, conditions
    path = tmp_path / "board_homography.npz"
    monkeypatch.setattr(config, "BOARD_HOMOGRAPHY_PATH", path)
    monkeypatch.setattr(calibrate, "load_crop_roi", lambda: None)
    monkeypatch.setattr(calibrate, "load_crop_rotation", lambda: 0)
    monkeypatch.setattr(conditions, "baseline_fields", lambda *a, **k: 1 / 0)
    assert calibrate.auto_calibrate_board(render_board(true_mapping(k1=0.0)))
    assert "Picture baseline not saved" in capsys.readouterr().out
    assert board.load_board_mapping(path) is not None


def test_a_failed_crop_save_leaves_the_old_crop(tmp_path, monkeypatch):
    from dartscorer import calibrate
    monkeypatch.setattr(config, "CROP_ROI_PATH", tmp_path / "crop_roi.npz")
    calibrate.save_crop_roi((89, 0, 632, 557), 0)

    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(calibrate.np, "savez", boom)
    try:
        calibrate.save_crop_roi((106, 1, 631, 561), 90)
        raised = False
    except OSError:
        raised = True
    assert raised
    monkeypatch.undo()
    monkeypatch.setattr(config, "CROP_ROI_PATH", tmp_path / "crop_roi.npz")
    assert calibrate.load_crop_roi() == (89, 0, 632, 557)
    assert not (tmp_path / "crop_roi.tmp.npz").exists()
