"""
conditions.py — Measure a picture, hold a calibration baseline, compare the two.

Pure: no camera, no HTTP. Calibration stores a baseline beside the board
mapping; the live scorer measures the current picture now and then and asks
`compare` what, if anything, has changed since calibration.
"""

from dataclasses import dataclass

import cv2
import numpy as np

from dartscorer import config
from dartscorer.board import as_mapping
from dartscorer.boardfit import _colourfulness, find_ring_edges, lens_center_in_crop, ring_errors

RECALIBRATE = "Empty the board, then: uv run calibrate --auto --no-undistort"
LIGHT_FIX = "Check the room light, or recalibrate in this light."

KINDS = ("crop", "size", "moved", "light", "colour", "focus")  # worst first


@dataclass(frozen=True)
class Conditions:
    brightness: float
    contrast: float
    colour: float
    sharpness: float
    ring_error_mm: float | None    # None without a mapping or with too few edge points
    ring_points: int | None        # None without a mapping


@dataclass(frozen=True)
class Baseline:
    brightness: float | None       # the four measures are None for a calibration made before this change
    contrast: float | None
    colour: float | None
    sharpness: float | None
    ring_points: int | None
    crop: tuple[int, int, int, int] | None    # (x, y, w, h); None = no crop, or unknown when crop_known is False
    crop_rotation: int
    crop_known: bool               # False for an old file: fall back to lens_center
    image_size: tuple[int, int] | None        # (w, h) of the calibration picture
    lens_center: tuple[float, float] | None
    ring_error_mm: float | None = None    # how far off the rings the calibration itself was


@dataclass(frozen=True)
class Problem:
    kind: str                      # one of KINDS
    text: str
    fix: str


def _board_mask(shape, mapping):
    """Pixels inside the outer double wire, or None if there are none."""
    if mapping is None:
        return None
    cx, cy = config.CANONICAL_CENTER
    t = np.radians(np.arange(180) * 2.0)
    board = np.stack([cx + config.DOUBLE_OUTER_RADIUS * np.sin(t),
                      cy - config.DOUBLE_OUTER_RADIUS * np.cos(t)], axis=1)
    pts = np.round(as_mapping(mapping).to_image_many(board)).astype(np.int32)
    mask = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(mask, [pts.reshape(-1, 1, 2)], 255)
    return mask.astype(bool) if mask.any() else None


def measure(image_bgr, mapping=None):
    """Brightness, contrast, colour strength, sharpness and ring-edge fit."""
    mask = _board_mask(image_bgr.shape, mapping)
    grey = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(grey, cv2.CV_64F)
    colour = _colourfulness(image_bgr)
    if mask is None:
        mask = np.ones(grey.shape, bool)
    g = grey[mask].astype(np.float64)
    ring_error = ring_points = None
    if mapping is not None:
        points, radii, _ = find_ring_edges(image_bgr, mapping)
        ring_points = int(len(points))
        if ring_points >= config.PICTURE_MIN_RING_POINTS:
            ring_error = float(np.median(np.abs(ring_errors(mapping, points, radii))))
    return Conditions(
        brightness=float(g.mean()), contrast=float(g.std()),
        colour=float(colour[mask].mean()), sharpness=float(lap[mask].var()),
        ring_error_mm=ring_error, ring_points=ring_points)


def baseline_fields(image_bgr, mapping, crop_roi, crop_rotation):
    """npz-ready arrays describing the picture a calibration was made in."""
    c = measure(image_bgr, mapping)
    h, w = image_bgr.shape[:2]
    return {
        "baseline_brightness": np.float64(c.brightness),
        "baseline_contrast": np.float64(c.contrast),
        "baseline_colour": np.float64(c.colour),
        "baseline_sharpness": np.float64(c.sharpness),
        "baseline_ring_points": np.int32(c.ring_points or 0),
        "baseline_ring_error_mm": np.float64(
            np.nan if c.ring_error_mm is None else c.ring_error_mm),
        "baseline_crop_roi": (np.array([int(v) for v in crop_roi], dtype=np.int32)
                              if crop_roi is not None else np.zeros(0, dtype=np.int32)),
        "baseline_crop_rotation": np.int32(crop_rotation),
        "baseline_image_size": np.array([w, h], dtype=np.int32),
    }


def load_baseline(path=None):
    """The baseline stored with the board calibration, or None if no file."""
    path = config.BOARD_HOMOGRAPHY_PATH if path is None else path
    if not path.exists():
        return None
    with np.load(str(path), allow_pickle=False) as data:
        files = data.files

        def num(key, cast=float):
            return cast(data[key]) if key in files else None

        crop_known = "baseline_crop_roi" in files
        crop = None
        if crop_known and len(data["baseline_crop_roi"]) == 4:
            crop = tuple(int(v) for v in data["baseline_crop_roi"])
        size = (tuple(int(v) for v in data["baseline_image_size"])
                if "baseline_image_size" in files else None)
        lens = (tuple(float(v) for v in data["lens_center"]) if "lens_center" in files else None)
        ring_err = num("baseline_ring_error_mm")
        if ring_err is not None and np.isnan(ring_err):
            ring_err = None
        return Baseline(
            brightness=num("baseline_brightness"), contrast=num("baseline_contrast"),
            colour=num("baseline_colour"), sharpness=num("baseline_sharpness"),
            ring_points=num("baseline_ring_points", int),
            crop=crop, crop_rotation=num("baseline_crop_rotation", int) or 0,
            crop_known=crop_known, image_size=size, lens_center=lens, ring_error_mm=ring_err)


def compare(now, baseline, crop_now, rotation_now, frame_size):
    """What has changed since calibration, worst first. Empty when nothing."""
    problems = []
    crop_changed = False
    if baseline.crop_known:
        crop_changed = ((crop_now is None and baseline.crop is not None)
                        or (crop_now is not None and baseline.crop is None)
                        or (crop_now is not None and tuple(crop_now) != tuple(baseline.crop))
                        or rotation_now != baseline.crop_rotation)
    elif baseline.lens_center is not None and rotation_now == 0:
        lx, ly = lens_center_in_crop(crop_now, 0)
        crop_changed = (abs(lx - baseline.lens_center[0]) > 0.5
                        or abs(ly - baseline.lens_center[1]) > 0.5)
    if crop_changed:
        problems.append(Problem(
            "crop", "The crop has changed since the board was calibrated. Scores will be wrong.",
            RECALIBRATE))
    if baseline.image_size is not None and tuple(frame_size) != tuple(baseline.image_size):
        w, h = frame_size
        w0, h0 = baseline.image_size
        problems.append(Problem(
            "size", f"The picture is {w}x{h}; the board was calibrated at {w0}x{h0}. "
                    "Scores will be wrong.", RECALIBRATE))
    if problems:
        return problems

    light = False
    b = baseline.brightness
    if b is not None:
        band = config.PICTURE_LIGHT_BAND
        if now.brightness < b * (1 - band) or now.brightness > b * (1 + band):
            light = True
            word = "darker" if now.brightness < b else "brighter"
            problems.append(Problem(
                "light", f"The picture is {word} than at calibration "
                         f"({now.brightness:.0f} against {b:.0f}).", LIGHT_FIX))

    moved_limit = config.PICTURE_MOVED_MM + (baseline.ring_error_mm or 0.0)
    if now.ring_points is not None:
        if now.ring_error_mm is not None and now.ring_error_mm > moved_limit:
            problems.append(Problem(
                "moved", f"The board has moved {now.ring_error_mm:.1f} mm since calibration. "
                         "Scores may be wrong.", RECALIBRATE))
        elif not light:
            if baseline.ring_points:
                limit = config.PICTURE_RING_POINTS_SHARE * baseline.ring_points
            else:
                limit = config.PICTURE_RING_POINTS_FLOOR
            if now.ring_points < limit:
                problems.append(Problem(
                    "moved", f"The rings are not where the calibration says "
                             f"({now.ring_points} edge points found). Scores may be wrong.",
                    RECALIBRATE))

    if baseline.colour is not None and now.colour < config.PICTURE_COLOUR_SHARE * baseline.colour:
        problems.append(Problem(
            "colour", f"The ring colours look washed out ({now.colour:.0f} against "
                      f"{baseline.colour:.0f}).", LIGHT_FIX))
    if baseline.sharpness is not None and now.sharpness < config.PICTURE_FOCUS_SHARE * baseline.sharpness:
        problems.append(Problem(
            "focus", "The picture is blurrier than at calibration.",
            "Check the camera's focus and lens."))
    problems.sort(key=lambda p: KINDS.index(p.kind))
    return problems
