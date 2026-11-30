"""
boardfit.py — Refine the board calibration from the board's own ring colours.

The click calibration pins the mapping with 21 hand clicks: the bull and one
eyeballed point per sector, all on the outer wire. That leaves every inner
ring unconstrained and inherits the click error (measured: the triple ring
up to ~4 mm out on one side of the board).

The red/green rings are a far better target. Their inner and outer colour
edges lie at known radii (99, 107, 162, 170 mm), all the way round, on the
board surface where dart tips actually land. This module finds those edges
in an image of the empty board and fits homography + one radial lens term to
them. The clicks are kept only to fix rotation, which rings cannot.
"""

import numpy as np
import cv2
from scipy.optimize import least_squares

from dartscorer import config
from dartscorer.board import BoardMapping, as_mapping

RINGS_MM = (
    (config.TRIPLE_INNER_RADIUS, config.TRIPLE_OUTER_RADIUS),
    (config.DOUBLE_INNER_RADIUS, config.DOUBLE_OUTER_RADIUS),
)
SEARCH_PAD_MM = 10.0       # how far either side of a ring to look for its edges
MIN_RING_CONTRAST = 25.0   # colourfulness step that counts as a ring
MIN_EDGE_POINTS = 200
MIN_SECTORS_COVERED = 15
CLICK_WEIGHT = 0.15        # clicks are ~1-2 mm noisy; they only pin rotation


def _colourfulness(image_bgr):
    """High on the red/green rings, low on black and cream."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(image_bgr, (3, 3), 0), cv2.COLOR_BGR2HSV).astype(np.float32)
    return hsv[..., 1] * (hsv[..., 2] / 255.0)


def find_ring_edges(image_bgr, mapping, step_deg=1.5):
    """Locate ring colour edges along rays from the board centre.

    Args:
        image_bgr: image of the board with no darts in it.
        mapping: current best BoardMapping (or 3x3 homography).

    Returns:
        (points, radii_mm, angles_deg): (N, 2) pixel positions of edges, the
        board radius each edge should map to, and the ray angle.
    """
    mapping = as_mapping(mapping)
    sat = _colourfulness(image_bgr)
    h, w = sat.shape
    cx, cy = config.CANONICAL_CENTER
    pts_out, radii, angles = [], [], []
    half = config.SECTOR_SPAN_DEG / 2
    for deg in np.arange(0.0, 360.0, step_deg):
        # skip rays that run along a sector wire
        if abs(((deg + half) % config.SECTOR_SPAN_DEG) - 0) < 1.2 or \
           abs(((deg + half) % config.SECTOR_SPAN_DEG) - config.SECTOR_SPAN_DEG) < 1.2:
            continue
        th = np.radians(deg)
        for lo, hi in RINGS_MM:
            rs = np.arange(lo - SEARCH_PAD_MM, hi + SEARCH_PAD_MM, 0.1)
            board = np.stack([cx + rs * np.sin(th), cy - rs * np.cos(th)], axis=1)
            img = mapping.to_image_many(board).astype(np.float32)
            if img[:, 0].min() < 0 or img[:, 1].min() < 0 or img[:, 0].max() > w - 1 or img[:, 1].max() > h - 1:
                continue
            v = cv2.remap(sat, img[:, 0].reshape(-1, 1), img[:, 1].reshape(-1, 1),
                          cv2.INTER_LINEAR).ravel()
            inside = v[(rs > lo + 2) & (rs < hi - 2)].mean()
            outside = np.r_[v[rs < lo - 5], v[rs > hi + 5]].mean()
            if inside - outside < MIN_RING_CONTRAST:
                continue
            above = v > (inside + outside) / 2
            mid = int(np.argmin(np.abs(rs - (lo + hi) / 2)))
            if not above[mid]:
                continue
            i = mid
            while i > 0 and above[i]:
                i -= 1
            j = mid
            while j < len(rs) - 1 and above[j]:
                j += 1
            if i == 0 or j == len(rs) - 1:
                continue  # ring ran off the search window: not trustworthy
            pts_out += [img[i], img[j]]
            radii += [lo, hi]
            angles += [deg, deg]
    return (np.array(pts_out, dtype=np.float64).reshape(-1, 2),
            np.array(radii, dtype=np.float64), np.array(angles, dtype=np.float64))


def ring_errors(mapping, points, radii):
    """Signed radial error (mm) of each edge point under a mapping."""
    c = np.array(config.CANONICAL_CENTER, dtype=np.float64)
    return np.linalg.norm(as_mapping(mapping).to_board_many(points) - c, axis=1) - radii


def _unpack(x, lens_center):
    return BoardMapping(np.append(x[:8], 1.0).reshape(3, 3), x[8], lens_center)


def fit_mapping(points, radii, clicks, click_targets, start, lens_center):
    """Fit homography + k1 so ring edges land on their radii.

    Args:
        points, radii: from find_ring_edges.
        clicks: (21, 2) calibration clicks in pixels (bull first).
        click_targets: (21, 2) where those clicks belong on the board.
        start: starting BoardMapping.
        lens_center: (x, y) of the lens axis in the same pixel space.

    Returns:
        BoardMapping.
    """
    start = as_mapping(start)
    c = np.array(config.CANONICAL_CENTER, dtype=np.float64)
    clicks = np.asarray(clicks, dtype=np.float64)
    targets = np.asarray(click_targets, dtype=np.float64)
    radial = targets[1:] - c
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    tangent = np.c_[-radial[:, 1], radial[:, 0]]

    def residuals(x):
        m = _unpack(x, lens_center)
        ring = np.linalg.norm(m.to_board_many(points) - c, axis=1) - radii
        off = m.to_board_many(clicks[1:]) - targets[1:]
        return np.r_[ring, CLICK_WEIGHT * (off * tangent).sum(axis=1)]

    x0 = np.r_[(start.H / start.H[2, 2]).ravel()[:8], start.k1]
    sol = least_squares(residuals, x0, loss="soft_l1", f_scale=1.0, x_scale="jac")
    return _unpack(sol.x, lens_center)


def refine_mapping(image_bgr, start, clicks, click_targets, lens_center, passes=2):
    """Refine a click calibration against the ring edges in an image.

    Returns:
        (mapping, report). mapping is the refined BoardMapping, or `start`
        unchanged if the rings could not be found well enough or the fit did
        not improve. report is a dict: ok, reason, n_points, rms_before,
        rms_after, worst_before, worst_after (mm).
    """
    start = as_mapping(start)
    current = start
    report = {"ok": False, "reason": "", "n_points": 0}
    for _ in range(passes):
        points, radii, angles = find_ring_edges(image_bgr, current)
        sectors = len(set((angles // config.SECTOR_SPAN_DEG).astype(int))) if len(angles) else 0
        report["n_points"] = len(points)
        if len(points) < MIN_EDGE_POINTS or sectors < MIN_SECTORS_COVERED:
            report["reason"] = (f"found only {len(points)} ring edge points over {sectors} "
                                f"sectors (need {MIN_EDGE_POINTS} over {MIN_SECTORS_COVERED}); "
                                "is the board empty, in frame and evenly lit?")
            return start, report
        current = fit_mapping(points, radii, clicks, click_targets, current, lens_center)

    points, radii, _ = find_ring_edges(image_bgr, current)
    before, after = ring_errors(start, points, radii), ring_errors(current, points, radii)
    report.update(
        n_points=len(points),
        rms_before=float(np.sqrt((before ** 2).mean())), rms_after=float(np.sqrt((after ** 2).mean())),
        worst_before=float(np.abs(before).max()), worst_after=float(np.abs(after).max()))
    if report["rms_after"] >= report["rms_before"]:
        report["reason"] = "refit was no better than the click calibration"
        return start, report
    report["ok"] = True
    return current, report


def lens_center_in_crop(crop_roi, rotation=0):
    """Lens axis position in cropped-frame pixels (the frame centre, shifted
    by the crop). With a rotated crop it is approximated by the crop centre."""
    if crop_roi is None:
        return config.CAMERA_WIDTH / 2.0, config.CAMERA_HEIGHT / 2.0
    x, y, w, h = [float(v) for v in crop_roi]
    if rotation:
        return w / 2.0, h / 2.0
    return config.CAMERA_WIDTH / 2.0 - x, config.CAMERA_HEIGHT / 2.0 - y
