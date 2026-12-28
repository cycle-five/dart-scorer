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
from dartscorer.board import BoardMapping, as_mapping, wire_angles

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
                                "is the board empty (no darts in it), in frame and evenly lit?")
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


# ---------------------------------------------------------------------------
# Fully automatic calibration (no clicks)
# ---------------------------------------------------------------------------

SECTOR_PROBE_RADII_MM = (60.0, 75.0, 120.0, 135.0, 150.0)  # single beds, clear of rings
MAX_AUTO_ROTATION_DEG = 17.0  # how far from "20 straight up" the picture may be


def _ring_components(image_bgr):
    """Find the double and triple rings as connected coloured annuli.

    Returns [(outer_contour, inner_contour), ...] largest first, each contour
    an (N, 2) float array, or [] if fewer than two rings were found.
    """
    sat = np.clip(_colourfulness(image_bgr), 0, 255).astype(np.uint8)
    _, mask = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    rings = []
    for i in range(1, n):
        w, h, area = stats[i, cv2.CC_STAT_WIDTH], stats[i, cv2.CC_STAT_HEIGHT], stats[i, cv2.CC_STAT_AREA]
        if min(w, h) < 0.15 * min(mask.shape) or area > 0.4 * w * h:
            continue  # too small, or a filled blob rather than a ring
        contours, hierarchy = cv2.findContours((labels == i).astype(np.uint8), cv2.RETR_CCOMP,
                                               cv2.CHAIN_APPROX_NONE)
        outer = [c for c, hh in zip(contours, hierarchy[0]) if hh[3] < 0]
        holes = [c for c, hh in zip(contours, hierarchy[0]) if hh[3] >= 0]
        if not outer or not holes:
            continue
        o = max(outer, key=cv2.contourArea)
        hole = max(holes, key=cv2.contourArea)
        if cv2.contourArea(hole) < 0.5 * cv2.contourArea(o):
            continue
        rings.append((w * h, o.reshape(-1, 2).astype(np.float64), hole.reshape(-1, 2).astype(np.float64)))
    rings.sort(key=lambda r: -r[0])
    return [(o, h) for _, o, h in rings]


def _initial_mapping(image_bgr):
    """Rough homography from the ring outlines alone. Rotation is arbitrary."""
    rings = _ring_components(image_bgr)
    if len(rings) < 2:
        return None, ("could not find the double and triple rings as two unbroken coloured bands; "
                      "is the board empty (no darts in it), fully in frame and evenly lit?")
    (d_out, d_in), (t_out, t_in) = rings[0], rings[1]
    (ex, ey), (ea, eb), eang = cv2.fitEllipse(d_out.astype(np.float32))
    (tx, ty), (ta, tb), _ = cv2.fitEllipse(t_out.astype(np.float32))
    ratio = (ta * tb) ** 0.5 / (ea * eb) ** 0.5
    if not 0.5 < ratio < 0.75 or np.hypot(tx - ex, ty - ey) > 0.2 * max(ea, eb):
        return None, ("the two largest coloured bands are not a concentric double and triple ring; "
                      "is the board empty (no darts in it) and fully in frame?")

    # Affine start: the double ring's ellipse onto a 170 mm circle.
    cx, cy = config.CANONICAL_CENTER
    t = np.radians(eang)
    rot = np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
    scale = np.diag([2 * config.DOUBLE_OUTER_RADIUS / ea, 2 * config.DOUBLE_OUTER_RADIUS / eb])
    A = rot.T @ scale @ rot
    H0 = np.eye(3)
    H0[:2, :2] = A
    H0[:2, 2] = np.array([cx, cy]) - A @ np.array([ex, ey])

    groups = ((d_out, config.DOUBLE_OUTER_RADIUS), (d_in, config.DOUBLE_INNER_RADIUS),
              (t_out, config.TRIPLE_OUTER_RADIUS), (t_in, config.TRIPLE_INNER_RADIUS))
    pts = np.vstack([g[::max(1, len(g) // 150)] for g, _ in groups])
    radii = np.concatenate([np.full(len(g[::max(1, len(g) // 150)]), r) for g, r in groups])
    c = np.array([cx, cy], dtype=np.float64)
    up_img = np.array([ex, ey - 0.4 * eb])

    def residuals(x):
        m = BoardMapping(np.append(x, 1.0).reshape(3, 3))
        ring = np.linalg.norm(m.to_board_many(pts) - c, axis=1) - radii
        up = m.to_board(up_img)
        return np.r_[ring, 0.05 * (up[0] - cx)]  # weakly hold rotation still

    sol = least_squares(residuals, (H0 / H0[2, 2]).ravel()[:8], loss="soft_l1", x_scale="jac")
    return BoardMapping(np.append(sol.x, 1.0).reshape(3, 3)), ""


def sector_phase(image_bgr, mapping):
    """Where the black/cream sector pattern sits under a mapping.

    Returns (delta_deg, strength): the board angle (clockwise from top, mod
    36) at which a black sector is centred, and how cleanly the pattern
    showed up (0..1). Under a correct mapping delta is 0: sector 20 is black
    and centred at the top.
    """
    mapping = as_mapping(mapping)
    gray = cv2.cvtColor(cv2.GaussianBlur(image_bgr, (3, 3), 0), cv2.COLOR_BGR2GRAY).astype(np.float32)
    h, w = gray.shape
    cx, cy = config.CANONICAL_CENTER
    thetas = np.radians(np.arange(0.0, 360.0, 0.5))
    rows = []
    for r in SECTOR_PROBE_RADII_MM:
        img = mapping.to_image_many(np.stack([cx + r * np.sin(thetas), cy - r * np.cos(thetas)], 1)).astype(np.float32)
        if img[:, 0].min() < 0 or img[:, 1].min() < 0 or img[:, 0].max() > w - 1 or img[:, 1].max() > h - 1:
            continue
        v = cv2.remap(gray, img[:, 0].reshape(-1, 1), img[:, 1].reshape(-1, 1), cv2.INTER_LINEAR).ravel()
        rows.append((v - v.mean()) / (v.std() + 1e-6))
    if not rows:
        return 0.0, 0.0
    s = np.mean(rows, axis=0)
    coef = (s * np.exp(-1j * 10 * thetas)).sum() / len(thetas)   # 10 black/cream pairs per turn
    delta = (-np.degrees(np.angle(-coef)) / 10.0) % 36.0
    return float(delta), float(min(1.0, 2 * abs(coef) / 1.27))  # 1.27 = square wave fundamental


def _rotated(mapping, alpha_deg):
    """Rotate board coordinates by alpha (clockwise from top) about the bull."""
    a = np.radians(alpha_deg)
    cx, cy = config.CANONICAL_CENTER
    T = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1.0]])
    R = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    return BoardMapping(T @ R @ np.linalg.inv(T) @ mapping.H, mapping.k1, mapping.lens_center)


def _upright(image_bgr, mapping):
    """Rotate a ring-fitted mapping so sector 20 is at the top.

    The sector colours fix rotation to a multiple of 36 degrees; of those,
    the one nearest "20 points up in the picture" is taken.

    Returns (mapping, tilt_deg, strength); tilt is how far 20 is from
    straight up in the picture.
    """
    delta, strength = sector_phase(image_bgr, mapping)
    cx, cy = config.CANONICAL_CENTER
    centre = np.array(mapping.to_image((cx, cy)))
    up = mapping.to_board(centre + [0.0, -40.0])
    theta_up = np.degrees(np.arctan2(up[0] - cx, -(up[1] - cy)))
    k = round((theta_up - delta) / 36.0)
    black_up = delta + 36.0 * k
    return _rotated(mapping, -black_up), float(black_up - theta_up), strength


def auto_calibrate(image_bgr, lens_center):
    """Calibrate the board from one image of the empty board, with no clicks.

    Rings give everything except rotation; the black/cream sectors give
    rotation, assuming the board hangs with 20 at the top and the camera is
    not rolled more than MAX_AUTO_ROTATION_DEG.

    Returns:
        (mapping, report). mapping is None on failure. report: ok, reason,
        n_points, rms_after, worst_after (mm), tilt_deg, sector_strength.
    """
    report = {"ok": False, "reason": "", "n_points": 0}
    mapping, why = _initial_mapping(image_bgr)
    if mapping is None:
        report["reason"] = why
        return None, report

    cx, cy = config.CANONICAL_CENTER
    ang = np.radians(np.arange(config.NUM_SECTORS) * config.SECTOR_SPAN_DEG)
    targets = np.vstack([[cx, cy], np.stack([cx + config.DOUBLE_OUTER_RADIUS * np.sin(ang),
                                             cy - config.DOUBLE_OUTER_RADIUS * np.cos(ang)], 1)])
    tilt = strength = 0.0
    for _ in range(3):
        points, radii, angles = find_ring_edges(image_bgr, mapping)
        sectors = len(set((angles // config.SECTOR_SPAN_DEG).astype(int))) if len(angles) else 0
        report["n_points"] = len(points)
        if len(points) < MIN_EDGE_POINTS or sectors < MIN_SECTORS_COVERED:
            report["reason"] = (f"found only {len(points)} ring edge points over {sectors} sectors; "
                                "is the board empty (no darts in it), fully in frame and evenly lit?")
            return None, report
        # "Clicks" generated from the current mapping hold rotation where it is.
        mapping = fit_mapping(points, radii, mapping.to_image_many(targets), targets, mapping,
                              lens_center)
        mapping, tilt, strength = _upright(image_bgr, mapping)

    points, radii, _ = find_ring_edges(image_bgr, mapping)
    err = ring_errors(mapping, points, radii)
    report.update(n_points=len(points), rms_after=float(np.sqrt((err ** 2).mean())),
                  worst_after=float(np.abs(err).max()), tilt_deg=tilt, sector_strength=strength)
    if strength < 0.3:
        report["reason"] = "could not see the black/cream sector pattern clearly enough to set rotation"
        return None, report
    if abs(tilt) > MAX_AUTO_ROTATION_DEG:
        report["reason"] = (f"the picture looks rotated {tilt:+.0f} degrees; automatic calibration "
                            "needs 20 near the top. Use the click calibration instead.")
        return None, report
    if report["rms_after"] > 1.0:
        report["reason"] = f"ring fit too loose ({report['rms_after']:.2f} mm rms)"
        return None, report
    report["ok"] = True
    return mapping, report


# ---------------------------------------------------------------------------
# The number wires
# ---------------------------------------------------------------------------

WIRE_PROBE_RADII_MM = (30, 45, 60, 75, 90, 115, 125, 135, 145, 155)  # single beds
WIRE_SEARCH_MM = 9.0       # how far either side of the even place to look,
WIRE_SEARCH_DEG = 6.5      # but never further than this
WIRE_SAMPLES = 161
WIRE_BED_SAMPLES = 35      # samples at each end of an arc that give a bed's grey
MIN_WIRE_CONTRAST = 35.0   # grey step that counts as black against cream
MIN_WIRE_POINTS = 6
WIRE_OUTLIER_MM = 1.0      # a point further than this from its line is dropped
MAX_WIRE_RMS_MM = 0.5
MAX_WIRE_OFFSET_MM = 5.0
MIN_BED_DEG = 9.0


def _wire_points(gray, mapping, i):
    """Where wire i is seen: (radii_mm, offsets_mm clockwise of its even place).

    On an arc at each probe radius, the place nearest the even one where the
    grey passes the middle between the two beds.
    """
    h, w = gray.shape
    cx, cy = config.CANONICAL_CENTER
    even = config.SECTOR_BOUNDARY_OFFSET + config.SECTOR_SPAN_DEG * i
    # SECTOR_ORDER[0] is black and the colours alternate: +1 where grey rises clockwise.
    rises = 1.0 if i % 2 == 0 else -1.0
    radii, offsets = [], []
    for r in WIRE_PROBE_RADII_MM:
        half = min(WIRE_SEARCH_DEG, np.degrees(WIRE_SEARCH_MM / r))
        turn = np.linspace(-half, half, WIRE_SAMPLES)
        th = np.radians(even + turn)
        img = mapping.to_image_many(np.stack([cx + r * np.sin(th), cy - r * np.cos(th)], 1)).astype(np.float32)
        if img[:, 0].min() < 0 or img[:, 1].min() < 0 or img[:, 0].max() > w - 1 or img[:, 1].max() > h - 1:
            continue
        v = cv2.remap(gray, img[:, 0].reshape(-1, 1), img[:, 1].reshape(-1, 1), cv2.INTER_LINEAR).ravel()
        before, after = np.median(v[:WIRE_BED_SAMPLES]), np.median(v[-WIRE_BED_SAMPLES:])
        if rises * (after - before) < MIN_WIRE_CONTRAST:
            continue
        s = v - (before + after) / 2
        k = np.flatnonzero((s[:-1] < 0) != (s[1:] < 0))
        if not len(k):
            continue
        cross = turn[k] + (turn[k + 1] - turn[k]) * s[k] / (s[k] - s[k + 1])
        radii.append(r)
        offsets.append(r * np.radians(cross[np.abs(cross).argmin()]))
    return np.array(radii, dtype=np.float64), np.array(offsets, dtype=np.float64)


def _fit_wire(radii, offsets):
    """A robust line offset = c + a * r through one wire's points.

    Returns (line, residuals in mm of the points kept).
    """
    def fit(r, off):
        return least_squares(lambda x: x[0] + x[1] * r - off, [np.median(off), 0.0],
                             loss="soft_l1", f_scale=0.3).x

    if len(radii) < MIN_WIRE_POINTS:
        return None, offsets
    line = fit(radii, offsets)
    keep = np.abs(line[0] + line[1] * radii - offsets) <= WIRE_OUTLIER_MM
    radii, offsets = radii[keep], offsets[keep]
    if len(radii) < MIN_WIRE_POINTS:
        return None, offsets
    line = fit(radii, offsets)
    return line, line[0] + line[1] * radii - offsets


def measure_wires(image_bgr, mapping):
    """Measure the board's number wires in an image of the empty board.

    Args:
        image_bgr: image of the board with no darts in it.
        mapping: ring-fitted BoardMapping; any wires it has are ignored.

    Returns:
        (wires, report). wires is a (20, 2) array for BoardMapping, or None
        unless all 20 were measured well. report: ok, reason, and on success
        rms_mm, largest_mm (signed, over the probe radii), largest_wire and
        weak (the wires that kept fewer points than there are probe radii).
    """
    mapping = as_mapping(mapping).without_wires()
    gray = cv2.cvtColor(cv2.GaussianBlur(image_bgr, (3, 3), 0), cv2.COLOR_BGR2GRAY).astype(np.float32)
    order = config.SECTOR_ORDER
    names = [f"{order[i]}/{order[(i + 1) % config.NUM_SECTORS]}" for i in range(config.NUM_SECTORS)]

    def refused(reason):
        return None, {"ok": False, "reason": reason}

    wires = np.zeros((config.NUM_SECTORS, 2))
    residuals, weak = [], []
    for i, name in enumerate(names):
        line, left = _fit_wire(*_wire_points(gray, mapping, i))
        if line is None:
            return refused(f"{name}: only {len(left)} of {len(WIRE_PROBE_RADII_MM)} points")
        rms = np.sqrt((left ** 2).mean())
        if rms > MAX_WIRE_RMS_MM:
            return refused(f"{name}: points {rms:.1f} mm off a straight line")
        wires[i] = line
        residuals.append(left)
        if len(left) < len(WIRE_PROBE_RADII_MM):
            weak.append(name)

    ends = np.array([config.OUTER_BULL_RADIUS, config.DOUBLE_OUTER_RADIUS])
    # An offset is linear in r, so the two ends are its extremes.
    reach = np.abs(wires[:, :1] + wires[:, 1:] * ends).max(axis=1)
    if reach.max() > MAX_WIRE_OFFSET_MM:
        return refused(f"{names[reach.argmax()]}: {reach.max():.1f} mm from its even place")
    # A bed's width is linear in 1 / r, so the same two radii cover the rest.
    real = wire_angles(wires, ends)
    widths = np.diff(np.c_[real, real[:, 0] + 360.0], axis=1).min(axis=0)
    if widths.min() < MIN_BED_DEG:
        bed = order[(int(widths.argmin()) + 1) % config.NUM_SECTORS]  # after wire i comes bed i + 1
        return refused(f"bed {bed}: only {widths.min():.1f} degrees wide")

    offsets = wires[:, :1] + wires[:, 1:] * np.array(WIRE_PROBE_RADII_MM, dtype=np.float64)
    i, k = np.unravel_index(np.abs(offsets).argmax(), offsets.shape)
    return wires, {"ok": True, "reason": "",
                   "rms_mm": float(np.sqrt((np.concatenate(residuals) ** 2).mean())),
                   "largest_mm": float(offsets[i, k]), "largest_wire": names[i], "weak": weak}
