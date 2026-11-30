#!/usr/bin/env python3
"""Preview the board effects on a saved frame, with no camera and no database.

    uv run python scripts/preview_fx.py --frame frame.jpg \\
        --calibration board_homography.npz --out out/ [--segments t20,t20,s5]

Writes numbered PNGs: after each dart lands and once it has settled, then the
round-total flash early, late and gone. A fake clock drives it, so the images
are the same every run.
"""

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import numpy as np

from dartscorer import config
from dartscorer.board import as_mapping, load_board_mapping
from dartscorer.boardfx import BoardFX, cell_polygon_mm
from dartscorer.classes_v2 import segment_shorthand
from dartscorer.record import segment_score

_RINGS = {"T": "triple", "D": "double"}


def _bed_centre_mm(segment):
    """Centre of the bed a segment names, in board mm (a miss sits off the board)."""
    if segment == "MISS":
        return (0.0, -(config.DOUBLE_OUTER_RADIUS + 30.0))
    if segment == "D_BULL":
        return (0.0, 0.0)
    if segment == "S_BULL":
        return (0.0, (config.INNER_BULL_RADIUS + config.OUTER_BULL_RADIUS) / 2)
    ring = _RINGS.get(segment[0], "outer_single")
    pts = cell_polygon_mm(ring, int(segment[1:]))
    x, y = pts.mean(axis=0)
    return (float(x), float(y))


def build_darts(shorthands, mapping):
    """Dart dicts, as the record gives them, for each shorthand (t20, d16, s5, sb, db, m)."""
    mapping = as_mapping(mapping)
    cx, cy = config.CANONICAL_CENTER
    darts = []
    for i, text in enumerate(shorthands, start=1):
        segment = segment_shorthand(text.strip())
        if segment is None:
            raise ValueError(f"'{text}' is not a segment (try t20, d16, s5, sb, db, m)")
        x, y = _bed_centre_mm(segment)
        tip = np.asarray(mapping.to_image_many(np.array([[x + cx, y + cy]], np.float64))).reshape(-1, 2)[0]
        darts.append({"id": i, "segment": segment, "score": segment_score(segment),
                      "board_x_mm": x, "board_y_mm": y,
                      "tip_x": float(tip[0]), "tip_y": float(tip[1])})
    return darts


class _Clock:
    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


def render_sequence(frame, mapping, darts, out_dir):
    """Write the preview PNGs for these darts; returns their paths in order."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    clock = _Clock()
    fx = BoardFX(mapping, clock=clock, out=print)
    paths = []

    def shot(name, wait):
        clock.t += wait
        img = frame.copy()
        fx.draw(img)
        path = out_dir / f"{len(paths) + 1:02d}_{name}.png"
        cv2.imwrite(str(path), img)
        paths.append(path)

    for n in range(1, len(darts) + 1):
        fx.set_round(darts[:n])
        shot(f"dart{n}_landed", 0.05)
        shot(f"dart{n}_settled", 0.75)
    if len(darts) < 3:
        fx.round_ended()  # a short round flashes when the darts are pulled
    shot("flash_mid", 0.4)
    shot("flash_late", 1.0)
    shot("flash_gone", 0.8)
    return paths


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Preview the board effects on a saved frame")
    ap.add_argument("--frame", required=True, type=Path, help="a camera frame (cropped, as the scorer sees it)")
    ap.add_argument("--calibration", required=True, type=Path, help="the board calibration .npz")
    ap.add_argument("--out", required=True, type=Path, help="folder for the PNGs")
    ap.add_argument("--segments", default="t20,t20,s5", help="comma-separated darts (default t20,t20,s5)")
    args = ap.parse_args(argv)

    frame = cv2.imread(str(args.frame)) if args.frame.is_file() else None
    if frame is None:
        print(f"Cannot read the frame {args.frame}")
        return 1
    try:
        mapping = load_board_mapping(args.calibration)
    except Exception as e:
        print(f"Cannot read the calibration {args.calibration}: {e}")
        return 1
    if mapping is None:
        print(f"No calibration at {args.calibration}")
        return 1
    try:
        darts = build_darts(args.segments.split(","), mapping)
    except ValueError as e:
        print(e)
        return 1
    for p in render_sequence(frame, mapping, darts, args.out):
        print(p)
    return 0


if __name__ == "__main__":
    sys.exit(main())
