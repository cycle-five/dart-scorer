#!/usr/bin/env python3
"""
visualize_board.py — Diagnostic visualizer for dartboard geometry.

Shows the ring boundaries the program uses for scoring, with labels
for each radius in mm. Lets you interactively adjust the miss cutoff.

Controls:
    +/-        Adjust miss cutoff (DOUBLE_OUTER_RADIUS) by 1mm
    r          Reset miss cutoff to standard
    s          Print current radii to console
    q/ESC      Quit

Usage:
    uv run python scripts/visualize_board.py
    uv run python scripts/visualize_board.py --camera   # Overlay on live camera feed
"""

import argparse
import math
import os

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import numpy as np

from dartscorer import config
from dartscorer import board


# Standard ring radii (reference)
_standard = {
    "inner_bull": config.INNER_BULL_RADIUS,
    "outer_bull": config.OUTER_BULL_RADIUS,
    "triple_inner": config.TRIPLE_INNER_RADIUS,
    "triple_outer": config.TRIPLE_OUTER_RADIUS,
    "double_inner": config.DOUBLE_INNER_RADIUS,
    "double_outer": config.DOUBLE_OUTER_RADIUS,
}

# Working copies — only double_outer can be interactively adjusted
_radii = dict(_standard)
_miss_adjust = 0.0  # mm adjustment to double_outer


def _update_radii():
    global _radii
    _radii = dict(_standard)
    _radii["double_outer"] = _standard["double_outer"] + _miss_adjust


def _draw_diagnostic(bg_img=None):
    """Draw the board geometry with labeled radii."""
    display_scale = 1.5
    margin = int(40 * display_scale)
    can_px = int(config.CANONICAL_DIAMETER * display_scale)
    size = can_px + 2 * margin
    cx, cy = size // 2, size // 2
    scale = display_scale

    if bg_img is not None:
        img = np.zeros((size, size, 3), dtype=np.uint8)
        img[:] = (30, 30, 30)
        scaled_bg = cv2.resize(bg_img, (can_px, can_px))
        img[margin:margin + can_px, margin:margin + can_px] = scaled_bg
    else:
        img = np.zeros((size, size, 3), dtype=np.uint8)
        img[:] = (30, 30, 30)

    # Filled ring bands (subtle)
    overlay = img.copy()
    cv2.circle(overlay, (cx, cy), int(_radii["double_outer"] * scale), (0, 0, 100), -1)
    cv2.circle(overlay, (cx, cy), int(_radii["double_inner"] * scale), (30, 30, 30), -1)
    cv2.circle(overlay, (cx, cy), int(_radii["triple_outer"] * scale), (0, 0, 100), -1)
    cv2.circle(overlay, (cx, cy), int(_radii["triple_inner"] * scale), (30, 30, 30), -1)
    cv2.circle(overlay, (cx, cy), int(_radii["outer_bull"] * scale), (0, 80, 0), -1)
    cv2.circle(overlay, (cx, cy), int(_radii["inner_bull"] * scale), (0, 0, 140), -1)
    img = cv2.addWeighted(overlay, 0.4, img, 0.6, 0)

    # Sector lines
    for i in range(config.NUM_SECTORS):
        boundary_deg = (i * config.SECTOR_SPAN_DEG - config.SECTOR_BOUNDARY_OFFSET) % 360
        boundary_rad = math.radians(boundary_deg)
        r_outer = _radii["double_outer"] * scale
        end_x = int(cx + r_outer * math.sin(boundary_rad))
        end_y = int(cy - r_outer * math.cos(boundary_rad))
        cv2.line(img, (cx, cy), (end_x, end_y), (60, 60, 60), 1)

    # Sector number labels
    label_r = (_radii["double_outer"] + 12) * scale
    for i, sector_num in enumerate(config.SECTOR_ORDER):
        angle_deg = i * config.SECTOR_SPAN_DEG
        angle_rad = math.radians(angle_deg)
        lx = int(cx + label_r * math.sin(angle_rad))
        ly = int(cy - label_r * math.cos(angle_rad))
        cv2.putText(img, str(sector_num), (lx - 8, ly + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1)

    # Ring boundary circles with labels
    ring_info = [
        ("inner_bull",   "D-BULL inner", (0, 255, 0)),
        ("outer_bull",   "S-BULL outer", (0, 200, 0)),
        ("triple_inner", "Triple inner",  (0, 180, 255)),
        ("triple_outer", "Triple outer",  (0, 140, 255)),
        ("double_inner", "Double inner",  (80, 80, 255)),
        ("double_outer", "Miss cutoff",   (0, 0, 255)),
    ]

    for key, label, color in ring_info:
        r_mm = _radii[key]
        r_px = int(r_mm * scale)
        cv2.circle(img, (cx, cy), r_px, color, 2)

        if key == "double_outer" and _miss_adjust != 0:
            r_orig_px = int(_standard["double_outer"] * scale)
            _draw_dotted_circle(img, (cx, cy), r_orig_px, (80, 80, 80), gap=8)

        label_angles = {
            "inner_bull": 30, "outer_bull": 60,
            "triple_inner": 120, "triple_outer": 150,
            "double_inner": 210, "double_outer": 315,
        }
        angle = math.radians(label_angles[key])
        lx = int(cx + r_px * math.sin(angle))
        ly = int(cy - r_px * math.cos(angle))

        text = f"{label}: {r_mm:.1f}mm"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
        tx, ty = lx + 4, ly - 2
        cv2.rectangle(img, (tx - 1, ty - th - 2), (tx + tw + 1, ty + 2), (0, 0, 0), -1)
        cv2.putText(img, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

    status_lines = []
    if _miss_adjust != 0:
        status_lines.append(f"Miss cutoff adjusted: {_miss_adjust:+.1f}mm")
    status_lines.append("[+/-] miss cutoff  [R] reset  [S] print  [Q] quit")

    for i, line in enumerate(status_lines):
        cv2.putText(img, line, (10, 18 + i * 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)

    return img


def _draw_dotted_circle(img, center, radius, color, gap=6):
    cx, cy = center
    circumference = 2 * math.pi * radius
    n_dots = max(int(circumference / gap), 20)
    for i in range(0, n_dots, 2):
        angle1 = 2 * math.pi * i / n_dots
        angle2 = 2 * math.pi * (i + 1) / n_dots
        pt1 = (int(cx + radius * math.cos(angle1)),
               int(cy + radius * math.sin(angle1)))
        pt2 = (int(cx + radius * math.cos(angle2)),
               int(cy + radius * math.sin(angle2)))
        cv2.line(img, pt1, pt2, color, 1)


def _print_radii():
    print(f"\n{'='*50}")
    print("Board Geometry")
    print(f"{'='*50}")
    for key in ("inner_bull", "outer_bull", "triple_inner",
                "triple_outer", "double_inner", "double_outer"):
        cur = _radii[key]
        extra = ""
        if key == "double_outer" and _miss_adjust != 0:
            extra = f"  (miss adjust: {_miss_adjust:+.1f}mm)"
        print(f"  {key:>14s}: {cur:6.1f}mm{extra}")
    print(f"\n  Miss boundary = everything beyond {_radii['double_outer']:.1f}mm from center")
    miss_inches = _radii['double_outer'] / 25.4
    print(f"                = {miss_inches:.2f}\" radius = {miss_inches*2:.2f}\" diameter")
    print()


def main():
    parser = argparse.ArgumentParser(description="Dartboard geometry visualizer")
    parser.add_argument("--camera", action="store_true",
                       help="Overlay on live canonical camera feed")
    args = parser.parse_args()

    global _miss_adjust

    _update_radii()

    homography = None
    cap = None
    if args.camera:
        if config.BOARD_HOMOGRAPHY_PATH.exists():
            data = np.load(str(config.BOARD_HOMOGRAPHY_PATH), allow_pickle=False)
            homography = data["homography"]
        else:
            print("WARNING: No homography found, camera mode won't show canonical view")

        from dartscorer.calibrate import open_camera, load_crop_roi, load_crop_rotation, apply_crop
        cap = open_camera()
        crop_roi = load_crop_roi()
        crop_rotation = load_crop_rotation()

    window = "Board Geometry"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(window, 630, 630)

    print("Board Geometry Visualizer")
    _print_radii()

    while True:
        bg = None
        if cap is not None and homography is not None:
            ret, frame = cap.read()
            if ret:
                frame = apply_crop(frame, crop_roi, crop_rotation)
                size = config.CANONICAL_DIAMETER
                bg = cv2.warpPerspective(frame, homography, (size, size))

        display = _draw_diagnostic(bg)
        cv2.imshow(window, display)

        key = cv2.waitKey(30 if cap else 100) & 0xFF

        if key == ord('q') or key == 27:
            break
        elif key in (ord('+'), ord('='), 171):
            _miss_adjust += 1.0
            _update_radii()
            print(f"Miss cutoff: {_radii['double_outer']:.1f}mm ({_miss_adjust:+.1f}mm)")
        elif key in (ord('-'), 173):
            _miss_adjust -= 1.0
            _update_radii()
            print(f"Miss cutoff: {_radii['double_outer']:.1f}mm ({_miss_adjust:+.1f}mm)")
        elif key == ord('r'):
            _miss_adjust = 0.0
            _update_radii()
            print("Reset miss cutoff.")
        elif key == ord('s'):
            _print_radii()

    if cap is not None:
        cap.release()
    cv2.destroyAllWindows()

    if _miss_adjust != 0:
        new_outer = _standard["double_outer"] + _miss_adjust
        print(f"\nTo apply your miss cutoff adjustment, update config.py:")
        print(f"  DOUBLE_OUTER_RADIUS = {new_outer:.1f}  # was {_standard['double_outer']}")


if __name__ == "__main__":
    main()
