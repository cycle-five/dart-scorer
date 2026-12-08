#!/usr/bin/env python3
"""
eval_tip.py — Measure a tip model on frames it was never trained on.

Runs the model over data/tip/<split>/ (default: test, the temporal holdout)
and compares predicted tips with the exact tip clicks.

Reports:
  - how many darts were found, and false detections
  - tip error in pixels and in millimetres on the board
  - scoring accuracy: predicted tip -> homography -> segment vs the label
  - the ceiling: the human click -> homography -> segment vs the label
    (errors there are calibration or labelling, not the model)

The segment numbers use the CURRENT data/board_homography.npz, so they only
mean something for frames taken at the current camera position. For older
frames, name the calibration that was in use with --calibration (calibrate
keeps each replaced file as board_homography.<when it was replaced>.npz).
Tip error in pixels is valid for any frame.

Usage:
    uv run python scripts/eval_tip.py
    uv run python scripts/eval_tip.py --split val
    uv run python scripts/eval_tip.py --weights runs/tip/darttip/weights/last.pt
    uv run python scripts/eval_tip.py --from 20260420   # only frames since recalibration
    uv run python scripts/eval_tip.py --calibration data/board_homography.<timestamp>.npz
                                                        # frames from before the camera moved
    uv run python scripts/eval_tip.py --calibration by-time
                                                        # each frame with the calibration of its day
"""

import argparse
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2
import numpy as np

from dartscorer import config
from dartscorer.board import apply_homography, load_board_mapping
from dartscorer.tipdata import stem_day
from dartscorer.yolo_detector import score_tip, tips_from_result


def match_tips(gt, pred, max_dist):
    """Greedy nearest matching. Returns list of (gt_index, pred_index, dist)."""
    pairs = sorted(
        (math.hypot(g[0] - p[0], g[1] - p[1]), gi, pi)
        for gi, g in enumerate(gt) for pi, p in enumerate(pred))
    used_g, used_p, out = set(), set(), []
    for d, gi, pi in pairs:
        if d > max_dist:
            break
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
        out.append((gi, pi, d))
    return out


def image_paths(img_dir):
    """{stem: picture} for the .png (collected) and .jpg (play) frames in a folder."""
    from pathlib import Path
    out = {}
    for suffix in (".png", ".jpg"):
        for p in Path(img_dir).glob(f"*{suffix}"):
            out[p.stem] = p
    return out


def _p90(values):
    q = sorted(values)
    return q[int(0.9 * (len(q) - 1))]


def build_metrics(n_gt, n_found, n_false, frames_exact, errs_px, errs_mm, seg_ok, n_known):
    """The numbers of the report as a dict; each value a number or None."""
    mapped = bool(errs_mm)
    return {
        "darts": n_gt,
        "found": n_found,
        "false_detections": n_false,
        "frames_exact": frames_exact,
        "tip_error_px_median": statistics.median(errs_px) if errs_px else None,
        "tip_error_px_p90": _p90(errs_px) if errs_px else None,
        "tip_error_mm_median": statistics.median(errs_mm) if mapped else None,
        "tip_error_mm_p90": _p90(errs_mm) if mapped else None,
        "scored_right": seg_ok if mapped else None,
        "scored_known": n_known if mapped else None,
        "end_to_end": seg_ok / n_known if mapped and n_known else None,
    }


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_eval_json(path, weights_sha256, split, n_frames, conf, imgsz, metrics, now,
                    dataset_sha256=None):
    """Write the evaluation record (atomic). The weights are named by the hash
    taken BEFORE they were evaluated, the dataset by the hash of the tips.json
    that was evaluated on."""
    record = {"format": 1, "weights_sha256": weights_sha256, "split": split,
              "dataset_sha256": dataset_sha256,
              "frames": n_frames, "conf": conf, "imgsz": imgsz, "created": now,
              "metrics": metrics}
    path = str(path)
    tmp = path + ".tmp"
    try:
        with open(tmp, "w") as f:
            f.write(json.dumps(record, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def load_calibration(path=None):
    """The board mapping to score with: the current one, or the file named.

    A named file that is missing is an error, not "no calibration": scoring
    must never be silently skipped or done with a different file.
    """
    if path is None:
        return load_board_mapping()
    path = Path(path)
    if not path.is_file():
        sys.exit(f"No calibration file at {path}")
    return load_board_mapping(path)


BY_TIME = "by-time"


def dated_calibrations(directory=None):
    """The replaced calibrations beside the current one: sorted [(stamp, path)].

    calibrate keeps each replaced file as board_homography.YYYYMMDD_HHMMSS.npz,
    named for the moment it was REPLACED, so a file was in use until its stamp.
    """
    current = config.BOARD_HOMOGRAPHY_PATH
    directory = current.parent if directory is None else Path(directory)
    found = []
    for path in directory.glob(f"{current.stem}.*.npz"):
        stamp = path.name[len(current.stem) + 1:-len(".npz")]
        if len(stamp) == 15 and stamp[8] == "_" and (stamp[:8] + stamp[9:]).isdigit():
            found.append((stamp, path))
    return sorted(found)


def calibration_for(stem, dated, current):
    """The calibration file in use when the frame was taken.

    That is the replaced file with the earliest stamp after the frame's own
    time (stems and stamps are both local time, YYYYMMDD_HHMMSS), else the
    current file. A stem with no leading time gets the current file.
    """
    when = stem[:15]
    if not (len(when) == 15 and when[8] == "_" and (when[:8] + when[9:]).isdigit()):
        return current
    for stamp, path in dated:
        if stamp > when:
            return path
    return current


class CalibrationChooser:
    """Gives each frame its board mapping: one fixed file, or by the frame's time."""

    def __init__(self, choice=None, directory=None):
        self.by_time = choice == BY_TIME
        self.used = {}                      # file name -> frames scored with it
        self._loaded = {}
        if self.by_time:
            self._dated = dated_calibrations(directory)
            self._current = (config.BOARD_HOMOGRAPHY_PATH if directory is None
                             else Path(directory) / config.BOARD_HOMOGRAPHY_PATH.name)
        else:
            self._fixed = load_calibration(choice)
            self._name = Path(choice).name if choice else "current"

    def mapping(self, stem):
        if not self.by_time:
            if self._fixed is not None:
                self.used[self._name] = self.used.get(self._name, 0) + 1
            return self._fixed
        path = calibration_for(stem, self._dated, self._current)
        if path not in self._loaded:
            self._loaded[path] = load_board_mapping(path)
        if self._loaded[path] is not None:
            self.used[path.name] = self.used.get(path.name, 0) + 1
        return self._loaded[path]

    def describe(self):
        if not self.by_time:
            return "current homography" if self._name == "current" else f"calibration {self._name}"
        return "calibration by frame time: " + ", ".join(
            f"{name} x{n}" for name, n in sorted(self.used.items()))


def pct(n, d):
    return f"{n}/{d} ({n / d:.1%})" if d else "n/a"


def main():
    parser = argparse.ArgumentParser(description="Evaluate a dart-tip model")
    parser.add_argument("--weights", type=str, default=str(config.TIP_WEIGHTS_PATH))
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--conf", type=float, default=config.YOLO_DEFAULT_CONF)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--from", dest="from_day", type=str, default=None, metavar="YYYYMMDD",
                        help="Only frames from this day onward")
    parser.add_argument("--max-dist", type=float, default=20.0,
                        help="Max pixels between a prediction and a click to count as found")
    parser.add_argument("--calibration", type=str, default=None, metavar="PATH",
                        help="Score with this board calibration instead of the current one "
                             "(for frames taken before the camera moved), or 'by-time' to "
                             "give each frame the calibration that was in use when it was taken")
    parser.add_argument("--json", type=str, default=None, metavar="PATH",
                        help="Also write the numbers as JSON, naming the weights by hash")
    args = parser.parse_args()

    from ultralytics import YOLO

    meta_path = config.TIP_DATASET_DIR / "tips.json"
    if not meta_path.exists():
        sys.exit("No tip dataset. Run: uv run python scripts/build_tip_dataset.py")
    if not os.path.exists(args.weights):
        sys.exit(f"No weights at {args.weights}. Run: uv run train --tip")
    meta_bytes = meta_path.read_bytes()
    dataset_sha = hashlib.sha256(meta_bytes).hexdigest()
    weights_sha = file_sha256(args.weights)   # before the model is loaded
    frames = json.loads(meta_bytes)["frames"]
    img_dir = config.TIP_DATASET_DIR / args.split / "images"
    paths = image_paths(img_dir)
    stems = sorted(paths)
    if args.from_day:
        stems = [s for s in stems if (stem_day(s) or "") >= args.from_day]
    if not stems:
        sys.exit(f"No frames in {img_dir}")

    chooser = CalibrationChooser(args.calibration)

    model = YOLO(args.weights)
    n_gt = n_found = n_false = frames_exact = 0
    errs_px, errs_mm = [], []
    seg_ok = click_ok = agree = seg_ok_clear = n_clear = 0
    n_known = n_found_known = n_unlabelled = 0   # darts with a labelled segment
    wrong = []

    for stem in stems:
        gt = frames[stem]["darts"]
        H = chooser.mapping(stem)
        img = cv2.imread(str(paths[stem]))
        result = model.predict(img, conf=args.conf, iou=config.TIP_NMS_IOU,
                               imgsz=args.imgsz, verbose=False)[0]
        preds = tips_from_result(result)
        pairs = match_tips([(d["tip_x"], d["tip_y"]) for d in gt], preds, args.max_dist)
        n_gt += len(gt)
        known = sum(d["segment"] is not None for d in gt)
        n_known += known
        n_unlabelled += len(gt) - known
        n_found += len(pairs)
        n_false += len(preds) - len(pairs)
        frames_exact += len(preds) == len(gt) == len(pairs)
        for gi, pi, dist in pairs:
            d, p = gt[gi], preds[pi]
            errs_px.append(dist)
            if H is None:
                continue
            a = apply_homography((d["tip_x"], d["tip_y"]), H)
            b = apply_homography((p[0], p[1]), H)
            errs_mm.append(math.hypot(a[0] - b[0], a[1] - b[1]))
            click = score_tip((d["tip_x"], d["tip_y"]), H)
            pred = score_tip((p[0], p[1]), H)
            agree += pred["segment"] == click["segment"]
            if d["segment"] is None:
                continue   # no labelled segment: no label accuracy
            n_found_known += 1
            ok = pred["segment"] == d["segment"]
            seg_ok += ok
            click_ok += click["segment"] == d["segment"]
            if pred["confidence"] >= config.GEO_CONF_HIGH:
                n_clear += 1
                seg_ok_clear += ok
            if not ok:
                wrong.append((stem, d["segment"], pred["segment"], round(dist, 1),
                              round(pred["confidence"], 2)))

    print(f"Weights: {args.weights}")
    print(f"Split:   {args.split}, {len(stems)} frames ({stems[0][:8]} to {stems[-1][:8]})")
    print(f"\nDarts found:            {pct(n_found, n_gt)}")
    print(f"False detections:       {n_false}")
    print(f"Frames with exact count: {pct(frames_exact, len(stems))}")
    if errs_px:
        q = sorted(errs_px)
        print(f"Tip error px:  median {statistics.median(q):.1f}, "
              f"p90 {q[int(0.9 * (len(q) - 1))]:.1f}, max {q[-1]:.1f}")
    if errs_mm:
        q = sorted(errs_mm)
        print(f"Tip error mm:  median {statistics.median(q):.1f}, "
              f"p90 {q[int(0.9 * (len(q) - 1))]:.1f}  (a wire is ~1.6 mm)")
        print(f"\nScoring, of darts found ({chooser.describe()}):")
        print(f"  model tip -> segment == label:   {pct(seg_ok, n_found_known)}")
        print(f"  human click -> segment == label: {pct(click_ok, n_found_known)}   <- ceiling")
        print(f"  model agrees with human click:   {pct(agree, n_found)}")
        print(f"  clear of wires (conf >= {config.GEO_CONF_HIGH}): "
              f"{pct(seg_ok_clear, n_clear)} correct, {pct(n_clear, n_found_known)} of darts")
        print(f"\nEnd to end (found AND scored right): {pct(seg_ok, n_known)}")
        if n_unlabelled:
            print(f"({n_unlabelled} darts had no labelled segment: left out of the "
                  f"label-accuracy lines and of end to end)")
        if wrong:
            print(f"\nFirst wrong scores (frame, label, predicted, tip err px, geo conf):")
            for row in wrong[:15]:
                print("  ", *row)
    else:
        print("\nNo board homography: skipped scoring accuracy.")

    if args.json:
        write_eval_json(args.json, weights_sha, args.split, len(stems), args.conf,
                        args.imgsz,
                        build_metrics(n_gt, n_found, n_false, frames_exact, errs_px,
                                      errs_mm, seg_ok, n_known),
                        time.time(), dataset_sha256=dataset_sha)
        print(f"Wrote {args.json}")


if __name__ == "__main__":
    main()
