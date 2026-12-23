"""Compare the lighting of the training pictures with pictures saved during play.

    uv run python scripts/analyze_conditions.py [--dataset DIR] [--frames DIR] [--every N]

Measures brightness, colour and sharpness of every Nth picture in each folder
and reports where play reaches lighting that training barely covers. Reads
pictures only; writes nothing.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from dartscorer import config  # noqa: E402
from dartscorer.conditions import Conditions, measure  # noqa: E402

BAND = 20
BARELY_PLAY_SHARE = 2.0   # percent of play pictures a band needs to be worth flagging
BARELY_RATIO = 0.25       # training's share must be under this fraction of play's
ROUND_PICTURE = re.compile(r"round_\d+\.jpg")   # kept beside the darts' own pictures of the round


def _pictures(folder: Path) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in (".jpg", ".png")
                  and not ROUND_PICTURE.fullmatch(p.name))


def _measure_counted(folder: Path, every: int = 1) -> tuple[list[Conditions], int]:
    results: list[Conditions] = []
    skipped = 0
    for path in _pictures(folder)[::max(1, every)]:
        try:
            image = cv2.imread(str(path))
            if image is None:
                skipped += 1
                continue
            results.append(measure(image))
        except Exception:
            skipped += 1
    return results, skipped


def measure_folder(folder: Path, every: int = 1) -> list[Conditions]:
    """Conditions of every Nth picture under folder; unreadable pictures are skipped."""
    return _measure_counted(Path(folder), every)[0]


def _stats_row(label: str, side: str, values: list[float]) -> str:
    a = np.asarray(values, dtype=float)
    p5, p50, p95 = np.percentile(a, [5, 50, 95])
    return (f"{label:<11}{side:<9}{len(a):>7}{a.min():>10.1f}{p5:>10.1f}"
            f"{p50:>10.1f}{p95:>10.1f}{a.max():>10.1f}")


def _shares(values: list[float]) -> list[float]:
    """Percent of values in each band: 0-19 ... 240-255 (the last is 16 wide)."""
    bands = np.zeros(255 // BAND + 1)
    for v in values:
        bands[min(int(v) // BAND, 255 // BAND)] += 1
    return list(100.0 * bands / len(values))


def _band_label(i: int) -> str:
    return f"{i * BAND}-{min(i * BAND + BAND - 1, 255)}"


def report(training: list[Conditions], play: list[Conditions]) -> str:
    sides = [(name, rows) for name, rows in (("training", training), ("play", play)) if rows]
    lines = [f"{'':<11}{'':<9}{'count':>7}{'min':>10}{'5th':>10}{'median':>10}{'95th':>10}{'max':>10}"]
    for label, attr in (("Brightness", "brightness"), ("Colour", "colour"), ("Sharpness", "sharpness")):
        for name, rows in sides:
            lines.append(_stats_row(label, name, [getattr(c, attr) for c in rows]))
    if not sides:
        return "\n".join(lines)

    shares = {name: _shares([c.brightness for c in rows]) for name, rows in sides}
    lines += ["", f"{'Brightness':<12}" + "".join(f"{name + ' %':>12}" for name, _ in sides)]
    for i in range(len(next(iter(shares.values())))):
        lines.append(f"{_band_label(i):<12}" + "".join(f"{shares[n][i]:>12.1f}" for n, _ in sides))

    if training and play:
        lines.append("")
        flagged = [
            f"Brightness {_band_label(i)}: {p:.1f}% of play, {t:.1f}% of training. "
            "Training barely covers this."
            for i, (t, p) in enumerate(zip(shares["training"], shares["play"]))
            if p >= BARELY_PLAY_SHARE and t < BARELY_RATIO * p]
        lines += flagged or ["Training covers every brightness that play reaches."]
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", type=Path, default=config.TIP_DATASET_DIR)
    ap.add_argument("--frames", type=Path, default=config.RECORD_FRAMES_DIR)
    ap.add_argument("--every", type=int, default=1, help="measure every Nth picture")
    args = ap.parse_args(argv)

    found: dict[str, list[Conditions]] = {}
    for name, folder in (("training", args.dataset), ("play", args.frames)):
        rows, skipped = _measure_counted(folder, args.every)
        if not rows:
            print(f"No pictures in {folder}.")
        found[name] = rows
        if skipped:
            print(f"{skipped} unreadable in {folder}, skipped.")
    if not found["training"] and not found["play"]:
        return 1
    print(report(found["training"], found["play"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
