"""Write a demo dart record to exercise the history editor page.

    uv run python scripts/seed_record.py [--db PATH] [--live] [--force]

Never touches the real record (default: data/demo/demo.db). Two sessions: one
ended, with 6 rounds covering every status and flag, and one still open.
With --live, keeps adding one scored dart every 2 seconds to the open
session until Ctrl-C. Frames go in <db dir>/frames, which is what the server
serves. --force deletes an existing demo db (and WAL/SHM files) and that
frames directory first; it refuses to touch the real record.
Serve it with:  uv run dartboard --db PATH --port 8799
"""

from __future__ import annotations

import argparse
import math
import os
import random
import shutil
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from dartscorer import config  # noqa: E402
from dartscorer.record import Record  # noqa: E402

FRAME_W, FRAME_H = 640, 541
SEGMENTS = ["S20", "T20", "S1", "S5", "D16", "S12", "T19", "S9", "D10", "S_BULL", "S18", "S3"]

_rng = random.Random(7)


def _tip() -> tuple[float, float]:
    return (_rng.uniform(150, 490), _rng.uniform(100, 440))


def _board_pos(segment: str) -> tuple[float, float]:
    """A plausible (x, y) mm from the centre, y down, for a segment, with scatter."""
    if segment == "S_BULL":
        r, angle = 10.0, _rng.uniform(0, 360)
    elif segment == "D_BULL":
        r, angle = 3.0, _rng.uniform(0, 360)
    elif segment[:1] in "STD" and segment[1:].isdigit():
        n = int(segment[1:])
        r = {"T": 103.0, "D": 166.0, "S": _rng.choice([60.0, 135.0])}[segment[0]]
        angle = config.SECTOR_ORDER.index(n) * 18 + _rng.uniform(-5, 5)
    else:  # a miss
        r, angle = 185.0, _rng.uniform(0, 360)
    r += _rng.gauss(0, 2.5)
    a = math.radians(angle)
    return (r * math.sin(a), -r * math.cos(a))


def _write_frame(db_path: Path, session_id: int, name: str, tip) -> str:
    """A grey image with a circle for the board and a dot at the tip."""
    img = np.full((FRAME_H, FRAME_W, 3), 70, np.uint8)
    cv2.circle(img, (FRAME_W // 2, FRAME_H // 2), 240, (40, 40, 40), -1)
    cv2.circle(img, (FRAME_W // 2, FRAME_H // 2), 240, (200, 200, 200), 3)
    cv2.circle(img, (FRAME_W // 2, FRAME_H // 2), 20, (60, 60, 200), -1)
    cv2.circle(img, (int(tip[0]), int(tip[1])), 4, (255, 255, 255), -1)
    rel = f"frames/{session_id}/{name}.jpg"
    path = db_path.parent / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
    return rel


class Seeder:
    def __init__(self, rec: Record, db_path: Path):
        self.rec, self.db_path, self.n = rec, db_path, 0

    def dart(self, rid, sid, segment, geo, agrees=True, yolo=0.9, frame=True):
        self.n += 1
        tip = _tip()
        fp = _write_frame(self.db_path, sid, f"d{self.n}", tip) if frame else None
        board = _board_pos(segment) if frame else None   # the frameless ones have none
        return self.rec.add_scored_dart(
            rid, segment=segment, tip=tip, yolo_confidence=yolo,
            geo_confidence=geo, geo_agrees=agrees, frame_path=fp, board=board,
        )


def seed(db_path: Path) -> tuple[Record, int, int, Seeder]:
    rec = Record(db_path)
    s = Seeder(rec, db_path)

    old = rec.start_session("runs/tip/darttip/weights/best.pt", "tip")
    # round 1: unreviewed, clean
    r = rec.start_round(old)
    for seg in ("S20", "S5", "S1"):
        s.dart(r, old, seg, 0.97)
    # round 2: every flag, all unreviewed
    r = rec.start_round(old)
    s.dart(r, old, "S12", 0.08, True, 0.62)            # [?]
    s.dart(r, old, "T19", 0.55, True, 0.80, False)     # [~]
    s.dart(r, old, "D16", 0.30, False, 0.71, False)    # [!geo]
    # round 3: confirmed, corrected, correction back to the model's call
    r = rec.start_round(old)
    a = s.dart(r, old, "S9", 0.2, True, 0.88)
    rec.confirm(a["id"])
    b = s.dart(r, old, "S9", 0.9)
    rec.correct(b["id"], "s12")
    c = s.dart(r, old, "S3", 0.9)
    rec.correct(c["id"], "s5")
    rec.correct(c["id"], "s3")                          # confirmed again
    # round 4: a deleted phantom and an added dart (round has two live darts)
    r = rec.start_round(old)
    s.dart(r, old, "S18", 0.95)
    s.dart(r, old, "S1", 0.95, frame=False)
    ghost = s.dart(r, old, "S20", 0.25, True, 0.5)
    rec.delete(ghost["id"])
    rec.add_missed_dart(r, "d10")
    # round 5: only two darts, room to add one
    r = rec.start_round(old)
    s.dart(r, old, "T20", 0.9)
    s.dart(r, old, "S_BULL", 0.4, True, 0.7, frame=False)
    # round 6: a corrected dart plus an added dart plus a flagged one
    r = rec.start_round(old)
    d = s.dart(r, old, "S19", 0.9, frame=False)
    rec.correct(d["id"], "t19")
    rec.add_missed_dart(r, "m", 1)
    s.dart(r, old, "S7", 0.1, False, 0.6, False)
    rec.end_session(old)

    live = rec.start_session("runs/tip/darttip/weights/best.pt", "tip")
    r = rec.start_round(live)
    s.dart(r, live, "S20", 0.95)
    s.dart(r, live, "S1", 0.2, True, 0.7)
    return rec, live, r, s


def run_live(rec: Record, sid: int, rid: int, s: Seeder) -> None:
    in_round = 2
    print("appending a dart every 2 s; Ctrl-C to stop")
    try:
        while True:
            time.sleep(2)
            if in_round == 3:
                rid, in_round = rec.start_round(sid), 0
            geo = _rng.choice([0.95, 0.9, 0.3, 0.05, 0.6])
            s.dart(rid, sid, _rng.choice(SEGMENTS), geo, True, _rng.uniform(0.5, 0.99), frame=_rng.random() < 0.8)
            in_round += 1
    except KeyboardInterrupt:
        pass


def check_safe_target(db_path) -> str | None:
    """A refusal message when seeding here could touch the real record, else None."""
    db = Path(db_path).resolve()
    frames = db.parent / "frames"
    real_db = config.RECORD_DB_PATH.resolve()
    real_frames = config.RECORD_FRAMES_DIR.resolve()
    if db == real_db:
        return "refusing to write the real record; pick another --db"
    if db.parent == real_db.parent:
        return f"refusing: {db.parent} holds the real record; use a directory of its own"
    if frames == real_frames or real_frames in frames.parents or frames in real_frames.parents:
        return f"refusing: {frames} overlaps the real frames directory {real_frames}"
    return None


def reset_target(db_path) -> None:
    """--force: delete the db, its WAL/SHM files, <db dir>/frames and the play labels. Nothing else."""
    db = Path(db_path)
    for suffix in ("", "-wal", "-shm"):
        Path(str(db) + suffix).unlink(missing_ok=True)
    shutil.rmtree(db.parent / "frames", ignore_errors=True)
    (db.parent / config.RECORD_LABELS_NAME).unlink(missing_ok=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--db", default=str(config.RECORD_DB_PATH.parent / "demo" / "demo.db"))
    p.add_argument("--live", action="store_true")
    p.add_argument("--force", action="store_true", help="replace an existing demo db")
    args = p.parse_args()
    db_path = Path(args.db)
    refusal = check_safe_target(db_path)
    if refusal:
        raise SystemExit(refusal)
    if args.force:
        reset_target(db_path)
    elif db_path.exists():
        raise SystemExit(f"{db_path} already exists; use --force to replace it")
    rec, live, rid, s = seed(db_path)
    print(f"seeded {db_path}: {len(rec.list_sessions())} sessions")
    print(f"serve it with: uv run dartboard --db {db_path} --port 8799")
    if args.live:
        run_live(rec, live, rid, s)
    rec.close()


if __name__ == "__main__":
    main()
