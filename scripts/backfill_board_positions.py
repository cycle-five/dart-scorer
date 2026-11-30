"""Fill in board positions (mm) for darts recorded before the scorer stored them.

    uv run python scripts/backfill_board_positions.py [--db PATH] [--dry-run]

Uses the current board calibration, so only darts from sessions that started
after it was saved are filled; older ones were scored with a different
calibration and stay empty. Safe to run again.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

from dartscorer import config  # noqa: E402
from dartscorer.board import load_board_mapping  # noqa: E402
from dartscorer.record import Record  # noqa: E402
from dartscorer.recorder import board_position  # noqa: E402


def backfill(record, mapping, calibrated_at: float, dry_run: bool = False) -> tuple[int, int, int]:
    """(filled, skipped, failed): darts positioned now, darts from sessions older
    than the calibration, darts whose position could not be computed."""
    filled = skipped = failed = 0
    for row in record.darts_missing_board():
        if row["session_started_at"] < calibrated_at:
            skipped += 1
            continue
        pos = board_position((row["tip_x"], row["tip_y"]), mapping)
        if pos is None:
            failed += 1
            continue
        if not dry_run:
            record.set_board_position(row["id"], pos)
        filled += 1
    return filled, skipped, failed


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--db", type=Path, default=config.RECORD_DB_PATH)
    p.add_argument("--dry-run", action="store_true", help="report the counts, write nothing")
    args = p.parse_args(argv)
    if not args.db.exists():
        print(f"no record at {args.db}")
        return 1
    mapping = load_board_mapping()
    if mapping is None:
        print("no board calibration found; run calibrate first")
        return 1
    calibrated_at = config.BOARD_HOMOGRAPHY_PATH.stat().st_mtime
    record = Record(args.db)
    try:
        filled, skipped, failed = backfill(record, mapping, calibrated_at, args.dry_run)
    finally:
        record.close()
    print(f"filled {filled}, skipped {skipped} (sessions older than the calibration), "
          f"failed {failed}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
