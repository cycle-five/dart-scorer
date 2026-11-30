"""Tests for the board-position backfill script."""

import importlib.util
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402

from dartscorer import config  # noqa: E402
from dartscorer.record import Record  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "backfill_board_positions",
    Path(__file__).parent / "scripts" / "backfill_board_positions.py")
backfill_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(backfill_mod)

CX, CY = config.CANONICAL_CENTER


def two_sessions(path):
    """Old session (started 100) and new session (started 300), two darts each."""
    rec = Record(path)
    ids = {}
    for name, started in (("old", 100), ("new", 300)):
        sid = rec.start_session("w.pt", "tip")
        rid = rec.start_round(sid)
        ids[name] = [
            rec.add_scored_dart(
                rid, segment="S20", tip=(CX + 10 + i, CY - 100), yolo_confidence=0.9,
                geo_confidence=1.0, geo_agrees=True)["id"]
            for i in range(2)
        ]
        with rec._write() as db:
            db.execute("UPDATE sessions SET started_at = ? WHERE id = ?", (started, sid))
    return rec, ids


def test_backfill_fills_only_sessions_after_calibration(tmp_path):
    rec, ids = two_sessions(tmp_path / "r.db")
    assert backfill_mod.backfill(rec, np.eye(3), 200) == (2, 2, 0)
    for i, dart_id in enumerate(ids["new"]):
        d = rec.get_dart(dart_id)
        assert (d["board_x_mm"], d["board_y_mm"]) == (10.0 + i, -100.0)
    for dart_id in ids["old"]:
        assert rec.get_dart(dart_id)["board_x_mm"] is None


def test_backfill_skips_added_darts_and_already_filled(tmp_path):
    rec, ids = two_sessions(tmp_path / "r.db")
    rid = rec.get_dart(ids["new"][0])["round_id"]
    rec.add_missed_dart(rid, "m")
    rec.set_board_position(ids["new"][0], (1.0, 2.0))
    assert backfill_mod.backfill(rec, np.eye(3), 200) == (1, 2, 0)
    assert rec.get_dart(ids["new"][0])["board_x_mm"] == 1.0


def test_backfill_is_idempotent(tmp_path):
    rec, _ = two_sessions(tmp_path / "r.db")
    assert backfill_mod.backfill(rec, np.eye(3), 200) == (2, 2, 0)
    assert backfill_mod.backfill(rec, np.eye(3), 200) == (0, 2, 0)


def test_main_dry_run_writes_nothing(tmp_path, monkeypatch, capsys):
    db = tmp_path / "r.db"
    rec, ids = two_sessions(db)
    rec.close()
    cal = tmp_path / "board.npz"
    cal.write_bytes(b"")
    os.utime(cal, (200, 200))
    monkeypatch.setattr(config, "BOARD_HOMOGRAPHY_PATH", cal)
    monkeypatch.setattr(backfill_mod, "load_board_mapping", lambda: np.eye(3))
    assert backfill_mod.main(["--db", str(db), "--dry-run"]) == 0
    assert "filled 2, skipped 2 (sessions older than the calibration), failed 0" in capsys.readouterr().out
    assert Record(db).get_dart(ids["new"][0])["board_x_mm"] is None
    assert backfill_mod.main(["--db", str(db)]) == 0
    assert Record(db).get_dart(ids["new"][0])["board_x_mm"] == 10.0


def test_main_without_calibration_returns_1(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(backfill_mod, "load_board_mapping", lambda: None)
    assert backfill_mod.main(["--db", str(tmp_path / "r.db")]) == 1
    assert "calibration" in capsys.readouterr().out


def test_backfill_counts_positions_that_could_not_be_computed(tmp_path, monkeypatch):
    rec, ids = two_sessions(tmp_path / "r.db")
    monkeypatch.setattr(backfill_mod, "board_position", lambda tip, mapping: None)
    assert backfill_mod.backfill(rec, np.eye(3), 200) == (0, 2, 2)
    assert rec.get_dart(ids["new"][0])["board_x_mm"] is None


def test_main_refuses_a_missing_db_and_creates_nothing(tmp_path, monkeypatch, capsys):
    db = tmp_path / "sub" / "nope.db"
    monkeypatch.setattr(backfill_mod, "load_board_mapping", lambda: np.eye(3))
    assert backfill_mod.main(["--db", str(db)]) == 1
    assert "no record at" in capsys.readouterr().out
    assert not db.exists() and not db.parent.exists()
