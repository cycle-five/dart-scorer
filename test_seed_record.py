"""Tests for the demo-seeding script's safety checks."""

import importlib.util
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dartscorer import config  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "seed_record", Path(__file__).parent / "scripts" / "seed_record.py")
seed_record = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(seed_record)


def test_own_directory_is_allowed(tmp_path):
    assert seed_record.check_safe_target(tmp_path / "demo" / "demo.db") is None


def test_real_record_refused():
    assert seed_record.check_safe_target(config.RECORD_DB_PATH)


def test_sibling_of_real_db_refused():
    # its frames dir would be the real one
    assert seed_record.check_safe_target(config.RECORD_DB_PATH.parent / "demo.db")


def test_frames_dir_inside_or_containing_real_frames_refused(tmp_path, monkeypatch):
    real = tmp_path / "real" / "frames"
    monkeypatch.setattr(config, "RECORD_DB_PATH", tmp_path / "real" / "r.db")
    monkeypatch.setattr(config, "RECORD_FRAMES_DIR", real)
    assert seed_record.check_safe_target(real / "x" / "demo.db")        # inside
    monkeypatch.setattr(config, "RECORD_FRAMES_DIR", tmp_path / "x" / "frames" / "deep")
    assert seed_record.check_safe_target(tmp_path / "x" / "d.db")       # contains
    assert seed_record.check_safe_target(tmp_path / "other" / "d.db") is None


def test_force_removes_only_its_own_files(tmp_path):
    d = tmp_path / "demo"
    (d / "frames" / "1").mkdir(parents=True)
    (d / "frames" / "1" / "a.jpg").write_bytes(b"x")
    for name in ("demo.db", "demo.db-wal", "demo.db-shm", config.RECORD_LABELS_NAME, "keep.txt"):
        (d / name).write_text("x")
    (tmp_path / "keep_sibling.txt").write_text("x")
    seed_record.reset_target(d / "demo.db")
    assert sorted(p.name for p in d.iterdir()) == ["keep.txt"]
    assert (tmp_path / "keep_sibling.txt").exists()


def test_seeded_darts_have_positions_consistent_with_segment(tmp_path):
    from dartscorer.board import classify_dart
    rec, *_ = seed_record.seed(tmp_path / "demo.db")
    cx, cy = config.CANONICAL_CENTER
    rows = [r for r in rec.dart_rows() if r["board_x_mm"] is not None]
    assert rows
    assert any(r["board_x_mm"] is None for r in rec.dart_rows())   # a few have none
    for r in rows:
        got = classify_dart(cx + r["board_x_mm"], cy + r["board_y_mm"])["segment"]
        assert got == r["model_segment"], (got, r["model_segment"])
