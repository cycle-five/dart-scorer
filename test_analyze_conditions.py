"""Tests for the lighting-coverage report script."""

import importlib.util
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "analyze_conditions", Path(__file__).parent / "scripts" / "analyze_conditions.py")
analyze_conditions = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(analyze_conditions)

measure_folder = analyze_conditions.measure_folder
report = analyze_conditions.report
main = analyze_conditions.main


def _grey_pictures(folder, levels):
    folder.mkdir(parents=True, exist_ok=True)
    for i, level in enumerate(levels):
        cv2.imwrite(str(folder / f"p{i:03d}.png"), np.full((32, 32, 3), level, np.uint8))


def test_reports_a_band_that_training_barely_covers(tmp_path):
    train, play = tmp_path / "train", tmp_path / "play"
    _grey_pictures(train, [100] * 20)
    _grey_pictures(play, [100] * 18 + [70] * 2)
    out = report(measure_folder(train), measure_folder(play))
    assert "Brightness 60-79: 10.0% of play, 0.0% of training. Training barely covers this." in out
    assert "Training covers every brightness that play reaches." not in out


def test_says_so_when_training_covers_play(tmp_path):
    train, play = tmp_path / "train", tmp_path / "play"
    _grey_pictures(train, [100] * 10 + [70] * 10)
    _grey_pictures(play, [100] * 18 + [70] * 2)
    out = report(measure_folder(train), measure_folder(play))
    assert "Training covers every brightness that play reaches." in out
    assert "barely covers" not in out


def test_every_takes_every_nth_picture(tmp_path):
    _grey_pictures(tmp_path / "f", [50] * 10)
    assert len(measure_folder(tmp_path / "f", every=3)) == 4


def test_unreadable_pictures_are_skipped(tmp_path):
    folder = tmp_path / "f"
    _grey_pictures(folder, [50] * 2)
    (folder / "bad.jpg").write_text("not a picture")
    assert len(measure_folder(folder)) == 2


def test_main_with_no_pictures_returns_1(tmp_path, capsys):
    code = main(["--dataset", str(tmp_path / "a"), "--frames", str(tmp_path / "b")])
    out = capsys.readouterr().out
    assert code == 1
    assert f"No pictures in {tmp_path / 'a'}." in out
    assert f"No pictures in {tmp_path / 'b'}." in out


def test_main_writes_nothing(tmp_path, capsys):
    train, play = tmp_path / "train", tmp_path / "play"
    _grey_pictures(train, [100] * 5)
    _grey_pictures(play, [100] * 4 + [70])
    (play / "bad.jpg").write_text("x")

    def listing():
        return sorted((str(p), p.stat().st_size, p.stat().st_mtime_ns)
                      for p in tmp_path.rglob("*"))

    before = listing()
    assert main(["--dataset", str(train), "--frames", str(play)]) == 0
    assert listing() == before
    out = capsys.readouterr().out
    assert "Brightness" in out
    assert "1 unreadable" in out


def test_the_picture_kept_of_each_round_is_not_counted_twice(tmp_path):
    folder = tmp_path / "frames" / "1"
    _grey_pictures(folder, [50])
    for name in ("round_3.jpg", "round_12.jpg", "r3_1700000000000.jpg"):
        cv2.imwrite(str(folder / name), np.full((32, 32, 3), 80, np.uint8))
    assert len(measure_folder(tmp_path / "frames")) == 2
