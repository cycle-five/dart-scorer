"""Tests for the board-effects preview script."""

import importlib.util
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from dartscorer import config  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "preview_fx", Path(__file__).parent / "scripts" / "preview_fx.py")
preview_fx = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(preview_fx)


def _mapping():
    # canonical px == image px; the board centre sits mid-frame
    return np.eye(3)


def _frame():
    return np.full((340, 340, 3), 90, np.uint8)


def test_render_sequence_writes_distinct_images(tmp_path):
    frame = _frame()
    mapping = _mapping()
    darts = preview_fx.build_darts(["t20", "t20", "s5"], mapping)
    paths = preview_fx.render_sequence(frame, mapping, darts, tmp_path)
    assert len(paths) >= 6 and all(p.exists() for p in paths)
    imgs = [cv2.imread(str(p)) for p in paths]
    assert not np.array_equal(imgs[0], frame)
    assert not np.array_equal(imgs[-2], imgs[-1])


def test_main_with_segments(tmp_path):
    cv2.imwrite(str(tmp_path / "f.png"), _frame())
    np.savez(tmp_path / "c.npz", homography=np.eye(3))
    rc = preview_fx.main(["--frame", str(tmp_path / "f.png"),
                          "--calibration", str(tmp_path / "c.npz"),
                          "--out", str(tmp_path / "o"), "--segments", "t20,d16,s5"])
    assert rc == 0
    assert list((tmp_path / "o").glob("*.png"))


def test_main_missing_inputs_returns_1(tmp_path):
    assert preview_fx.main(["--frame", str(tmp_path / "no.png"),
                            "--calibration", str(tmp_path / "no.npz"),
                            "--out", str(tmp_path / "o")]) == 1
