"""What the commands do when no option is given: no lens undistortion, scorer debug on."""

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest

from dartscorer import calibrate, collect
from test_scorer import run_loop, three_then_a_fourth

LENS = [([], False), (["--no-undistort"], False), (["--undistort"], True)]


@pytest.mark.parametrize("extra, wanted", LENS)
@pytest.mark.parametrize("mode, worker", [("collect", "collect_data"), ("capture", "capture_only")])
def test_collect_leaves_the_lens_alone(monkeypatch, mode, worker, extra, wanted):
    seen = []
    monkeypatch.setattr(collect, worker, lambda *a, **k: seen.append(k["use_undistort"]))
    monkeypatch.setattr(sys, "argv", ["collect", mode, *extra])
    collect.main()
    assert seen == [wanted]


@pytest.mark.parametrize("extra, wanted", LENS)
def test_calibrate_leaves_the_lens_alone(monkeypatch, extra, wanted):
    seen = []

    class Camera:
        def release(self):
            pass

    monkeypatch.setattr(calibrate, "open_camera", Camera)
    monkeypatch.setattr(calibrate, "calibrate_board",
                        lambda cap, debug, use_undistort: seen.append(use_undistort))
    monkeypatch.setattr(calibrate, "capture_empty_board",
                        lambda cap, use_undistort: seen.append(use_undistort))
    for action in ("--board", "--auto"):
        monkeypatch.setattr(sys, "argv", ["calibrate", action, *extra])
        calibrate.main()
    assert seen == [wanted, wanted]


def test_the_functions_agree_with_the_commands():
    import inspect

    for function in (collect.collect_data, collect.capture_only,
                     calibrate.calibrate_board, calibrate.capture_empty_board):
        assert inspect.signature(function).parameters["use_undistort"].default is False


@pytest.mark.parametrize("extra, wanted", LENS)
def test_scorer_leaves_the_lens_alone(tmp_path, monkeypatch, extra, wanted):
    from dartscorer import config

    lens = tmp_path / "lens_params.npz"
    lens.write_bytes(b"x")             # an old lens file lies on the disk
    loaded = []
    monkeypatch.setattr(config, "LENS_PARAMS_PATH", lens)
    monkeypatch.setattr(calibrate, "load_lens_params", lambda: loaded.append(1) or ())
    monkeypatch.setattr(calibrate, "undistort_frame", lambda frame: frame)
    run_loop(tmp_path, monkeypatch, three_then_a_fourth, {}, extra_args=extra)
    assert bool(loaded) is wanted


@pytest.mark.parametrize("extra, wanted", [([], True), (["--debug"], True), (["--no-debug"], False)])
def test_scorer_shows_the_details(tmp_path, monkeypatch, extra, wanted):
    from dartscorer.yolo_detector import YOLODartDetector

    drawn = []
    real = YOLODartDetector.get_debug_frame
    monkeypatch.setattr(YOLODartDetector, "get_debug_frame",
                        lambda self, *a: drawn.append(1) or real(self, *a))
    run_loop(tmp_path, monkeypatch, three_then_a_fourth, {}, extra_args=extra)
    assert bool(drawn) is wanted
