"""Tests for the JSON record eval_tip.py writes (no model, no dataset)."""

import hashlib
import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parent / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


evaltip = _load("eval_tip")


def test_build_metrics_values():
    m = evaltip.build_metrics(10, 9, 1, 3, [1.0, 2.0, 3.0], [0.5, 1.5, 2.5], 8, 10)
    assert m["darts"] == 10 and m["found"] == 9 and m["false_detections"] == 1
    assert m["frames_exact"] == 3
    assert m["tip_error_px_median"] == 2.0 and m["tip_error_mm_median"] == 1.5
    assert m["scored_right"] == 8 and m["scored_known"] == 10
    assert m["end_to_end"] == 0.8
    assert set(m) == {"darts", "found", "false_detections", "frames_exact",
                      "tip_error_px_median", "tip_error_px_p90",
                      "tip_error_mm_median", "tip_error_mm_p90",
                      "scored_right", "scored_known", "end_to_end"}


def test_build_metrics_p90_matches_the_printed_report():
    errs = [float(i) for i in range(1, 12)]
    m = evaltip.build_metrics(11, 11, 0, 0, errs, errs, 1, 1)
    assert m["tip_error_px_p90"] == sorted(errs)[int(0.9 * (len(errs) - 1))]


def test_build_metrics_without_a_mapping():
    m = evaltip.build_metrics(10, 9, 1, 3, [1.0, 2.0], [], 8, 10)
    for key in ("tip_error_mm_median", "tip_error_mm_p90", "scored_right",
                "scored_known", "end_to_end"):
        assert m[key] is None
    assert m["tip_error_px_median"] == 1.5


def test_build_metrics_with_nothing_found():
    m = evaltip.build_metrics(4, 0, 2, 0, [], [], 0, 0)
    assert m["tip_error_px_median"] is None and m["tip_error_px_p90"] is None
    assert m["found"] == 0


def test_build_metrics_end_to_end_is_null_with_no_known_darts():
    m = evaltip.build_metrics(4, 4, 0, 0, [1.0], [1.0], 0, 0)
    assert m["scored_known"] == 0 and m["end_to_end"] is None


def test_write_eval_json_names_the_weights(tmp_path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"fake weights" * 1000)
    out = tmp_path / "eval.json"
    metrics = evaltip.build_metrics(1, 1, 0, 1, [1.0], [1.0], 1, 1)
    sha = evaltip.file_sha256(weights)
    assert sha == hashlib.sha256(weights.read_bytes()).hexdigest()
    evaltip.write_eval_json(out, sha, "test", 5, 0.25, 640, metrics, 1234.5,
                            dataset_sha256="d" * 64)
    data = json.loads(out.read_text())
    assert data["weights_sha256"] == sha
    assert data["dataset_sha256"] == "d" * 64
    assert data["format"] == 1 and data["split"] == "test" and data["frames"] == 5
    assert data["conf"] == 0.25 and data["imgsz"] == 640 and data["created"] == 1234.5
    assert data["metrics"] == metrics
    assert not list(tmp_path.glob("*.tmp"))


def test_write_eval_json_removes_its_temp_file_on_failure(tmp_path):
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"w")
    out = tmp_path / "eval.json"
    try:
        evaltip.write_eval_json(out, "a" * 64, "test", 1, 0.25, 640, {"x": object()}, 1.0,
                                dataset_sha256="d" * 64)
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError")
    assert not out.exists() and not list(tmp_path.glob("*.tmp"))


def _write_calibration(path, shift):
    import numpy as np
    H = np.eye(3)
    H[0, 2] = shift
    np.savez(str(path), homography=H)


def test_load_calibration_reads_the_named_file(tmp_path):
    from dartscorer.board import apply_homography
    old = tmp_path / "board_homography.20261129_194925.npz"
    _write_calibration(old, 7.0)
    mapping = evaltip.load_calibration(str(old))
    x, y = apply_homography((1.0, 2.0), mapping)
    assert (round(float(x), 6), round(float(y), 6)) == (8.0, 2.0)


def test_load_calibration_refuses_a_missing_file(tmp_path):
    import pytest
    with pytest.raises(SystemExit) as exc:
        evaltip.load_calibration(str(tmp_path / "nope.npz"))
    assert "No calibration file" in str(exc.value)


def test_load_calibration_defaults_to_the_current_one(monkeypatch):
    seen = []
    monkeypatch.setattr(evaltip, "load_board_mapping", lambda *a: seen.append(a) or "current")
    assert evaltip.load_calibration() == "current"
    assert seen == [()]
