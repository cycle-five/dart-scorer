"""Tests for the training record (trained_on.json) in dartscorer.weights."""

import hashlib
import json
import sys
import types

import pytest

from dartscorer import config, train, weights

SOURCES = {
    "labels": [
        {"path": "data/v3/annotations.jsonl", "sha256": "a" * 64},
        {"path": "data/dartscorer/play_labels.jsonl", "sha256": "b" * 64},
    ],
    "frames": {"click": 40, "play": 7},
}


def _tips(tmp_path, sources=SOURCES):
    meta = {"format": "box"}
    if sources is not None:
        meta["sources"] = sources
    p = tmp_path / "tips.json"
    p.write_text(json.dumps(meta))
    return p


def _weights(tmp_path, data=b"weights-bytes"):
    p = tmp_path / "best.pt"
    p.write_bytes(data)
    return p


def test_write_trained_on_copies_sources_and_hashes_the_weights(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    w = _weights(tmp_path)
    out = weights.write_trained_on(run_dir, _tips(tmp_path), w, 1234.0)
    assert out == run_dir / config.TRAINED_ON_NAME
    rec = json.loads(out.read_text())
    assert rec["format"] == 1
    assert rec["weights_sha256"] == hashlib.sha256(b"weights-bytes").hexdigest()
    assert rec["created"] == 1234.0
    assert rec["labels"] == SOURCES["labels"]
    assert rec["frames"] == SOURCES["frames"]
    assert not list(run_dir.glob("*.tmp"))


def test_write_trained_on_without_sources_records_null(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    out = weights.write_trained_on(
        run_dir, _tips(tmp_path, None), _weights(tmp_path), 1.0)
    rec = json.loads(out.read_text())
    assert rec["labels"] is None and rec["frames"] is None


def test_write_trained_on_unknown_when_resumed(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    out = weights.write_trained_on(
        run_dir, _tips(tmp_path), _weights(tmp_path), 1.0, known=False)
    rec = json.loads(out.read_text())
    assert rec["labels"] is None and rec["frames"] is None
    assert rec["weights_sha256"]


def test_write_trained_on_missing_weights_raises_weights_error(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with pytest.raises(weights.WeightsError):
        weights.write_trained_on(
            run_dir, _tips(tmp_path), tmp_path / "nope.pt", 1.0)


def test_write_trained_on_missing_or_bad_tips_raises_weights_error(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    w = _weights(tmp_path)
    with pytest.raises(weights.WeightsError):
        weights.write_trained_on(run_dir, tmp_path / "nope.json", w, 1.0)
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(weights.WeightsError):
        weights.write_trained_on(run_dir, bad, w, 1.0)


def test_read_trained_on_roundtrip(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    weights.write_trained_on(run_dir, _tips(tmp_path), _weights(tmp_path), 5.0)
    assert weights.read_trained_on(run_dir)["frames"] == SOURCES["frames"]


def test_read_trained_on_missing_is_none(tmp_path):
    assert weights.read_trained_on(tmp_path) is None


@pytest.mark.parametrize("text", ["[1, 2]", "{nope", '{"format": 2}', '{}'])
def test_read_trained_on_rejects_garbage(tmp_path, text):
    (tmp_path / config.TRAINED_ON_NAME).write_text(text)
    with pytest.raises(weights.WeightsError):
        weights.read_trained_on(tmp_path)


def _stub_ultralytics(monkeypatch):
    class StubYOLO:
        def __init__(self, *a, **k):
            pass

        def train(self, **k):
            return None

    mod = types.ModuleType("ultralytics")
    mod.YOLO = StubYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", mod)


def _tip_dataset(tmp_path, monkeypatch):
    data = tmp_path / "tip"
    data.mkdir()
    (data / "dataset.yaml").write_text("x: 1\n")
    (data / "tips.json").write_text(json.dumps({"format": "box"}))
    runs = tmp_path / "runs"
    monkeypatch.setattr(config, "TIP_DATASET_DIR", data)
    monkeypatch.setattr(config, "TIP_RUNS_DIR", runs)
    monkeypatch.setattr(
        config, "TIP_WEIGHTS_PATH",
        runs / config.TIP_RUN_NAME / "weights" / "best.pt")
    return data


def test_train_tip_survives_a_failed_record(tmp_path, monkeypatch, capsys):
    _tip_dataset(tmp_path, monkeypatch)
    _stub_ultralytics(monkeypatch)

    def boom(*a, **k):
        raise weights.WeightsError("disk on fire")

    monkeypatch.setattr(weights, "write_trained_on", boom)
    train.train_tip(epochs=1)
    out = capsys.readouterr().out
    assert "trained_on.json: not written (disk on fire)" in out


def test_train_tip_writes_the_record(tmp_path, monkeypatch, capsys):
    _tip_dataset(tmp_path, monkeypatch)
    _stub_ultralytics(monkeypatch)
    w = config.TIP_WEIGHTS_PATH
    w.parent.mkdir(parents=True)
    w.write_bytes(b"abc")
    train.train_tip(epochs=1)
    out = capsys.readouterr().out
    assert "Recorded what it was trained on:" in out
    run_dir = config.TIP_RUNS_DIR / config.TIP_RUN_NAME
    assert weights.read_trained_on(run_dir)["weights_sha256"] == \
        hashlib.sha256(b"abc").hexdigest()
