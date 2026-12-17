"""Tests for the scorer's pure helpers (the camera loop is never run)."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from dartscorer import scorer  # noqa: E402


def test_ends_on_empty_only_when_the_model_found_a_dart():
    assert not scorer.ends_on_empty(0, False)
    assert not scorer.ends_on_empty(2, False)     # forced darts only
    assert scorer.ends_on_empty(1, True)
    assert not scorer.ends_on_empty(0, False, True)       # pulled, but nothing to end
    assert scorer.ends_on_empty(2, False, True)           # forced only, owner pulled them
    assert not scorer.ends_on_empty(2, False, False)


def test_space_cooldown_and_held_key():
    assert scorer.space_allowed(0.0, None)
    assert not scorer.space_allowed(0.1, 0.0)
    last, t = 0.0, 0.0
    for _ in range(100):                  # auto-repeat every 0.1 s refreshes the time
        t += 0.1
        assert not scorer.space_allowed(t, last)
        last = t
    assert scorer.space_allowed(last + 1.6, last)


def test_typed_det_has_no_tip_and_the_typed_segment():
    d = scorer.typed_det("t20")
    assert d["segment"] == "T20" and d["score"] == 60 and d["tip"] is None
    assert d["yolo_confidence"] == 0.0
    assert scorer.typed_det("m")["score"] == 0
    assert scorer.typed_det("zz") is None


def test_force_refusal_reasons():
    assert scorer.force_refusal(True, 0, False) is None
    assert scorer.force_refusal(True, 2, False) is None
    assert scorer.force_refusal(True, 3, False)
    assert scorer.force_refusal(False, 3, False)
    assert scorer.force_refusal(False, 1, False)
    assert scorer.force_refusal(True, 1, True)


def test_log_detection_takes_a_dart_with_no_tip(tmp_path, monkeypatch):
    monkeypatch.setattr(scorer.config, "LOG_FILE", tmp_path / "log.csv")
    d = scorer.typed_det("d16")
    d["ordinal"] = 1
    scorer.log_detection(d)
    assert "D16" in (tmp_path / "log.csv").read_text()


def test_force_refusal_names_the_pull_key_when_darts_wait():
    assert "p = darts pulled" in scorer.force_refusal(False, 1, False)
