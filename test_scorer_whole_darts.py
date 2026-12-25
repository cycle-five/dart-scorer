"""scorer.py --darts: the real loop and detector, two stand-in models."""

import pytest

from dartscorer import board, config, yolo_detector
from dartscorer.record import Record
from dartscorer.yolo_detector import score_tip
from test_scorer import StandIns, gone, live, run_loop
from test_two_models import MAPPING, dart, tip

# Tip and tail in the picture; 1 px is 1 mm, the board's centre is (320, 240).
A = ((320, 110), (320, 60))
B = ((450, 240), (500, 240))
C = ((320, 370), (320, 420))


def segment(place):
    return score_tip(place[0], board.BoardMapping(MAPPING))["segment"]


def moved(place, dx, dy=0):
    (x, y), (u, v) = place
    return ((x + dx, y + dy), (u + dx, v + dy))


def tips(*places):
    return [tip(*p[0]) for p in places]


def darts(*places):
    return [dart(*p) for p in places]


def run(tmp_path, monkeypatch, tips_at, darts_at, keys={}, end=80, **kwargs):
    """Run the loop with --darts; returns (rounds, texts)."""
    return run_loop(tmp_path, monkeypatch, None, keys,
                    extra_args=("--darts", str(tmp_path / "whole.pt")), end=end,
                    models=StandIns(tips_at, darts_at), **kwargs)


def session():
    record = Record(config.RECORD_DB_PATH)
    (row,) = record.list_sessions()
    record.close()
    return row


def test_a_covered_third_dart_is_scored_after_30_pictures(tmp_path, monkeypatch, capsys):
    counts = {}

    def count(i, edit):
        if i in (29, 30):      # before the 30th picture is read, and after it
            edit(lambda record, round_id:
                 counts.__setitem__(i, len(record.round_darts(round_id))))

    rounds, _ = run(tmp_path, monkeypatch, lambda i: tips(A, B),
                    lambda i: darts(A, B, C), on_frame=count)
    assert counts == {29: 2, 30: 3}
    assert [live(r) for r in rounds] == [
        [(1, segment(A)), (2, segment(B)), (3, segment(C))]]
    hidden = rounds[0]["darts"][2]
    assert hidden["geo_confidence"] == 0.0 and hidden["needs_review"]
    assert rounds[0]["darts"][0]["geo_confidence"] > 0.0
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith(">>> DART")]
    assert lines[2].endswith("[?]  tip hidden, place guessed")
    assert not any("hidden" in l for l in lines[:2])


@pytest.mark.parametrize("tip_seen", [
    lambda i: i % 2 == 0,     # comes and goes from the start
    lambda i: i < 10,         # seen, then covered
])
def test_a_tip_that_comes_and_goes_is_one_dart(tmp_path, monkeypatch, tip_seen):
    guess = ((A[0][0] + 10, A[0][1]), A[1])
    rounds, _ = run(tmp_path, monkeypatch,
                    lambda i: tips(A) if tip_seen(i) else [],
                    lambda i: darts(A if tip_seen(i) else guess), end=100)
    assert [live(r) for r in rounds] == [[(1, segment(A))]]
    assert rounds[0]["darts"][0]["geo_confidence"] > 0.0


def test_two_darts_in_line_are_two_darts(tmp_path, monkeypatch):
    far = ((320, 55), (320, 20))      # its tip 5 px from the tail of A
    rounds, _ = run(tmp_path, monkeypatch,
                    lambda i: tips(A) + (tips(far) if i >= 15 else []),
                    lambda i: darts(A) + (darts(far) if i >= 15 else []))
    assert [live(r) for r in rounds] == [[(1, segment(A)), (2, segment(far))]]


def test_a_covered_dart_nudged_by_the_next_one_stays_the_same_dart(tmp_path, monkeypatch):
    def nudged(i):
        return moved(C, 2 * max(0, min(i - 40, 10)))      # 20 px, 2 at a time

    def arrived(i):
        return [B] if i >= 40 else []

    rounds, _ = run(tmp_path, monkeypatch, lambda i: tips(*arrived(i)),
                    lambda i: darts(nudged(i), *arrived(i)), end=120)
    assert [live(r) for r in rounds] == [[(1, segment(C)), (2, segment(B))]]


def test_x_removes_a_hidden_dart_and_it_stays_gone(tmp_path, monkeypatch):
    def guess(i):
        return ((C[0][0] + (10 if i % 2 else 0), C[0][1]), C[1])

    rounds, _ = run(tmp_path, monkeypatch, lambda i: tips(A),
                    lambda i: darts(A, guess(i)), {40: "x", 41: "2"}, end=140)
    assert [live(r) for r in rounds] == [[(1, segment(A))]]
    assert gone(rounds[0]) == [segment(C)]


def test_the_second_model_failing_half_way_prints_one_line(tmp_path, monkeypatch, capsys):
    def whole(i):
        if i >= 50:
            raise RuntimeError("out of memory")
        return darts(A, C)

    rounds, _ = run(tmp_path, monkeypatch,
                    lambda i: tips(A) + (tips(B) if i >= 60 else []), whole, end=110)
    assert [live(r) for r in rounds] == [
        [(1, segment(A)), (2, segment(C)), (3, segment(B))]]
    out = capsys.readouterr().out
    assert [l for l in out.splitlines() if l.startswith("whole darts:")] == [
        "whole darts: disabled (out of memory); the tip model goes on alone"]


def break_tracker(monkeypatch, when):
    """Make the tracker raise once, on the first call `when(tracker, new)` says."""
    update = yolo_detector.DartTracker.update
    broken = []

    def raising(self, detections):
        new = update(self, detections)
        if not broken and when(self, new):
            broken.append(True)
            raise ValueError("boom")
        return new

    monkeypatch.setattr(yolo_detector.DartTracker, "update", raising)


@pytest.mark.parametrize("when", [
    lambda t, new: bool(t.candidates) and t.count == 1,    # C still waiting
    lambda t, new: bool(new) and t.count == 2,             # B just confirmed
])
def test_a_tracker_that_raises_drops_the_second_model_only(tmp_path, monkeypatch,
                                                           capsys, when):
    break_tracker(monkeypatch, when)
    rounds, _ = run(tmp_path, monkeypatch,
                    lambda i: tips(A) + (tips(B) if i >= 15 else []),
                    lambda i: darts(A, C) + (darts(B) if i >= 15 else []), end=110)
    # C, covered, is gone with its model; A stays; B is scored once, by the tips.
    assert [live(r) for r in rounds] == [[(1, segment(A)), (2, segment(B))]]
    out = capsys.readouterr().out
    assert [l for l in out.splitlines() if l.startswith("whole darts:")] == [
        "whole darts: disabled (boom); the tip model goes on alone"]
    assert len([l for l in out.splitlines() if l.startswith(">>> DART")]) == 2


def test_a_tracker_failure_without_darts_is_not_caught(tmp_path, monkeypatch):
    break_tracker(monkeypatch, lambda t, new: bool(t.candidates))
    with pytest.raises(ValueError, match="boom"):
        run_loop(tmp_path, monkeypatch, None, {}, end=60,
                 models=StandIns(lambda i: tips(A), lambda i: []))


def test_the_round_ends_when_both_models_see_nothing(tmp_path, monkeypatch, capsys):
    empty = 80
    last = empty + config.EMPTY_FRAME_REMOVAL_THRESHOLD - 1     # the frame that ends it
    printed = {}

    def watch(i, edit):
        if i in (empty, last, last + 1):          # what was printed before frame i
            printed[i] = "Darts removed" in capsys.readouterr().out

    rounds, _ = run(tmp_path, monkeypatch,
                    lambda i: tips(A) if i < 40 else [],
                    lambda i: darts(C) if i < empty else [],
                    end=last + 10, on_frame=watch)
    assert printed == {empty: False, last: False, last + 1: True}
    assert [live(r) for r in rounds] == [[(1, segment(A)), (2, segment(C))]]


def test_the_session_names_both_models(tmp_path, monkeypatch, capsys):
    run(tmp_path, monkeypatch, lambda i: [], lambda i: [], end=2)
    row = session()
    assert row["model"] == f"{tmp_path / 'w.pt'} + {tmp_path / 'whole.pt'}"
    assert row["model_kind"] == "tip"
    assert f"Whole darts: {tmp_path / 'whole.pt'}" in capsys.readouterr().out


def test_without_darts_no_second_model_is_made(tmp_path, monkeypatch, capsys):
    models = StandIns(lambda i: tips(A), lambda i: darts(A, C))
    rounds, _ = run_loop(tmp_path, monkeypatch, None, {}, end=60, models=models)
    assert models.loaded == ["w.pt"]
    assert [live(r) for r in rounds] == [[(1, segment(A))]]
    assert session()["model"] == str(tmp_path / "w.pt")
    assert "Whole darts" not in capsys.readouterr().out


@pytest.mark.parametrize("second, why", [
    (None, "Whole-dart weights not found at"),
    ("detect", "is not a whole-dart model."),
])
def test_a_second_model_that_cannot_be_used_stops_the_start(tmp_path, monkeypatch, capsys,
                                                            second, why):
    models = StandIns(lambda i: [], lambda i: [], second=second)
    with pytest.raises(SystemExit) as stopped:
        run_loop(tmp_path, monkeypatch, None, {}, models=models,
                 extra_args=("--darts", str(tmp_path / "whole.pt")))
    assert stopped.value.code == 1
    (error,) = [l for l in capsys.readouterr().out.splitlines() if l.startswith("ERROR: ")]
    assert why in error and "whole.pt" in error
    assert not models.opened
    assert not config.RECORD_DB_PATH.exists()


def weakly(*places):
    """Tips under the floor for a tip with no whole dart."""
    return [tip(*p[0], conf=0.5) for p in places]


def test_a_weak_tip_keeps_the_round_open_while_the_whole_dart_is_unseen(tmp_path,
                                                                       monkeypatch, capsys):
    gap = range(20, 20 + config.EMPTY_FRAME_REMOVAL_THRESHOLD)
    rounds, _ = run(tmp_path, monkeypatch, lambda i: weakly(A),
                    lambda i: [] if i in gap else darts(A))
    assert [live(r) for r in rounds] == [[(1, segment(A))]]
    assert "Darts removed" not in capsys.readouterr().out


def test_a_weak_tip_alone_is_never_scored(tmp_path, monkeypatch):
    rounds, _ = run(tmp_path, monkeypatch, lambda i: weakly(A), lambda i: [], end=150)
    assert rounds == []


def test_a_removed_dart_seen_only_weakly_stays_removed(tmp_path, monkeypatch):
    rounds, _ = run(tmp_path, monkeypatch,
                    lambda i: tips(A) if i < 22 else weakly(A),
                    lambda i: darts(A) if i < 22 else [], {20: "x", 21: "1"}, end=150)
    assert [live(r) for r in rounds] == [[]]
    assert gone(rounds[0]) == [segment(A)]
