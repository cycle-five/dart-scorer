"""The tracker with tails and hidden tips: pictures in, scored darts out."""

import pytest

from dartscorer import config
from dartscorer.wholedarts import WholeDart, combine, one_each
from dartscorer.yolo_detector import DartTracker, YOLODartDetector

TAIL = (100.0, 40.0)


def det(tip, tail=None, hidden=False):
    """One detection as the detector will give it."""
    d = {"tip": tip, "tip_f": (float(tip[0]), float(tip[1])),
         "segment": "S1", "confidence": 0.8}
    if tail is not None:
        d["tail"] = tail
    if hidden:
        d["hidden"] = True
    return d


def play(tracker, *pictures, times=1):
    """Show these detections `times` pictures in a row; return the new darts."""
    new = []
    for _ in range(times):
        new += tracker.update([dict(d) for d in pictures])
    return new


def hidden_dart(tracker, tip=(100, 100), tail=TAIL):
    """Score one covered dart."""
    [dart] = play(tracker, det(tip, tail, hidden=True),
                  times=config.WHOLE_HIDDEN_FRAMES)
    return dart


def seen_dart(tracker, tip=(100, 100), tail=TAIL):
    [dart] = play(tracker, det(tip, tail), times=config.SCORER_CONFIRM_FRAMES)
    return dart


# Review focus 1: the same dart with its tip, then without it

def test_scored_with_tip_then_tip_hidden_is_one_dart():
    t = DartTracker()
    seen_dart(t)
    assert play(t, det((120, 100), TAIL, hidden=True), times=40) == []
    assert t.count == 1


def test_scored_hidden_then_tip_seen_is_one_dart():
    t = DartTracker()
    hidden_dart(t)
    assert play(t, det((120, 100), TAIL), times=40) == []
    assert t.count == 1


def test_tip_coming_and_going_is_one_dart():
    t = DartTracker()
    new = []
    for i in range(80):
        if i % 2:
            new += play(t, det((118, 100), TAIL, hidden=True))
        else:
            new += play(t, det((100, 100), TAIL))
    assert len(new) == 1 and not new[0]["hidden"]
    assert new[0]["tip"] == (100, 100)


# Waiting and confirming

def test_hidden_dart_waits_for_thirty_pictures():
    t = DartTracker()
    d = det((100, 100), TAIL, hidden=True)
    assert play(t, d, times=29) == []
    [dart] = play(t, d)
    assert dart["hidden"] is True
    assert dart["tail"] == TAIL
    assert dart["tip"] == (100, 100)
    assert dart["confidence"] == 0.0


def test_hidden_confidence_is_zero_even_if_score_fn_says_more():
    t = DartTracker(score_fn=lambda tip: {"confidence": 0.9, "segment": "T20"})
    dart = hidden_dart(t)
    assert dart["confidence"] == 0.0
    assert dart["segment"] == "T20"


def test_ordinary_dart_keeps_score_fn_confidence_and_says_not_hidden():
    t = DartTracker(score_fn=lambda tip: {"confidence": 0.9})
    dart = seen_dart(t)
    assert dart["confidence"] == 0.9
    assert dart["hidden"] is False and dart["tail"] == TAIL


def test_detection_without_tail_or_hidden_gets_none_and_false():
    t = DartTracker()
    [dart] = play(t, det((50, 50)), times=6)
    assert dart["tail"] is None and dart["hidden"] is False


def test_hidden_guess_is_the_mean_of_the_guesses_while_tail_holds():
    t = DartTracker()
    new = []
    for i in range(30):
        new += play(t, det((100 + 20 * (i % 2), 100), TAIL, hidden=True))
    [dart] = new
    assert dart["tip"] == (110, 100)


def test_hidden_then_tip_seen_six_times_scores_from_seen_tips():
    t = DartTracker()
    assert play(t, det((125, 100), TAIL, hidden=True), times=10) == []
    assert play(t, det((100, 100), TAIL), times=5) == []
    [dart] = play(t, det((100, 100), TAIL))
    assert dart["hidden"] is False
    assert dart["tip"] == (100, 100)
    assert dart["confidence"] == 0.8


def test_first_seen_tip_replaces_the_guess_as_the_place():
    """With no tail to go by, only the new place can hold the candidate."""
    t = DartTracker()
    play(t, det((125, 100), TAIL, hidden=True))
    play(t, det((100, 100), TAIL))
    assert play(t, det((100, 100)), times=4) == []
    [dart] = play(t, det((100, 100)))
    assert dart["tip"] == (100, 100) and dart["tail"] == TAIL


def test_a_seen_tip_within_reach_does_not_move_the_place():
    t = DartTracker()
    play(t, det((100, 100), TAIL))
    play(t, det((103, 100), TAIL))
    assert t.candidates[0]["tip"] == (100, 100)
    play(t, det((106, 100), TAIL))     # 6 px off: counting starts again there
    assert t.candidates[0]["tip"] == (106, 100)
    assert t.candidates[0]["hits"] == 3
    assert play(t, det((106, 100), TAIL), times=4) == []
    [dart] = play(t, det((106, 100), TAIL))
    assert dart["tip"] == (106, 100) and dart["hidden"] is False


def test_a_first_seen_tip_near_the_guess_still_replaces_it():
    t = DartTracker()
    play(t, det((100, 100), TAIL, hidden=True))
    play(t, det((103, 100), TAIL))
    assert t.candidates[0]["tip"] == (103, 100)


def test_a_missed_picture_does_not_move_the_place():
    t = DartTracker()
    play(t, det((100, 100), TAIL))
    play(t)
    play(t, det((103, 100), TAIL))
    assert t.candidates[0]["tip"] == (100, 100)


def test_a_sliding_tip_with_a_steady_tail_is_not_scored():
    t = DartTracker()
    for i in range(config.WHOLE_HIDDEN_FRAMES - 1):
        assert play(t, det((100 + 10 * i, 100), TAIL)) == []


def test_a_shape_seen_one_picture_in_three_is_not_an_ordinary_dart():
    t = DartTracker()
    for _ in range(20):
        assert play(t, det((100, 100), TAIL)) == []
        assert play(t, times=2) == []


def test_the_candidate_tail_does_not_drift():
    t = DartTracker()
    for tip_x, tail_x in ((100, 100), (120, 106), (140, 112)):
        play(t, det((tip_x, 100), (tail_x, 40), hidden=True))
    assert [c["hits"] for c in t.candidates] == [2, 1]


def test_seen_tips_need_not_be_in_a_row_while_the_dart_stays():
    t = DartTracker()
    new = []
    for _ in range(5):
        new += play(t, det((100, 100), TAIL))
        new += play(t, det((120, 100), TAIL, hidden=True))
    assert new == []
    [dart] = play(t, det((100, 100), TAIL))
    assert dart["hidden"] is False and dart["tip"] == (100, 100)


def test_a_few_seen_tips_and_thirty_pictures_is_hidden_from_the_seen():
    t = DartTracker()
    play(t, det((100, 100), TAIL), times=3)
    assert play(t, det((125, 100), TAIL, hidden=True), times=26) == []
    [dart] = play(t, det((125, 100), TAIL, hidden=True))
    assert dart["hidden"] is True and dart["tip"] == (100, 100)


def test_one_or_two_missed_pictures_do_not_start_the_wait_again():
    t = DartTracker()
    d = det((100, 100), TAIL, hidden=True)
    play(t, d, times=10)
    play(t, times=config.WHOLE_MISSED_FRAMES)
    play(t, d, times=10)
    play(t, times=1)
    assert play(t, d, times=9) == []          # found 29 times: the misses do not count
    assert len(play(t, d)) == 1


def test_a_third_missed_picture_drops_the_candidate():
    t = DartTracker()
    d = det((100, 100), TAIL, hidden=True)
    play(t, d, times=20)
    play(t, times=3)
    assert t.candidates == []
    assert play(t, d, times=29) == []
    assert len(play(t, d)) == 1


def test_a_missed_picture_starts_the_six_again():
    t = DartTracker()
    d = det((100, 100), TAIL)
    play(t, d, times=5)
    play(t)
    assert play(t, d, times=5) == []
    [dart] = play(t, d)
    assert dart["hidden"] is False


def test_after_a_miss_the_thirty_use_only_the_tips_counted_now():
    t = DartTracker()
    play(t, det((100, 100), TAIL), times=3)
    play(t)
    [dart] = play(t, det((125, 100), TAIL, hidden=True), times=27)
    assert dart["hidden"] is True and dart["tip"] == (125, 100)


def test_a_candidate_without_tail_is_dropped_at_the_first_miss():
    t = DartTracker()
    play(t, det((100, 100)), times=5)
    play(t)
    assert t.candidates == []
    assert play(t, det((100, 100)), times=5) == []
    assert len(play(t, det((100, 100)))) == 1


def test_a_waiting_tail_may_be_eight_px_off():
    t = DartTracker()
    play(t, det((100, 100), (100, 40), hidden=True))
    play(t, det((120, 100), (108, 40), hidden=True))
    assert [c["hits"] for c in t.candidates] == [2]
    play(t, det((140, 100), (91, 40), hidden=True))      # 9 px from the first
    assert [c["hits"] for c in t.candidates] == [2, 1]


def test_a_candidate_gains_the_first_tail_it_meets():
    t = DartTracker()
    play(t, det((100, 100)))
    play(t, det((100, 100), TAIL))
    play(t, det((100, 100), (106, 40)))
    assert t.candidates[0]["tail"] == TAIL              # the first one stays
    play(t)                                             # and it is now kept
    play(t, det((120, 100), TAIL, hidden=True))         # and known by it
    assert [c["hits"] for c in t.candidates] == [4]


def test_a_tail_seen_after_the_first_picture_is_kept_on_the_dart():
    t = DartTracker()
    play(t, det((100, 100)))
    [dart] = play(t, det((100, 100), TAIL), times=5)
    assert dart["tail"] == TAIL


# Review focus 2: scored from a guess, real tip shows 20 px away later

def test_real_tip_twenty_px_from_the_guess_is_not_scored_again():
    t = DartTracker()
    hidden_dart(t, tip=(100, 100))
    assert play(t, det((120, 100), TAIL), times=40) == []
    assert play(t, det((120, 100)), times=40) == []      # no whole dart at all
    assert t.count == 1


def test_scored_without_tail_then_hidden_twenty_px_away_is_one_dart():
    t = DartTracker()
    [first] = play(t, det((100, 100)), times=6)
    assert play(t, det((120, 100), TAIL, hidden=True), times=40) == []
    assert t.count == 1
    assert first["tail"] == TAIL                          # taken over


def test_guess_reach_needs_a_hidden_one_and_a_missing_tail():
    t = DartTracker()
    dart = seen_dart(t)                                   # tail, not hidden
    assert t.confirmed_for(det((120, 100))) is None       # nobody hidden
    assert t.confirmed_for(det((121, 100), (300, 40), hidden=True)) is None
    assert t.confirmed_for(det((120, 100), hidden=True)) is dart
    assert t.confirmed_for(det((131, 100), hidden=True)) is None
    assert t.confirmed_for(det((130, 100), hidden=True)) is dart


def test_confirmed_for_takes_the_nearest_by_tail_or_tip():
    t = DartTracker()
    a, b = play(t, det((100, 100), (100, 40)), det((140, 100), (130, 40)), times=6)
    assert t.confirmed_for(det((143, 100), (101, 40))) is a   # 1 px tail, 3 px tip
    assert t.confirmed_for(det((135, 100), (101, 40))) is a
    assert t.confirmed_for(det((139, 100), (105, 40))) is b


# Review focus 3: two darts in line

def test_two_darts_in_line_are_two():
    t = DartTracker()
    a = det((100, 100), (100, 40))
    b = det((103, 45), (103, 5))          # its tip is near the tail of the first
    assert len(play(t, a, b, times=6)) == 2
    assert play(t, a, b, times=10) == []
    assert t.visible([a, b]) == 2


def test_tips_close_tails_apart_are_two_darts():
    t = DartTracker()
    a, b = det((100, 100), (80, 40)), det((113, 100), (120, 40))
    assert len(play(t, a)) == 0
    play(t, a, times=5)
    assert len(play(t, a, b, times=6)) == 1
    assert t.count == 2


# Review focus 4: nudged a little at a time

def test_nudged_covered_dart_is_still_the_same_dart():
    t = DartTracker()
    dart = hidden_dart(t)
    for i in range(1, 9):
        moved = det((100 + 5 * i, 100), (100 + 5 * i, 40), hidden=True)
        assert play(t, moved, times=3) == []
    assert t.count == 1
    assert dart["tail"] == (140, 40)
    assert dart["tip"] == (100, 100)


def test_removed_dart_follows_its_tail_too():
    t = DartTracker()
    hidden_dart(t)
    t.remove(1)
    for i in range(1, 9):
        moved = det((100 + 5 * i, 100), (100 + 5 * i, 40), hidden=True)
        assert play(t, moved, times=5) == []
    assert t.count == 0


def test_visible_does_not_move_the_tail():
    t = DartTracker()
    dart = seen_dart(t)
    assert t.visible([det((100, 100), (110, 40))]) == 1
    assert dart["tail"] == TAIL


def test_a_claim_without_tail_keeps_the_old_tail():
    t = DartTracker()
    dart = seen_dart(t)
    play(t, det((100, 100)))
    assert dart["tail"] == TAIL


# A claim by the tip does not take over another dart's tail

def test_another_darts_guess_does_not_give_its_tail_away():
    t = DartTracker()
    dart = hidden_dart(t, (100, 100), TAIL)
    play(t, det((106, 100), (170, 40), hidden=True))    # the other dart only
    assert dart["tail"] == TAIL
    assert play(t, det((120, 100), TAIL, hidden=True), times=40) == []
    assert t.count == 1


def test_a_nearer_guess_of_another_dart_does_not_take_the_place_of_the_own():
    t = DartTracker()
    a, b = play(t, det((100, 100), (100, 40), hidden=True),
                det((160, 100), (170, 40), hidden=True),
                times=config.WHOLE_HIDDEN_FRAMES)
    own = det((125, 100), (108, 40), hidden=True)       # A, nudged
    other = det((101, 100), (170, 40), hidden=True)     # B's guess lands by A
    assert play(t, own, other, times=40) == []
    assert t.count == 2 and t.candidates == []
    assert a["tail"] == (108, 40) and b["tail"] == (170, 40)


def test_tails_are_given_out_nearest_first():
    t = DartTracker()
    a, b = play(t, det((100, 100), (100, 40)), det((140, 100), (118, 40)), times=6)
    play(t, det((200, 200), (110, 40)))                 # 10 from A, 8 from B
    assert a["tail"] == (100, 40) and b["tail"] == (110, 40)


def test_a_new_dart_far_off_is_not_claimed_while_the_scored_one_is_missing():
    t = DartTracker()
    seen_dart(t)
    assert len(play(t, det((300, 300), (300, 240)), times=6)) == 1


@pytest.mark.parametrize("apart", [5, 11])
def test_a_lone_own_tip_beats_another_darts_tail(apart):
    """B's flight lies over A's: A shows as a tip only, B whole."""
    t = DartTracker()
    a = seen_dart(t, (100, 100), (100, 40))
    own = det((101, 100))
    other = det((130, 100), (100 + apart, 40))
    [b] = play(t, own, other, times=6)
    assert b["tip"] == (130, 100)
    assert play(t, own, other, times=40) == []
    assert t.count == 2
    assert a["tail"] == (100, 40)


def test_a_lone_tip_goes_to_the_nearer_of_a_tailed_and_a_tailless_dart():
    t = DartTracker()
    tailed, bare = play(t, det((100, 100), (100, 40)), det((116, 100)), times=6)
    claimed = t._claim([tailed, bare], [det((111, 100))], [0])
    assert [dart for dart, _ in claimed] == [bare]


# Removed darts

def test_removed_hidden_dart_is_not_scored_again_while_the_guess_wanders():
    t = DartTracker()
    hidden_dart(t)
    t.remove(1)
    new = []
    for i in range(80):
        d = det((100 + 10 * (i % 3 - 1), 100), TAIL, hidden=True)
        assert t.ignores(d)
        new += play(t, d)
    assert new == []


def test_ignores_by_tail_and_by_guess_reach():
    t = DartTracker()
    hidden_dart(t)
    t.remove(1)
    assert t.ignores(det((200, 100), TAIL))
    assert t.ignores(det((125, 100)))
    assert not t.ignores(det((125, 100), (300, 40)))


def test_a_removed_dart_without_tail_never_gains_one():
    t = DartTracker()
    [false_tip] = play(t, det((100, 100)), times=6)
    t.remove(1)
    play(t, det((108, 100), TAIL), times=3)             # the real dart beside it
    assert false_tip["tail"] is None
    assert not t.ignores(det((130, 100), TAIL))
    assert len(play(t, det((130, 100), TAIL), times=6)) == 1


def test_a_removed_dart_does_not_take_a_far_tail():
    t = DartTracker()
    dart = hidden_dart(t)
    t.remove(1)
    play(t, det((106, 100), (170, 40), hidden=True))
    assert dart["tail"] == TAIL


def test_as_near_to_a_scored_dart_as_to_a_removed_one_is_the_scored_ones():
    t = DartTracker()
    a, b = det((100, 100), (100, 40)), det((140, 100), (108, 40))
    assert len(play(t, a, b, times=6)) == 2
    t.remove(1)
    d = det((100, 100), (108, 40))           # 0 from the removed by tip,
    assert not t.ignores(d)                  # 0 from the scored by tail
    assert t.visible([d]) == 1


# visible, force, follow

def test_visible_counts_a_hidden_scored_dart_whose_tip_shows_elsewhere():
    t = DartTracker()
    hidden_dart(t)
    assert t.visible([det((140, 100), TAIL)]) == 1


def test_force_clears_candidates_that_are_the_same_by_tail():
    t = DartTracker()
    play(t, det((100, 100), TAIL, hidden=True), det((200, 200)))
    t.force(det((130, 100), TAIL))
    assert [c["tip"] for c in t.candidates] == [(200, 200)]


def test_forced_and_added_darts_have_tail_and_hidden():
    t = DartTracker()
    forced = t.force(det((100, 100)))
    assert forced["tail"] is None and forced["hidden"] is False
    t.follow([{"id": 5, "segment": "S5"}])
    added = t.confirmed[1]
    assert added["tail"] is None and added["hidden"] is False
    assert t.confirmed_for(det((100, 100), TAIL, hidden=True)) is forced


# Weak tips: they hold a dart's place but are never a new dart

def weak(tip):
    return {**det(tip), "weak": True}


def test_a_weak_tip_is_never_scored():
    t = DartTracker()
    assert play(t, weak((100, 100)), times=100) == []
    assert t.candidates == []


def test_a_weak_tip_neither_continues_nor_completes_a_waiting_dart():
    t = DartTracker()
    play(t, det((100, 100)), times=config.SCORER_CONFIRM_FRAMES - 1)
    assert play(t, weak((100, 100))) == []
    assert t.candidates == []       # no tail: the wait is over
    assert play(t, det((100, 100))) == []

    t = DartTracker()
    hidden = det((100, 100), TAIL, hidden=True)
    play(t, hidden, times=config.WHOLE_HIDDEN_FRAMES - 1)
    assert play(t, weak((100, 100))) == []
    assert t.candidates[0]["missed"] == 1
    assert len(play(t, hidden)) == 1


def test_a_weak_tip_is_a_scored_dart_still_there():
    t = DartTracker()
    seen_dart(t)
    assert t.visible([weak((103, 100))]) == 1
    assert t.confirmed_for(weak((103, 100))) is not None
    assert play(t, weak((103, 100)), times=40) == []
    assert t.confirmed[1]["tail"] == TAIL


def test_a_weak_tip_beside_a_dart_does_not_free_its_whole_detection():
    t = DartTracker()
    seen_dart(t)
    both = (weak((100, 100)), det((125, 100), (105.0, 40.0), hidden=True))
    assert play(t, *both, times=40) == []
    assert t.candidates == []


def test_a_weak_tip_at_a_removed_dart_is_ignored():
    t = DartTracker()
    hidden_dart(t)
    t.remove(1)
    assert t.ignores(weak((120, 100)))
    assert play(t, weak((120, 100)), times=100) == []


# No dart too many: a guess beside a scored dart's tip is that dart.

@pytest.mark.parametrize("off, more", [(20, 0), (21, 1)])
def test_guess_beside_a_scored_tip_is_that_dart(off, more):
    t = DartTracker()
    seen_dart(t)
    new = play(t, det((100, 100), TAIL), det((100 + off, 100), (300, 300), hidden=True),
               times=60)
    assert len(new) == more


def test_guess_beside_a_removed_dart_is_that_dart():
    t = DartTracker()
    seen_dart(t)
    t.remove(1)
    ghost = det((120, 100), (300, 300), hidden=True)
    assert t.ignores(ghost)
    assert play(t, det((100, 100), TAIL), ghost, times=60) == []


def test_a_flickering_dart_beside_a_scored_one_is_scored_and_nothing_raises():
    """15 px off a scored tip, five pictures in and one out: never six in a row."""
    t = DartTracker()
    seen_dart(t)
    a, b = det((100, 100), TAIL), det((115, 100), (215, 175))
    for i in range(120):
        play(t, a, *([] if i % 6 == 5 else [b]))
    assert t.count == 2
    assert t.confirmed[2]["tip"] == (115, 100) and t.confirmed[2]["hidden"] is True


def test_a_candidate_with_no_points_is_never_scored():
    t = DartTracker()
    t.candidates = [{"tip": (100, 100), "tail": TAIL, "hits": 40, "missed": 0,
                     "on_tip": True, "seen": [], "guessed": [], "det": det((100, 100))}]
    assert play(t) == []
    assert t.count == 0


def test_a_failed_tracker_keeps_the_scored_darts_and_nothing_settling(capsys):
    detector = YOLODartDetector.__new__(YOLODartDetector)
    detector.whole_model, detector.tracker = object(), DartTracker()
    seen_dart(detector.tracker)
    play(detector.tracker, det((200, 200)))
    detector.tracker_failed(ValueError("two\nlines"), 1)
    assert detector.whole_model is None
    assert detector.tracker.count == 1 and detector.tracker.candidates == []
    assert capsys.readouterr().out == (
        "whole darts: disabled (two lines); the tip model goes on alone\n")


C_TAIL = (300.0, 40.0)
# The scored dart A shows covered, its guess far from its tip; A's tip shows
# joined to the tail of a third dart, whose guesses lie elsewhere.
A_COVERED = det((135, 100), TAIL, hidden=True)
A_TIP_C_TAIL = det((100, 100), C_TAIL)
C_GUESS = det((150, 100), C_TAIL, hidden=True)


def test_a_third_dart_with_some_of_a_scored_darts_tips_is_not_scored_there():
    t = DartTracker()
    seen_dart(t)
    new = play(t, A_COVERED, C_GUESS, times=10)
    new += play(t, A_COVERED, A_TIP_C_TAIL, times=3)
    new += play(t, A_COVERED, C_GUESS, times=30)
    assert [(d["tip"], d["hidden"]) for d in new] == [((150, 100), True)]


@pytest.mark.parametrize("removed", [False, True])
def test_six_of_a_darts_own_tips_with_another_tail_are_not_a_new_dart(removed):
    t = DartTracker()
    seen_dart(t)
    if removed:
        t.remove(1)
        other = det((100, 100), TAIL, hidden=True)
    else:
        other = A_COVERED
    assert play(t, other, A_TIP_C_TAIL, times=60) == []


def test_a_tip_without_tail_at_a_scored_dart_is_not_a_new_dart():
    """The scored dart takes the nearer tail; its own tip is left over."""
    t = DartTracker()
    seen_dart(t)
    assert play(t, A_COVERED, det((101, 100)), times=60) == []


def test_only_tips_and_no_guess_at_a_scored_dart_are_never_scored():
    t = DartTracker()
    seen_dart(t)
    for n in range(40):              # a miss now and then: never six in a row
        assert play(t, A_COVERED, *([] if n % 4 == 3 else [A_TIP_C_TAIL])) == []


def test_a_real_dart_eight_px_from_a_scored_one_is_still_scored():
    t = DartTracker()
    seen_dart(t)
    assert len(play(t, det((100, 100), TAIL), det((108, 100), (140, 40)),
                    times=config.SCORER_CONFIRM_FRAMES)) == 1


@pytest.mark.parametrize("off", [13, 19])
def test_a_flickering_dart_13_to_20_px_off_is_scored(off):
    t = DartTracker()
    seen_dart(t)
    a, b = det((100, 100), TAIL), det((100 + off, 100), (215, 175))
    for i in range(60):
        play(t, a, *([] if i % 6 == 5 else [b]))
    assert t.count == 2 and t.confirmed[2]["tip"] == (100 + off, 100)


def test_two_guesses_beside_each_other_are_one_dart():
    t = DartTracker()
    new = play(t, det((100, 100), TAIL, hidden=True),
               det((114, 100), (300, 300), hidden=True), times=60)
    assert len(new) == 1


def test_seen_tip_beside_a_scored_tip_is_still_a_dart():
    t = DartTracker()
    seen_dart(t)
    new = play(t, det((100, 100), TAIL), det((114, 100), (300, 300)),
               times=config.SCORER_CONFIRM_FRAMES)
    assert len(new) == 1


@pytest.mark.parametrize("first", [0, 1])
def test_ghost_between_two_darts_is_never_a_third(first):
    """Real picture: the tip of one of them is missed in every second one."""
    darts = one_each([WholeDart(a, b, 0.8, (0, 0, 1, 1)) for a, b in (
        ((346, 226), (437, 303)), ((376, 228), (449, 295)),
        ((385, 239), (475, 310)))])
    tips = [(346, 226, 0.9, (0, 0, 1, 1)), (376, 228, 0.9, (0, 0, 1, 1))]
    t = DartTracker()
    for n in range(60):
        found = combine(tips if n % 2 == first else tips[:1], darts)
        t.update([det(f.tip, f.tail, f.hidden) for f in found])
        if n >= 20:                        # both darts are scored by now
            assert t.candidates == []        # nothing left to draw as settling
    assert sorted(d["tip"] for d in t.confirmed.values()) == [(346, 226), (376, 228)]
