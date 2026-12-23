"""Tests for the picture kept of each round (no camera, a hand-turned clock)."""

import numpy as np
import pytest

from dartscorer.roundpicture import RoundPicture

DARTS = [(60, 100), (200, 150), (340, 300), (450, 420)]   # top-left corners


def board(darts=0, size=(570, 600)):
    """A grey board with the first `darts` of DARTS as dark bars."""
    frame = np.full((*size, 3), 128, np.uint8)
    for x, y in DARTS[:darts]:
        frame[y:y + 10, x:x + 40] = 20
    return frame


class Rig:
    def __init__(self, fail=False):
        self.saved, self.printed, self.now = [], [], 0.0

        def save(frame):
            if fail:
                raise OSError("disk full")
            self.saved.append(frame.copy())
            return True

        self.picture = RoundPicture(save, out=self.printed.append, clock=lambda: self.now)

    def hold(self, frame, seen, placed, seconds=2.0):
        """Show the same frame for `seconds`, ten times a second."""
        for _ in range(int(seconds * 10) + 1):
            self.picture.frame(frame, seen, placed)
            self.now += 0.1


def test_a_recorded_dart_is_saved_at_once():
    rig = Rig()
    rig.picture.dart_recorded(board(1), 1)
    assert len(rig.saved) == 1
    assert np.array_equal(rig.saved[0], board(1))


def test_a_missed_dart_is_saved_once_still():
    rig = Rig()
    rig.picture.dart_recorded(board(1), 1)
    rig.hold(board(1), 1, 1)
    assert len(rig.saved) == 1
    rig.hold(board(2), 1, 1, seconds=0.8)
    assert len(rig.saved) == 1
    rig.hold(board(2), 1, 1)
    assert len(rig.saved) == 2 and np.array_equal(rig.saved[1], board(2))
    rig.hold(board(2), 1, 1, seconds=5)
    assert len(rig.saved) == 2


def test_a_change_restarts_the_wait():
    rig = Rig()
    rig.picture.dart_recorded(board(1), 1)
    for _ in range(20):
        rig.hold(board(2), 1, 1, seconds=0.4)
        rig.hold(board(3), 1, 1, seconds=0.4)
    assert len(rig.saved) == 1


def test_noise_is_still_and_not_new():
    rig = Rig()
    rig.picture.dart_recorded(board(1), 1)
    rng = np.random.default_rng(1)
    for _ in range(50):
        noise = rng.integers(-6, 7, board().shape)
        rig.picture.frame((board(1) + noise).astype(np.uint8), 1, 1)
        rig.now += 0.1
    assert len(rig.saved) == 1


def test_a_hand_that_hides_darts_is_not_saved():
    rig = Rig()
    rig.picture.dart_recorded(board(3), 3)
    hand = board(3)
    hand[50:350, 30:300] = 60
    rig.hold(hand, 1, 3)
    assert len(rig.saved) == 1


def test_pulled_darts_are_not_saved():
    rig = Rig()
    rig.picture.dart_recorded(board(3), 3)
    for left in (2, 1, 0):
        rig.hold(board(left), left, 3)
    assert len(rig.saved) == 1


def test_a_removed_dart_does_not_block_the_next_picture():
    rig = Rig()
    rig.picture.dart_recorded(board(3), 3)
    rig.hold(board(4), 2, 2)
    assert len(rig.saved) == 2


def test_no_dart_found_is_never_saved():
    rig = Rig()
    rig.picture.dart_recorded(board(1), 0)
    rig.hold(board(2), 0, 0)
    assert len(rig.saved) == 1


def test_nothing_before_the_first_dart_or_after_the_round():
    rig = Rig()
    rig.hold(board(1), 1, 1)
    assert rig.saved == []
    rig.picture.dart_recorded(board(1), 1)
    rig.picture.round_ended()
    rig.hold(board(2), 2, 2)
    assert len(rig.saved) == 1


def test_a_failing_save_prints_one_line_and_stops():
    rig = Rig(fail=True)
    rig.picture.dart_recorded(board(1), 1)
    rig.picture.frame(board(2), 1, 1)
    rig.picture.round_ended()
    rig.picture.dart_recorded(board(1), 1)
    rig.hold(board(2), 1, 1)
    assert rig.printed == ["round picture: disabled (disk full)"]


def test_a_changed_picture_size_does_not_raise():
    rig = Rig()
    rig.picture.dart_recorded(board(1), 1)
    rig.hold(board(1), 1, 1)
    rig.hold(board(1, size=(400, 640)), 1, 1)
    assert len(rig.saved) == 2 and rig.printed == []
    assert rig.saved[1].shape == (400, 640, 3)


@pytest.mark.parametrize("darts", [1, 2])
def test_the_frame_is_not_kept(darts):
    rig = Rig()
    buffer = board(1)
    rig.picture.dart_recorded(buffer, 1)
    buffer[:] = board(darts)          # the caller reuses its buffer
    rig.hold(buffer, 1, 1)
    assert len(rig.saved) == darts


def test_slow_movement_is_not_still():
    rig = Rig()
    rig.picture.dart_recorded(board(1), 1)

    def moving(step):
        frame = board(1)
        x = 100 + 4 * step            # about one compared point a frame
        frame[300:310, x:x + 40] = 20
        return frame

    for step in range(30):
        rig.picture.frame(moving(step), 1, 1)
        rig.now += 0.1
    assert len(rig.saved) == 1
    rig.hold(moving(29), 1, 1)
    assert len(rig.saved) == 2 and np.array_equal(rig.saved[1], moving(29))


def test_a_dart_missed_by_one_frame_does_not_lower_the_guard():
    rig = Rig()
    rig.picture.dart_recorded(board(3), 1)      # two are scored; one is undetected here
    rig.hold(board(3), 2, 2)
    rig.hold(board(2), 1, 2)                    # one pulled, the board still
    assert len(rig.saved) == 1
