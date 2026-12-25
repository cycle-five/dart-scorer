"""Tests for dartscorer.dartcut, on drawn pictures only."""

import colorsys
import math

import cv2
import numpy as np
import pytest

from dartscorer import config
from dartscorer.dartcut import EmptyBoard, Look, Seen, cut

RED = (0, 0, 255)
GREEN = (0, 255, 0)
BLUE = (255, 0, 0)
WHITE_BLOB = (235, 235, 235)
GREY = (125, 125, 125)
PLAIN = ("#eef4ff", "#8fa3c8")


def board(width=360, height=320):
    picture = np.full((height, width, 3), 60, np.uint8)
    picture[:, width // 2:] = 180
    return picture


def add_dart(picture, tip, tail, colours=(RED, GREEN), shaft=(130, 120, 110)):
    """A thick line from the tip, then a flight of two coloured halves."""
    t, q = np.array(tip, float), np.array(tail, float)
    along = q - t
    side = np.array([-along[1], along[0]]) / np.linalg.norm(along)
    point = lambda v: tuple(int(round(x)) for x in v)
    cv2.line(picture, point(t), point(t + along * 0.75), shaft, 7)
    flight = t + along * 0.84
    cv2.circle(picture, point(flight + side * 8), 9, colours[0], -1)
    cv2.circle(picture, point(flight - side * 8), 9, colours[1], -1)
    cv2.line(picture, point(t + along * 0.75), point(q), shaft, 5)
    return picture


def lean(tip):
    return (tip[0] + 90, tip[1] + 60)


def dart(number, tip, tail=None, hidden=False):
    return Seen(number, tip, tail, hidden)


def hue(colour):
    rgb = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    return colorsys.rgb_to_hls(*rgb)[0] * 360


def near_hue(colour, degrees):
    gap = abs(hue(colour) - degrees) % 360
    return min(gap, 360 - gap) <= 12


def alpha_at(picture, point):
    return int(picture[int(point[1]), int(point[0]), 3])


# -- the empty board ----------------------------------------------------------

class Clock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


def feed(empty, clock, picture, clear=True, seconds=0.0):
    clock.now += seconds
    return empty.frame(picture, clear)


def test_the_empty_board_is_kept_after_a_still_second_and_not_before(clock):
    empty = EmptyBoard(clock)
    picture = board()
    assert feed(empty, clock, picture) is False
    almost = config.EMPTY_BOARD_STILL_SECONDS - 0.1
    assert feed(empty, clock, picture, seconds=almost) is False
    assert empty.picture is None
    assert feed(empty, clock, picture, seconds=0.11) is True
    assert np.array_equal(empty.picture, picture)


def test_the_kept_picture_is_its_own_copy(clock):
    empty = EmptyBoard(clock)
    picture = board()
    feed(empty, clock, picture)
    feed(empty, clock, picture, seconds=1.5)
    picture[:] = 0
    assert np.array_equal(empty.picture, board())


def test_nothing_is_kept_while_something_moves(clock):
    empty = EmptyBoard(clock)
    for step in range(8):
        moving = board()
        cv2.circle(moving, (40 + 30 * step, 100), 25, (30, 90, 140), -1)
        assert feed(empty, clock, moving, seconds=0.5) is False
    assert empty.picture is None


def test_stillness_is_measured_from_where_it_began(clock):
    # Creeping a little each frame: no two neighbours differ, the start does.
    empty = EmptyBoard(clock)
    # One column of 40 pixels is about 16 compared points, fewer than make a change.
    for step in range(12):
        creeping = board()
        cv2.rectangle(creeping, (20, 40), (60 + step, 79), (10, 200, 10), -1)
        assert feed(empty, clock, creeping, seconds=0.3) is False


def test_a_dart_reported_ends_the_stillness(clock):
    empty = EmptyBoard(clock)
    picture = board()
    feed(empty, clock, picture)
    feed(empty, clock, picture, clear=False, seconds=0.5)
    assert feed(empty, clock, picture, seconds=0.6) is False
    assert empty.picture is None


def test_replaced_only_once_in_a_clear_spell(clock):
    empty = EmptyBoard(clock)
    feed(empty, clock, board())
    assert feed(empty, clock, board(), seconds=1.5) is True
    other = board()
    other[:] = 90
    assert feed(empty, clock, other, seconds=0.1) is False
    assert feed(empty, clock, other, seconds=2.0) is False
    assert np.array_equal(empty.picture, board())


def test_a_new_one_after_darts(clock):
    empty = EmptyBoard(clock)
    feed(empty, clock, board())
    feed(empty, clock, board(), seconds=1.5)
    feed(empty, clock, board(), clear=False, seconds=1.0)
    other = board()
    other[:] = 90
    assert feed(empty, clock, other, seconds=0.1) is False
    assert feed(empty, clock, other, seconds=1.5) is True
    assert np.array_equal(empty.picture, other)


def test_another_size_drops_the_picture_and_starts_over(clock):
    empty = EmptyBoard(clock)
    feed(empty, clock, board())
    feed(empty, clock, board(), seconds=1.5)
    small = board(300, 260)
    assert feed(empty, clock, small, seconds=0.1) is False
    assert empty.picture is None
    assert feed(empty, clock, small, seconds=1.5) is True
    assert empty.picture.shape == small.shape


def test_another_size_while_not_clear_drops_the_picture(clock):
    empty = EmptyBoard(clock)
    feed(empty, clock, board())
    feed(empty, clock, board(), seconds=1.5)
    assert feed(empty, clock, board(300, 260), clear=False) is False
    assert empty.picture is None


# -- the cut ------------------------------------------------------------------

TIP, TAIL = (60.0, 60.0), (150.0, 130.0)


def test_the_dart_is_cut_out_and_nothing_far_from_it():
    empty = board()
    frame = add_dart(board(), TIP, TAIL)
    cv2.circle(frame, (300, 270), 20, RED, -1)   # a change nowhere near a dart
    out, looks = cut(frame, empty, [dart(7, TIP, TAIL)], lean)
    assert out.shape == (320, 360, 4) and out.dtype == np.uint8
    t, q = np.array(TIP), np.array(TAIL)
    for along in (0.05, 0.4, 0.84):
        assert alpha_at(out, t + (q - t) * along) == 255
    assert alpha_at(out, (300, 270)) == 0
    assert alpha_at(out, (40, 260)) == 0
    opaque = out[:, :, 3] == 255
    assert np.array_equal(out[:, :, :3][opaque], frame[opaque])
    assert not out[out[:, :, 3] == 0].any()      # zero outside, not only clear
    assert set(looks) == {7}


def test_the_edge_is_soft():
    out, _ = cut(add_dart(board(), TIP, TAIL), board(), [dart(1, TIP, TAIL)], lean)
    alpha = out[:, :, 3]
    assert ((alpha > 0) & (alpha < 255)).any()


def test_small_holes_are_closed():
    frame = add_dart(board(), TIP, TAIL)
    flight = (135, 118)
    before = frame[flight[1], flight[0]].copy()
    frame[flight[1] - 2:flight[1] + 2, flight[0] - 2:flight[0] + 2] = board()[flight[1], flight[0]]
    assert not np.array_equal(before, frame[flight[1], flight[0]])
    out, _ = cut(frame, board(), [dart(1, TIP, TAIL)], lean)
    assert alpha_at(out, flight) == 255


def test_a_change_beside_the_shaft_is_left_out():
    frame = add_dart(board(), TIP, TAIL)
    mid = np.array(TIP) + (np.array(TAIL) - np.array(TIP)) * 0.3
    side = np.array([-70.0, 90.0]) / math.hypot(70, 90)
    far = tuple(int(v) for v in mid + side * (config.CUT_NEAR_SHAFT_PX + 14))
    cv2.circle(frame, far, 6, RED, -1)
    out, _ = cut(frame, board(), [dart(1, TIP, TAIL)], lean)
    assert alpha_at(out, far) == 0


def test_a_brightness_shift_of_the_whole_picture_is_nothing():
    empty = board()
    frame = add_dart(board(), TIP, TAIL)
    bare = board()
    shifted = cv2.add(frame, (15, 15, 15, 0))
    shifted_bare = cv2.add(bare, (25, 25, 25, 0))   # more than CUT_LEVEL
    out, _ = cut(shifted, empty, [dart(1, TIP, TAIL)], lean)
    plain, _ = cut(frame, empty, [dart(1, TIP, TAIL)], lean)
    assert np.count_nonzero(out[:, :, 3]) <= np.count_nonzero(plain[:, :, 3]) * 1.02
    out, _ = cut(shifted_bare, empty, [dart(1, TIP, TAIL)], lean)
    assert not out.any()


def test_a_difference_below_the_level_is_nothing():
    frame = board()
    cv2.line(frame, (60, 60), (150, 130), (60 + config.CUT_LEVEL - 4,) * 3, 9)
    out, _ = cut(frame, board(), [dart(1, TIP, TAIL)], lean)
    assert not out.any()


def test_no_darts_give_an_all_clear_picture():
    out, looks = cut(add_dart(board(), TIP, TAIL), board(), [], lean)
    assert out.shape == (320, 360, 4) and not out.any() and looks == {}


def test_pictures_of_different_size_raise():
    with pytest.raises(ValueError):
        cut(board(), board(300, 260), [], lean)


# -- the tail -----------------------------------------------------------------

def test_the_given_tail_is_used():
    frame = add_dart(board(), TIP, TAIL)
    _, looks = cut(frame, board(), [dart(1, TIP, (140.0, 135.0))], lean)
    assert looks[1].tail == (140.0, 135.0)
    assert isinstance(looks[1], Look)


def test_the_tail_is_found_from_the_changed_patch():
    frame = add_dart(board(), TIP, (80.0, 170.0))   # not the usual lean
    _, looks = cut(frame, board(), [dart(1, TIP)], lean)
    assert math.dist(looks[1].tail, (80.0, 170.0)) < 14


def test_a_patch_a_few_pixels_from_the_tip_still_counts():
    frame = add_dart(board(), (64.0, 64.0), TAIL)
    _, looks = cut(frame, board(), [dart(1, TIP)], lean)
    assert math.dist(looks[1].tail, TAIL) < 14


def test_a_patch_beyond_the_touching_distance_does_not_count():
    # 14 px from the tip along the dart: near, but not touching it.
    frame = add_dart(board(), (71.0, 69.0), TAIL, shaft=(130, 120, 110))
    _, looks = cut(frame, board(), [dart(1, (59.0, 59.0))], lean)
    assert looks[1].tail == lean((59.0, 59.0))


def test_a_break_in_the_shaft_is_bridged():
    frame = add_dart(board(), TIP, TAIL)
    bare = board()
    t, q = np.array(TIP), np.array(TAIL)
    gap = np.zeros(frame.shape[:2], np.uint8)
    mid = t + (q - t) * 0.45
    side = np.array([-90.0, 70.0]) / math.hypot(90, 70)
    cv2.line(gap, tuple(int(v) for v in mid + side * 20),
             tuple(int(v) for v in mid - side * 20), 255, 9)
    frame[gap > 0] = bare[gap > 0]
    _, looks = cut(frame, bare, [dart(1, TIP)], lean)
    assert math.dist(looks[1].tail, TAIL) < 14


def test_the_tail_is_the_middle_of_the_far_end_not_a_corner():
    frame = board()
    cv2.line(frame, (60, 60), (150, 130), (130, 120, 110), 7)
    side = np.array([-70, 90]) / math.hypot(70, 90)
    cv2.line(frame, tuple(int(v) for v in np.array(TAIL) + side * 16),
             tuple(int(v) for v in np.array(TAIL) - side * 16), (0, 0, 255), 5)
    _, looks = cut(frame, board(), [dart(1, TIP)], lean)
    assert math.dist(looks[1].tail, TAIL) < 9


def test_the_usual_lean_when_nothing_touches_the_tip():
    frame = add_dart(board(), (90.0, 90.0), (170.0, 160.0))
    _, looks = cut(frame, board(), [dart(1, (40.0, 40.0))], lean)
    assert looks[1].tail == lean((40.0, 40.0))


@pytest.mark.parametrize("tail", [(84.0, 72.0), (260.0, 220.0)])   # about 27 px, 256 px
def test_the_usual_lean_when_the_patch_is_too_short_or_too_long(tail):
    frame = board()
    cv2.line(frame, (60, 60), (int(tail[0]), int(tail[1])), (130, 120, 110), 6)
    _, looks = cut(frame, board(), [dart(1, TIP)], lean)
    assert looks[1].tail == lean(TIP)


def test_a_found_tail_past_another_darts_tip_is_not_used():
    # The patch from the first tip runs on into the second dart.
    frame = add_dart(board(), TIP, TAIL)
    other_tip = (105.0, 95.0)
    _, alone = cut(frame, board(), [dart(1, TIP)], lean)
    assert math.dist(alone[1].tail, TAIL) < 14
    _, looks = cut(frame, board(), [dart(1, TIP), dart(2, other_tip)], lean)
    assert looks[1].tail == lean(TIP)


def test_another_tip_well_off_the_line_does_not_matter():
    frame = add_dart(board(), TIP, TAIL)
    _, looks = cut(frame, board(), [dart(1, TIP), dart(2, (60.0, 200.0))], lean)
    assert math.dist(looks[1].tail, TAIL) < 14


# -- the colours --------------------------------------------------------------

def test_the_two_strongest_colours_of_the_flight():
    frame = add_dart(board(), TIP, TAIL, colours=(RED, GREEN))
    _, looks = cut(frame, board(), [dart(1, TIP, TAIL)], lean)
    first, second = looks[1].colours
    assert {round(hue(first) / 120) % 3, round(hue(second) / 120) % 3} == {0, 1}
    for colour in (first, second):
        rgb = [int(colour[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        _, light, saturation = colorsys.rgb_to_hls(*rgb)
        assert abs(light - 0.62) < 0.01 and saturation > 0.99


def test_the_stronger_colour_comes_first():
    frame = add_dart(board(), TIP, TAIL, colours=(BLUE, (30, 60, 110)))
    _, looks = cut(frame, board(), [dart(1, TIP, TAIL)], lean)
    assert near_hue(looks[1].colours[0], 240)


def test_one_colour_and_the_second_is_white():
    frame = add_dart(board(), TIP, TAIL, colours=(BLUE, BLUE))
    _, looks = cut(frame, board(), [dart(1, TIP, TAIL)], lean)
    assert near_hue(looks[1].colours[0], 240)
    assert looks[1].colours[1] == "#eef4ff"


def test_two_hues_closer_than_36_degrees_are_one():
    near = (0, 128, 255)                          # orange, 30 degrees from red
    frame = add_dart(board(), TIP, TAIL, colours=(RED, near))
    _, looks = cut(frame, board(), [dart(1, TIP, TAIL)], lean)
    assert looks[1].colours[1] == "#eef4ff"


def test_no_colour_gives_white_and_grey():
    frame = add_dart(board(), TIP, TAIL, colours=(WHITE_BLOB, GREY), shaft=(20, 20, 20))
    _, looks = cut(frame, board(), [dart(1, TIP, TAIL)], lean)
    assert looks[1].colours == PLAIN


def test_a_speck_of_colour_is_not_a_flight_colour():
    frame = add_dart(board(), TIP, TAIL, colours=(WHITE_BLOB, WHITE_BLOB))
    flight = np.array(TIP) + (np.array(TAIL) - np.array(TIP)) * config.CUT_FLIGHT_AT
    x, y = int(flight[0]), int(flight[1])
    frame[y - 2:y + 2, x - 2:x + 2] = RED
    _, looks = cut(frame, board(), [dart(1, TIP, TAIL)], lean)
    assert looks[1].colours == PLAIN


def test_board_under_no_change_gives_no_colour():
    # A red and green board is not the flight's colour.
    empty = board()
    empty[:] = (0, 0, 200)
    frame = add_dart(empty.copy(), TIP, TAIL, colours=(BLUE, BLUE), shaft=(20, 20, 20))
    _, looks = cut(frame, empty, [dart(1, TIP, TAIL)], lean)
    assert near_hue(looks[1].colours[0], 240)
    assert looks[1].colours[1] == "#eef4ff"


def test_two_darts_in_line_keep_their_own_colours():
    first = ((60.0, 60.0), (150.0, 130.0))
    second = ((42.0, 84.0), (132.0, 154.0))        # beside it, the flights overlap
    frame = add_dart(board(), *second, colours=(BLUE, BLUE))
    add_dart(frame, *first, colours=(RED, RED))
    _, looks = cut(frame, board(), [dart(1, *first), dart(2, *second)], lean)
    assert near_hue(looks[1].colours[0], 0)
    assert looks[1].colours[1] == "#eef4ff"
    assert near_hue(looks[2].colours[0], 240)
    assert looks[2].colours[1] == "#eef4ff"


def test_a_pixel_nearer_another_flight_counts_for_that_dart_only():
    # The blue flight lies within reach of the red dart's flight point.
    first = ((60.0, 60.0), (150.0, 130.0))
    second = ((49.0, 74.0), (139.0, 144.0))        # 18 px beside it
    frame = board()
    for (tip, tail), colour in ((first, RED), (second, BLUE)):
        flight = np.array(tip) + (np.array(tail) - np.array(tip)) * config.CUT_FLIGHT_AT
        cv2.circle(frame, (int(round(flight[0])), int(round(flight[1]))), 8, colour, -1)
    _, looks = cut(frame, board(), [dart(1, *first), dart(2, *second)], lean)
    assert looks[1].colours[1] == "#eef4ff" and looks[2].colours[1] == "#eef4ff"
    assert near_hue(looks[1].colours[0], 0) and near_hue(looks[2].colours[0], 240)


def test_two_darts_are_both_in_the_picture():
    other = ((250.0, 60.0), (330.0, 140.0))
    frame = add_dart(add_dart(board(), TIP, TAIL), *other)
    out, looks = cut(frame, board(), [dart(1, TIP, TAIL), dart(2, *other)], lean)
    assert alpha_at(out, (135, 118)) == 255 and alpha_at(out, (317, 127)) == 255
    assert set(looks) == {1, 2}
