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


def lit(level):
    picture = board()
    picture[:] = level
    return picture


def taken(clock, picture):
    empty = EmptyBoard(clock)
    feed(empty, clock, picture)
    assert feed(empty, clock, picture, seconds=1.5) is True
    return empty


def test_not_replaced_again_while_nothing_changes(clock):
    empty = taken(clock, board())
    for _ in range(6):
        assert feed(empty, clock, board(), seconds=0.7) is False


def test_replaced_again_when_the_board_looks_different_and_is_still(clock):
    empty = taken(clock, board())
    assert feed(empty, clock, lit(90), seconds=5.0) is False    # only just changed
    assert feed(empty, clock, lit(90), seconds=0.9) is False
    assert feed(empty, clock, lit(90), seconds=0.2) is True
    assert np.array_equal(empty.picture, lit(90))
    assert feed(empty, clock, lit(90), seconds=3.0) is False


def test_a_change_that_does_not_stay_replaces_nothing(clock):
    empty = taken(clock, board())
    feed(empty, clock, lit(90), seconds=0.1)
    assert feed(empty, clock, board(), seconds=0.5) is False
    assert feed(empty, clock, board(), seconds=2.0) is False
    assert np.array_equal(empty.picture, board())


def stays(clock, empty, picture):
    """The picture, held long past a second; True when it was taken."""
    return any([feed(empty, clock, picture, seconds=0.6) for _ in range(5)])


def test_a_dart_no_model_sees_does_not_renew_the_empty_board(clock):
    empty = taken(clock, board())
    assert not stays(clock, empty, add_dart(board(), (60.0, 60.0), (150.0, 130.0)))
    assert np.array_equal(empty.picture, board())


def test_a_hand_over_a_fifth_of_the_picture_does_not_renew_it(clock):
    empty = taken(clock, board())
    held = board()
    held[:, :72] = (90, 120, 200)                 # 72 of 360 columns
    assert not stays(clock, empty, held)


@pytest.mark.parametrize("columns", [108, 360])   # three tenths of the picture, all of it
def test_a_lamp_renews_it(clock, columns):
    empty = taken(clock, board())
    lamp = board()
    lamp[:, :columns] += 40
    assert stays(clock, empty, lamp)
    assert np.array_equal(empty.picture, lamp)
    assert not stays(clock, empty, lamp)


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
    flight = (125, 127)                    # well off the dart's own line
    before = frame[flight[1], flight[0]].copy()
    frame[flight[1] - 2:flight[1] + 2, flight[0] - 2:flight[0] + 2] = board()[flight[1], flight[0]]
    assert not np.array_equal(before, frame[flight[1], flight[0]])
    out, _ = cut(frame, board(), [dart(1, TIP, TAIL)], lean)
    assert alpha_at(out, flight) == 255


def beside(tip, tail, along, off):
    """A point `along` the way from tip to tail and `off` pixels to the lower left."""
    t, q = np.array(tip, float), np.array(tail, float)
    d = q - t
    side = np.array([-d[1], d[0]]) / np.linalg.norm(d)
    return tuple(int(v) for v in t + d * along + side * off)


def test_a_patch_that_belongs_to_no_dart_is_not_shown():
    frame = add_dart(board(), TIP, TAIL)
    far = beside(TIP, TAIL, 0.3, 34)       # a 24 px gap: more than is bridged
    cv2.circle(frame, far, 6, RED, -1)
    out, _ = cut(frame, board(), [dart(1, TIP, TAIL)], lean)
    assert alpha_at(out, far) == 0


def test_the_whole_patch_is_shown_however_far_from_the_line():
    frame = add_dart(board(), TIP, TAIL)
    end = beside(TIP, TAIL, 0.3, 60)
    cv2.line(frame, beside(TIP, TAIL, 0.3, 0), end, RED, 5)
    out, _ = cut(frame, board(), [dart(1, TIP, TAIL)], lean)
    assert alpha_at(out, beside(TIP, TAIL, 0.3, 55)) == 255


def test_a_flight_is_not_cut_off_when_the_direction_is_only_guessed():
    steep = (70.0, 170.0)                   # 51 degrees off the usual lean
    frame = add_dart(board(), TIP, steep)
    out, looks = cut(frame, board(), [dart(1, TIP)], lean)
    assert looks[1].tail == lean(TIP)
    t, q = np.array(TIP), np.array(steep)
    assert alpha_at(out, beside(TIP, steep, 0.84, 12)) == 255
    assert alpha_at(out, t + (q - t) * 0.98) == 255


def test_thin_lines_from_a_shifted_board_are_not_part_of_the_patch():
    # A pixel of camera movement leaves the wires as lines that run into the dart.
    frame = add_dart(board(), TIP, TAIL)
    start, end = beside(TIP, TAIL, 0.4, 0), beside(TIP, TAIL, 0.4, 80)
    cv2.line(frame, start, end, (230, 230, 230), 1)
    out, _ = cut(frame, board(), [dart(1, TIP, TAIL)], lean)
    assert alpha_at(out, beside(TIP, TAIL, 0.4, 40)) == 0
    assert alpha_at(out, beside(TIP, TAIL, 0.4, 0)) == 255


def test_a_break_in_the_patch_is_shown_past():
    frame = add_dart(board(), TIP, TAIL)
    gap = np.zeros(frame.shape[:2], np.uint8)
    cv2.line(gap, beside(TIP, TAIL, 0.45, 20), beside(TIP, TAIL, 0.45, -20), 255, 9)
    frame[gap > 0] = board()[gap > 0]
    out, _ = cut(frame, board(), [dart(1, TIP)], lean)
    assert alpha_at(out, beside(TIP, TAIL, 0.84, 8)) == 255
    assert alpha_at(out, beside(TIP, TAIL, 0.45, 0)) == 0      # the break itself stays clear


def test_the_patch_ends_at_the_reach_from_the_tip():
    frame = board()
    far = (60.0 + 0.8 * 250, 60.0 + 0.6 * 250)
    cv2.line(frame, (60, 60), (int(far[0]), int(far[1])), (130, 120, 110), 7)
    out, _ = cut(frame, board(), [dart(1, TIP)], lean)
    reach = config.CUT_REACH_PX
    assert alpha_at(out, (60 + 0.8 * (reach - 4), 60 + 0.6 * (reach - 4))) == 255
    assert alpha_at(out, (60 + 0.8 * (reach + 5), 60 + 0.6 * (reach + 5))) == 0


def test_a_given_tail_shows_a_patch_on_its_line_that_misses_the_tip():
    frame = board()
    middle = beside(TIP, TAIL, 0.7, 0)
    cv2.circle(frame, middle, 9, RED, -1)
    out, _ = cut(frame, board(), [dart(1, TIP, TAIL)], lean)
    assert alpha_at(out, middle) == 255
    out, _ = cut(frame, board(), [dart(1, TIP)], lean)
    assert not out.any()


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


# -- the thin shaft --------------------------------------------------------------

def dim():
    return np.full((320, 360, 3), 60, np.uint8)


def thin_dart(picture, tip, tail, shaft=(86, 86, 86), barrel=(130, 120, 110)):
    """A thick barrel, a shaft three pixels wide, and the flight."""
    point = lambda along, off=0: beside(tip, tail, along, off)
    if barrel is not None:
        cv2.line(picture, point(0), point(0.4), barrel, 9)
    cv2.line(picture, point(0.4), point(0.75), shaft, 3)
    for side, colour in ((8, RED), (-8, GREEN)):
        cv2.circle(picture, point(0.84, side), 9, colour, -1)
    return picture


def shaft_is_shown(out, tip, tail, shares=(0.48, 0.56, 0.64)):
    return all(alpha_at(out, beside(tip, tail, share, 0)) > 128 for share in shares)


@pytest.mark.parametrize("tail", [TAIL, (105.0, 160.0), (80.0, 170.0), (175.0, 80.0)])
def test_a_thin_shaft_is_kept_whatever_the_darts_direction(tail):
    out, _ = cut(thin_dart(dim(), TIP, tail), dim(), [dart(1, TIP)], lean)
    assert shaft_is_shown(out, TIP, tail)


def test_a_thin_shaft_is_kept_when_the_given_tail_is_off():
    frame = thin_dart(dim(), TIP, TAIL)
    out, _ = cut(frame, dim(), [dart(1, TIP, (100.0, 165.0))], lean)
    assert shaft_is_shown(out, TIP, TAIL)


def test_a_given_tail_keeps_the_shaft_of_a_dart_whose_barrel_hardly_shows():
    frame = thin_dart(dim(), TIP, TAIL, barrel=None)
    cv2.line(frame, beside(TIP, TAIL, 0, 0), beside(TIP, TAIL, 0.4, 0), (86, 86, 86), 3)
    out, _ = cut(frame, dim(), [dart(1, TIP, TAIL)], lean)
    assert shaft_is_shown(out, TIP, TAIL, (0.2, 0.5, 0.64))


@pytest.mark.parametrize("more,shown", [(14, True), (6, False)])
def test_a_shaft_that_hardly_differs_is_kept_down_to_its_own_level(more, shown):
    frame = thin_dart(dim(), TIP, TAIL, shaft=(60 + more,) * 3)
    assert config.CUT_SHAFT_LEVEL < 14 < config.CUT_LEVEL
    out, _ = cut(frame, dim(), [dart(1, TIP, TAIL)], lean)
    assert shaft_is_shown(out, TIP, TAIL) is shown


def test_a_ring_wire_across_the_shaft_stays_away():
    frame = thin_dart(dim(), TIP, TAIL)
    cv2.line(frame, beside(TIP, TAIL, 0.55, -90), beside(TIP, TAIL, 0.55, 90), (235, 235, 235), 1)
    out, _ = cut(frame, dim(), [dart(1, TIP)], lean)
    for off in (-70, -40, -14, 14, 40, 70):
        assert alpha_at(out, beside(TIP, TAIL, 0.55, off)) == 0


def test_a_thin_line_past_the_end_of_the_dart_stays_away():
    frame = thin_dart(dim(), TIP, TAIL)
    cv2.line(frame, beside(TIP, TAIL, 0.9, 0), beside(TIP, TAIL, 1.7, 0), (140, 140, 140), 1)
    out, _ = cut(frame, dim(), [dart(1, TIP, TAIL)], lean)
    assert alpha_at(out, beside(TIP, TAIL, 1.3, 0)) == 0
    assert alpha_at(out, beside(TIP, TAIL, 1.6, 0)) == 0


def test_a_shaft_is_not_looked_for_beyond_a_darts_length():
    # A hairline on to another thick thing, farther than a dart is long.
    frame = thin_dart(dim(), TIP, TAIL)
    far = (60.0 + 0.79 * 230, 60.0 + 0.61 * 230)
    cv2.line(frame, (150, 130), (int(far[0]), int(far[1])), (140, 140, 140), 1)
    cv2.circle(frame, (int(far[0]), int(far[1])), 10, RED, -1)
    out, _ = cut(frame, dim(), [dart(1, TIP, TAIL)], lean)
    assert alpha_at(out, (60 + 0.79 * 135, 60 + 0.61 * 135)) == 0


def test_a_faint_shaft_that_breaks_up_is_one_piece():
    frame = thin_dart(dim(), TIP, TAIL, shaft=(60,) * 3)
    for step in range(4):                     # dashes with five pixels between
        start = 0.42 + step * 0.08
        cv2.line(frame, beside(TIP, TAIL, start, 0), beside(TIP, TAIL, start + 0.035, 0), (80,) * 3, 3)
    out, _ = cut(frame, dim(), [dart(1, TIP, TAIL)], lean)
    assert all(alpha_at(out, beside(TIP, TAIL, share / 100, 0)) > 128 for share in range(45, 71))


# -- the light of the whole picture --------------------------------------------

def shaded_board():
    """Four greys, the brightest of which a gain of 1.3 pushes past white."""
    picture = np.full((320, 360, 3), 20, np.uint8)
    picture[:, 90:] = 70
    picture[:, 180:] = 190
    picture[160:, 270:] = 230
    picture[:160, 270:] = 120
    return picture


def relit(picture, gain, offset, seed):
    noise = np.random.default_rng(seed).normal(0, 2.0, picture.shape)
    return np.clip(np.rint(picture * np.array(gain) + offset + noise), 0, 255).astype(np.uint8)


def drawn(frame, empty):
    """Where something was drawn on the empty board, a little generously."""
    changed = (cv2.absdiff(frame, empty).max(axis=2) > 0).astype(np.uint8)
    return cv2.dilate(changed, np.ones((7, 7), np.uint8)) > 0


def assert_only_the_darts(frame, empty, seen_in):
    """The cut of `seen_in` (frame in some light) shows the dart and nothing else."""
    out, _ = cut(seen_in, empty, [dart(1, TIP, TAIL)], lean)
    alpha = out[:, :, 3]
    assert not alpha[~drawn(frame, empty)].any()
    solid = cv2.erode((cv2.absdiff(frame, empty).max(axis=2) > 40).astype(np.uint8),
                      np.ones((5, 5), np.uint8)) > 0
    assert solid.sum() > 200 and (alpha[solid] > 128).mean() > 0.98


@pytest.mark.parametrize("gain,offset", [
    (1.0, 0), (0.8, 0), (1.2, 0), (1.3, 0), (1.3, -20), (0.8, 25),
    ((1.25, 1.1, 0.85), (4, -6, 10))])
def test_another_light_changes_nothing_outside_the_darts(gain, offset):
    frame = add_dart(shaded_board(), TIP, TAIL)
    assert_only_the_darts(frame, shaded_board(), relit(frame, gain, offset, 1))


@pytest.mark.parametrize("width", [180, 195, 200, 205, 220])
@pytest.mark.parametrize("shaft", [(60, 90, 100), (130, 120, 110)])
def test_shades_that_share_the_picture_unevenly_do_not_fool_the_fit(width, shaft):
    # A dart moves a percentile from one shade to the next when they meet there.
    empty = shaded_board()
    empty[:, width:] = 200
    frame = add_dart(empty.copy(), TIP, TAIL, shaft=shaft)
    assert_only_the_darts(frame, empty, frame)


def test_a_much_brighter_picture_of_a_two_tone_board():
    # An offset alone would fit one shade and not the other.
    empty = np.full((320, 360, 3), 40, np.uint8)
    empty[:, 180:] = 150
    frame = add_dart(empty.copy(), TIP, TAIL, shaft=(200, 100, 60))
    assert_only_the_darts(frame, empty, relit(frame, 1.5, 0, 1))


def test_a_hand_in_the_picture_does_not_bend_the_light():
    frame = add_dart(shaded_board(), TIP, TAIL)
    held = frame.copy()
    held[190:, :170] = 150                    # over the darkest of the board
    assert_only_the_darts(frame, shaded_board(), relit(held, 1.2, 0, 2))


def test_clipped_white_says_nothing_about_the_light():
    # Well over a quarter of the picture is pushed to 255.
    empty = shaded_board()
    empty[:, 200:] = 200
    frame = add_dart(empty.copy(), TIP, TAIL, shaft=(60, 90, 100))
    assert_only_the_darts(frame, empty, relit(frame, 1.6, 0, 3))


def test_a_flat_picture_has_no_gain_to_find():
    empty = np.full((320, 360, 3), 90, np.uint8)
    frame = add_dart(np.full((320, 360, 3), 120, np.uint8), TIP, TAIL)
    out, _ = cut(frame, empty, [dart(1, TIP, TAIL)], lean)
    assert alpha_at(out, (135, 118)) == 255
    assert alpha_at(out, (30, 90)) == 0 and alpha_at(out, (60, 90)) == 0


# -- the tail -----------------------------------------------------------------

def test_the_given_tail_is_used():
    frame = add_dart(board(), TIP, TAIL)
    _, looks = cut(frame, board(), [dart(1, TIP, (140.0, 135.0))], lean)
    assert looks[1].tail == (140.0, 135.0)
    assert isinstance(looks[1], Look)


def test_the_tail_is_found_from_the_changed_patch():
    frame = add_dart(board(), TIP, (105.0, 160.0))   # 32 degrees off the usual lean
    _, looks = cut(frame, board(), [dart(1, TIP)], lean)
    assert math.dist(looks[1].tail, (105.0, 160.0)) < 14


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


def test_the_usual_lean_when_the_patch_is_too_short():
    frame = board()
    cv2.line(frame, (60, 60), (84, 72), (130, 120, 110), 6)    # about 27 px
    _, looks = cut(frame, board(), [dart(1, TIP)], lean)
    assert looks[1].tail == lean(TIP)


def test_the_far_end_is_looked_for_only_within_the_tails_reach():
    frame = board()
    cv2.line(frame, (60, 60), (260, 210), (130, 120, 110), 6)  # 250 px
    _, looks = cut(frame, board(), [dart(1, TIP)], lean)
    reach = config.CUT_TAIL_REACH_PX
    assert reach * 0.85 <= math.dist(TIP, looks[1].tail) <= reach


def test_a_change_off_the_usual_lean_does_not_pull_the_tail():
    frame = add_dart(board(), TIP, TAIL)
    cv2.line(frame, (60, 60), (50, 190), (130, 120, 110), 7)   # joined, and farther out
    _, looks = cut(frame, board(), [dart(1, TIP)], lean)
    assert math.dist(looks[1].tail, TAIL) < 14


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


STEEPER = (105.0, 160.0)       # a tail that is not the usual lean


@pytest.mark.parametrize("along,off", [(0.0, 8), (-0.1, 0), (0.1, 6)])
def test_a_tip_beside_or_behind_this_one_does_not_matter(along, off):
    frame = add_dart(board(), TIP, STEEPER)
    other = beside(TIP, STEEPER, along, off)
    _, looks = cut(frame, board(), [dart(1, TIP), dart(2, other)], lean)
    assert math.dist(looks[1].tail, STEEPER) < 14


def test_a_tip_a_little_way_along_the_line_counts():
    frame = add_dart(board(), TIP, STEEPER)
    other = beside(TIP, STEEPER, 0.25, 6)
    _, looks = cut(frame, board(), [dart(1, TIP), dart(2, other)], lean)
    assert looks[1].tail == lean(TIP)


# -- what comes out, and the edge of the picture -------------------------------

def plain_floats(pair):
    return type(pair) is tuple and len(pair) == 2 and all(type(v) is float for v in pair)


def test_the_tail_is_a_pair_of_python_floats_whatever_goes_in():
    def numpy_lean(tip):
        return np.array([tip[0] + 90, tip[1] + 60], np.float32)

    frame = add_dart(board(), TIP, TAIL)
    given = (np.float32(150), np.int64(130))
    _, looks = cut(frame, board(), [dart(1, TIP, given), dart(2, (250.0, 40.0)),
                                    dart(3, (np.float32(60), np.float32(60)))], numpy_lean)
    for look in looks.values():
        assert plain_floats(look.tail)


def test_a_dart_with_its_tip_at_the_edge_is_still_cut_out():
    frame = add_dart(board(), (3.0, 3.0), (93.0, 63.0))
    out, looks = cut(frame, board(), [dart(1, (3.0, 3.0))], lean)
    assert alpha_at(out, (48, 33)) == 255
    assert math.dist(looks[1].tail, (93.0, 63.0)) < 14


@pytest.mark.parametrize("tip", [(0.0, 0.0), (359.0, 319.0), (-30.0, 50.0), (400.0, 350.0)])
@pytest.mark.parametrize("tail", [None, (0.0, 319.0), (-50.0, -50.0), (500.0, 100.0)])
def test_a_tip_or_tail_on_the_edge_or_outside_the_picture(tip, tail):
    frame = add_dart(board(), TIP, TAIL)
    out, looks = cut(frame, board(), [dart(1, tip, tail)], lean)
    assert out.shape == (320, 360, 4)
    assert plain_floats(looks[1].tail) and len(looks[1].colours) == 2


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
