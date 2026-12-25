"""Tests for joining the tip model's and the whole-dart model's answers."""

import math
from types import SimpleNamespace

import pytest

from dartscorer.wholedarts import (
    Found, WholeDart, combine, is_whole_dart_model, one_each, read,
)


def dart(tip, tail=None, conf=0.8):
    tail = tail or (tip[0], tip[1] - 100.0)
    return WholeDart(tip, tail, conf, (tip[0] - 10, tail[1], tip[0] + 10, tip[1]))


def tip(x, y, conf=0.9):
    return (x, y, conf, (x - 5, y - 5, x + 5, y + 5))


class _Tensor:
    def __init__(self, data):
        self.data = data

    def tolist(self):
        return self.data


class _Box:
    def __init__(self, xyxy, conf):
        self.xyxy = [_Tensor(list(xyxy))]
        self.conf = [conf]


def result(boxes, points):
    keypoints = None if points is None else SimpleNamespace(xy=_Tensor(points))
    return SimpleNamespace(boxes=boxes, keypoints=keypoints)


# --- read -------------------------------------------------------------------

def test_read_takes_tip_then_tail():
    got = read(result(
        [_Box((1, 2, 3, 4), 0.9), _Box((5, 6, 7, 8), 0.5)],
        [[[10.0, 20.0], [30.0, 40.0]], [[50.0, 60.0], [70.0, 80.0]]]))
    assert got == [
        WholeDart((10.0, 20.0), (30.0, 40.0), 0.9, (1, 2, 3, 4)),
        WholeDart((50.0, 60.0), (70.0, 80.0), 0.5, (5, 6, 7, 8)),
    ]


def test_read_no_boxes():
    assert read(result([], [])) == []
    assert read(result(None, None)) == []


def test_read_without_keypoints():
    assert read(result([_Box((1, 2, 3, 4), 0.9)], None)) == []


def test_read_leaves_out_an_empty_keypoint_row():
    got = read(result(
        [_Box((1, 2, 3, 4), 0.9), _Box((5, 6, 7, 8), 0.5)],
        [[], [[50.0, 60.0], [70.0, 80.0]]]))
    assert got == [WholeDart((50.0, 60.0), (70.0, 80.0), 0.5, (5, 6, 7, 8))]


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
@pytest.mark.parametrize("part", ["tip", "tail", "conf", "box"])
def test_read_leaves_out_a_number_that_is_not_finite(part, bad):
    tip_, tail, conf, box = [10.0, 20.0], [30.0, 40.0], 0.9, [1, 2, 3, 4]
    if part == "tip":
        tip_[0] = bad
    elif part == "tail":
        tail[1] = bad
    elif part == "conf":
        conf = bad
    else:
        box[2] = bad
    got = read(result(
        [_Box(box, conf), _Box((5, 6, 7, 8), 0.5)],
        [[tip_, tail], [[50.0, 60.0], [70.0, 80.0]]]))
    assert got == [WholeDart((50.0, 60.0), (70.0, 80.0), 0.5, (5, 6, 7, 8))]


# --- one_each ---------------------------------------------------------------

def test_one_each_surest_first():
    weak = dart((0.0, 100.0), conf=0.3)
    sure = dart((200.0, 100.0), conf=0.9)
    assert one_each([weak, sure]) == [sure, weak]


def test_one_each_same_tail():
    sure = dart((100.0, 200.0), tail=(100.0, 100.0), conf=0.9)
    near = dart((160.0, 200.0), tail=(111.0, 100.0), conf=0.5)
    edge = dart((160.0, 200.0), tail=(112.0, 100.0), conf=0.5)
    far = dart((160.0, 200.0), tail=(113.0, 100.0), conf=0.5)
    assert one_each([near, sure]) == [sure]
    assert one_each([edge, sure]) == [sure]
    assert one_each([far, sure]) == [sure, far]


def test_one_each_twin_tips_and_tails():
    sure = dart((100.0, 200.0), tail=(100.0, 100.0), conf=0.9)

    def other(tip_dx, tail_dx):
        return dart((100.0 + tip_dx, 200.0), tail=(100.0 + tail_dx, 100.0), conf=0.5)

    assert one_each([sure, other(7, 24)]) == [sure]
    assert one_each([sure, other(8, 25)]) == [sure]
    assert len(one_each([sure, other(7, 26)])) == 2
    assert len(one_each([sure, other(9, 20)])) == 2


# --- combine ----------------------------------------------------------------

def test_combine_pairs_a_tip_near_the_tip_end():
    d = dart((100.0, 200.0), conf=0.4)
    t = tip(114.0, 200.0, conf=0.4)
    assert combine([t], [d]) == [
        Found((114.0, 200.0), d.tail, 0.4, t[3], False)]


def test_combine_does_not_pair_a_far_tip():
    d = dart((100.0, 200.0))
    got = combine([tip(116.0, 200.0, conf=0.5)], [d], lone_conf=0.6)
    assert [(f.tip, f.hidden, f.weak) for f in got] == [
        ((100.0, 200.0), True, False), ((116.0, 200.0), False, True)]


def test_combine_pairs_nearest_first_one_to_one():
    a, b = dart((100.0, 200.0)), dart((112.0, 200.0))
    # t1 is 7 px from a and 5 px from b; t2 only reaches a.
    t1, t2 = tip(107.0, 200.0, 0.5), tip(90.0, 200.0, 0.5)
    for tips in ([t1, t2], [t2, t1]):
        for darts in ([a, b], [b, a]):
            got = combine(tips, darts)
            assert {f.tail[0]: f.tip[0] for f in got} == {100.0: 90.0, 112.0: 107.0}
            assert len(got) == 2


def test_combine_one_tip_per_dart():
    d = dart((100.0, 200.0))
    near, far = tip(103.0, 200.0), tip(86.0, 200.0)
    for tips in ([near, far], [far, near]):
        assert combine(tips, [d]) == [
            Found((103.0, 200.0), d.tail, 0.9, near[3], False),
            Found((86.0, 200.0), None, 0.9, far[3], False)]


def test_combine_pairs_at_the_limit():
    d = dart((100.0, 200.0))
    t = tip(115.0, 200.0, conf=0.4)
    assert combine([t], [d]) == [Found((115.0, 200.0), d.tail, 0.4, t[3], False)]


def test_combine_joins_a_sure_tip_near_a_guess():
    d = dart((100.0, 200.0), conf=0.4)
    t = tip(130.0, 200.0, conf=0.6)
    assert combine([t], [d]) == [Found((130.0, 200.0), d.tail, 0.6, t[3], False)]
    got = combine([tip(131.0, 200.0)], [d])
    assert [(f.tip[0], f.hidden) for f in got] == [(100.0, True), (131.0, False)]


def test_combine_does_not_join_a_weak_tip():
    d = dart((100.0, 200.0))
    weak = tip(120.0, 200.0, conf=0.59)
    assert combine([weak], [d]) == [
        Found(d.tip, d.tail, d.conf, d.bbox, True),
        Found((120.0, 200.0), None, 0.59, weak[3], False, True)]


def test_combine_joins_the_nearer_guess():
    a, b = dart((100.0, 200.0)), dart((140.0, 200.0))
    # 22 px from a, 18 px from b.
    for darts in ([a, b], [b, a]):
        got = {f.tail[0]: (f.tip[0], f.hidden) for f in combine([tip(122.0, 200.0)], darts)}
        assert got == {100.0: (100.0, True), 140.0: (122.0, False)}


def test_combine_joins_one_tip_per_guess():
    d = dart((100.0, 200.0))
    near, far = tip(120.0, 200.0), tip(75.0, 200.0)
    for tips in ([near, far], [far, near]):
        assert combine(tips, [d]) == [
            Found((120.0, 200.0), d.tail, 0.9, near[3], False),
            Found((75.0, 200.0), None, 0.9, far[3], False)]
    # Too close to the joined point to be a dart of its own.
    assert len(combine([near, tip(130.0, 200.0)], [d])) == 1


def test_combine_leaves_a_dart_with_its_own_tip():
    d = dart((100.0, 200.0))
    own, other = tip(100.0, 200.0), tip(120.0, 200.0)
    assert combine([other, own], [d]) == [
        Found((100.0, 200.0), d.tail, 0.9, own[3], False),
        Found((120.0, 200.0), None, 0.9, other[3], False)]


def test_combine_pairs_close_tips_before_joining_far_ones():
    d = dart((100.0, 200.0))
    close, sure = tip(101.0, 200.0, conf=0.4), tip(120.0, 200.0)
    got = combine([sure, close], [d])
    assert [f.tip for f in got] == [(101.0, 200.0), (120.0, 200.0)]


def test_combine_does_not_join_a_second_box_of_a_pinned_dart():
    pinned, hidden = dart((100.0, 200.0)), dart((130.0, 200.0))
    own = tip(100.0, 200.0)
    for x in (108.0, 112.0):
        got = combine([own, tip(x, 200.0)], [pinned, hidden])
        assert [(f.tip[0], f.hidden) for f in got] == [(100.0, False), (130.0, True)]
    got = combine([own, tip(113.0, 200.0)], [pinned, hidden])
    assert [(f.tip[0], f.hidden) for f in got] == [(100.0, False), (113.0, False)]


def test_combine_keeps_a_dart_without_a_tip_as_hidden():
    d = dart((100.0, 200.0), conf=0.4)
    assert combine([], [d]) == [Found(d.tip, d.tail, 0.4, d.bbox, True)]


def test_combine_lone_tip_needs_to_be_sure():
    t = tip(300.0, 300.0, conf=0.6)
    assert combine([t], []) == [Found((300.0, 300.0), None, 0.6, t[3], False)]
    (weak,) = combine([tip(300.0, 300.0, conf=0.59)], [])
    assert weak.weak and weak.tail is None and not weak.hidden


def test_combine_lone_tip_must_be_apart_from_the_list():
    d = dart((100.0, 200.0))
    own = tip(114.0, 200.0)   # pinned 14 px from the dart's own tip end
    for x in (125.0, 126.0):
        assert len(combine([own, tip(x, 200.0)], [d])) == 1
    got = combine([own, tip(127.0, 200.0)], [d])
    assert got[1] == Found((127.0, 200.0), None, 0.9, tip(127.0, 200.0)[3], False)


def test_combine_lone_tips_are_not_measured_against_each_other():
    got = combine([tip(300.0, 300.0), tip(305.0, 300.0)], [])
    assert [f.tip for f in got] == [(300.0, 300.0), (305.0, 300.0)]


def test_combine_darts_in_line_stay_two():
    first = dart((100.0, 200.0), tail=(100.0, 100.0))
    second = dart((100.0, 300.0), tail=(100.0, 205.0))
    got = combine([tip(100.0, 300.0)], [first, second])
    assert [(f.tail, f.hidden) for f in got] == [
        ((100.0, 100.0), True), ((100.0, 205.0), False)]


def test_combine_order_whole_darts_then_lone_tips():
    a, b = dart((100.0, 200.0)), dart((200.0, 200.0))
    got = combine([tip(500.0, 200.0), tip(200.0, 200.0), tip(400.0, 200.0)], [a, b])
    assert [f.tip[0] for f in got] == [100.0, 200.0, 500.0, 400.0]


def test_combine_without_darts_only_the_sure_tips():
    got = combine([tip(100.0, 100.0, 0.9), tip(200.0, 200.0, 0.3)], [])
    assert [f.tip for f in got if not f.weak] == [(100.0, 100.0)]


def test_combine_without_tips_all_hidden():
    got = combine([], [dart((100.0, 200.0)), dart((200.0, 200.0))])
    assert [f.hidden for f in got] == [True, True]


def test_combine_lower_floor_for_lone_tips():
    got = combine([tip(300.0, 300.0, conf=0.25)], [], lone_conf=0.2)
    assert [(f.tip, f.weak) for f in got] == [((300.0, 300.0), False)]


def test_combine_weak_tips_come_last():
    d = dart((100.0, 200.0))
    got = combine([tip(300.0, 300.0, 0.4), tip(400.0, 300.0, 0.9)], [d])
    assert [(f.tip[0], f.weak) for f in got] == [
        (100.0, False), (400.0, False), (300.0, True)]


def test_combine_weak_tip_must_be_apart_from_the_list():
    own = tip(114.0, 200.0)                      # pinned to the dart
    d, sure = dart((100.0, 200.0)), tip(300.0, 300.0)
    near = [tip(125.0, 200.0, 0.4), tip(116.0, 200.0, 0.4), tip(312.0, 300.0, 0.4)]
    assert not any(f.weak for f in combine([own, sure, *near], [d]))
    got = combine([own, sure, tip(313.0, 300.0, 0.4)], [d])
    assert [f.tip[0] for f in got if f.weak] == [313.0]


# --- is_whole_dart_model ----------------------------------------------------

def model(task="pose", names=None, kpt_shape=(2, 3)):
    return SimpleNamespace(task=task, names=names or {0: "dart"},
                           model=SimpleNamespace(kpt_shape=list(kpt_shape)))


def test_is_whole_dart_model():
    assert is_whole_dart_model(model())
    assert not is_whole_dart_model(model(task="detect"))
    assert not is_whole_dart_model(model(names={i: str(i) for i in range(62)}))
    assert not is_whole_dart_model(model(names={0: "cat"}))
    assert not is_whole_dart_model(model(names={0: "dart", 1: "x"}))
    assert not is_whole_dart_model(model(kpt_shape=(1, 3)))
    assert not is_whole_dart_model(object())


def test_is_whole_dart_model_reads_the_shape_from_the_yaml():
    m = model()
    m.model = SimpleNamespace(yaml={"kpt_shape": [2, 3]})
    assert is_whole_dart_model(m)


# --- a tip found at the other end of its dart, and no dart too many ----------

def covered(tail, guess=(200.0, 245.0), conf=0.8):
    """A whole dart whose guess is 45 px below the tip at (200, 200): too far
    to join by the guess, near enough to join by the tail."""
    return dart(guess, tail=tail, conf=conf)


def toward(start, length, angle):
    """The point `length` px from `start`, `angle` degrees below level right."""
    return (start[0] + length * math.cos(math.radians(angle)),
            start[1] + length * math.sin(math.radians(angle)))


@pytest.mark.parametrize("length, angle, joins", [
    (60.0, 0.0, True), (59.9, 0.0, False),
    (195.0, 0.0, True), (195.1, 0.0, False),
    (118.0, 75.9, True), (118.0, 76.1, False),
    (118.0, -3.9, True), (118.0, -4.1, False),
    (118.0, 216.0, False),
])
def test_combine_lone_tip_takes_a_dart_by_its_tail(length, angle, joins):
    start = (200.0, 200.0)
    d = covered(toward(start, length, angle))
    t = tip(*start, conf=0.6)
    got = combine([t], [d])
    if joins:
        assert got == [Found(start, d.tail, 0.6, t[3], False)]
    else:
        assert [(f.tip, f.hidden) for f in got] == [(d.tip, True), (start, False)]


@pytest.mark.parametrize("off, joins", [(60.0, True), (61.0, False)])
def test_combine_by_tail_needs_the_guess_within_reach_of_the_tip(off, joins):
    start = (200.0, 200.0)
    d = covered(toward(start, 118.0, 36.0), guess=(200.0, 200.0 + off))
    got = combine([tip(*start)], [d])
    assert [f.hidden for f in got] == ([False] if joins else [True, False])


def test_combine_weak_tip_takes_no_dart_by_its_tail():
    d = covered(toward((200.0, 200.0), 118.0, 36.0))
    got = combine([tip(200.0, 200.0, conf=0.59)], [d])
    assert [(f.hidden, f.weak) for f in got] == [(True, False), (False, True)]


def test_combine_by_tail_takes_the_usual_length_one_to_one():
    start = (200.0, 200.0)
    short = covered(toward(start, 100.0, 36.0))
    long = covered(toward(start, 130.0, 36.0), guess=(200.0, 155.0))
    for darts in ([short, long], [long, short]):
        got = combine([tip(*start)], darts)
        assert [f.tail for f in got if not f.hidden] == [long.tail]
        assert [f.tail for f in got if f.hidden] == [short.tail]
    # Two tips on that line, one dart: the one at the usual length gets it.
    d = covered(toward(start, 130.0, 36.0))
    near = toward(start, 14.0, 36.0)
    for tips in ([tip(*start), tip(*near)], [tip(*near), tip(*start)]):
        got = combine(tips, [d])
        assert got[0].tip == near and got[0].tail == d.tail
        assert [(f.tip, f.tail) for f in got[1:]] == [(start, None)]


def test_combine_by_tail_skips_a_second_box_of_a_pinned_dart():
    pinned = dart((200.0, 200.0))
    d = covered(toward((200.0, 200.0), 118.0, 36.0))
    got = combine([tip(200.0, 200.0), tip(212.0, 200.0)], [pinned, d])
    assert [(f.tip, f.hidden) for f in got] == [
        ((200.0, 200.0), False), (d.tip, True)]


def test_combine_by_tail_comes_after_the_guess_pairing():
    d = dart((100.0, 200.0), tail=toward((100.0, 200.0), 100.0, 36.0))
    by_guess = tip(125.0, 200.0)
    by_tail = tip(*toward(d.tail, 118.0, 186.0))   # far from the guess
    got = combine([by_tail, by_guess], [d])
    assert got[0].tip == (125.0, 200.0)
    assert got[1].tail is None


def test_combine_drops_a_guess_beside_a_seen_tip():
    a = dart((100.0, 200.0))
    for x, kept in ((120.0, False), (121.0, True)):
        ghost = dart((x, 200.0), tail=(400.0, 100.0))
        for darts in ([a, ghost], [ghost, a]):
            got = combine([tip(100.0, 200.0)], darts)
            assert [f.tip[0] for f in got if f.hidden] == ([x] if kept else [])
            assert len(got) == 2 if kept else len(got) == 1


def test_combine_keeps_a_guess_beside_a_weak_tip():
    d = dart((100.0, 200.0))
    got = combine([tip(117.0, 200.0, conf=0.3)], [d])
    assert [(f.hidden, f.weak) for f in got] == [(True, False), (False, True)]


def test_combine_keeps_guesses_beside_each_other():
    got = combine([], [dart((100.0, 200.0)), dart((110.0, 200.0), tail=(400.0, 100.0))])
    assert [f.hidden for f in got] == [True, True]


# Real pictures: tips as (x, y, conf), whole darts as (tip, tail).

def real(tips, darts):
    return combine([tip(*t) for t in tips],
                   one_each([dart(a, tail=b) for a, b in darts]))


def points(found):
    return sorted((f.tip, f.hidden) for f in found)


def test_real_two_darts_one_tip_far_from_its_guess():
    got = real([(391, 328, 0.9), (374, 333, 0.88)],
               [((391, 328), (459, 410)), ((410, 345), (477, 426))])
    assert points(got) == [((374, 333), False), ((391, 328), False)]


def test_real_third_tip_57_px_from_its_guess():
    got = real([(345, 178), (305, 238), (315, 218)],
               [((345, 178), (443, 244)), ((305, 238), (390, 343)),
                ((334, 272), (414, 378))])
    assert points(got) == [((305, 238), False), ((315, 218), False),
                           ((345, 178), False)]


def test_real_ghost_across_two_darts():
    got = real([(346, 226), (376, 228)],
               [((346, 226), (437, 303)), ((376, 228), (449, 295)),
                ((385, 239), (475, 310))])
    assert points(got) == [((346, 226), False), ((376, 228), False)]


@pytest.mark.parametrize("tips, darts, seen, hidden", [
    ([(207, 429, 0.9), (152, 266, 0.86)],
     [((207, 429), (272, 539)), ((152, 266), (211, 375)),
      ((188, 331), (256, 419))],
     [(207, 429), (152, 266)], (188, 331)),
    ([(367, 266), (373, 390)],
     [((367, 266), (467, 339)), ((373, 390), (440, 499)),
      ((441, 319), (538, 380))],
     [(367, 266), (373, 390)], (441, 319)),
])
def test_real_covered_dart_stays(tips, darts, seen, hidden):
    assert points(real(tips, darts)) == sorted(
        [(p, False) for p in seen] + [(hidden, True)])
