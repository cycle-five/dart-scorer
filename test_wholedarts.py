"""Tests for joining the tip model's and the whole-dart model's answers."""

from types import SimpleNamespace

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
    t = tip(114.0, 200.0, conf=0.7)
    assert combine([t], [d]) == [
        Found((114.0, 200.0), d.tail, 0.7, t[3], False)]


def test_combine_does_not_pair_a_far_tip():
    d = dart((100.0, 200.0))
    got = combine([tip(116.0, 200.0)], [d])
    assert [(f.tip, f.hidden) for f in got] == [
        ((100.0, 200.0), True), ((116.0, 200.0), False)]


def test_combine_pairs_nearest_first_one_to_one():
    a, b = dart((100.0, 200.0)), dart((112.0, 200.0))
    # t1 is 7 px from a and 5 px from b; t2 only reaches a.
    t1, t2 = tip(107.0, 200.0), tip(90.0, 200.0)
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
    t = tip(115.0, 200.0)
    assert combine([t], [d]) == [Found((115.0, 200.0), d.tail, 0.9, t[3], False)]


def test_combine_keeps_a_dart_without_a_tip_as_hidden():
    d = dart((100.0, 200.0), conf=0.4)
    assert combine([], [d]) == [Found(d.tip, d.tail, 0.4, d.bbox, True)]


def test_combine_lone_tip_needs_to_be_sure():
    t = tip(300.0, 300.0, conf=0.6)
    assert combine([t], []) == [Found((300.0, 300.0), None, 0.6, t[3], False)]
    assert combine([tip(300.0, 300.0, conf=0.59)], []) == []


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
    assert [f.tip for f in got] == [(100.0, 100.0)]


def test_combine_without_tips_all_hidden():
    got = combine([], [dart((100.0, 200.0)), dart((200.0, 200.0))])
    assert [f.hidden for f in got] == [True, True]


def test_combine_lower_floor_for_lone_tips():
    got = combine([tip(300.0, 300.0, conf=0.25)], [], lone_conf=0.2)
    assert [f.tip for f in got] == [(300.0, 300.0)]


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
