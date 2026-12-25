"""The hub's darts: the empty board, the cut-out and what the state says of them."""

import json
import os
import threading

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from dartscorer import config, dartcut  # noqa: E402
from dartscorer.board import BoardMapping  # noqa: E402
from dartscorer.live import LiveHub  # noqa: E402
from test_scorer import run_loop, seen as detection  # noqa: E402
from test_scorer_whole_darts import A, B, C, darts as whole_darts, run as run_whole, tips  # noqa: E402

WAIT = 5.0      # the longest any of these waits for the worker
H, W = 480, 640
TIP, TAIL = (200.0, 150.0), (290.0, 215.0)
TIP2, TAIL2 = (400.0, 250.0), (490.0, 315.0)
NO_PICTURES = {"empty": None, "darts": None, "of": []}


@pytest.fixture(autouse=True)
def no_waiting_for_stillness(monkeypatch):
    monkeypatch.setattr(config, "EMPTY_BOARD_STILL_SECONDS", 0.0)


@pytest.fixture
def lines():
    return []


@pytest.fixture
def hub(lines):
    hub = LiveHub(out=lines.append, build="t")
    yield hub
    hub.close()


def board_picture(*places, size=(H, W)):
    """A grey board with a white shaft and a red flight for each (tip, tail)."""
    picture = np.full((*size, 3), 90, np.uint8)
    for tip, tail in places:
        a, b = (tuple(int(v) for v in p) for p in (tip, tail))
        cv2.line(picture, a, b, (235, 235, 235), 7)
        flight = tuple(int(a[i] + (b[i] - a[i]) * 0.84) for i in (0, 1))
        cv2.circle(picture, flight, 13, (0, 0, 255), -1)
    return picture


def row(number, tip=TIP, segment="S20", score=20):
    x, y = (None, None) if tip is None else tip
    return {"id": number, "segment": segment, "score": score,
            "board_x_mm": None, "board_y_mm": None, "tip_x": x, "tip_y": y}


def seen_as(tail=TAIL, hidden=False):
    return {"tail": tail, "hidden": hidden}


def state(hub):
    return json.loads(hub.wait_state(0, 0)[1])


def show(hub, frame, clear=False):
    hub.board(frame, clear)
    assert hub.wait_worker(WAIT)


def keep_empty(hub, size=(H, W)):
    for _ in range(2):
        show(hub, board_picture(size=size), clear=True)


def png(hub):
    return cv2.imdecode(np.frombuffer(hub.darts_png(), np.uint8), cv2.IMREAD_UNCHANGED)


def alpha_at(hub, point):
    return png(hub)[int(point[1]), int(point[0]), 3]


class Gate:
    """A stand-in that stops the worker inside `original` until opened."""

    def __init__(self, original):
        self.original = original
        self.shut = False
        self.calls = []
        self.inside = threading.Event()
        self.opened = threading.Event()

    def __call__(self, *args):
        if self.shut:
            self.inside.set()
            assert self.opened.wait(WAIT)
        self.calls.append(args)
        return self.original(*args)

    def close(self):
        self.shut = True
        self.inside.clear()
        self.opened.clear()

    def open(self):
        self.shut = False
        self.opened.set()


@pytest.fixture
def cutting(monkeypatch):
    gate = Gate(dartcut.cut)
    monkeypatch.setattr(dartcut, "cut", gate)
    yield gate
    gate.open()


@pytest.fixture
def looking(monkeypatch):
    """The gate on EmptyBoard.frame: the first thing the worker does."""
    original = dartcut.EmptyBoard.frame
    gate = Gate(original)

    def frame(self, picture, clear):
        return gate(self, picture, clear)

    monkeypatch.setattr(dartcut.EmptyBoard, "frame", frame)
    yield gate
    gate.open()


# -- the empty board and the cut ----------------------------------------------

def test_the_empty_board_is_published_once_kept(hub):
    show(hub, board_picture(), clear=True)
    assert state(hub)["pictures"] == NO_PICTURES and hub.empty_jpeg() is None
    show(hub, board_picture(), clear=True)
    n = state(hub)["pictures"]["empty"]
    assert isinstance(n, int) and hub.empty_jpeg()[:2] == b"\xff\xd8"
    decoded = cv2.imdecode(np.frombuffer(hub.empty_jpeg(), np.uint8), cv2.IMREAD_COLOR)
    assert decoded.shape == (H, W, 3)
    seq = state(hub)["seq"]
    show(hub, board_picture(), clear=True)
    assert state(hub)["seq"] == seq


def test_a_new_dart_goes_out_at_once_and_again_with_its_cut(hub):
    keep_empty(hub)
    empty = state(hub)["pictures"]["empty"]
    hub.set_round([row(1)], {1: seen_as()})
    first = state(hub)
    (dart,) = first["round"]["darts"]
    assert (dart["tail"], dart["colours"], dart["hidden"]) == ([290.0, 215.0], None, False)
    assert first["pictures"] == {"empty": empty, "darts": None, "of": []}
    assert hub.darts_png() is None

    show(hub, board_picture((TIP, TAIL)))
    second = state(hub)
    (dart,) = second["round"]["darts"]
    assert dart["tail"] == [290.0, 215.0]
    assert len(dart["colours"]) == 2 and all(c.startswith("#") for c in dart["colours"])
    assert second["pictures"]["empty"] == empty and second["pictures"]["of"] == [1]
    assert second["pictures"]["darts"] > empty and second["seq"] == first["seq"] + 1
    assert png(hub).shape == (H, W, 4)
    assert alpha_at(hub, TAIL) == 255 and alpha_at(hub, (50, 400)) == 0


def test_the_cut_waits_for_a_picture_taken_after_the_round_changed(hub, looking, cutting):
    keep_empty(hub)
    looking.close()
    hub.board(board_picture(), False)          # still without the dart
    assert looking.inside.wait(WAIT)
    hub.set_round([row(1)], {1: seen_as()})
    looking.open()
    assert hub.wait_worker(WAIT)
    assert cutting.calls == [] and hub.darts_png() is None
    show(hub, board_picture((TIP, TAIL)))
    assert len(cutting.calls) == 1 and alpha_at(hub, TAIL) == 255


def test_the_same_round_is_not_cut_again(hub, cutting):
    keep_empty(hub)
    picture = board_picture((TIP, TAIL))
    for _ in range(4):
        hub.set_round([row(1)], {1: seen_as()})
        show(hub, picture)
    assert len(cutting.calls) == 1


# An arm over a flight moves the model's tail: a cut made then would keep the arm on the stream.
TAILS = {"shakes": (TAIL, (TAIL[0] + 1.4, TAIL[1] - 1.1)), "moves": (TAIL, (150.0, 260.0)),
         "appears": (None, TAIL), "vanishes": (TAIL, None)}


@pytest.mark.parametrize("what", TAILS)
def test_a_tail_alone_changes_nothing(hub, cutting, what):
    first, later = TAILS[what]
    keep_empty(hub)
    hub.set_round([row(1), row(2, TIP2)], {1: seen_as(first), 2: seen_as(TAIL2)})
    show(hub, board_picture((TIP, TAIL), (TIP2, TAIL2)))
    before, png_before = state(hub), hub.darts_png()
    hub.set_round([row(1), row(2, TIP2)], {1: seen_as(later), 2: seen_as(TAIL2)})
    arm = board_picture((TIP, TAIL), (TIP2, TAIL2))
    cv2.line(arm, (260, 190), (600, 20), (120, 150, 200), 40)
    show(hub, arm)
    assert len(cutting.calls) == 1
    assert state(hub) == before and hub.darts_png() == png_before


def test_the_current_tails_are_taken_when_a_dart_lands(hub, cutting):
    keep_empty(hub)
    hub.set_round([row(1), row(2, TIP2)], {1: seen_as(), 2: seen_as(None)})
    show(hub, board_picture((TIP, TAIL), (TIP2, TAIL2)))
    hub.set_round([row(1), row(2, TIP2)], {1: seen_as(NUDGED), 2: seen_as(TAIL2)})
    third = (100.0, 300.0)
    hub.set_round([row(1), row(2, TIP2), row(3, third)],
                  {1: seen_as(NUDGED), 2: seen_as(TAIL2), 3: seen_as(None)})
    assert [d["tail"] for d in state(hub)["round"]["darts"]] == [list(NUDGED), list(TAIL2), None]
    show(hub, board_picture((TIP, NUDGED), (TIP2, TAIL2)))
    assert [d.tail for d in cutting.calls[-1][2]] == [NUDGED, TAIL2, None]


def test_a_covered_tip_alone_makes_no_new_cut(hub, cutting):
    keep_empty(hub)
    hub.set_round([row(1)], {1: seen_as()})
    show(hub, board_picture((TIP, TAIL)))
    hub.set_round([row(1)], {1: seen_as(hidden=True)})
    show(hub, board_picture((TIP, TAIL)))
    assert len(cutting.calls) == 1 and state(hub)["round"]["darts"][0]["hidden"] is True


@pytest.fixture
def numbered(monkeypatch):
    """Every cut says something new of every dart: the nth one, tails at x = n
    for a dart with none given, and colours "#00000n"."""
    original, made = dartcut.cut, []

    def cut(frame, empty, darts, lean):
        made.append(darts)
        n = len(made)
        picture, _ = original(frame, empty, darts, lean)
        return picture, {d.id: dartcut.Look(d.tail or (float(n), 0.0), (f"#00000{n}",) * 2)
                         for d in darts}

    monkeypatch.setattr(dartcut, "cut", cut)
    return made


def looks(hub):
    """(tail, the number of the cut the colours are from) of each dart."""
    return [(d["tail"], d["colours"] and int(d["colours"][0][-1]))
            for d in state(hub)["round"]["darts"]]


def round_of(hub, *darts):
    """Set the round to darts of (id, tip, the scorer's tail) and let it be cut."""
    hub.set_round([row(n, tip) for n, tip, _ in darts],
                  {n: seen_as(tail) for n, _, tail in darts})
    show(hub, board_picture())


FIRST, SECOND = (1, TIP, None), (2, TIP2, None)
NUDGED = (TAIL[0] + 20, TAIL[1])


def test_a_standing_dart_keeps_what_was_first_seen_of_it(hub, numbered):
    keep_empty(hub)
    round_of(hub, FIRST)
    assert looks(hub) == [([1.0, 0.0], 1)]
    pictures = state(hub)["pictures"]["darts"]
    hub.set_round([row(1), row(2, TIP2)])
    assert looks(hub) == [([1.0, 0.0], 1), (None, None)]
    show(hub, board_picture())
    assert looks(hub) == [([1.0, 0.0], 1), ([2.0, 0.0], 2)]
    assert state(hub)["pictures"]["darts"] > pictures          # the picture is new
    round_of(hub, FIRST, SECOND, (3, (100.0, 300.0), None))
    assert looks(hub) == [([1.0, 0.0], 1), ([2.0, 0.0], 2), ([3.0, 0.0], 3)]


def test_a_covered_tip_does_not_change_the_look(hub, numbered):
    keep_empty(hub)
    round_of(hub, FIRST)
    hub.set_round([row(1)], {1: seen_as(None, True)})
    show(hub, board_picture())
    assert len(numbered) == 1 and looks(hub) == [([1.0, 0.0], 1)]


def test_a_tail_from_the_scorer_is_taken_with_the_next_dart_and_the_colours_stay(hub, numbered):
    keep_empty(hub)
    round_of(hub, (1, TIP, TAIL))
    round_of(hub, (1, TIP, NUDGED))
    assert len(numbered) == 1 and looks(hub) == [(list(TAIL), 1)]
    round_of(hub, (1, TIP, NUDGED), SECOND)
    assert looks(hub) == [(list(NUDGED), 1), ([2.0, 0.0], 2)]


def test_a_tail_from_the_model_replaces_one_from_the_picture_with_the_next_dart(hub, numbered):
    keep_empty(hub)
    round_of(hub, FIRST)
    round_of(hub, (1, TIP, TAIL))
    assert looks(hub) == [([1.0, 0.0], 1)]
    round_of(hub, (1, TIP, TAIL), SECOND)
    assert looks(hub)[0] == (list(TAIL), 2)                    # colours taken anew, once
    round_of(hub, (1, TIP, NUDGED), SECOND, (3, (100.0, 300.0), None))
    assert looks(hub)[0] == (list(NUDGED), 2)


def test_a_tail_the_scorer_stops_giving_stays(hub, numbered):
    keep_empty(hub)
    round_of(hub, (1, TIP, TAIL))
    round_of(hub, FIRST)
    assert looks(hub) == [(list(TAIL), 1)]
    round_of(hub, FIRST, SECOND)
    assert looks(hub)[0] == (list(TAIL), 1)


def moved_tip(hub):
    round_of(hub, (1, (210.0, 150.0), None))


def removed_and_restored(hub):
    round_of(hub, SECOND)
    round_of(hub, FIRST, SECOND)


def round_over(hub):
    hub.round_ended()
    round_of(hub, FIRST)


def new_session(hub):
    hub.set_session(8)
    assert looks(hub) == [(None, None)] and hub.darts_png() is None
    assert state(hub)["pictures"]["of"] == []
    round_of(hub, FIRST)


def new_size(hub):
    for _ in range(2):
        show(hub, board_picture(size=(400, 600)), clear=True)
    hub.set_round([])
    hub.set_round([row(1)])
    show(hub, board_picture(size=(400, 600)))


@pytest.mark.parametrize("forget", [moved_tip, removed_and_restored, round_over,
                                    new_session, new_size])
def test_a_dart_is_looked_at_afresh(hub, numbered, forget):
    hub.set_session(7)
    keep_empty(hub)
    round_of(hub, FIRST)
    forget(hub)
    last = len(numbered)
    assert last > 1 and looks(hub)[0] == ([float(last), 0.0], last)


def test_a_new_picture_size_forgets_at_once(hub, numbered):
    keep_empty(hub)
    round_of(hub, FIRST)
    show(hub, board_picture(size=(400, 600)))
    assert looks(hub) == [(None, None)]
    hub.set_round([row(1)])                      # the scorer's next read
    assert looks(hub) == [(None, None)]


def test_the_same_session_again_forgets_nothing(hub, numbered):
    hub.set_session(7)
    keep_empty(hub)
    round_of(hub, FIRST)
    before = state(hub)
    hub.set_session(7)
    assert state(hub) == before


def test_a_correction_moves_the_light_and_leaves_the_cut(hub, cutting):
    keep_empty(hub)
    hub.set_round([row(1)], {1: seen_as()})
    show(hub, board_picture((TIP, TAIL)))
    before = state(hub)
    hub.set_round([row(1, segment="T5", score=15)], {1: seen_as()})
    show(hub, board_picture((TIP, TAIL)))
    after = state(hub)
    (dart,) = after["round"]["darts"]
    assert dart["cells"] == ["triple:5"]
    assert dart["colours"] == before["round"]["darts"][0]["colours"] is not None
    assert after["pictures"] == before["pictures"] and len(cutting.calls) == 1


CHANGES = {
    "removed": lambda hub: hub.set_round([row(2, TIP2)], {2: seen_as(TAIL2)}),
    "added": lambda hub: hub.set_round(
        [row(1), row(2, TIP2), row(3, (100.0, 300.0))], {1: seen_as(), 2: seen_as(TAIL2)}),
    "tip": lambda hub: hub.set_round(
        [row(1, (210.0, 150.0)), row(2, TIP2)], {1: seen_as(), 2: seen_as(TAIL2)}),
    "pulled": lambda hub: hub.round_ended(),
}


@pytest.mark.parametrize("change", CHANGES)
def test_a_cut_of_an_older_round_is_never_shown(hub, cutting, change):
    keep_empty(hub)
    picture = board_picture((TIP, TAIL), (TIP2, TAIL2))
    cutting.close()
    hub.set_round([row(1), row(2, TIP2)], {1: seen_as(), 2: seen_as(TAIL2)})
    hub.board(picture, False)
    assert cutting.inside.wait(WAIT)
    CHANGES[change](hub)
    seq = state(hub)["seq"]
    cutting.open()
    assert hub.wait_worker(WAIT)
    assert state(hub)["seq"] == seq and hub.darts_png() is None
    assert all(d["colours"] is None for d in state(hub)["round"]["darts"])
    show(hub, picture)                                          # the newest round is not lost
    ids = [d["id"] for d in state(hub)["round"]["darts"]]
    assert state(hub)["pictures"]["of"] == ids
    assert (hub.darts_png() is None) == (change == "pulled")


def test_a_round_that_changes_while_the_worker_is_busy_waits_for_it(hub, cutting):
    keep_empty(hub)
    cutting.close()
    hub.set_round([row(1)], {1: seen_as()})
    hub.board(board_picture((TIP, TAIL)), False)
    assert cutting.inside.wait(WAIT)
    for rows, seen in (([row(1), row(2, TIP2)], {1: seen_as(), 2: seen_as(TAIL2)}),
                       ([row(2, TIP2)], {2: seen_as(TAIL2)})):
        hub.set_round(rows, seen)
        hub.board(board_picture(), False)                      # dropped
    cutting.open()
    assert hub.wait_worker(WAIT)
    show(hub, board_picture((TIP2, TAIL2)))
    assert state(hub)["pictures"]["of"] == [2] and len(cutting.calls) == 2


def test_two_darts_and_a_removed_one_leaves_the_cut(hub):
    keep_empty(hub)
    hub.set_round([row(1), row(2, TIP2)], {1: seen_as(), 2: seen_as(TAIL2)})
    show(hub, board_picture((TIP, TAIL), (TIP2, TAIL2)))
    both = state(hub)
    assert both["pictures"]["of"] == [1, 2]
    assert alpha_at(hub, TAIL) == 255 and alpha_at(hub, TAIL2) == 255
    hub.set_round([row(2, TIP2)], {2: seen_as(TAIL2)})
    # the old cut stands until the new one is there; the dart left keeps its colours
    assert state(hub)["pictures"] == both["pictures"]
    assert state(hub)["round"]["darts"][0]["colours"] == both["round"]["darts"][1]["colours"]
    show(hub, board_picture((TIP, TAIL), (TIP2, TAIL2)))
    assert state(hub)["pictures"]["of"] == [2]
    assert state(hub)["pictures"]["darts"] > both["pictures"]["darts"]
    assert alpha_at(hub, TAIL) == 0 and alpha_at(hub, TAIL2) == 255


def test_a_typed_dart_has_no_place_in_the_cut(hub, cutting):
    keep_empty(hub)
    hub.set_round([row(3, None)], {3: seen_as(None, True)})
    show(hub, board_picture())
    assert cutting.calls == [] and state(hub)["pictures"]["darts"] is None

    hub.set_round([row(1), row(3, None)], {1: seen_as(), 3: seen_as((1.0, 2.0), True)})
    show(hub, board_picture((TIP, TAIL)))
    s = state(hub)
    typed = s["round"]["darts"][1]
    assert (typed["tip"], typed["tail"], typed["colours"], typed["hidden"]) == \
        (None, None, None, False)
    assert s["pictures"]["of"] == [1] and [d.id for d in cutting.calls[0][2]] == [1]


def test_what_the_scorer_did_not_say(hub, cutting):
    keep_empty(hub)
    hub.set_round([row(1), row(2, TIP2)], {1: {}})
    assert [(d["tail"], d["hidden"]) for d in state(hub)["round"]["darts"]] == [(None, False)] * 2
    show(hub, board_picture((TIP, TAIL), (TIP2, TAIL2)))
    assert [d.tail for d in cutting.calls[0][2]] == [None, None]
    assert all(d["tail"] is not None and d["colours"] for d in state(hub)["round"]["darts"])


def test_the_usual_lean_is_measured_on_the_board(lines):
    hub = LiveHub(BoardMapping(np.diag([0.5, 0.5, 1.0])), out=lines.append)   # 2 px per mm
    try:
        keep_empty(hub)
        hub.set_round([row(1)])
        show(hub, board_picture())              # nothing to find the tail from
        x, y = config.CUT_USUAL_LEAN_MM
        assert state(hub)["round"]["darts"][0]["tail"] == pytest.approx(
            [TIP[0] + 2 * x, TIP[1] + 2 * y], abs=0.11)
    finally:
        hub.close()


@pytest.mark.parametrize("end", [lambda h: h.round_ended(), lambda h: h.round_ended(flash=False),
                                 lambda h: h.set_round([])])
def test_the_end_of_a_round_clears_the_cut_and_keeps_the_empty_board(hub, end):
    keep_empty(hub)
    empty = state(hub)["pictures"]["empty"]
    hub.set_round([row(1)], {1: seen_as()})
    show(hub, board_picture((TIP, TAIL)))
    end(hub)
    assert state(hub)["pictures"] == {"empty": empty, "darts": None, "of": []}
    assert hub.darts_png() is None and hub.empty_jpeg() is not None
    keep_empty(hub)                              # the next clear spell
    assert state(hub)["pictures"]["empty"] > empty


def test_another_picture_size_drops_both(hub):
    keep_empty(hub)
    hub.set_round([row(1)], {1: seen_as()})
    show(hub, board_picture((TIP, TAIL)))
    show(hub, board_picture(size=(400, 600)))
    assert state(hub)["pictures"] == NO_PICTURES
    assert hub.darts_png() is None and hub.empty_jpeg() is None
    assert state(hub)["round"]["darts"][0]["colours"] is None


def test_after_another_picture_size_the_same_round_is_cut_again(hub, cutting):
    keep_empty(hub)
    hub.set_round([row(1)], {1: seen_as()})
    show(hub, board_picture((TIP, TAIL)))
    size = (500, 660)
    show(hub, board_picture((TIP, TAIL), size=size))
    assert state(hub)["pictures"] == NO_PICTURES and len(cutting.calls) == 1
    keep_empty(hub, size)
    show(hub, board_picture((TIP, TAIL), size=size))
    assert state(hub)["pictures"]["of"] == [1] and png(hub).shape == (*size, 4)
    assert len(cutting.calls) == 2 and state(hub)["round"]["darts"][0]["colours"]


def test_a_scorer_started_with_darts_up_has_no_pictures(hub, cutting):
    hub.set_round([row(1)], {1: seen_as()})
    for _ in range(3):
        show(hub, board_picture((TIP, TAIL)))
    s = state(hub)
    assert s["pictures"] == NO_PICTURES and cutting.calls == []
    assert s["round"]["darts"][0]["tail"] == [290.0, 215.0]


def test_a_page_that_joins_in_mid_round_gets_it_all_at_once(hub):
    keep_empty(hub)
    hub.set_round([row(1)], {1: seen_as()})
    show(hub, board_picture((TIP, TAIL)))
    s = state(hub)                               # what a new connection is sent first
    assert s["pictures"]["of"] == [1] and s["pictures"]["empty"] and s["pictures"]["darts"]
    assert s["round"]["darts"][0]["colours"] and hub.darts_png() and hub.empty_jpeg()


# -- the camera loop is never held up or broken --------------------------------

class Counting(np.ndarray):
    copies = 0

    def copy(self, *args, **kwargs):
        Counting.copies += 1
        return np.asarray(self).copy()


def test_a_stuck_worker_holds_nobody_up(hub, looking):
    looking.close()
    hub.board(board_picture(), True)
    assert looking.inside.wait(WAIT)
    frame = board_picture().view(Counting)
    Counting.copies = 0

    def camera_loop():
        for i in range(20):
            hub.board(frame, False)
            hub.set_round([row(1 + i % 2)], {1: seen_as()})

    loop = threading.Thread(target=camera_loop, daemon=True)
    loop.start()
    loop.join(2.0)
    assert not loop.is_alive() and looking.calls == []
    assert Counting.copies == 0                  # dropped pictures are not copied
    assert not hub.wait_worker(0.01)


def test_the_worker_gets_its_own_copy(hub, looking):
    buffer = board_picture()
    looking.close()
    hub.board(buffer, True)
    assert looking.inside.wait(WAIT)
    buffer[:] = 7                                # the camera reuses it
    looking.open()
    assert hub.wait_worker(WAIT)
    assert looking.calls[0][1][0, 0, 0] == 90


@pytest.mark.parametrize("breaks", ["cut", "empty board", "board()"])
def test_a_failure_prints_one_line_and_the_state_goes_on(hub, lines, monkeypatch, breaks):
    keep_empty(hub)
    hub.set_round([row(1)], {1: seen_as()})
    show(hub, board_picture((TIP, TAIL)))

    def broken(*args):
        raise RuntimeError("boom")

    if breaks == "cut":
        monkeypatch.setattr(dartcut, "cut", broken)
    elif breaks == "empty board":
        monkeypatch.setattr(dartcut.EmptyBoard, "frame", broken)
    hub.set_round([row(1), row(2, TIP2)], {1: seen_as(), 2: seen_as(TAIL2)})
    if breaks == "board()":
        hub.board(None, False)
    else:
        show(hub, board_picture())
    s = state(hub)
    assert s["pictures"] == NO_PICTURES and hub.darts_png() is None and hub.empty_jpeg() is None
    assert [d["colours"] for d in s["round"]["darts"]] == [None, None]
    assert [d["tail"] for d in s["round"]["darts"]] == [[290.0, 215.0], [490.0, 315.0]]
    (line,) = lines
    assert line.startswith("overlay: darts disabled (")

    hub.board(None, False)
    hub.board(board_picture(), True)
    hub.set_round([row(1), row(3, TIP2)], {1: seen_as(), 3: seen_as(TAIL2)})
    assert [d["tail"] for d in state(hub)["round"]["darts"]] == [[290.0, 215.0], [490.0, 315.0]]
    hub.round_ended()
    assert state(hub)["ended"]["how"] == "pulled" and hub.enabled and not hub.closed
    assert len(lines) == 1


def test_an_error_of_several_lines_is_printed_as_one(hub, lines, monkeypatch):
    def broken(*args):
        raise cv2.error("OpenCV(4.0) error:\n    in function 'cut'\n")

    monkeypatch.setattr(dartcut.EmptyBoard, "frame", broken)
    show(hub, board_picture())
    assert lines == ["overlay: darts disabled (OpenCV(4.0) error: in function 'cut')"]


def test_no_thread_before_the_first_picture_and_none_after_close(lines):
    def workers():
        return [t for t in threading.enumerate() if t.name == "overlay-darts" and t.is_alive()]

    before = len(workers())
    hub = LiveHub(out=lines.append)
    hub.set_round([row(1)])
    assert len(workers()) == before and hub.wait_worker(0)
    show(hub, board_picture())
    show(hub, board_picture())
    assert len(workers()) == before + 1
    hub.close()
    assert len(workers()) == before
    hub.board(board_picture(), True)
    assert len(workers()) == before and lines == []


def test_a_failed_hub_ends_the_worker(hub, lines):
    show(hub, board_picture())
    hub.frame(None)                              # the whole overlay goes
    hub.close()
    assert not any(t.name == "overlay-darts" and t.is_alive() for t in threading.enumerate())


# -- through the scorer -------------------------------------------------------

def test_the_scorer_hands_over_tails_and_hidden(tmp_path, monkeypatch):
    hubs, states = [], []

    def watch(i, edit):
        if i == 60:
            states.append(state(hubs[0]))

    run_whole(tmp_path, monkeypatch, lambda i: tips(A, B), lambda i: whole_darts(A, B, C),
              hubs=hubs, on_frame=watch)
    (s,) = states
    got = [(d["tail"], d["hidden"]) for d in s["round"]["darts"]]
    assert got == [([float(v) for v in place[1]], hidden)
                   for place, hidden in ((A, False), (B, False), (C, True))]


@pytest.mark.parametrize("sees", ["nothing", "a weak box", "a box"])
def test_the_scorer_keeps_the_empty_board_only_when_nothing_is_reported(tmp_path, monkeypatch,
                                                                        sees):
    hubs, states = [], []
    box = {**detection("S20", 100), "weak": True} if sees == "a weak box" else detection("S20", 100)

    def watch(i, edit):
        if hubs:
            assert hubs[0].wait_worker(WAIT)
            states.append(state(hubs[0]))

    run_loop(tmp_path, monkeypatch, lambda i: [] if sees == "nothing" else [box], {},
             on_frame=watch, hubs=hubs, end=12)
    assert (states[-1]["pictures"]["empty"] is not None) == (sees == "nothing")


def test_without_the_darts_model_the_tail_comes_from_the_picture(tmp_path, monkeypatch):
    hubs, states, pictures = [], [], []
    tip, tail = (100.0, 200.0), (190.0, 265.0)
    with_dart = board_picture((tip, tail))

    def watch(i, edit):
        if hubs:
            assert hubs[0].wait_worker(WAIT)
        if i == 30:
            states.append(state(hubs[0]))
            pictures.append(hubs[0].darts_png())

    run_loop(tmp_path, monkeypatch,
             lambda i: [detection("S20", 100)] if i >= 5 else [], {},
             pixels=lambda i: with_dart if i >= 5 else board_picture(),
             on_frame=watch, hubs=hubs)
    (s,) = states
    (dart,) = s["round"]["darts"]
    assert dart["tail"] is not None and dart["colours"] and s["pictures"]["of"] == [dart["id"]]
    # found along the drawn dart, not the usual lean
    assert np.hypot(dart["tail"][0] - tail[0], dart["tail"][1] - tail[1]) < 25
    assert pictures[0] is not None and s["pictures"]["empty"] is not None
