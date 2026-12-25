import json

import pytest

from dartscorer import autolabels as al
from dartscorer import config
from dartscorer import dartlabels as dl
from dartscorer import playlabels as pl
from dartscorer.record import Record

W, H = 600, 570


def _dart(i, pos, frame=None):
    return {"id": i, "position": pos, "status": "confirmed",
            "frame_path": frame or f"frames/f{i}.jpg", "created_at": 1000.0 + i,
            "tip_x": 100.0 * i, "tip_y": 100.0 * i, "segment": "S1", "name": f"d{i}"}


def _round(*darts, full=True):
    """A round of these darts; `full` makes up the three with darts no picture shows,
    recorded ones thrown after the others."""
    darts = list(darts) or [_dart(1, 1), _dart(2, 2), _dart(3, 3)]
    live = sum(d["status"] != "deleted" for d in darts)
    for i in range(90, 93 - live if full else 90):
        darts.append({**_dart(i, i), "frame_path": None})
    return {"id": 4, "session_id": 7, "number": 1, "started_at": 1.0,
            "session_started_at": 0.5, "darts": darts}


TIP = {"x": 50.0, "y": 60.0, "covered": False, "by": "haiku"}


def _auto(picture=1, state="labelled", tips=(TIP,), reasons=(), round_=None, now=10.0):
    return al.make_line(round_ or _round(), picture, (W, H), state, list(tips),
                        list(reasons), ["ab" * 32], now)


def _write(path, *raw):
    path.write_text("".join(r if isinstance(r, str) else json.dumps(r) + "\n" for r in raw),
                    encoding="utf-8")


def _click(dart_id, picture, frame=None, state="labelled"):
    line = {"kind": "dart", "dart_id": dart_id, "picture": picture, "round_id": 4,
            "session_id": 7, "frame": frame or f"frames/f{picture}.jpg",
            "taken_at": 1000.0 + picture, "width": W, "height": H, "state": state,
            "tip": {"x": 100, "y": 100, "seen": True}, "tail": None, "segment": None,
            "source": "click", "timestamp": 5.0}
    return line


def _picture(picture, state, frame=None):
    return {"kind": "picture", "picture": picture, "round_id": 4, "session_id": 7,
            "frame": frame or f"frames/f{picture}.jpg", "taken_at": 1000.0 + picture,
            "width": W, "height": H, "state": state, "timestamp": 6.0}


def _old(dart_id, state="labelled", frame=None):
    return {"dart_id": dart_id, "round_id": 4, "session_id": 7,
            "frame": frame or f"frames/f{dart_id}.jpg", "taken_at": 1000.0 + dart_id,
            "width": W, "height": H, "state": state, "tips": [], "timestamp": 5.0}


def _person(tmp_path, new=(), old=()):
    """What a person said, read back from real files as the callers read it."""
    _write(tmp_path / "new.jsonl", *new)
    _write(tmp_path / "old.jsonl", *old)
    return dl.read(tmp_path / "new.jsonl"), pl.read_labels(tmp_path / "old.jsonl")


# -- the file ------------------------------------------------------------------

def test_paths_are_beside_the_record(tmp_path):
    db = tmp_path / "dartscorer.db"
    assert al.labels_path_for(db) == tmp_path / "auto_labels.jsonl"
    assert al.answers_path_for(db) == tmp_path / "auto_answers.jsonl"


def test_a_line_holds_what_the_spec_names():
    assert _auto(picture=2) == {
        "kind": "picture", "source": "auto", "picture": 2, "round_id": 4, "session_id": 7,
        "frame": "frames/f2.jpg", "taken_at": 1002.0, "width": W, "height": H,
        "state": "labelled", "tips": [TIP], "reasons": [], "weights": ["ab" * 32],
        "check": al.CHECK_VERSION, "timestamp": 10.0}


def test_a_made_line_reads_back_as_it_was(tmp_path):
    p = tmp_path / "auto.jsonl"
    tips = [{"x": 50, "y": 60, "covered": True, "by": "click"}]
    line = al.make_line(_round(), 1, (W, H), "open", tips, ("hidden",), ("cd" * 32,), 10.0)
    al.append(p, [line], {})
    assert al.read(p) == {1: line}


def test_newest_valid_line_wins_and_damage_is_skipped(tmp_path):
    p = tmp_path / "auto.jsonl"
    first = _auto(state="labelled")
    first["picture"] = 5
    second = {**first, "state": "open", "reasons": ["unsure"]}
    torn = json.dumps(first)[:40] + "\n"
    outside = {**first, "tips": [{**TIP, "x": W}]}
    _write(p, first, second, torn, outside)
    assert al.read(p)[5]["state"] == "open" and list(al.read(p)) == [5]


@pytest.mark.parametrize("damage", [
    {"kind": "dart"}, {"source": "click"}, {"picture": "1"}, {"picture": True},
    {"round_id": None}, {"session_id": "7"}, {"frame": ""}, {"taken_at": float("nan")},
    {"width": 0}, {"height": 5.5}, {"state": "cleared"}, {"tips": None}, {"tips": [1]},
    {"tips": [{**TIP, "y": float("inf")}]}, {"tips": [{**TIP, "y": -1}]},
    {"tips": [{**TIP, "covered": 1}]}, {"tips": [{**TIP, "by": "opus"}]},
    {"reasons": "hidden"}, {"reasons": [1]}, {"weights": None}, {"check": "1"},
    {"timestamp": None}, {"tips": []}, {"state": "no_darts"},
])
def test_a_damaged_line_is_not_read(tmp_path, damage):
    p = tmp_path / "auto.jsonl"
    _write(p, {**_auto(), **damage})
    assert al.read(p) == {}


def test_bytes_that_are_not_text_lose_only_their_own_line(tmp_path):
    p = tmp_path / "auto.jsonl"
    p.write_bytes(b"\xff\xfe junk\n[1]\n" + json.dumps(_auto()).encode() + b"\n")
    assert list(al.read(p)) == [1]


def test_missing_file_reads_as_none(tmp_path):
    assert al.read(tmp_path / "no") == {}


def test_a_file_that_cannot_be_read_is_not_read_as_none(tmp_path):
    with pytest.raises(OSError):
        al.read(tmp_path)       # a directory: there, but not readable as a file


def test_the_store_does_not_remember_a_failed_read(tmp_path, monkeypatch):
    p = tmp_path / "auto.jsonl"
    al.append(p, [_auto()], {})
    real = al.read
    broken = [True]

    def read(path):
        if broken[0]:
            raise PermissionError("no")
        return real(path)

    monkeypatch.setattr(al, "read", read)
    store = al.AutoStore(p)
    assert store.lines() == {}
    broken[0] = False
    assert list(store.lines()) == [1]                      # same file, asked again
    al.append(p, [_auto(picture=2)], real(p))
    broken[0] = True
    assert list(store.lines()) == [1]                      # the last good value
    broken[0] = False
    assert list(store.lines()) == [1, 2]


def test_append_writes_only_what_changed(tmp_path):
    p = tmp_path / "data" / "auto.jsonl"
    line = _auto()
    assert al.append(p, [line], {}) == 1
    assert al.append(p, [{**line, "timestamp": 99}], al.read(p)) == 0
    assert len(p.read_text().splitlines()) == 1
    assert al.append(p, [{**line, "state": "open"}, _auto(picture=2)], al.read(p)) == 2
    assert al.read(p)[1]["state"] == "open" and list(al.read(p)) == [1, 2]


def test_nothing_to_write_creates_no_file(tmp_path):
    assert al.append(tmp_path / "auto.jsonl", [], {}) == 0
    assert not (tmp_path / "auto.jsonl").exists()


def test_the_store_reads_again_only_when_the_file_changes(tmp_path, monkeypatch):
    p = tmp_path / "auto.jsonl"
    reads = []
    real = al.read
    monkeypatch.setattr(al, "read", lambda path: reads.append(path) or real(path))
    store = al.AutoStore(p)
    assert store.lines() == {} and store.lines() == {} and len(reads) == 1
    al.append(p, [_auto()], {})
    assert list(store.lines()) == [1] and list(store.lines()) == [1] and len(reads) == 2


# -- what counts ----------------------------------------------------------------

def test_a_line_for_an_older_frame_is_ignored():
    auto = {1: _auto()}
    assert al.current(_round(), auto) == auto
    assert al.current(_round(_dart(1, 1, frame="frames/again.jpg")), auto) == {}


def test_another_rounds_line_is_not_this_rounds():
    assert al.current(_round(_dart(2, 1)), {1: _auto()}) == {}


@pytest.mark.parametrize("new, old", [
    ([_click(2, 2)], []),
    ([_click(1, 2, state="gone")], []),
    ([_click(2, 2), _click(2, 2, state="cleared")], []),
    ([_picture(2, "excluded")], []),
    ([_picture(2, "checked")], []),
    ([_picture(2, "cleared")], []),
    ([], [_old(2)]),
    ([], [_old(2, "excluded")]),
], ids=["labelled", "gone", "cleared dart", "excluded", "checked", "cleared picture",
        "old file", "old file excluded"])
def test_a_person_spoke(tmp_path, new, old):
    assert al.spoken_for(_round(), *_person(tmp_path, new, old)) == {2}


def test_an_inherited_and_usable_picture_is_spoken_for(tmp_path):
    new, old = _person(tmp_path, [_click(1, 1), _click(2, 2)])
    assert al.spoken_for(_round(), new, old) == {1, 2}


def test_words_about_an_older_frame_do_not_count(tmp_path):
    new, old = _person(tmp_path, [_click(2, 2, frame="frames/before.jpg"),
                                  _picture(3, "excluded", frame="frames/before.jpg")],
                       [_old(1, frame="frames/before.jpg")])
    assert al.spoken_for(_round(), new, old) == set()


def test_an_inherited_tip_on_a_picture_nobody_looked_at_is_not_spoken_for(tmp_path):
    new, old = _person(tmp_path, [_click(1, 1)])
    round_ = _round()
    assert dl.resolve(round_, dl.labels_for_round(round_, new, old))[3][0]["from"] == 1
    assert al.spoken_for(round_, new, old) == {1}


def _usable(round_, auto, spoken=frozenset(), new=(), old=(), tmp_path=None):
    said = {} if tmp_path is None else al.person_says(round_, *_person(tmp_path, new, old))
    return al.usable(round_, auto, set(spoken), said)


def _lines(round_, *darts):
    """A labelled line per picture of `round_`, its tips on these darts' recorded places."""
    return {p: _auto(p, round_=round_, tips=[{**TIP, "x": 100.0 * d, "y": 100.0 * d}
                                             for d in range(1, p + 1)])
            for p in darts}


@pytest.mark.parametrize("x, kept", [(110, {}), (105, {1, 2, 3})], ids=["10 px", "5 px"])
def test_a_click_on_an_earlier_picture_decides_the_later_ones(tmp_path, x, kept):
    click = {**_click(1, 1), "tip": {"x": x, "y": 100, "seen": True}}
    got = _usable(_round(), _lines(_round(), 1, 2, 3), new=[click], tmp_path=tmp_path)
    assert {line["picture"] for line in got} == set(kept)


def test_a_dart_gone_by_a_persons_word_leaves_the_pictures_from_there_out(tmp_path):
    got = _usable(_round(), _lines(_round(), 1, 2, 3), new=[_click(1, 2, state="gone")],
                  tmp_path=tmp_path)
    assert [line["picture"] for line in got] == [1]


def test_usable_leaves_out_open_and_spoken():
    round_ = _round(_dart(1, 1), _dart(2, 2), _dart(3, 3), {**_dart(8, 4), "status": "deleted"})
    one, two = ({**TIP, "x": 100.0, "y": 100.0}, {**TIP, "x": 200.0, "y": 200.0})
    auto = {1: _auto(1, tips=[one]), 2: _auto(2, tips=[one, two]),
            3: _auto(3, state="open", reasons=["hidden"]),
            8: _auto(8, state="no_darts", tips=(), round_=round_)}
    assert [l["picture"] for l in _usable(round_, auto, {2})] == [1]


def test_usable_drops_a_line_for_an_older_frame():
    assert _usable(_round(_dart(1, 1, frame="frames/again.jpg")), {1: _auto()}) == []


def test_both_files_are_in_the_snapshot():
    assert {"data/auto_labels.jsonl", "data/auto_answers.jsonl"} <= set(config.STORE_INCLUDE)


# -- the rules -------------------------------------------------------------------

def spot(conf=.7, picture=1, x=50.0, y=50.0, at=None):
    return al.Spot(picture, x, y, conf, at or {picture: (x, y)})


def _never(point, from_picture, to_picture):
    return False


def _always(point, from_picture, to_picture):
    return True


def _answer(u=0, v=0, is_dart_tip=True, tip_visible=True):
    return {"what_is_there": "a dart", "is_dart_tip": is_dart_tip,
            "tip_visible": tip_visible, "x": u, "y": v}


def test_proposals_of_two_models_within_7_px_are_one():
    first, second = [(50, 50, .5), (100, 100, .9)], [(57, 50, .8), (100, 108, .4)]
    assert al.merge_proposals([first, second]) == [(50, 50, .8), (100, 100, .9), (100, 108, .4)]


def test_one_models_own_proposals_are_never_merged():
    both = [(50, 50, .9), (55, 50, .8)]
    assert al.merge_proposals([both]) == both
    assert al.merge_proposals([both, [(56, 50, .95)]]) == [(50, 50, .9), (55, 50, .95)]
    assert al.merge_proposals([]) == []


def test_an_earlier_point_takes_one_proposal_of_a_later_model_nearest_first():
    first, second = [(50, 50, .5)], [(56, 50, .9), (50, 50, .7)]
    assert al.merge_proposals([first, second]) == [(50, 50, .7), (56, 50, .9)]


def test_one_spot_over_three_pictures_is_asked_once():
    spots = al.cluster([1, 2, 3], {1: [(50, 50, .4)], 2: [(52, 50, .9)], 3: [(50, 53, .5)]}, {})
    assert len(spots) == 1 and spots[0].picture == 1 and set(spots[0].at) == {1, 2, 3}
    assert (spots[0].x, spots[0].y, spots[0].conf) == (50, 50, .9)
    assert spots[0].at[2] == (52, 50)


def test_the_order_of_the_pictures_says_which_is_earliest():
    spots = al.cluster([9, 4], {4: [(51, 50, .9)], 9: [(50, 50, .9)]}, {})
    assert [s.picture for s in spots] == [9]


def test_two_darts_close_together_stay_two():
    assert len(al.cluster([1], {1: [(50, 50, .9), (55, 50, .9)]}, {})) == 2


def test_the_nearest_proposal_takes_the_spot_whatever_its_order():
    spots = al.cluster([1, 2], {1: [(50, 50, .5)], 2: [(53, 50, .9), (50, 50, .5)]}, {})
    assert [(s.picture, s.at) for s in spots] == [
        (1, {1: (50, 50), 2: (50, 50)}), (2, {2: (53, 50)})]


def test_a_clicked_tip_owns_6_px():
    known = {1: [(50, 50, True, 1)]}
    assert al.cluster([1], {1: [(55.5, 50, .9)]}, known) == []
    assert len(al.cluster([1], {1: [(56.5, 50, .9)]}, known)) == 1


def test_a_clicked_tip_absorbs_one_proposal_the_nearest():
    known = {1: [(50, 50, True, 1)]}
    proposals = {1: [(55, 50, .9), (51, 50, .9)]}
    spots = al.cluster([1], proposals, known)
    assert [(s.x, s.y) for s in spots] == [(55, 50)]
    # and the second dart beside the click is listed once it is settled
    out = al.picture_tips([1], spots, [SETTLED], known, _never)
    assert [(t["x"], t["by"]) for t in out[1]["tips"]] == [(50, "click"), (55, "haiku")]


def test_a_proposal_on_a_clicked_tip_makes_no_spot_on_that_picture_only():
    spots = al.cluster([1, 2], {1: [(50, 50, .9)], 2: [(52, 50, .9), (90, 90, .9)]},
                       {2: [(50, 50, True, 2)]})
    assert [(s.picture, set(s.at)) for s in spots] == [(1, {1}), (2, {2})]
    assert (spots[1].x, spots[1].y) == (90, 90)


def test_known_tips_say_where_each_click_was_made(tmp_path):
    hidden = _click(2, 2)
    hidden["tip"] = {"x": 200, "y": 210, "seen": False}
    new, old = _person(tmp_path, [_click(1, 1), hidden])
    assert al.known_tips(_round(), new, old) == {
        1: [(100, 100, True, 1)],
        2: [(100, 100, True, 1), (200, 210, False, 2)],
        3: [(100, 100, True, 1), (200, 210, False, 2)]}


@pytest.mark.parametrize("answer, said", [
    (None, "none"),
    (_answer(is_dart_tip=False), "no"),
    (_answer(tip_visible=False), "hidden"),
    # origin (32, 40): enlarged pixel 147.5 is picture pixel 32 + 148 / 8 - 0.5 = 50
    (_answer(147.5, 83.5), "yes"),
    (_answer(147.5 + 24, 83.5), "yes"),        # 3 px away
    (_answer(147.5 + 25, 83.5), "off"),
    (_answer(147.5, 83.5 - 25), "off"),
])
def test_read_answer(answer, said):
    assert al.read_answer(answer, (32, 40), spot()) == said


def test_judge():
    lo, hi = spot(conf=.5), spot(conf=.7)
    assert al.judge(hi, "yes", "none") == "settled"
    assert al.judge(lo, "no", "none") == "not_tip"
    assert al.judge(hi, "no", "no") == "unsure"          # a "no" does not beat a confident model
    assert al.judge(lo, "off", "no") == "not_tip"
    assert al.judge(hi, "hidden", "off") == "hidden" and al.judge(hi, "off", "hidden") == "hidden"
    assert al.judge(hi, "hidden", "none") == "hidden"
    assert al.judge(hi, "off", "yes") == "settled"
    assert al.judge(hi, "off", "none") == "unanswered" and al.judge(hi, "none", "none") == "unanswered"
    assert al.judge(spot(conf=config.AUTO_SURE_CONF), "no", "no") == "unsure"
    assert al.judge(lo, "hidden", "no") == "not_tip"


def test_second_look_only_where_the_first_did_not_settle():
    assert [al.needs_second_look(spot(conf=.7), a)
            for a in ("yes", "no", "off", "hidden", "none")] == [False, True, True, True, False]
    assert not al.needs_second_look(spot(conf=.5), "no")


SETTLED = ("settled", "haiku")
UNSURE = ("unsure", "sonnet")


def test_a_clicked_tip_is_free_and_kept_when_no_model_sees_it():
    known = {2: [(80, 80, True, 2)]}
    out = al.picture_tips([1, 2], [], [], known, _always)
    assert out == {1: {"tips": [], "open": []},
                   2: {"tips": [{"x": 80, "y": 80, "covered": False, "by": "click"}], "open": []}}


def test_an_inherited_click_is_covered_when_the_picture_changed_there():
    asked = []

    def covered(point, from_picture, to_picture):
        asked.append((point, from_picture, to_picture))
        return True

    out = al.picture_tips([1, 2], [], [], {1: [(80, 80, True, 1)], 2: [(80, 80, True, 1)]}, covered)
    assert [t["covered"] for p in (1, 2) for t in out[p]["tips"]] == [False, True]
    assert asked == [((80, 80), 1, 2)]


def test_a_guessed_click_is_always_covered():
    out = al.picture_tips([1], [], [], {1: [(80, 80, False, 1)]}, _never)
    assert out[1]["tips"] == [{"x": 80, "y": 80, "covered": True, "by": "click"}]


def test_a_settled_tip_is_carried_under_a_later_flight():
    out = al.picture_tips([1, 2], [spot(at={1: (50, 50), 2: (52, 51)})], [SETTLED], {}, _always)
    assert out[1]["tips"] == [{"x": 50, "y": 50, "covered": False, "by": "haiku"}]
    assert out[2]["tips"] == [{"x": 50, "y": 50, "covered": True, "by": "haiku"}]


def test_a_carried_tip_uses_the_later_pictures_own_point_when_not_covered():
    s = spot(at={1: (50, 50), 2: (52, 51)})
    out = al.picture_tips([1, 2, 3], [s], [("settled", "sonnet")], {}, _never)
    assert out[2]["tips"] == [{"x": 52, "y": 51, "covered": False, "by": "sonnet"}]
    assert out[3]["tips"] == [{"x": 50, "y": 50, "covered": False, "by": "sonnet"}]


def test_a_tip_is_never_carried_backwards():
    asked = []
    out = al.picture_tips([1, 2], [spot(picture=2)], [SETTLED], {},
                          lambda *a: asked.append(a) or False)
    assert out[1]["tips"] == [] and len(out[2]["tips"]) == 1 and asked == []


def test_a_tip_clicked_on_a_later_picture_is_not_listed_twice_there():
    out = al.picture_tips([1, 2], [spot()], [SETTLED], {2: [(52, 50, True, 2)]}, _never)
    assert [t["by"] for t in out[1]["tips"]] == ["haiku"]
    assert [t["by"] for t in out[2]["tips"]] == ["click"]


def test_a_click_takes_the_place_of_one_settled_tip_within_6_px_the_nearest():
    spots = [spot(x=55.0), spot(x=52.0), spot(x=90.0)]
    out = al.picture_tips([1, 2], spots, [SETTLED] * 3, {2: [(50, 50, True, 2)]}, _never)
    assert [t["x"] for t in out[2]["tips"]] == [50, 55, 90]
    out = al.picture_tips([1, 2], [spot(x=55.0)], [SETTLED], {2: [(50, 50, True, 2)]}, _never)
    assert [t["x"] for t in out[2]["tips"]] == [50]
    out = al.picture_tips([1, 2], [spot(x=56.5)], [SETTLED], {2: [(50, 50, True, 2)]}, _never)
    assert [t["x"] for t in out[2]["tips"]] == [50, 56.5]


def test_an_unsettled_spot_opens_its_picture_and_every_later_one():
    s = spot(picture=2)        # not proposed again on 3 or 4
    for result in ("hidden", "unsure", "unanswered"):
        out = al.picture_tips([1, 2, 3, 4], [s], [(result, "sonnet")], {}, _never)
        assert [out[p]["open"] for p in (1, 2, 3, 4)] == [[], [result], [result], [result]]
        assert all(out[p]["tips"] == [] for p in (1, 2, 3, 4))


def test_the_drop_uses_the_later_pictures_own_point_where_there_is_one():
    s = spot(x=80.0, at={1: (80, 50), 2: (68, 50)})
    out = al.picture_tips([1, 2, 3], [s], [UNSURE], {1: [(50, 50, False, 1)],
                          2: [(50, 50, False, 1)], 3: [(50, 50, False, 1)]}, _never)
    assert [out[p]["open"] for p in (1, 2, 3)] == [["unsure"], [], ["unsure"]]


def test_an_unsettled_spot_clicked_later_opens_nothing_there():
    known = {p: [(52, 50, True, 2)] for p in (2, 3)}
    out = al.picture_tips([1, 2, 3], [spot()], [UNSURE], known, _never)
    assert [out[p]["open"] for p in (1, 2, 3)] == [["unsure"], [], []]


def test_a_click_answers_one_carried_spot_and_none_the_picture_proposed():
    clicked = {2: [(50, 50, True, 2)]}
    two = [spot(x=52.0), spot(x=55.0)]            # neither proposed on picture 2
    out = al.picture_tips([1, 2], two, [UNSURE, ("hidden", "sonnet")], clicked, _never)
    assert out[2]["open"] == ["hidden"]
    proposed = spot(x=55.0, at={1: (55, 50), 2: (55, 50)})
    out = al.picture_tips([1, 2], [proposed], [UNSURE], clicked, _never)
    assert out[2]["open"] == ["unsure"]


@pytest.mark.parametrize("result", ["settled", "unsure"])
def test_a_click_does_not_take_a_spot_it_was_beside_from_the_start(result):
    known = {p: [(50, 50, True, 1)] for p in (1, 2)}
    spots = al.cluster([1, 2], {1: [(50, 50, .9), (55, 50, .9)], 2: [(50, 50, .9)]}, known)
    assert [(s.x, set(s.at)) for s in spots] == [(55, {1})]
    out = al.picture_tips([1, 2], spots, [(result, "haiku")], known, _never)
    if result == "settled":
        assert [t["x"] for t in out[2]["tips"]] == [50, 55]
    else:
        assert out[2]["open"] == [result]


def test_a_click_takes_a_settled_spot_before_a_nearer_unsettled_one():
    spots = [spot(x=51.0), spot(x=55.0)]
    out = al.picture_tips([1, 2], spots, [UNSURE, SETTLED], {2: [(50, 50, True, 2)]}, _never)
    assert [t["x"] for t in out[2]["tips"]] == [50] and out[2]["open"] == ["unsure"]


def test_a_spot_that_is_not_a_tip_leaves_nothing():
    out = al.picture_tips([1], [spot()], [("not_tip", "haiku")], {}, _never)
    assert out == {1: {"tips": [], "open": []}}


def test_open_reasons_are_listed_once_and_in_the_specs_order():
    spots = [spot(x=50), spot(x=200), spot(x=300), spot(x=400)]
    verdicts = [("unanswered", "sonnet"), UNSURE, ("hidden", "sonnet"), UNSURE]
    out = al.picture_tips([1], spots, verdicts, {}, _never)
    assert out[1]["open"] == ["hidden", "unsure", "unanswered"]


def _settled_and_stray(covered, stray_x=64.0, stray=UNSURE):
    spots = [spot(), spot(picture=2, x=stray_x)]
    return al.picture_tips([1, 2], spots, [SETTLED, stray], {}, covered)


def test_an_unsettled_spot_14_px_from_a_covered_tip_is_dropped():
    for result in ("hidden", "unsure"):
        out = _settled_and_stray(_always, stray=(result, "sonnet"))
        assert out[2]["open"] == [] and len(out[2]["tips"]) == 1
    assert _settled_and_stray(_always, stray_x=71.0)[2]["open"] == ["unsure"]


def test_an_unanswered_spot_is_never_dropped():
    # no label may rest on a missing answer
    out = _settled_and_stray(_always, stray=("unanswered", "sonnet"))
    assert out[2]["open"] == ["unanswered"]
    out = al.picture_tips([1], [spot(x=64.0)], [("unanswered", "haiku")],
                          {1: [(50, 50, False, 1)]}, _never)
    assert out[1]["open"] == ["unanswered"]


def test_the_same_spot_near_an_uncovered_tip_stays_open():
    assert _settled_and_stray(_never)[2]["open"] == ["unsure"]


def test_an_unsettled_spot_near_a_covered_click_is_dropped():
    out = al.picture_tips([1], [spot(x=64.0)], [UNSURE], {1: [(50, 50, False, 1)]}, _never)
    assert out[1]["open"] == []


def test_verdict():
    t = {"x": 50, "y": 50, "covered": False, "by": "haiku"}
    ok = {"every_dart_marked": True, "every_ring_has_a_dart": True}
    assert al.verdict([t], [], ok) == ("labelled", [])
    assert al.verdict([], [], ok) == ("no_darts", [])
    assert al.verdict([t], [], {**ok, "every_dart_marked": False}) == ("open", ["unmarked"])
    assert al.verdict([t], [], {**ok, "every_ring_has_a_dart": False}) == ("open", ["unsure"])
    assert al.verdict([t], [], None) == ("open", ["unanswered"])
    assert al.verdict([t], ["hidden"], None) == ("open", ["hidden"])
    assert al.verdict([t], ["unanswered"], {**ok, "every_dart_marked": False}) == (
        "open", ["unmarked", "unanswered"])


# -- one dart, two tips ----------------------------------------------------------

def _carried_beside_own(distance, covered=_never, verdicts=(SETTLED, SETTLED)):
    """A tip from picture 1 carried to picture 2, which proposed its own `distance` px on."""
    spots = [spot(), spot(picture=2, x=50.0 + distance)]
    return al.picture_tips([1, 2], spots, list(verdicts), {}, covered)


@pytest.mark.parametrize("distance", [3.6, 6.0])
@pytest.mark.parametrize("covered", [_never, _always])
def test_a_carried_tip_within_6_px_of_the_pictures_own_is_the_same_dart(distance, covered):
    out = _carried_beside_own(distance, covered)
    assert [t["x"] for t in out[1]["tips"]] == [50]
    assert [t["x"] for t in out[2]["tips"]] == [50 + distance] and out[2]["open"] == []


@pytest.mark.parametrize("distance", [6.5, 12.0])
def test_a_carried_tip_6_to_12_px_from_the_pictures_own_cannot_be_told(distance):
    out = _carried_beside_own(distance, _always)
    assert sorted(t["x"] for t in out[2]["tips"]) == [50, 50 + distance]
    assert out[2]["open"] == ["unsure"] and out[1]["open"] == []


def test_a_carried_tip_over_12_px_from_the_pictures_own_is_another_dart():
    out = _carried_beside_own(12.5)
    assert len(out[2]["tips"]) == 2 and out[2]["open"] == []


def test_one_own_tip_stands_for_one_carried_tip_the_nearest():
    spots = [spot(x=45.0), spot(x=54.0), spot(picture=2, x=50.0)]
    out = al.picture_tips([1, 2], spots, [SETTLED] * 3, {}, _never)
    assert sorted(t["x"] for t in out[2]["tips"]) == [45, 50]
    assert out[2]["open"] == ["unsure"]        # the one left over is 5 px from it


def test_two_tips_the_picture_proposed_stay_two_however_close():
    both = {1: (50, 50), 2: (50, 50)}
    near = {1: (54, 50), 2: (54, 50)}
    spots = [spot(at=both), spot(x=54.0, at=near)]
    out = al.picture_tips([1, 2], spots, [SETTLED] * 2, {}, _never)
    assert [(len(out[p]["tips"]), out[p]["open"]) for p in (1, 2)] == [(2, []), (2, [])]


def test_an_own_spot_that_is_not_settled_takes_no_carried_tip():
    out = _carried_beside_own(4.0, verdicts=(SETTLED, UNSURE))
    assert [t["x"] for t in out[2]["tips"]] == [50] and out[2]["open"] == ["unsure"]


# -- what the record says ---------------------------------------------------------

def _at(*points):
    return [{"x": x, "y": y, "covered": False, "by": "haiku"} for x, y in points]


def test_a_dart_of_the_record_with_no_tip_near_it_is_missed():
    round_ = _round()             # dart i is recorded at (100 i, 100 i)
    assert al.record_doubts(round_, 2, []) == {"record"}
    assert al.record_doubts(round_, 2, _at((100, 100), (200, 212))) == set()
    assert al.record_doubts(round_, 2, _at((100, 100), (200, 213))) == {"record"}


def test_one_tip_does_not_answer_for_two_recorded_darts():
    round_ = _round(_dart(1, 1), {**_dart(2, 2), "tip_x": 105.0, "tip_y": 100.0})
    assert al.record_doubts(round_, 2, _at((102, 100), (300, 300))) == {"record"}


def test_a_dart_added_by_hand_only_counts():
    added = {**_dart(2, 2, frame=None), "frame_path": None, "tip_x": None, "tip_y": None}
    round_ = _round(_dart(1, 1), added, _dart(3, 3))
    assert al.record_doubts(round_, 3, _at((100, 100), (300, 300))) == {"record"}
    assert al.record_doubts(round_, 3, _at((100, 100), (300, 300), (9, 9))) == set()


def test_a_deleted_dart_is_no_dart_of_the_record():
    false = {**_dart(2, 2), "status": "deleted", "position": None}
    round_ = _round(_dart(1, 1), false, _dart(3, 2))
    assert al.record_doubts(round_, 3, _at((100, 100), (300, 300))) == set()
    assert al.record_doubts(round_, 2, _at((100, 100))) == set()  # the false dart's picture
    assert al.record_doubts(round_, 3, _at((100, 100), (300, 300), (309, 300))) == {
        "record", "unsure"}


@pytest.mark.parametrize("extra", [(112, 100), (113, 100), (400, 400)])
def test_more_tips_than_recorded_darts_are_withheld_however_far_apart(extra):
    said = al.record_doubts(_round(), 1, _at((100, 100), extra))
    assert said == ({"record", "unsure"} if extra == (112, 100) else {"record"})


def test_two_close_tips_that_two_recorded_darts_back_are_no_doubt():
    round_ = _round(_dart(1, 1), {**_dart(2, 2), "tip_x": 109.0, "tip_y": 100.0})
    assert al.record_doubts(round_, 2, _at((100, 100), (109, 100))) == set()


def test_two_close_tips_beside_a_dart_added_by_hand_are_doubted():
    # the added dart is not marked and the other one is marked twice: the numbers agree
    added = {**_dart(2, 2, frame=None), "frame_path": None, "tip_x": None, "tip_y": None}
    round_ = _round(added, _dart(1, 1), _dart(3, 3))
    tips = _at((100, 100), (109, 100), (300, 300))
    assert al.record_doubts(round_, 3, tips) == {"unsure"}


def test_usable_leaves_out_a_line_the_record_contradicts_now():
    line = _auto(1, tips=[{**TIP, "x": 100.0, "y": 100.0}])
    assert _usable(_round(_dart(1, 1)), {1: line}) == [line]
    added = {**_dart(2, 1, frame=None), "frame_path": None, "tip_x": None, "tip_y": None}
    assert _usable(_round(added, _dart(1, 2)), {1: line}) == []
    moved = {**_dart(1, 1), "tip_x": 200.0}
    assert _usable(_round(moved), {1: line}) == []


@pytest.mark.parametrize("darts", [1, 2])
def test_a_round_without_three_darts_is_short(darts):
    # the scorer may have missed a dart that no picture shows the tip of
    all_ = [_dart(i, i) for i in range(1, darts + 1)]
    line = _auto(1, tips=[{**TIP, "x": 100.0, "y": 100.0}])
    assert al.record_doubts(_round(*all_, full=False), 1, line["tips"]) == {"short"}
    assert _usable(_round(*all_, full=False), {1: line}) == []
    assert not al.stands(_round(*all_, full=False), line, {})


def test_a_deleted_dart_does_not_make_a_round_full():
    deleted = {**_dart(3, 3), "status": "deleted"}
    line = _auto(1, tips=[{**TIP, "x": 100.0, "y": 100.0}])
    assert al.record_doubts(_round(_dart(1, 1), _dart(2, 2), deleted, full=False), 1,
                            line["tips"]) == {"short"}


@pytest.mark.parametrize("place, short", [(3, [1, 2]), (2, [1])],
                         ids=["placed last", "placed where it was thrown"])
def test_a_dart_added_by_hand_after_a_picture_leaves_it_short(place, short):
    # it may already be on that picture, hidden, and nothing else would notice
    places = [p for p in (1, 2, 3) if p != place]
    by_hand = {**_dart(3, place), "frame_path": None, "tip_x": None, "tip_y": None}
    round_ = _round(_dart(1, places[0]), _dart(2, places[1]), by_hand, full=False)
    tips = [{**TIP, "x": 100.0, "y": 100.0}]
    got = [p["picture"] for p in dl.pictures(round_)
           if "short" in al.record_doubts(round_, p["picture"], tips)]
    assert got == short


def test_an_added_dart_that_is_deleted_again_leaves_nothing_short():
    gone = {**_dart(9, 9), "frame_path": None, "tip_x": None, "status": "deleted"}
    round_ = _round(_dart(1, 1), _dart(2, 2), _dart(3, 3), gone)
    assert al.record_doubts(round_, 1, [{**TIP, "x": 100.0, "y": 100.0}]) == set()


@pytest.mark.parametrize("reasons, listed", [
    (["short"], False),
    (["record", "short"], True),
    (["hidden", "short"], True),
    (["unsure", "short"], False),
])
def test_short_hides_nothing_from_the_owner(reasons, listed):
    assert al.for_the_owner(_auto(state="open", reasons=reasons)) is listed


def test_the_list_takes_a_record_case_of_a_short_round_and_not_a_merely_short_one(played):
    quiet, ids = played.round(2)
    played.line(quiet, ids[1], tips=2, reasons=["short"])
    finished, ids = played.round(2)
    played.line(finished, ids[1], tips=2, state="labelled")
    record, ids = played.round(2)
    played.line(record, ids[1], tips=3, reasons=["record", "short"])
    assert played.listed() == [(record, "record")]


def test_record_is_the_first_reason():
    assert al.REASONS[0] == "record"
    t = _at((50, 50))
    assert al.verdict(t, ["record"], None) == ("open", ["record"])
    assert al.verdict(t, ["hidden", "record"], None) == ("open", ["record", "hidden"])


def _two_carried(distance, verdicts=(SETTLED, SETTLED)):
    """Picture 3 proposes neither of two spots, begun on pictures 1 and 2."""
    spots = [spot(), spot(picture=2, x=50.0 + distance)]
    return al.picture_tips([1, 2, 3], spots, list(verdicts), {}, _always)[3]


@pytest.mark.parametrize("distance", [3.6, 6.0])
def test_of_two_carried_tips_within_6_px_the_later_begun_one_stays(distance):
    out = _two_carried(distance)
    assert [t["x"] for t in out["tips"]] == [50 + distance] and out["open"] == []


@pytest.mark.parametrize("distance", [6.5, 12.0])
def test_two_carried_tips_6_to_12_px_apart_cannot_be_told(distance):
    out = _two_carried(distance)
    assert [t["x"] for t in out["tips"]] == [50, 50 + distance] and out["open"] == ["unsure"]


def test_two_carried_tips_over_12_px_apart_are_two_darts():
    out = _two_carried(12.5)
    assert len(out["tips"]) == 2 and out["open"] == []


def test_a_dart_that_was_three_spots_gets_one_tip():
    spots = [spot(), spot(picture=2, x=54.0), spot(picture=3, x=58.0)]
    out = al.picture_tips([1, 2, 3, 4], spots, [SETTLED] * 3, {}, _always)
    assert [(t["x"], out[4]["open"]) for t in out[4]["tips"]] == [(58, [])]


def test_one_later_carried_tip_stands_for_one_earlier_one():
    spots = [spot(x=45.0), spot(x=54.0), spot(picture=2, x=50.0)]
    out = al.picture_tips([1, 2, 3], spots, [SETTLED] * 3, {}, _always)
    assert [t["x"] for t in out[3]["tips"]] == [45, 50] and out[3]["open"] == ["unsure"]


@pytest.mark.parametrize("distance", [5.0, 10.0])
@pytest.mark.parametrize("first, second", [
    ((1,), (1,)),            # side by side on the first picture, neither proposed again
    ((1,), (1, 2)),          # later pictures propose only one
    ((1, 2), (2,)),          # side by side first on picture 2
    ((1, 3), (2, 3)),        # side by side only after the pictures looked at
])
def test_two_spots_ever_proposed_side_by_side_stay_two(distance, first, second):
    a = spot(picture=first[0], at={p: (50.0, 50.0) for p in first})
    b = spot(picture=second[0], x=50.0 + distance,
             at={p: (50.0 + distance, 50.0) for p in second})
    out = al.picture_tips([1, 2, 3, 4], [a, b], [SETTLED] * 2, {}, _always)
    for picture in range(second[0], 5):
        assert (len(out[picture]["tips"]), out[picture]["open"]) == (2, []), picture


@pytest.mark.parametrize("reasons, listed", [
    (["record"], True),
    (["hidden"], True),
    (["record", "hidden"], True),
    (["hidden", "unmarked", "unsure"], True),
    (["record", "unsure"], False),       # the tip was not settled
    (["record", "unmarked"], False),
    (["unsure"], False),
    (["unmarked"], False),
    (["unanswered"], False),
])
def test_what_is_for_the_owner(reasons, listed):
    assert al.for_the_owner(_auto(state="open", reasons=reasons)) is listed


def test_a_labelled_picture_is_not_for_the_owner():
    assert not al.for_the_owner(_auto())
    assert not al.for_the_owner(_auto(state="no_darts", tips=()))


# -- the list for the owner -----------------------------------------------------


class Played:
    """A real record with automatic lines and the owner's labels beside it."""

    def __init__(self, tmp_path):
        self.rec = Record(tmp_path / "r.db")
        self.session = self.rec.start_session("w.pt", "tip")
        self.labels = tmp_path / "dart_labels.jsonl"
        self.store = dl.LabelStore(self.labels, tmp_path / "play_labels.jsonl")
        self.auto = {}

    def round(self, darts=3):
        """(round id, dart ids); dart i's recorded tip is `_place(i)`."""
        rid = self.rec.start_round(self.session)
        ids = [self.rec.add_scored_dart(
            rid, segment="S20", tip=_place(i), yolo_confidence=0.9, geo_confidence=1.0,
            geo_agrees=True, frame_path=f"frames/{rid}_{i}.jpg")["id"] for i in range(darts)]
        return rid, ids

    def line(self, round_id, picture, state="open", tips=1, reasons=()):
        """An automatic line for a picture, `tips` of them on the first darts' places."""
        points = [{"x": _place(i)[0], "y": _place(i)[1], "covered": False, "by": "haiku"}
                  for i in range(tips)]
        self.auto[picture] = al.make_line(self.rec.label_round(round_id), picture, (W, H),
                                          state, points, list(reasons), [], 1.0)

    def label(self, round_id, picture, *darts, state=None):
        """The owner's save on one picture: these darts' tips, or the picture's state."""
        body = {"width": W, "height": H, "picture": state,
                "darts": [{"dart_id": d, "state": "labelled", "tip": [100, 100, True],
                           "tail": "none"} for d in darts]}
        dl.save(self.labels, self.rec.label_round(round_id), picture, body)

    def list(self):
        return al.needs_you(self.rec.label_rounds(), self.store, self.auto)

    def listed(self):
        return [(r["id"], r["reason"]) for r in self.list()["rounds"]]


def _place(i):
    return (100.0 + 100 * i, 200.0)


@pytest.fixture
def played(tmp_path):
    p = Played(tmp_path)
    yield p
    p.rec.close()


def test_a_false_dart_in_the_record_is_found_and_deleting_it_takes_the_round_off(played):
    rid, (a, false, c) = played.round()
    # the pictures show darts 0 and 2 only
    for picture, seen in ((false, [0]), (c, [0, 2])):
        played.line(rid, picture, reasons=["record"])
        played.auto[picture]["tips"] = [
            {"x": _place(i)[0], "y": _place(i)[1], "covered": False, "by": "haiku"} for i in seen]
    got = played.list()
    assert got == {"filter": "needs_you", "more": 0,
                   "counts": {"rounds": 1, "darts": 3, "labelled": 0},
                   "rounds": [{"id": rid, "session_id": played.session, "number": 1,
                               "pictures": 3, "labelled": 0, "of": 3,
                               "status": "unlabelled", "reason": "record"}]}
    played.rec.delete(false)
    assert played.listed() == []


def test_a_dart_the_scorer_missed_is_found(played):
    rid, ids = played.round(2)
    played.line(rid, ids[1], tips=3, reasons=["record"])
    assert played.listed() == [(rid, "record")]


@pytest.mark.parametrize("state, tips", [("labelled", 3), ("no_darts", 0)])
def test_a_label_the_record_later_contradicts_is_listed(played, state, tips):
    rid, ids = played.round(3 if tips else 1)
    if not tips:
        played.rec.delete(ids[0])
    played.line(rid, ids[-1], state=state, tips=tips)
    assert played.listed() == []
    if tips:
        played.rec.delete(ids[1])
    else:
        played.rec.restore(ids[0])
    assert played.listed() == [(rid, "record")]


def test_unsure_and_unmarked_pictures_are_never_listed(played):
    # the record disagrees in every one, and that is not all that is wrong
    for reasons in (["unsure"], ["unmarked"], ["unanswered"], ["unmarked", "unsure"],
                    ["record", "unsure"], ["record", "unmarked"]):
        rid, ids = played.round()
        played.line(rid, ids[2], tips=2, reasons=reasons)
    assert played.listed() == []


def test_a_dart_added_by_hand_next_to_another_takes_the_round_off(played):
    # the added dart has no point, so the record cannot back both tips: that is
    # "unsure" alone, and nothing is left for the owner to fix
    rid, ids = played.round(1)
    played.line(rid, ids[0], reasons=["record"])
    x, y = _place(0)
    played.auto[ids[0]]["tips"] = [{"x": x + dx, "y": y, "covered": False, "by": "haiku"}
                                   for dx in (0, 5)]
    assert played.listed() == [(rid, "record")]
    played.rec.add_missed_dart(rid, "S20", position=1, frame_path=None)
    assert played.listed() == []


def test_order_is_newest_round_first_whatever_the_reason(played):
    made = []
    for reason in ("hidden", "record", "hidden", "record"):
        rid, ids = played.round()
        played.line(rid, ids[2], tips=2, reasons=[reason])
        made.append(rid)
    got = played.list()
    assert [r["id"] for r in got["rounds"]] == made[::-1]
    assert [r["reason"] for r in got["rounds"]] == ["record", "hidden", "record", "hidden"]


@pytest.mark.parametrize("state", ["open", "labelled"])
def test_darts_scored_a_moment_after_the_picture_are_no_record_case(played, state):
    rid, ids = played.round()                   # all three show on the first picture
    played.line(rid, ids[0], tips=3, state=state,
                reasons=["record"] if state == "open" else [])
    assert played.listed() == []
    played.rec.delete(ids[2])                   # now one tip is nobody's
    assert played.listed() == [(rid, "record")]


def test_a_further_tip_is_one_other_darts_only(played):
    rid, ids = played.round(2)
    played.line(rid, ids[0], tips=2, reasons=["record"])
    x, y = _place(1)
    played.auto[ids[0]]["tips"].append({"x": x + 8, "y": y, "covered": False, "by": "haiku"})
    assert played.listed() == [(rid, "record")]


def test_every_dart_of_the_picture_needs_its_own_tip(played):
    rid, ids = played.round()
    played.line(rid, ids[1], tips=1, reasons=["record"])
    x, y = _place(2)                            # the third dart, but not the second
    played.auto[ids[1]]["tips"].append({"x": x, "y": y, "covered": False, "by": "haiku"})
    assert played.listed() == [(rid, "record")]


@pytest.mark.parametrize("position", [1, 3], ids=["in the picture", "thrown after it"])
def test_a_missed_dart_added_by_hand_stands_for_one_further_tip(played, position):
    rid, ids = played.round(2)
    played.line(rid, ids[1], tips=3, reasons=["record"])
    assert played.listed() == [(rid, "record")]
    played.rec.add_missed_dart(rid, "s20", position=position)
    assert played.listed() == []


def test_one_hand_added_dart_does_not_stand_for_two_tips(played):
    rid, ids = played.round(1)
    played.line(rid, ids[0], tips=3, reasons=["record"])
    played.rec.add_missed_dart(rid, "s20", position=2)
    assert played.listed() == [(rid, "record")]


def test_a_hand_added_dart_of_the_picture_needs_a_tip(played):
    rid, ids = played.round(1)
    played.rec.add_missed_dart(rid, "s20", position=1)
    played.line(rid, ids[0], tips=1, reasons=["record"])
    assert played.listed() == [(rid, "record")]


def test_a_round_with_both_reasons_shows_the_record(played):
    rid, ids = played.round()
    played.line(rid, ids[0], reasons=["hidden"])
    played.line(rid, ids[2], tips=2, reasons=["record"])
    assert played.listed() == [(rid, "record")]


def test_a_round_leaves_when_labelled_or_its_open_pictures_are_skipped(played):
    skipped, ids = played.round()
    played.line(skipped, ids[0], tips=0, reasons=["hidden"])
    played.line(skipped, ids[1], tips=1, reasons=["hidden"])
    labelled, (a, b, gone) = played.round()
    played.line(labelled, gone, tips=1, reasons=["hidden"])
    played.rec.delete(gone)  # its picture stays, and nobody speaks of it
    assert played.listed() == [(labelled, "hidden"), (skipped, "hidden")]

    played.label(skipped, ids[0], state="excluded")
    assert played.listed() == [(labelled, "hidden"), (skipped, "hidden")]
    played.label(skipped, ids[1], state="excluded")
    assert played.listed() == [(labelled, "hidden")]

    played.label(labelled, a, a)
    assert played.listed() == [(labelled, "hidden")]
    played.label(labelled, b, b)
    assert played.listed() == []


def test_a_line_for_a_picture_taken_again_is_not_listed(played):
    rid, ids = played.round()
    played.line(rid, ids[0], reasons=["hidden"])
    played.auto[ids[0]]["frame"] = "frames/before.jpg"
    assert played.listed() == []


def test_the_list_stops_at_30_and_says_how_many_more(played):
    made = []
    for _ in range(33):
        rid, ids = played.round(1)
        played.line(rid, ids[0], tips=0, reasons=["hidden"])
        made.append(rid)
    got = played.list()
    assert [r["id"] for r in got["rounds"]] == made[::-1][:30]
    assert got["more"] == 3
    assert got["counts"] == {"rounds": 30, "darts": 30, "labelled": 0}


@pytest.mark.parametrize("word", ["click", "gone"])
def test_a_line_a_persons_word_contradicts_is_not_a_record_case(played, word):
    rid, (a, b, c) = played.round()
    played.line(rid, c, tips=2, reasons=["record"])      # the record holds three
    assert played.listed() == [(rid, "record")]
    if word == "click":                                  # 100 px from the line's tip
        played.label(rid, a, a)
    else:
        dl.save(played.labels, played.rec.label_round(rid), b,
                {"width": W, "height": H, "picture": None,
                 "darts": [{"dart_id": a, "state": "gone"}]})
    assert played.listed() == []


def test_a_hidden_tip_is_not_listed_where_a_dart_is_said_to_be_gone(played):
    rid, (a, b, c) = played.round()
    played.line(rid, c, tips=2, reasons=["hidden"])
    assert played.listed() == [(rid, "hidden")]
    dl.save(played.labels, played.rec.label_round(rid), b,
            {"width": W, "height": H, "picture": None,
             "darts": [{"dart_id": a, "state": "gone"}]})
    assert played.listed() == []


def test_a_round_whose_only_words_are_an_old_label_is_read_with_them(played):
    rid, (a, b) = played.round(2)
    for picture in (a, b):
        played.line(rid, picture, tips=0, reasons=["hidden"])
    assert played.listed() == [(rid, "hidden")]
    frames = {p["picture"]: p["frame"] for p in dl.pictures(played.rec.label_round(rid))}
    _write(played.labels.with_name("play_labels.jsonl"),
           *[{**_old(p, "excluded"), "round_id": rid, "frame": frames[p]} for p in (a, b)])
    assert played.listed() == []


def test_a_round_whose_only_word_is_a_cleared_picture_is_read_with_it(played):
    rid, (a,) = played.round(1)
    played.line(rid, a, tips=0, reasons=["hidden"])
    played.label(rid, a, state="cleared")
    assert played.listed() == []


def test_the_queue_of_the_labels_does_not_serve_the_list(played):
    assert "needs_you" in dl.FILTERS
    for rounds in ([], [played.rec.label_round(played.round()[0])]):
        with pytest.raises(dl.LabelError):
            dl.queue(rounds, played.store, "needs_you")
