import json

import pytest

from dartscorer import autolabels as al
from dartscorer import config
from dartscorer import dartlabels as dl
from dartscorer import playlabels as pl

W, H = 600, 570


def _dart(i, pos, frame=None):
    return {"id": i, "position": pos, "status": "confirmed",
            "frame_path": frame or f"frames/f{i}.jpg", "created_at": 1000.0 + i,
            "tip_x": 100.0 * i, "tip_y": 100.0 * i, "segment": "S1", "name": f"d{i}"}


def _round(*darts):
    return {"id": 4, "session_id": 7, "number": 1, "started_at": 1.0,
            "session_started_at": 0.5,
            "darts": list(darts) or [_dart(1, 1), _dart(2, 2), _dart(3, 3)]}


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
    {"timestamp": None},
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


def test_usable_leaves_out_open_and_spoken():
    round_ = _round(_dart(1, 1), _dart(2, 2), _dart(3, 3), _dart(8, 4))
    auto = {1: _auto(1), 2: _auto(2), 3: _auto(3, state="open", reasons=["hidden"]),
            8: _auto(8, state="no_darts", tips=(), round_=round_)}
    assert [l["picture"] for l in al.usable(round_, auto, {2})] == [1]


def test_usable_drops_a_line_for_an_older_frame():
    assert al.usable(_round(_dart(1, 1, frame="frames/again.jpg")), {1: _auto()}, set()) == []


def test_both_files_are_in_the_snapshot():
    assert {"data/auto_labels.jsonl", "data/auto_answers.jsonl"} <= set(config.STORE_INCLUDE)
