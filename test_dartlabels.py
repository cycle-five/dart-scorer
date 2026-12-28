import json

from dartscorer import dartlabels as dl

W, H = 600, 570


def _dart(i, pos, status="confirmed", frame=True, tip=None, round_id=1):
    d = {"id": i, "position": None if status == "deleted" else pos, "status": status,
         "frame_path": f"frames/f{i}.jpg" if frame else None, "created_at": 1000.0 + i,
         "tip_x": tip[0] if tip else None, "tip_y": tip[1] if tip else None,
         "segment": "S1", "name": f"d{i}", "model_segment": "S1", "model_name": "x", "flag": None}
    return d


def _round(darts):
    return {"id": 1, "session_id": 7, "number": 1, "started_at": 1.0,
            "session_started_at": 0.5, "darts": darts}


def _line(dart_id, picture, tip=(100, 100, True), tail=None, state="labelled", seg=None,
          frame=None):
    ln = {"kind": "dart", "dart_id": dart_id, "picture": picture, "round_id": 1,
          "session_id": 7, "frame": frame or f"frames/f{picture}.jpg",
          "taken_at": 1000.0 + picture, "width": W, "height": H, "state": state,
          "segment": seg, "source": "click", "timestamp": 5.0}
    if state == "labelled":
        ln["tip"] = {"x": tip[0], "y": tip[1], "seen": tip[2]}
        if tail == "none":
            ln["tail"] = {"none": True}
        elif tail is not None:
            ln["tail"] = {"x": tail[0], "y": tail[1], "seen": tail[2]}
        else:
            ln["tail"] = None
    return ln


def _pic(picture, state="checked"):
    return {"kind": "picture", "picture": picture, "round_id": 1, "session_id": 7,
            "frame": f"frames/f{picture}.jpg", "taken_at": 1000.0 + picture,
            "width": W, "height": H, "state": state, "timestamp": 6.0}


def _labels(*lines):
    out = {"darts": {}, "pictures": {}, "cleared": {"darts": set(), "pictures": set()}}
    for ln in lines:
        if ln["kind"] == "dart":
            out["darts"][(ln["dart_id"], ln["picture"])] = ln
        else:
            out["pictures"][ln["picture"]] = ln
    return out


def _three():
    return _round([_dart(1, 1, tip=(100, 100)), _dart(2, 2, tip=(200, 200)),
                   _dart(3, 3, tip=(300, 300))])


def test_read_keeps_newest_line_per_key_and_drops_cleared(tmp_path):
    p = tmp_path / "dart_labels.jsonl"
    assert dl.read(p) == _labels()
    good1 = _line(1, 1, tip=(10, 10, True))
    good2 = _line(1, 1, tip=(20, 20, False), tail=(30, 30, True))
    cleared = _line(2, 2, state="cleared")
    lines = [
        json.dumps(good1), json.dumps(_line(2, 2)), json.dumps(good2), json.dumps(cleared),
        json.dumps(_line(3, 3, tip=(W + 5, 10, True))),             # outside the picture
        json.dumps({**_line(4, 4), "tip": None}),                   # labelled, no tip
        json.dumps({**_line(5, 5), "kind": "mystery"}),             # unknown kind
        json.dumps(_pic(1)), json.dumps(_pic(2, "excluded")), json.dumps(_pic(2, "cleared")),
        '{"kind": "dart", "dart_id": 9,',                           # torn
    ]
    p.write_text("\n".join(lines), encoding="utf-8")
    got = dl.read(p)
    assert list(got["darts"]) == [(1, 1)]
    assert got["darts"][(1, 1)]["tip"] == {"x": 20, "y": 20, "seen": False}
    assert list(got["pictures"]) == [1]
    assert got["cleared"] == {"darts": {(2, 2)}, "pictures": {2}}


def test_pictures_are_frame_darts_in_id_order_with_phantoms_marked():
    r = _round([_dart(1, 1), _dart(2, 2, frame=False), _dart(3, 0, status="deleted"),
                _dart(4, 3)])
    got = dl.pictures(r)
    assert [(g["picture"], g["phantom"], g["position"]) for g in got] == \
        [(1, False, 1), (3, True, None), (4, False, 3)]
    assert got[0] == {"picture": 1, "frame": "frames/f1.jpg", "phantom": False,
                      "position": 1, "taken_at": 1001.0}


def test_resolve_inherits_forward_only():
    r = _three()
    labels = _labels(_line(1, 1, (11, 11, True)), _line(2, 2, (22, 22, True)),
                     _line(3, 3, (33, 33, True)))
    got = dl.resolve(r, labels)
    assert [(e["dart_id"], e["from"]) for e in got[3]] == [(1, 1), (2, 2), (3, 3)]
    assert [(e["dart_id"], e["from"]) for e in got[1]] == [(1, 1)]
    assert got[3][0]["tip"] == {"x": 11, "y": 11, "seen": True}
    labels = _labels(_line(1, 3, (5, 5, True)))
    got = dl.resolve(r, labels)
    assert got[1][0]["from"] is None and got[2][0]["from"] is None
    assert got[3][0]["from"] == 3
    assert got[1][0]["state"] is None and got[1][0]["tip"] is None


def test_resolve_reclick_on_a_later_picture_wins_from_there_on():
    r = _three()
    labels = _labels(_line(1, 1, (11, 11, True)), _line(1, 2, (12, 12, False)))
    got = dl.resolve(r, labels)
    assert got[1][0]["from"] == 1
    assert got[2][0]["from"] == 2 and got[2][0]["tip"]["seen"] is False
    assert got[3][0]["from"] == 2


def test_gone_removes_the_dart_from_that_picture_on():
    r = _three()
    labels = _labels(_line(1, 1), _line(1, 2, state="gone"))
    got = dl.resolve(r, labels)
    assert [e["dart_id"] for e in got[1]] == [1]
    assert [e["dart_id"] for e in got[2]] == [2]
    assert [e["dart_id"] for e in got[3]] == [2, 3]


def test_phantom_picture_holds_live_darts_with_smaller_ids_only():
    r = _round([_dart(1, 1), _dart(2, 0, status="deleted"), _dart(3, 2)])
    got = dl.resolve(r, _labels())
    assert [e["dart_id"] for e in got[2]] == [1]
    assert [e["dart_id"] for e in got[3]] == [1, 3]
    assert [e["dart_id"] for e in got[1]] == [1]


def test_added_dart_without_a_frame_joins_later_pictures_by_position():
    r = _round([_dart(1, 1), _dart(2, 2, frame=False), _dart(3, 3)])
    got = dl.resolve(r, _labels())
    assert [e["dart_id"] for e in got[3]] == [1, 2, 3]
    assert dl.home_picture(r, _labels(), 2) == 3
    assert dl.home_picture(r, _labels(), 1) == 1
    r2 = _round([_dart(1, 1), _dart(2, 2, frame=False)])
    st = dl.status(r2, _labels())
    assert st["darts"][2] == "no_picture" and st["of"] == 1
    assert dl.home_picture(r2, _labels(), 2) is None


def test_lines_for_a_replaced_frame_are_ignored():
    r = _three()
    labels = _labels(_line(1, 1, frame="frames/old.jpg"), _line(2, 2), _pic(3))
    labels["pictures"][3] = {**_pic(3), "frame": "frames/old.jpg"}
    mine = dl.for_round(r, labels)
    assert list(mine["darts"]) == [(2, 2)] and mine["pictures"] == {}
    assert dl.resolve(r, labels)[1][0]["state"] is None


def test_status_rolls_up():
    r = _three()
    st = dl.status(r, _labels())
    assert st["round"] == "unlabelled" and st["of"] == 3 and st["labelled"] == 0
    assert set(st["darts"].values()) == {"unlabelled"}
    st = dl.status(r, _labels(_line(1, 1)))
    assert st["darts"] == {1: "tip", 2: "unlabelled", 3: "unlabelled"}
    assert st["round"] == "partial"
    full = _labels(_line(1, 1, tail=(1, 1, True)), _line(2, 2, tail="none"),
                   _line(3, 3, tail=(2, 2, False)))
    st = dl.status(r, full)
    assert st["round"] == "labelled" and st["labelled"] == 3 and st["of"] == 3
    assert dl.status(_round([_dart(1, 0, status="deleted")]), _labels())["round"] == "none"
    assert dl.status(_round([_dart(1, 1, frame=False)]), _labels())["round"] == "none"
    ex = _labels(_pic(1, "excluded"), _line(2, 2, tail="none"), _line(3, 3, tail="none"))
    st = dl.status(r, ex)
    assert st["darts"][1] == "excluded" and st["round"] == "labelled" and st["labelled"] == 3


def _old(picture, tips, state="labelled"):
    return {"dart_id": picture, "round_id": 1, "session_id": 7,
            "frame": f"frames/f{picture}.jpg", "taken_at": 1000.0 + picture,
            "width": W, "height": H, "state": state, "timestamp": 3.0,
            "tips": [{"x": x, "y": y, "segment": s} for x, y, s in tips]}


def test_adapt_old_pairs_every_tip_or_leaves_the_picture_alone():
    r = _three()
    old = {3: _old(3, [(305, 298, "S3"), (101, 99, "S1"), (198, 203, "S2")])}
    got = dl.adapt_old(r, old)
    assert sorted(got["darts"]) == [(1, 3), (2, 3), (3, 3)]
    l1 = got["darts"][(1, 3)]
    assert l1["tip"] == {"x": 101, "y": 99, "seen": True} and l1["tail"] is None
    assert l1["legacy"] is True and l1["segment"] == "S1" and l1["state"] == "labelled"
    assert got["pictures"][3]["state"] == "checked" and got["pictures"][3]["legacy"] is True
    old = {3: _old(3, [(305, 298, "S3"), (101, 99, "S1"), (198, 203, "S2"), (500, 500, None)])}
    assert dl.adapt_old(r, old) == _labels()
    r2 = _round([_dart(1, 1), _dart(2, 2, tip=(200, 200))])
    old = {2: _old(2, [(100, 100, None), (200, 200, None)])}
    assert dl.adapt_old(r2, old) == _labels()
    got = dl.adapt_old(r, {2: _old(2, [], state="excluded")})
    assert got["pictures"][2]["state"] == "excluded" and got["darts"] == {}


def test_merge_lets_a_new_line_win_over_an_adapted_one():
    adapted = _labels({**_line(1, 1, (1, 1, True)), "legacy": True}, _line(2, 2), _pic(1))
    new = _labels(_line(1, 1, (9, 9, False)), _pic(2, "excluded"))
    got = dl.merge(new, adapted)
    assert got["darts"][(1, 1)]["tip"] == {"x": 9, "y": 9, "seen": False}
    assert (2, 2) in got["darts"]
    assert sorted(got["pictures"]) == [1, 2] and got["pictures"][2]["state"] == "excluded"


def test_usable_pictures():
    r = _three()
    full = _labels(_line(1, 1, tail=(1, 1, True), seg="S1"), _line(2, 2, (22, 22, False)),
                   _line(3, 3, (33, 33, True)))
    pics, skipped = dl.usable_pictures(r, full)
    assert [(p["picture"], len(p["tips"])) for p in pics] == [(1, 1), (2, 2), (3, 3)]
    assert not skipped
    p3 = pics[2]
    assert (p3["width"], p3["height"], p3["round_id"], p3["frame"], p3["taken_at"]) == \
        (W, H, 1, "frames/f3.jpg", 1003.0)
    assert p3["tips"][0] == {"x": 100, "y": 100, "seen": True, "segment": "S1", "dart_id": 1}
    assert p3["tips"][1]["seen"] is False and p3["tips"][1]["dart_id"] == 2
    pics, skipped = dl.usable_pictures(r, _labels(_line(1, 1), _line(3, 3)))
    assert [p["picture"] for p in pics] == [1]
    assert skipped == {"dart not labelled": 2}
    ph = _round([_dart(1, 1), _dart(2, 0, status="deleted")])
    pics, skipped = dl.usable_pictures(ph, _labels(_line(1, 1)))
    assert [p["picture"] for p in pics] == [1] and skipped == {"not looked at": 1}
    pics, skipped = dl.usable_pictures(ph, _labels(_line(1, 1), _pic(2)))
    assert [(p["picture"], len(p["tips"])) for p in pics] == [(1, 1), (2, 1)]
    e = _round([_dart(1, 0, status="deleted")])
    pics, _ = dl.usable_pictures(e, _labels(_pic(1)))
    assert pics[0]["tips"] == [] and pics[0]["width"] == W
    pics, skipped = dl.usable_pictures(r, _labels(_line(1, 1), _line(2, 2), _line(3, 3),
                                                   _pic(2, "excluded")))
    assert [p["picture"] for p in pics] == [1, 3] and skipped == {"excluded by hand": 1}
    odd = {**_line(1, 1), "width": 700}
    pics, skipped = dl.usable_pictures(r, _labels(odd, _line(2, 2), _line(3, 3)))
    assert [p["picture"] for p in pics] == [1] and skipped == {"sizes differ": 2}


# -- fixes from the Task 1 review -------------------------------------------

def _file(tmp_path, *lines):
    p = tmp_path / "dart_labels.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    return p


def test_clearing_a_legacy_dart_label_hides_it_after_merge(tmp_path):
    adapted = _labels({**_line(1, 1), "legacy": True}, _line(2, 2))
    p = _file(tmp_path, _line(1, 1, state="cleared"))
    new = dl.read(p)
    got = dl.merge(new, adapted)
    assert list(got["darts"]) == [(2, 2)]
    assert got["cleared"]["darts"] == {(1, 1)}
    # a later labelled line for the same key removes it from cleared
    p = _file(tmp_path, _line(1, 1, state="cleared"), _line(1, 1, (7, 7, True)))
    new = dl.read(p)
    assert new["cleared"]["darts"] == set()
    assert dl.merge(new, adapted)["darts"][(1, 1)]["tip"]["x"] == 7


def test_clearing_a_legacy_picture_line_hides_it_after_merge(tmp_path):
    adapted = _labels({**_pic(1), "legacy": True}, {**_pic(2, "excluded"), "legacy": True})
    p = _file(tmp_path, _pic(1, "cleared"), _pic(2, "cleared"))
    got = dl.merge(dl.read(p), adapted)
    assert got["pictures"] == {} and got["cleared"]["pictures"] == {1, 2}
    r = _three()
    mine = dl.for_round(r, got)
    assert mine["cleared"]["pictures"] == {1, 2}
    assert dl.status(r, got)["darts"][2] == "unlabelled"
    p = _file(tmp_path, _pic(1, "cleared"), _pic(1, "excluded"))
    assert dl.read(p)["cleared"]["pictures"] == set()


def test_for_round_keeps_only_this_rounds_cleared_keys():
    r = _three()
    labels = _labels()
    labels["cleared"] = {"darts": {(1, 1), (99, 1)}, "pictures": {2, 99}}
    got = dl.for_round(r, labels)["cleared"]
    assert got == {"darts": {(1, 1)}, "pictures": {2}}


def test_a_live_dart_without_a_position_does_not_raise():
    r = _round([_dart(1, 1), _dart(2, 2), {**_dart(3, 3), "position": None}])
    got = dl.resolve(r, _labels())
    assert [e["dart_id"] for e in got[2]] == [1, 2]
    assert [e["dart_id"] for e in got[3]][-1] == 3
    dl.status(r, _labels())


def test_only_a_labelled_own_line_counts_as_looked_at():
    r = _round([_dart(1, 1)])
    pics, skipped = dl.usable_pictures(r, _labels(_line(1, 1, state="gone")))
    assert pics == []
    assert skipped == {"not looked at": 1}


def test_a_line_for_a_picture_that_does_not_hold_the_dart_is_not_inherited():
    r = _three()
    # dart 3 is not in picture 1; a stray (3, 1) line must not feed picture 3
    labels = _labels(_line(3, 1, (9, 9, True)))
    got = dl.resolve(r, labels)
    assert got[3][-1]["dart_id"] == 3 and got[3][-1]["from"] is None


def test_dart_added_at_position_one_without_a_frame_after_labels_exist():
    r = _round([_dart(1, 2, tip=(100, 100)), _dart(2, 3, tip=(200, 200)),
                _dart(3, 4, tip=(300, 300)), _dart(9, 1, frame=False)])
    labels = _labels(_line(1, 1, tail="none"), _line(2, 2, tail="none"), _line(3, 3, tail="none"))
    got = dl.resolve(r, labels)
    for pid in (1, 2, 3):
        assert 9 in [e["dart_id"] for e in got[pid]]
    assert dl.home_picture(r, labels, 9) == 1
    st = dl.status(r, labels)
    assert st["round"] == "partial" and st["darts"][9] == "unlabelled"
    assert st["darts"][1] == st["darts"][2] == st["darts"][3] == "labelled"
    pics, skipped = dl.usable_pictures(r, labels)
    assert pics == [] and skipped == {"dart not labelled": 3}


def test_read_keeps_a_none_tail_and_skips_a_malformed_tail(tmp_path):
    good = _line(1, 1, tail="none")
    bad1 = {**_line(2, 2), "tail": {"none": False}}
    bad2 = {**_line(3, 3), "tail": {"x": 1, "y": 2}}            # no seen
    bad3 = {**_line(4, 4), "tail": "none"}
    bad4 = {**_line(5, 5), "tail": {"x": W + 1, "y": 2, "seen": True}}
    got = dl.read(_file(tmp_path, good, bad1, bad2, bad3, bad4))
    assert list(got["darts"]) == [(1, 1)]
    assert got["darts"][(1, 1)]["tail"] == {"none": True}


# -- saving -----------------------------------------------------------------

import pytest

from dartscorer import config
from dartscorer.record import NotFound, RecordError


def _body(**kw):
    b = {"width": W, "height": H, "darts": [], "picture": None}
    b.update(kw)
    return b


def _entry(dart_id, state="labelled", tip=(10, 20, True), tail=None):
    return {"dart_id": dart_id, "state": state,
            "tip": None if tip is None else list(tip),
            "tail": tail if tail in ("none", None) else list(tail)}


def _parse(body, picture=3, r=None, labels=None):
    return dl.parse_save(r or _three(), picture, body)


def test_parse_save_gives_dart_lines_then_one_picture_line():
    r = _three()
    r["darts"][2]["status"] = "corrected"
    r["darts"][2]["segment"] = "T20"
    r["darts"][1]["status"] = "unreviewed"
    body = _body(darts=[_entry(3, tail=(30.126, 40, False)),
                        _entry(2, tip=(1.005, 2, False), tail="none"),
                        _entry(1, state="gone", tip=None)],
                 picture="checked")
    lines = _parse(body, r=r)
    assert [l["kind"] for l in lines] == ["dart", "dart", "dart", "picture"]
    a, b, c, pic = lines
    assert a["dart_id"] == 3 and a["picture"] == 3 and a["state"] == "labelled"
    assert a["tip"] == {"x": 10, "y": 20, "seen": True}
    assert a["tail"] == {"x": 30.13, "y": 40, "seen": False}
    assert a["segment"] == "T20" and a["source"] == "click"
    assert (a["round_id"], a["session_id"], a["frame"], a["taken_at"], a["width"], a["height"]) == \
        (1, 7, "frames/f3.jpg", 1003.0, W, H)
    assert b["tail"] == {"none": True} and b["segment"] is None
    assert c["state"] == "gone" and "tip" not in c
    assert pic == {"kind": "picture", "picture": 3, "round_id": 1, "session_id": 7,
                   "frame": "frames/f3.jpg", "taken_at": 1003.0, "width": W, "height": H,
                   "state": "checked"}
    assert all("timestamp" not in l for l in lines)


def test_parse_save_segment_only_for_confirmed_corrected_or_added():
    r = _three()
    for status, want in (("confirmed", "S1"), ("corrected", "S1"), ("added", "S1"),
                         ("unreviewed", None)):
        r["darts"][0]["status"] = status
        assert _parse(_body(darts=[_entry(1)]), r=r)[0]["segment"] == want


def test_parse_save_cleared_dart_and_cleared_picture_need_no_line():
    lines = _parse(_body(darts=[_entry(2, "cleared", None)], picture="cleared"))
    assert [(l["kind"], l["state"]) for l in lines] == [("dart", "cleared"), ("picture", "cleared")]
    assert lines[0]["dart_id"] == 2 and lines[0]["picture"] == 3


BAD = [
    ("not an object", lambda: [1, 2], "object"),
    ("width zero", lambda: _body(width=0), "width"),
    ("width huge", lambda: _body(width=10001), "width"),
    ("width fraction", lambda: _body(width=10.5), "width"),
    ("height text", lambda: _body(height="9"), "height"),
    ("height bool", lambda: _body(height=True), "height"),
    ("darts not a list", lambda: _body(darts="x"), "darts"),
    ("dart not an object", lambda: _body(darts=[1]), "dart"),
    ("unknown dart", lambda: _body(darts=[_entry(99)]), "in this picture"),
    ("repeated dart", lambda: _body(darts=[_entry(1), _entry(1)]), "repeated"),
    ("bad state", lambda: _body(darts=[_entry(1, "maybe")]), "state"),
    ("labelled without tip", lambda: _body(darts=[_entry(1, tip=None)]), "tip"),
    ("tip too short", lambda: _body(darts=[{"dart_id": 1, "state": "labelled", "tip": [1, 2]}]), "tip"),
    ("tip seen not bool", lambda: _body(darts=[{"dart_id": 1, "state": "labelled", "tip": [1, 2, 1]}]), "tip"),
    ("tip nan", lambda: _body(darts=[_entry(1, tip=(float("nan"), 2, True))]), "tip"),
    ("tip outside", lambda: _body(darts=[_entry(1, tip=(W, 2, True))]), "tip"),
    ("tip negative", lambda: _body(darts=[_entry(1, tip=(-1, 2, True))]), "tip"),
    ("tail text", lambda: _body(darts=[{**_entry(1), "tail": "x"}]), "tail"),
    ("tail outside", lambda: _body(darts=[_entry(1, tail=(1, H, True))]), "tail"),
    ("picture state", lambda: _body(picture="seen"), "picture"),
]


@pytest.mark.parametrize("name,make,word", BAD, ids=[b[0] for b in BAD])
def test_parse_save_refuses_and_save_writes_nothing(tmp_path, name, make, word):
    path = tmp_path / "dart_labels.jsonl"
    with pytest.raises(dl.LabelError) as exc:
        dl.save(path, _three(), 3, make())
    assert word in str(exc.value)
    assert isinstance(exc.value, RecordError)
    assert not path.exists()


def test_parse_save_refuses_a_dart_that_is_not_in_the_picture(tmp_path):
    path = tmp_path / "dart_labels.jsonl"
    with pytest.raises(dl.LabelError, match="in this picture"):
        dl.save(path, _three(), 1, _body(darts=[_entry(3)]))
    assert not path.exists()


def test_parse_save_refuses_too_many_darts(monkeypatch):
    monkeypatch.setattr(config, "LABEL_MAX_DARTS", 2)
    with pytest.raises(dl.LabelError):
        _parse(_body(darts=[_entry(1), _entry(2), _entry(3)]))


def test_parse_save_unknown_picture_is_not_found():
    r = _round([_dart(1, 1), _dart(2, 2, frame=False)])
    for pid in (2, 99):
        with pytest.raises(NotFound):
            dl.parse_save(r, pid, _body())


def test_a_dart_that_is_gone_here_can_still_be_saved_again_on_this_picture():
    labels = _labels(_line(1, 1), _line(1, 2, state="gone"))
    lines = _parse(_body(darts=[_entry(1)]), picture=3, labels=labels)
    assert lines[0]["dart_id"] == 1


def test_save_appends_all_lines_in_one_write(tmp_path):
    path = tmp_path / "dart_labels.jsonl"
    body = _body(darts=[_entry(3), _entry(2, tail="none"), _entry(1, "gone", None)],
                 picture="checked")
    n = dl.save(path, _three(), 3, body, now=lambda: 77.5)
    assert n == 4
    text = path.read_text()
    assert text.endswith("\n")
    rows = [json.loads(x) for x in text.splitlines()]
    assert len(rows) == 4 and {r["timestamp"] for r in rows} == {77.5}
    assert [r["kind"] for r in rows] == ["dart", "dart", "dart", "picture"]
    got = dl.read(path)
    assert sorted(got["darts"]) == [(1, 3), (2, 3), (3, 3)] and 3 in got["pictures"]
    assert dl.save(path, _three(), 3, _body(darts=[_entry(1, tip=(5, 5, False))]),
                   now=lambda: 80.0) == 1
    assert len(path.read_text().splitlines()) == 5
    assert dl.read(path)["darts"][(1, 3)]["tip"]["x"] == 5


def test_save_with_nothing_to_write_writes_nothing(tmp_path):
    path = tmp_path / "dart_labels.jsonl"
    assert dl.save(path, _three(), 3, _body()) == 0
    assert not path.exists()


def test_save_after_a_torn_last_line_keeps_the_new_lines(tmp_path):
    path = tmp_path / "dart_labels.jsonl"
    path.write_text('{"kind": "dart", "dart_i', encoding="utf-8")
    dl.save(path, _three(), 1, _body(darts=[_entry(1)]))
    assert list(dl.read(path)["darts"]) == [(1, 1)]


# -- the round view ---------------------------------------------------------

def _viewround():
    r = _round([_dart(1, 1, tip=(100, 100)), _dart(2, 2, tip=(200, 200)),
                _dart(3, 3, tip=(300, 300))])
    r["darts"][0]["status"] = "confirmed"
    return r


def test_round_view_withholds_the_model_tip_until_the_dart_is_labelled():
    r = _viewround()
    v = dl.round_view(r, _labels(_line(1, 1, (101, 99, True))))
    pic3 = next(p for p in v["pictures"] if p["picture"] == 3)
    by = {e["dart_id"]: e for e in pic3["darts"]}
    assert by[1]["model"] == [100, 100] and by[1]["tip"]["x"] == 101
    assert by[2]["model"] is None and by[3]["model"] is None
    assert by[2]["check"] is None
    assert by[1]["own"] is False and by[1]["from"] == 1 and by[1]["name"] == "d1"
    assert next(e for e in v["pictures"][0]["darts"])["own"] is True
    assert "model" in str(by[2]) and "tip_x" not in str(v)
    none = dl.round_view(r, _labels())
    assert all(e["model"] is None for p in none["pictures"] for e in p["darts"])


def test_round_view_shape():
    r = _viewround()
    v = dl.round_view(r, _labels(_line(1, 1), _pic(2, "excluded")))
    assert (v["id"], v["session_id"], v["number"], v["started_at"], v["calibrated"]) == \
        (1, 7, 1, 1.0, False)
    assert v["status"] == dl.status(r, _labels(_line(1, 1), _pic(2, "excluded")))
    assert [d["dart_id"] for d in v["darts"]] == [1, 2, 3]
    d1 = v["darts"][0]
    assert d1["status"] == "tip" and d1["home"] == 1 and d1["name"] == "d1"
    assert {"position", "segment", "flag"} <= set(d1)
    assert [(p["picture"], p["state"], p["phantom"], p["position"], p["old"])
            for p in v["pictures"]] == [(1, None, False, 1, False), (2, "excluded", False, 2, False),
                                       (3, None, False, 3, False)]


def test_round_view_check_in_pixels_and_in_mm_when_calibrated():
    import numpy as np
    from dartscorer.board import BoardMapping

    cx, cy = config.CANONICAL_CENTER
    r = _round([{**_dart(1, 1, tip=(cx, cy - 103)), "segment": "S20", "status": "confirmed"}])
    labels = _labels(_line(1, 1, (cx, cy - 100, True)))
    v = dl.round_view(r, labels)
    chk = v["pictures"][0]["darts"][0]["check"]
    assert v["calibrated"] is False
    assert chk["error_px"] == pytest.approx(3.0)
    assert chk["error_mm"] is None and chk["click_segment"] is None and chk["agrees"] is None
    m = BoardMapping(np.eye(3))
    v = dl.round_view(r, labels, mapping=m, calibrated_at=0.1)
    chk = v["pictures"][0]["darts"][0]["check"]
    assert v["calibrated"] is True
    assert chk["error_mm"] == pytest.approx(3.0)
    assert chk["click_segment"] == "T20" and chk["agrees"] is False
    # session older than the calibration: pixels only
    v = dl.round_view(r, labels, mapping=m, calibrated_at=99.0)
    assert v["calibrated"] is False and v["pictures"][0]["darts"][0]["check"]["error_mm"] is None
    # a mapping that raises never raises
    v = dl.round_view(r, labels, mapping=object(), calibrated_at=0.1)
    assert v["pictures"][0]["darts"][0]["check"]["error_px"] == pytest.approx(3.0)


def test_round_view_marks_an_old_picture_the_adapter_left_alone():
    r = _three()
    old = {3: _old(3, [(305, 298, "S3"), (101, 99, "S1"), (198, 203, "S2"), (500, 500, None)])}
    v = dl.round_view(r, _labels(), old_labels=old)
    assert [p["old"] for p in v["pictures"]] == [False, False, True]
    good = {3: _old(3, [(305, 298, "S3"), (101, 99, "S1"), (198, 203, "S2")])}
    assert [p["old"] for p in dl.round_view(r, _labels(), old_labels=good)["pictures"]] == \
        [False, False, False]
    other = {3: {**old[3], "frame": "frames/else.jpg"}}
    assert not any(p["old"] for p in dl.round_view(r, _labels(), old_labels=other)["pictures"])
    assert not any(p["old"] for p in dl.round_view(r, _labels())["pictures"])


def test_gone_then_labelled_again_on_a_later_picture_brings_the_dart_back():
    r = _three()
    labels = _labels(_line(1, 1), _line(1, 2, state="gone"), _line(1, 3, (44, 44, False)))
    got = dl.resolve(r, labels)
    assert [e["dart_id"] for e in got[2]] == [2]
    assert [(e["dart_id"], e["from"]) for e in got[3]] == [(1, 3), (2, None), (3, None)]
    v = dl.round_view(r, labels)
    assert [d["dart_id"] for d in v["pictures"][1]["darts"]] == [2]


# -- the store --------------------------------------------------------------

def test_label_store_rereads_only_when_a_file_changes(tmp_path, monkeypatch):
    new_path, old_path = tmp_path / "dart_labels.jsonl", tmp_path / "play_labels.jsonl"
    store = dl.LabelStore(new_path, old_path)
    r = _three()
    calls = []
    real = dl.read
    monkeypatch.setattr(dl, "read", lambda p: calls.append(p) or real(p))
    assert store.labels_for(r)["darts"] == {}
    store.labels_for(r)
    store.status_for(r)
    assert len(calls) == 1
    dl.save(new_path, r, 1, _body(darts=[_entry(1)]))
    got = store.labels_for(r)
    assert list(got["darts"]) == [(1, 1)] and len(calls) == 2
    assert store.status_for(r)["darts"][1] == "tip"
    store.labels_for(r)
    assert len(calls) == 2
    assert store.old_labels() == {}


def test_label_store_merges_the_old_file_and_honours_clear(tmp_path):
    from dartscorer import playlabels

    new_path, old_path = tmp_path / "dart_labels.jsonl", tmp_path / "play_labels.jsonl"
    old = _old(3, [(305, 298, "S3"), (101, 99, "S1"), (198, 203, "S2")])
    playlabels.append_labels(old_path, [dict(old)])
    store = dl.LabelStore(new_path, old_path)
    r = _three()
    assert sorted(store.labels_for(r)["darts"]) == [(1, 3), (2, 3), (3, 3)]
    assert 3 in store.old_labels()
    dl.save(new_path, r, 3, _body(darts=[_entry(1, "cleared", None)]))
    got = store.labels_for(r)
    assert sorted(got["darts"]) == [(2, 3), (3, 3)]
    assert dl.status(r, got)["darts"][1] == "unlabelled"
    assert store.status_for(r) == dl.status(r, got)
    v = dl.round_view(r, got, old_labels=store.old_labels())
    assert v["status"]["darts"][1] == "unlabelled"


def test_label_store_is_thread_safe(tmp_path):
    import threading

    new_path = tmp_path / "dart_labels.jsonl"
    store = dl.LabelStore(new_path, tmp_path / "play_labels.jsonl")
    r = _three()
    errors = []

    def work(i):
        try:
            for j in range(20):
                dl.save(new_path, r, 1, _body(darts=[_entry(1, tip=(i + 1, j + 1, True))]))
                store.labels_for(r)
        except Exception as exc:
            errors.append(exc)

    ts = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errors
    assert len(new_path.read_text().splitlines()) == 80


def test_old_marker_clears_once_the_new_file_says_something_about_the_picture(tmp_path):
    r = _three()
    old = {3: _old(3, [(305, 298, "S3"), (101, 99, "S1"), (198, 203, "S2"), (500, 500, None)])}
    path = tmp_path / "dart_labels.jsonl"
    assert dl.round_view(r, _labels(), old_labels=old)["pictures"][2]["old"] is True
    dl.save(path, r, 3, _body(darts=[_entry(3)]))
    assert dl.round_view(r, dl.read(path), old_labels=old)["pictures"][2]["old"] is False
    # a picture line alone, and a cleared key alone, also count
    assert dl.round_view(r, _labels(_pic(3)), old_labels=old)["pictures"][2]["old"] is False
    p2 = tmp_path / "c.jsonl"
    dl.save(p2, r, 3, _body(darts=[_entry(3, "cleared", None)]))
    assert dl.round_view(r, dl.read(p2), old_labels=old)["pictures"][2]["old"] is False


def test_check_never_raises_even_for_a_bad_tip():
    r = _viewround()
    labels = _labels(_line(1, 1))
    labels["darts"][(1, 1)]["tip"] = {"x": "a", "y": None, "seen": True}
    v = dl.round_view(r, labels)
    assert v["pictures"][0]["darts"][0]["check"]["error_px"] is None


def test_queue_counts_and_filters(tmp_path):
    r1 = _round([_dart(1, 1), _dart(2, 2)])
    r2 = {**_round([_dart(11, 1, frame=False)]), "id": 2}
    r3 = {**_round([_dart(21, 1, status="corrected", round_id=3)]), "id": 3, "number": 3}
    r4 = {**_round([_dart(31, 1)]), "id": 4, "number": 4}
    p = _file(tmp_path, _line(1, 1, tail="none"), _line(2, 2, tail="none"),
              {**_line(31, 31, tail="none"), "round_id": 4})
    store = dl.LabelStore(p, tmp_path / "play_labels.jsonl")
    rounds = [r1, r2, r3, r4]
    got = dl.queue(rounds, store, "all")
    assert [r["id"] for r in got["rounds"]] == [1, 3, 4]  # r2 has no picture
    assert got["rounds"][0] == {"id": 1, "session_id": 7, "number": 1, "pictures": 2,
                                "labelled": 2, "of": 2, "status": "labelled"}
    assert got["counts"] == {"rounds": 3, "darts": 4, "labelled": 3}
    assert [r["id"] for r in dl.queue(rounds, store, "unlabelled")["rounds"]] == [3]
    assert [r["id"] for r in dl.queue(rounds, store, "wrong")["rounds"]] == [3]
    assert dl.queue(rounds, store, "wrong")["counts"] == {"rounds": 1, "darts": 1, "labelled": 0}
    try:
        dl.queue(rounds, store, "nope")
    except dl.LabelError:
        pass
    else:
        raise AssertionError("expected LabelError")


def test_round_view_lists_a_gone_dart_on_its_picture_and_every_later_one():
    r = _three()
    gone = _labels(_line(1, 1), _line(1, 2, state="gone"))
    v = dl.round_view(r, gone)
    by = {p["picture"]: p for p in v["pictures"]}
    assert by[1]["gone"] == []
    assert by[2]["gone"] == [{"dart_id": 1, "name": "d1", "since": 2}]
    assert by[3]["gone"] == [{"dart_id": 1, "name": "d1", "since": 2}]
    assert [e["dart_id"] for e in by[3]["darts"]] == [2, 3]
    # once that key is cleared the dart is back, with its inherited label
    back = dl.round_view(r, _labels(_line(1, 1)))
    by = {p["picture"]: p for p in back["pictures"]}
    assert by[3]["gone"] == [] and by[2]["gone"] == []
    inherited = [e for e in by[3]["darts"] if e["dart_id"] == 1][0]
    assert inherited["from"] == 1 and inherited["tip"]["x"] == 100


# -- final review fix wave -----------------------------------------------------

def _deleted_labelled_round():
    return _round([_dart(1, 1, tip=(100, 100)), _dart(2, None, status="deleted", tip=(200, 200)),
                   _dart(3, 2, tip=(300, 300))])


def test_a_phantom_whose_dart_was_labelled_is_not_looked_at_by_that_line():
    r = _deleted_labelled_round()
    labels = _labels(_line(1, 1), _line(2, 2), _line(3, 3))
    pics, skipped = dl.usable_pictures(r, labels)
    assert [p["picture"] for p in pics] == [1]
    assert skipped["a deleted dart was labelled here"] == 2   # picture 2 and the later picture 3


def test_a_deleted_labelled_dart_blocks_its_picture_and_later_ones_until_cleared():
    r = _deleted_labelled_round()
    # even a checked picture line does not make it usable
    labels = _labels(_line(1, 1), _line(2, 2), _pic(2), _line(3, 3))
    pics, skipped = dl.usable_pictures(r, labels)
    assert [p["picture"] for p in pics] == [1]
    assert "not looked at" not in skipped
    # cleared: the picture needs `checked`, then it and the later one are used again
    cleared = _labels(_line(1, 1), _line(3, 3), _pic(2))
    pics, skipped = dl.usable_pictures(r, cleared)
    assert [p["picture"] for p in pics] == [1, 2, 3] and not skipped
    pics, skipped = dl.usable_pictures(r, _labels(_line(1, 1), _line(3, 3)))
    assert [p["picture"] for p in pics] == [1, 3] and skipped == {"not looked at": 1}


def _guess(dart, picture, after, **kw):
    """A hidden tip guessed `after` seconds after the picture (taken at 1000 + picture)."""
    return {**_line(dart, picture, (22, 22, False), **kw), "timestamp": 1000.0 + picture + after}


def test_a_guess_made_while_throwing_is_training_data():
    labels = _labels(_line(1, 1), _guess(2, 2, 300), _line(3, 3))
    pics, skipped = dl.usable_pictures(_three(), labels)
    assert [p["picture"] for p in pics] == [1, 2, 3] and not skipped


def test_a_guess_made_later_takes_its_pictures_out_of_training():
    labels = _labels(_line(1, 1), _guess(2, 2, 301), _line(3, 3))
    pics, skipped = dl.usable_pictures(_three(), labels)
    assert [p["picture"] for p in pics] == [1]                  # picture 3 inherits the guess
    assert skipped == {"hidden tip guessed after the throw": 2}
    # the label stays, and so does the round's status
    assert dl.status(_three(), labels)["darts"][2] == "tip"
    # clicked on a later picture where the tip can be seen: that one is good again
    labels = _labels(_line(1, 1), _guess(2, 2, 301), {**_line(2, 3), "timestamp": 9e9}, _line(3, 3))
    assert [p["picture"] for p in dl.usable_pictures(_three(), labels)[0]] == [1, 3]


def test_a_tip_seen_later_or_a_guessed_tail_does_not_matter():
    late = {**_line(2, 2, tail=(5, 5, False)), "timestamp": 9e9}
    assert len(dl.usable_pictures(_three(), _labels(_line(1, 1), late, _line(3, 3)))[0]) == 3


def test_a_guess_without_a_time_does_not_count():
    line = _guess(1, 1, 0)
    del line["timestamp"]
    assert dl.late_guess(_three(), line)


def test_a_dart_added_days_later_does_not_make_a_guess_live():
    # dart 2 was added by hand, with a copy of the picture, a day after the round
    day = 86400.0
    added = {**_dart(2, 2, status="added"), "model_segment": None, "created_at": 1001.0 + day}
    r = _round([_dart(1, 1), added])
    line = {**_guess(2, 2, 0), "timestamp": 1001.0 + day + 60, "taken_at": 1001.0 + day}
    assert dl.guess_until(r, 2) == 1001.0 + 300
    assert dl.late_guess(r, line)
    assert not dl.late_guess(r, {**line, "timestamp": 1001.0 + 290})
    # nothing the scorer found in the round: its start decides
    assert dl.guess_until({**r, "started_at": 990.0, "darts": [added]}, 2) == 990.0 + 300


def test_round_view_says_which_guesses_are_late():
    v = dl.round_view(_three(), _labels(_line(1, 1), _guess(2, 2, 301), _guess(3, 3, 10)))
    assert [[d["late"] for d in p["darts"]] for p in v["pictures"]] == [
        [False], [False, True], [False, True, False]]
    assert [p["guess_until"] for p in v["pictures"]] == [1301.0, 1302.0, 1303.0]


def test_pictures_before_a_deleted_labelled_dart_stay_usable():
    r = _deleted_labelled_round()
    labels = _labels(_line(1, 1), _line(2, 2))
    pics, _ = dl.usable_pictures(r, labels)
    assert [p["picture"] for p in pics] == [1]


def _three_at(base):
    """_three() with every dart id shifted by `base` (a second round in the same files)."""
    r = _three()
    r = {**r, "id": base, "darts": [{**d, "id": d["id"] + base,
                                      "frame_path": f"frames/f{d['id'] + base}.jpg"}
                                     for d in r["darts"]]}
    return r


def test_the_indexed_store_gives_what_the_plain_functions_give(tmp_path):
    from dartscorer import playlabels

    r1, r2, r3 = _three(), _three_at(10), _three_at(20)
    new_path, old_path = tmp_path / "dart_labels.jsonl", tmp_path / "play_labels.jsonl"
    playlabels.append_labels(old_path, [_old(3, [(305, 298, "S3"), (101, 99, "S1"), (198, 203, "S2")]),
                                        _old(13, [(305, 298, "S3"), (101, 99, "S1"), (198, 203, "S2")])])
    lines = [_line(1, 1), _line(3, 3, tail=(5, 5, True)), _line(1, 3, state="cleared"),
             _line(11, 12, tail="none", frame="frames/f12.jpg"), _pic(2),
             _line(12, 13, state="gone", frame="frames/f13.jpg"),
             _line(21, 21, frame="frames/f21.jpg"), _pic(23, "excluded")]
    new_path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    store = dl.LabelStore(new_path, old_path)
    new, old = dl.read(new_path), playlabels.read_labels(old_path)
    for r in (r1, r2, r3):
        assert store.labels_for(r) == dl.for_round(r, dl.merge(new, dl.adapt_old(r, old)))
        assert store.labels_for(r) == dl.labels_for_round(r, new, old)
    assert store.status_for(r2) == dl.status(r2, dl.for_round(r2, dl.merge(new, dl.adapt_old(r2, old))))


def test_the_store_index_follows_a_change_to_either_file(tmp_path):
    from dartscorer import playlabels

    new_path, old_path = tmp_path / "dart_labels.jsonl", tmp_path / "play_labels.jsonl"
    store = dl.LabelStore(new_path, old_path)
    r = _three()
    assert store.labels_for(r)["darts"] == {}
    new_path.write_text(json.dumps(_line(2, 2)) + "\n")
    assert list(store.labels_for(r)["darts"]) == [(2, 2)]
    playlabels.append_labels(old_path, [_old(3, [(305, 298, "S3"), (101, 99, "S1"), (198, 203, "S2")])])
    assert sorted(store.labels_for(r)["darts"]) == [(1, 3), (2, 2), (2, 3), (3, 3)]


def test_gone_is_refused_on_a_darts_home_picture_and_allowed_later():
    r = _three()
    with pytest.raises(dl.LabelError, match="own picture"):
        dl.parse_save(r, 2, _body(darts=[_entry(2, "gone", None)]))
    lines = dl.parse_save(r, 3, _body(darts=[_entry(2, "gone", None)]))
    assert [(x["dart_id"], x["state"]) for x in lines] == [(2, "gone")]


def test_the_model_tip_is_sent_only_in_a_picture_where_the_dart_is_labelled():
    r = _three()
    labels = _labels(_line(1, 3, (5, 5, True)))     # dart 1's only line is on picture 3
    v = dl.round_view(r, labels)
    by_pic = {p["picture"]: {d["dart_id"]: d["model"] for d in p["darts"]} for p in v["pictures"]}
    assert by_pic[1][1] is None and by_pic[3][1] == [100, 100]
    labels = _labels(_line(1, 1), _line(1, 3, (5, 5, True)))
    by_pic = {p["picture"]: {d["dart_id"]: d["model"] for d in p["darts"]}
              for p in dl.round_view(r, labels)["pictures"]}
    assert by_pic[1][1] == [100, 100] and by_pic[2][1] == [100, 100]


# -- click_segments -------------------------------------------------------------

S1 = (185, 122)          # with an identity mapping these pictures are the board itself
S20 = (170, 120)


def _clicked(*lines, darts=None, mapping=None, calibrated_at=0.1):
    from dartscorer.board import BoardMapping
    import numpy as np

    r = _round(darts or [_dart(1, 1, "unreviewed")])
    return dl.click_segments(r, _labels(*lines), mapping or BoardMapping(np.eye(3)),
                             calibrated_at)


def test_click_segments_gives_the_segment_under_the_click():
    assert _clicked(_line(1, 1, (*S1, True))) == {1: "S1"}
    # a click in another number is given too; the caller compares
    assert _clicked(_line(1, 1, (*S20, True))) == {1: "S20"}
    cx, cy = config.CANONICAL_CENTER
    for point, seg in (((cx, cy), "D_BULL"), ((cx, cy - 10), "S_BULL"), ((cx, cy - 200), "MISS")):
        assert _clicked(_line(1, 1, (*point, True))) == {1: seg}


def test_click_segments_leaves_out_a_guess_and_a_click_on_a_later_picture():
    assert _clicked(_line(1, 1, (*S1, False))) == {}
    darts = [_dart(1, 1, "unreviewed"), _dart(2, 2, "unreviewed")]
    # dart 1 was only clicked on dart 2's picture, where it may have been knocked to
    assert _clicked(_line(1, 2, (*S1, True)), darts=darts) == {}
    # its own picture counts, whatever was clicked later
    assert _clicked(_line(1, 1, (*S1, True)), _line(1, 2, (*S20, True)), darts=darts) == {1: "S1"}


def test_click_segments_leaves_out_cleared_and_excluded():
    assert _clicked() == {}
    assert _clicked(_line(1, 1, (*S1, True)), _pic(1, "excluded")) == {}
    assert _clicked(_line(1, 1, (*S1, True)), _pic(1, "checked")) == {1: "S1"}


@pytest.mark.parametrize("status", ["confirmed", "corrected", "added", "deleted"])
def test_click_segments_only_for_unreviewed_darts(status):
    assert _clicked(_line(1, 1, (*S1, True)), darts=[_dart(1, 1, status)]) == {}


def test_click_segments_needs_a_calibration_and_never_raises_for_the_mapping():
    line = _line(1, 1, (*S1, True))
    r = _round([_dart(1, 1, "unreviewed")])
    assert dl.click_segments(r, _labels(line), None, None) == {}
    assert _clicked(line, calibrated_at=None) == {}
    assert _clicked(line, calibrated_at=99.0) == {}          # calibrated after the session
    assert _clicked(line, mapping=object()) == {}


# -- the segment of a training tip ------------------------------------------------

def _tip_segments(darts, *lines):
    pics, _ = dl.usable_pictures(_round(darts), _labels(*lines))
    return {p["picture"]: {t["dart_id"]: t["segment"] for t in p["tips"]} for p in pics}


@pytest.mark.parametrize("status", ["confirmed", "corrected", "added"])
def test_a_tip_with_no_stored_segment_takes_the_reviewed_darts_current_one(status):
    darts = [{**_dart(1, 1, status), "segment": "T20"}, _dart(2, 2, "unreviewed")]
    got = _tip_segments(darts, _line(1, 1), _line(2, 2, (200, 200, True)))
    # inherited from the dart's own picture counts too; the unreviewed one stays unknown
    assert got == {1: {1: "T20"}, 2: {1: "T20", 2: None}}


def test_a_moved_darts_later_click_gets_no_segment_from_the_record():
    darts = [{**_dart(1, 1), "segment": "T20"}, _dart(2, 2), _dart(3, 3)]
    got = _tip_segments(darts, _line(1, 1), _line(1, 2, (150, 150, True)),
                        _line(2, 2, (200, 200, True)), _line(3, 3, (300, 300, True)))
    assert got[1][1] == "T20"
    assert got[2][1] is None and got[3][1] is None
