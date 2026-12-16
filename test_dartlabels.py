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
    out = {"darts": {}, "pictures": {}}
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
    assert dl.read(p) == {"darts": {}, "pictures": {}}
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
    assert dl.adapt_old(r, old) == {"darts": {}, "pictures": {}}
    r2 = _round([_dart(1, 1), _dart(2, 2, tip=(200, 200))])
    old = {2: _old(2, [(100, 100, None), (200, 200, None)])}
    assert dl.adapt_old(r2, old) == {"darts": {}, "pictures": {}}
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
