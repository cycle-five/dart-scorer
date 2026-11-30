"""Tests for the SQLite dart record."""

import threading

import pytest

from dartscorer.record import (
    NotFound,
    Record,
    flag_for,
    segment_name,
    segment_score,
)


def scored(rec, rid, seg="S9", geo=1.0, agrees=True):
    return rec.add_scored_dart(
        rid, segment=seg, tip=(10, 20), yolo_confidence=0.9,
        geo_confidence=geo, geo_agrees=agrees,
    )


def new_round(rec, model="w.pt"):
    sid = rec.start_session(model, "tip")
    return sid, rec.start_round(sid)


def test_schema_created_and_version_starts_at_zero(tmp_path):
    p = tmp_path / "r.db"
    rec = Record(p)
    assert rec.version() == 0
    sid, rid = new_round(rec)
    scored(rec, rid)
    rec.close()
    again = Record(p)
    assert again.get_session(sid)["darts"] == 1
    again.close()


def test_session_round_dart_roundtrip(tmp_path):
    rec = Record(tmp_path / "r.db")
    _, rid = new_round(rec)
    d = rec.add_scored_dart(
        rid, segment="T20", tip=(101.5, 88.25), yolo_confidence=0.88,
        geo_confidence=1.0, geo_agrees=True, frame_path="frames/1/a.jpg",
    )
    assert d["position"] == 1
    assert d["status"] == "unreviewed"
    assert d["segment"] == d["model_segment"] == "T20"
    assert d["score"] == 60
    assert d["name"] == "Triple 20"
    assert d["model_name"] == "Triple 20"
    assert d["tip_x"] == 101.5 and d["tip_y"] == 88.25
    assert d["frame_path"] == "frames/1/a.jpg"
    assert d["flag"] is None
    assert d["needs_review"] is False
    assert d["prev_status"] is None and d["prev_position"] is None
    assert rec.get_dart(d["id"]) == d


def test_positions_count_up_and_fourth_scored_dart_is_accepted(tmp_path):
    rec = Record(tmp_path / "r.db")
    _, rid = new_round(rec)
    assert [scored(rec, rid)["position"] for _ in range(4)] == [1, 2, 3, 4]


def test_round_numbers_are_per_session(tmp_path):
    rec = Record(tmp_path / "r.db")
    s1 = rec.start_session("w.pt", "tip")
    rec.start_round(s1)
    scored(rec, rec.start_round(s1))
    s2 = rec.start_session("w.pt", "tip")
    scored(rec, rec.start_round(s2))
    assert [r["number"] for r in rec.get_session(s1)["rounds"]] == [2, 1]
    assert [r["number"] for r in rec.get_session(s2)["rounds"]] == [1]


def test_every_write_bumps_version(tmp_path):
    rec = Record(tmp_path / "r.db")
    seen = [rec.version()]
    sid = rec.start_session("w.pt", "tip")
    seen.append(rec.version())
    rid = rec.start_round(sid)
    seen.append(rec.version())
    scored(rec, rid)
    seen.append(rec.version())
    rec.end_session(sid)
    seen.append(rec.version())
    assert seen == sorted(set(seen))


def test_flags(tmp_path):
    assert flag_for(False, 1.0) == "!geo"
    assert flag_for(True, 0.08) == "?"
    assert flag_for(True, 0.5) == "~"
    assert flag_for(True, 0.9) is None
    assert flag_for(None, None) is None
    rec = Record(tmp_path / "r.db")
    _, rid = new_round(rec)
    d = scored(rec, rid, geo=0.08)
    assert d["flag"] == "?" and d["needs_review"] is True


def test_get_session_orders_rounds_newest_first_with_totals(tmp_path):
    rec = Record(tmp_path / "r.db")
    sid = rec.start_session("w.pt", "tip")
    r1 = rec.start_round(sid)
    scored(rec, r1, "S9")
    scored(rec, r1, "S5")
    r2 = rec.start_round(sid)
    scored(rec, r2, "T20")
    s = rec.get_session(sid)
    assert [r["number"] for r in s["rounds"]] == [2, 1]
    assert s["rounds"][0]["total"] == 60
    assert s["rounds"][1]["total"] == 14
    assert len(s["rounds"][1]["darts"]) == 2


def test_list_sessions_counts_and_newest_first(tmp_path):
    rec = Record(tmp_path / "r.db")
    s1 = rec.start_session("a.pt", "tip")
    r = rec.start_round(s1)
    scored(rec, r)
    scored(rec, r, geo=0.1)
    s2 = rec.start_session("b.pt", "segment")
    rows = rec.list_sessions()
    assert [x["id"] for x in rows] == [s2, s1]
    assert rows[1]["darts"] == 2 and rows[1]["rounds"] == 1
    assert rows[1]["needs_review"] == 1
    assert rows[0]["darts"] == 0 and rows[0]["rounds"] == 0
    assert rows[0]["model_kind"] == "segment" and rows[0]["model"] == "b.pt"


def test_default_session_prefers_open_session(tmp_path):
    rec = Record(tmp_path / "r.db")
    assert rec.default_session_id() is None
    old_open = rec.start_session("a.pt", "tip")
    newer = rec.start_session("b.pt", "tip")
    rec.end_session(newer)
    assert rec.default_session_id() == old_open
    rec.end_session(old_open)
    assert rec.default_session_id() == newer


def test_close_stale_sessions_uses_last_dart_time(tmp_path):
    rec = Record(tmp_path / "r.db")
    with_darts = rec.start_session("a.pt", "tip")
    empty = rec.start_session("b.pt", "tip")
    done = rec.start_session("c.pt", "tip")
    rec.end_session(done)
    d = scored(rec, rec.start_round(with_darts))
    assert rec.close_stale_sessions() == 2
    by_id = {s["id"]: s for s in rec.list_sessions()}
    assert by_id[with_darts]["ended_at"] == d["created_at"]
    assert by_id[empty]["ended_at"] == by_id[empty]["started_at"]
    assert rec.close_stale_sessions() == 0


def test_unknown_ids(tmp_path):
    rec = Record(tmp_path / "r.db")
    assert rec.get_dart(99) is None
    assert rec.get_session(99) is None
    with pytest.raises(NotFound):
        scored(rec, 99)
    with pytest.raises(NotFound):
        rec.start_round(99)


def test_two_connections_interleave_writes(tmp_path):
    p = tmp_path / "r.db"
    main = Record(p)
    sid = main.start_session("w.pt", "tip")
    rid = main.start_round(sid)
    errors = []
    start = threading.Barrier(2)

    def work():
        # One connection per thread, as the record requires.
        try:
            rec = Record(p)
            start.wait()
            for _ in range(20):
                scored(rec, rid)
            rec.close()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=work) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert errors == []
    darts = main.get_session(sid)["rounds"][0]["darts"]
    assert sorted(d["position"] for d in darts) == list(range(1, 41))


def test_segment_helpers():
    assert segment_name("S9") == "Single 9"
    assert segment_name("S_BULL") == "Single Bull"
    assert segment_name("MISS") == "Miss"
    assert segment_score("D16") == 32
    assert segment_score("MISS") == 0
