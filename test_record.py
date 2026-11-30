"""Tests for the SQLite dart record."""

import threading

import pytest

from dartscorer.record import (
    NotFound,
    Record,
    RecordError,
    flag_for,
    parse_segment,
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


# -- owner edits ---------------------------------------------------------


def live(rec, sid):
    """(segment, position) of the first round's live darts, in order."""
    darts = rec.get_session(sid)["rounds"][0]["darts"]
    return [(d["segment"], d["position"]) for d in darts if d["status"] != "deleted"]


def test_parse_segment_accepts_names_and_shorthand():
    assert parse_segment("  T20 ") == "T20"
    assert parse_segment("d16") == "D16"
    assert parse_segment("sb") == "S_BULL"
    assert parse_segment("S_BULL") == "S_BULL"
    assert parse_segment("db") == "D_BULL"
    assert parse_segment("m") == "MISS"
    assert parse_segment("miss") == "MISS"


@pytest.mark.parametrize("text", ["", "s25", "t0", "x5", "20", "tt"])
def test_parse_segment_refuses_nonsense(text):
    with pytest.raises(RecordError, match="is not a segment"):
        parse_segment(text)


def test_confirm_marks_confirmed(tmp_path):
    rec = Record(tmp_path / "r.db")
    _, rid = new_round(rec)
    d = scored(rec, rid)
    out = rec.confirm(d["id"])
    assert out["status"] == "confirmed"
    assert out["reviewed_at"] is not None
    assert out["segment"] == out["model_segment"] == "S9"
    assert rec.confirm(d["id"])["status"] == "confirmed"


def test_correct_changes_segment_and_keeps_model_call(tmp_path):
    rec = Record(tmp_path / "r.db")
    _, rid = new_round(rec)
    d = scored(rec, rid, "S9")
    out = rec.correct(d["id"], "s12")
    assert out["segment"] == "S12"
    assert out["score"] == 12
    assert out["model_segment"] == "S9"
    assert out["status"] == "corrected"
    assert out["reviewed_at"] is not None


def test_correct_to_model_segment_is_a_confirm(tmp_path):
    rec = Record(tmp_path / "r.db")
    _, rid = new_round(rec)
    a = scored(rec, rid, "S9")
    b = scored(rec, rid, "S9")
    assert rec.correct(a["id"], "s9")["status"] == "confirmed"
    rec.correct(b["id"], "s12")
    out = rec.correct(b["id"], "s9")
    assert out["status"] == "confirmed"
    assert out["segment"] == "S9" and out["score"] == 9


def test_confirm_refused_on_corrected(tmp_path):
    rec = Record(tmp_path / "r.db")
    _, rid = new_round(rec)
    d = scored(rec, rid, "S9")
    rec.correct(d["id"], "s12")
    with pytest.raises(RecordError, match="already corrected to Single 12; correct it again"):
        rec.confirm(d["id"])


def test_delete_is_soft_and_renumbers(tmp_path):
    rec = Record(tmp_path / "r.db")
    sid, rid = new_round(rec)
    a, b, c = (scored(rec, rid, s) for s in ("S1", "S2", "S3"))
    out = rec.delete(b["id"])
    assert out["status"] == "deleted"
    assert out["position"] is None
    assert out["prev_status"] == "unreviewed" and out["prev_position"] == 2
    assert live(rec, sid) == [("S1", 1), ("S3", 2)]
    rnd = rec.get_session(sid)["rounds"][0]
    assert rnd["total"] == 4
    assert [d["id"] for d in rnd["darts"]] == [a["id"], c["id"], b["id"]]


def test_restore_returns_to_old_position_and_status(tmp_path):
    rec = Record(tmp_path / "r.db")
    sid, rid = new_round(rec)
    scored(rec, rid, "S1")
    b = scored(rec, rid, "S2")
    scored(rec, rid, "S3")
    rec.confirm(b["id"])
    rec.delete(b["id"])
    out = rec.restore(b["id"])
    assert out["status"] == "confirmed"
    assert out["position"] == 2
    assert out["prev_status"] is None and out["prev_position"] is None
    assert live(rec, sid) == [("S1", 1), ("S2", 2), ("S3", 3)]


def test_restore_refused_into_full_round(tmp_path):
    rec = Record(tmp_path / "r.db")
    _, rid = new_round(rec)
    a = scored(rec, rid, "S1")
    scored(rec, rid, "S2")
    scored(rec, rid, "S3")
    rec.delete(a["id"])
    rec.add_missed_dart(rid, "m")
    with pytest.raises(RecordError, match="round is full"):
        rec.restore(a["id"])
    with pytest.raises(RecordError, match="dart is not deleted"):
        rec.restore(rec.get_session(1)["rounds"][0]["darts"][0]["id"])


def test_edits_refused_on_deleted(tmp_path):
    rec = Record(tmp_path / "r.db")
    _, rid = new_round(rec)
    d = scored(rec, rid)
    rec.delete(d["id"])
    with pytest.raises(RecordError, match="dart is deleted; restore it first"):
        rec.confirm(d["id"])
    with pytest.raises(RecordError, match="dart is deleted; restore it first"):
        rec.correct(d["id"], "s1")
    with pytest.raises(RecordError, match="dart is already deleted"):
        rec.delete(d["id"])


def test_add_missed_dart_default_last_and_at_position(tmp_path):
    rec = Record(tmp_path / "r.db")
    sid, rid = new_round(rec)
    scored(rec, rid, "S1")
    scored(rec, rid, "S2")
    last = rec.add_missed_dart(rid, "t20")
    assert last["position"] == 3 and last["status"] == "added"
    assert last["segment"] == "T20" and last["score"] == 60
    for k in ("model_segment", "tip_x", "tip_y", "yolo_confidence",
              "geo_confidence", "geo_agrees", "frame_path"):
        assert last[k] is None
    assert last["reviewed_at"] is not None
    rec.delete(last["id"])
    first = rec.add_missed_dart(rid, "d1", position=1)
    assert first["position"] == 1
    assert live(rec, sid) == [("D1", 1), ("S1", 2), ("S2", 3)]


def test_add_refused_when_full_or_bad_position(tmp_path):
    rec = Record(tmp_path / "r.db")
    _, rid = new_round(rec)
    scored(rec, rid, "S1")
    with pytest.raises(RecordError, match="position must be 1 to 2"):
        rec.add_missed_dart(rid, "s2", position=0)
    with pytest.raises(RecordError, match="position must be 1 to 2"):
        rec.add_missed_dart(rid, "s2", position=3)
    with pytest.raises(RecordError, match="is not a segment"):
        rec.add_missed_dart(rid, "zz")
    scored(rec, rid, "S2")
    scored(rec, rid, "S3")
    with pytest.raises(RecordError, match=r"round is full \(3 darts\); delete one first"):
        rec.add_missed_dart(rid, "s4")
    with pytest.raises(NotFound):
        rec.add_missed_dart(999, "s4")


def test_correct_added_dart_stays_added(tmp_path):
    rec = Record(tmp_path / "r.db")
    _, rid = new_round(rec)
    d = rec.add_missed_dart(rid, "s5")
    out = rec.correct(d["id"], "t5")
    assert out["status"] == "added"
    assert out["segment"] == "T5" and out["score"] == 15
    assert out["model_segment"] is None
    assert rec.confirm(d["id"])["status"] == "added"


def test_scored_dart_accepted_into_round_filled_by_adds(tmp_path):
    rec = Record(tmp_path / "r.db")
    _, rid = new_round(rec)
    for t in ("s1", "s2", "s3"):
        rec.add_missed_dart(rid, t)
    assert scored(rec, rid, "S4")["position"] == 4


def test_edits_bump_version_and_unknown_ids_raise_notfound(tmp_path):
    rec = Record(tmp_path / "r.db")
    _, rid = new_round(rec)
    d = scored(rec, rid)
    v = rec.version()
    for call in (
        lambda: rec.confirm(d["id"]),
        lambda: rec.correct(d["id"], "s2"),
        lambda: rec.delete(d["id"]),
        lambda: rec.restore(d["id"]),
        lambda: rec.add_missed_dart(rid, "m"),
    ):
        call()
        v += 1
        assert rec.version() == v
    for call in (rec.confirm, rec.delete, rec.restore, lambda i: rec.correct(i, "s1")):
        with pytest.raises(NotFound):
            call(9999)


def test_refused_edit_changes_nothing(tmp_path):
    rec = Record(tmp_path / "r.db")
    sid, rid = new_round(rec)
    d = scored(rec, rid, "S9")
    rec.correct(d["id"], "s12")
    v, before, session = rec.version(), rec.get_dart(d["id"]), rec.get_session(sid)
    with pytest.raises(RecordError):
        rec.confirm(d["id"])
    with pytest.raises(RecordError):
        rec.correct(d["id"], "nonsense")
    assert rec.version() == v
    assert rec.get_dart(d["id"]) == before
    assert rec.get_session(sid) == session


def test_unknown_segment_is_refused_before_any_write(tmp_path):
    rec = Record(tmp_path / "r.db")
    sid, rid = new_round(rec)
    v = rec.version()
    with pytest.raises(RecordError):
        scored(rec, rid, "unknown")
    assert rec.version() == v
    assert rec.get_session(sid)["rounds"][0]["darts"] == []


def test_session_round_count_ignores_rounds_without_live_darts(tmp_path):
    rec = Record(tmp_path / "r.db")
    sid, rid = new_round(rec)
    d = scored(rec, rid)
    rid2 = rec.start_round(sid)
    scored(rec, rid2)
    rec.delete(d["id"])  # round 1 now has only a deleted dart
    rec.start_round(sid)  # round 3 is empty
    session = rec.get_session(sid)
    assert len(session["rounds"]) == 3
    assert session["round_count"] == 1
    assert session["round_count"] == rec.list_sessions()[0]["rounds"]


def test_restore_returns_added_and_corrected_darts_to_previous_status(tmp_path):
    rec = Record(tmp_path / "r.db")
    sid, rid = new_round(rec)
    a = rec.add_missed_dart(rid, "t20")
    c = scored(rec, rid, "S9")
    rec.correct(c["id"], "s12")
    for d, status in ((a, "added"), (c, "corrected")):
        rec.delete(d["id"])
        assert rec.restore(d["id"])["status"] == status


def test_restore_position_is_clamped_to_last_live_position(tmp_path):
    rec = Record(tmp_path / "r.db")
    sid, rid = new_round(rec)
    ds = [scored(rec, rid, s) for s in ("S1", "S2", "S3")]
    rec.delete(ds[2]["id"])  # was position 3
    rec.delete(ds[0]["id"])  # S2 is now position 1
    restored = rec.restore(ds[2]["id"])
    assert restored["position"] == 2
    assert live(rec, sid) == [("S2", 1), ("S3", 2)]
