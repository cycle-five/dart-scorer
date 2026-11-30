"""Tests for the statistics computed from the dart record."""

import json
import time
from datetime import datetime

import pytest

from dartscorer import stats
from dartscorer.record import NotFound, Record, segment_score
from dartscorer.stats import ScopeError, parse_scope, scope_filter, summarize

ALL = {"kind": "all"}
_ids = iter(range(1, 10**6))


def row(session=1, rnd=1, pos=1, seg="S20", status="unreviewed", model="same",
        geo=1.0, agrees=True, board=None, t=1000.0, model_kind="tip", model_name="w.pt"):
    return {
        "id": next(_ids),
        "session_id": session,
        "session_started_at": 500.0 + session,
        "model": model_name,
        "model_kind": model_kind,
        "round_id": session * 100 + rnd,
        "round_number": rnd,
        "round_started_at": 900.0 + rnd,
        "position": pos,
        "created_at": t,
        "segment": seg,
        "score": segment_score(seg),
        "status": status,
        "model_segment": seg if model == "same" else model,
        "geo_confidence": geo,
        "geo_agrees": agrees,
        "board_x_mm": None if board is None else board[0],
        "board_y_mm": None if board is None else board[1],
    }


def full_round(segs, session=1, rnd=1, **kw):
    return [row(session=session, rnd=rnd, pos=i + 1, seg=s, **kw) for i, s in enumerate(segs)]


# -- scope ---------------------------------------------------------------


def test_parse_scope_accepts_the_three_forms():
    assert parse_scope("all") == {"kind": "all"}
    assert parse_scope("session:3") == {"kind": "session", "id": 3}
    assert parse_scope("day:2026-11-30") == {"kind": "day", "day": "2026-11-30"}


@pytest.mark.parametrize(
    "text",
    ["", "session:abc", "session:", "session:0", "session:-1", "day:2026-13-40",
     "day:yesterday", "all:1", "ALL", " all", "session:99999999999999999999"],
)
def test_parse_scope_refuses_everything_else(text):
    with pytest.raises(ScopeError) as e:
        parse_scope(text)
    assert str(e.value) == (
        f"unknown scope '{text}' (use all, session:<id> or day:YYYY-MM-DD)"
    )


def test_scope_filter_day_is_local_midnight_to_midnight():
    f = scope_filter(parse_scope("day:2026-11-30"))
    assert f["start"] == time.mktime(datetime(2026, 11, 30).timetuple())
    assert f["end"] - f["start"] == 86400
    assert scope_filter({"kind": "session", "id": 3}) == {"session_id": 3}
    assert scope_filter(ALL) == {}


def test_scope_filter_dst_day_is_not_86400():
    # Whatever the local zone, start/end must be real local midnights.
    f = scope_filter({"kind": "day", "day": "2026-03-29"})
    assert f["end"] == time.mktime(datetime(2026, 3, 30).timetuple())


# -- summarize -----------------------------------------------------------


def test_empty_scope_has_every_key_and_no_nan():
    out = summarize([], ALL)
    assert out["volume"] == {"darts": 0, "rounds": 0, "sessions": 0, "seconds": 0.0}
    assert out["scoring"]["three_dart_average"] is None
    assert out["scoring"]["best_round"] is None
    assert out["scoring"]["bands"] == {"180": 0, "140": 0, "100": 0, "60": 0, "under_60": 0}
    assert len(out["numbers"]) == 20 and set(out["numbers"].values()) == {0}
    assert out["positions"] == [] and out["sessions"] == []
    assert out["bests"] == {"round": None, "session_average": None}
    assert out["streaks"]["same_number"] == {
        "best": 0, "best_number": None, "current": 0, "current_number": None}
    json.dumps(out, allow_nan=False)


def test_single_dart():
    out = summarize([row(seg="T20")], ALL)
    assert out["scoring"]["points"] == 60
    assert out["scoring"]["three_dart_average"] == 180.0
    assert out["volume"]["rounds"] == 1
    assert out["scoring"]["best_round"] is None
    assert set(out["scoring"]["bands"].values()) == {0}


def test_average_points_and_rings():
    rows = full_round(["T20", "S20", "S5"]) + full_round(
        ["D16", "S_BULL", "D_BULL"], rnd=2) + full_round(["MISS"], rnd=3)
    out = summarize(rows, ALL)
    assert out["scoring"]["points"] == 192
    assert out["volume"]["darts"] == 7
    assert out["scoring"]["three_dart_average"] == 82.3
    assert out["rings"] == {"single": 2, "double": 1, "triple": 1,
                            "outer_bull": 1, "bull": 1, "miss": 1}


def test_ring_and_number_helpers():
    assert stats.ring_of("S5") == "single"
    assert stats.ring_of("S_BULL") == "outer_bull"
    assert stats.ring_of("D_BULL") == "bull"
    assert stats.ring_of("MISS") == "miss"
    assert stats.number_of("T19") == 19
    assert stats.number_of("D_BULL") == 25
    assert stats.number_of("MISS") is None


def test_numbers_and_top_segments():
    rows = full_round(["S20", "S20", "T5"]) + full_round(
        ["S_BULL", "MISS", "D1"], rnd=2)
    out = summarize(rows, ALL)
    assert out["numbers"]["20"] == 2 and out["numbers"]["5"] == 1 and out["numbers"]["1"] == 1
    assert sum(out["numbers"].values()) == 4
    assert out["top_segments"][0] == {"segment": "S20", "name": "Single 20", "count": 2}
    rest = [t["segment"] for t in out["top_segments"][1:]]
    assert rest == sorted(rest) == ["D1", "MISS", "S_BULL", "T5"]


def test_bands_use_full_rounds_only():
    totals = [
        ["T20", "T20", "T20"],        # 180
        ["T20", "T20", "S20"],        # 140
        ["T20", "T20", "S19"],        # 139
        ["T20", "S20", "S20"],        # 100
        ["S20", "S20", "S20"],        # 60
        ["S20", "S20", "S19"],        # 59
    ]
    rows = []
    for i, segs in enumerate(totals, start=1):
        rows += full_round(segs, rnd=i)
    rows += full_round(["T20"], rnd=7)  # short round of 60
    out = summarize(rows, ALL)
    assert out["scoring"]["bands"] == {"180": 1, "140": 1, "100": 2, "60": 1, "under_60": 1}


def test_best_round_is_highest_full_round_earliest_on_tie():
    rows = (full_round(["S20", "S20", "S20"], rnd=1)
            + full_round(["T20", "T19", "S1"], rnd=2)       # 118
            + full_round(["T20", "T19", "S1"], rnd=3)       # 118 again
            + full_round(["T20"], rnd=4))
    best = summarize(rows, ALL)["scoring"]["best_round"]
    assert best["total"] == 118
    assert best["segments"] == ["T20", "T19", "S1"]
    assert best["round_number"] == 2 and best["session_id"] == 1
    assert best["round_id"] == 102 and best["started_at"] == 902.0
    assert summarize(rows, ALL)["bests"]["round"] == best


def test_round_streaks_skip_short_and_overfull_rounds():
    rows = (full_round(["S20", "S20", "S20"], rnd=1)          # 60
            + full_round(["S5"], rnd=2)                       # short
            + full_round(["T20", "S20", "S20"], rnd=3)        # 100
            + full_round(["T20"] * 4, rnd=4)                  # over-full
            + full_round(["S10", "S5", "S5"], rnd=5)          # 20
            + full_round(["T20", "S1", "MISS"], rnd=6))       # 61
    s = summarize(rows, ALL)["streaks"]
    assert s["rounds_60"] == {"best": 2, "current": 1}
    assert s["rounds_100"] == {"best": 1, "current": 0}


def test_same_number_streak():
    segs = ["S20", "T20", "D20", "S5", "S_BULL", "D_BULL", "MISS", "S1"]
    rows = [row(pos=i + 1, seg=s, rnd=1 + i // 3) for i, s in enumerate(segs)]
    s = summarize(rows, ALL)["streaks"]["same_number"]
    assert s == {"best": 3, "best_number": 20, "current": 1, "current_number": 1}
    rows.append(row(seg="MISS", rnd=9))
    s = summarize(rows, ALL)["streaks"]["same_number"]
    assert s["current"] == 0 and s["current_number"] is None and s["best"] == 3


def test_deleted_darts_count_nowhere_but_accuracy():
    base = full_round(["S20", "S5"])
    with_dead = base + [row(pos=None, seg="T20", status="deleted")]
    a, b = summarize(base, ALL), summarize(with_dead, ALL)
    for key in ("volume", "scoring", "rings", "numbers", "top_segments", "streaks",
                "positions", "sessions", "caveats"):
        assert a[key] == b[key], key
    assert b["accuracy"]["deleted"] == 1
    assert b["accuracy"]["scored"] == a["accuracy"]["scored"] + 1


def test_corrected_dart_uses_segment_not_model_segment():
    out = summarize([row(seg="S12", status="corrected", model="S9")], ALL)
    assert out["scoring"]["points"] == 12
    assert out["numbers"]["12"] == 1 and out["numbers"]["9"] == 0


def test_overfull_round_is_listed_and_its_darts_still_count():
    rows = full_round(["T20"] * 4)
    out = summarize(rows, ALL)
    assert out["caveats"]["overfull_rounds"] == [
        {"round_id": 101, "round_number": 1, "session_id": 1,
         "session_started_at": 501.0, "darts": 4}]
    assert out["volume"]["darts"] == 4 and out["scoring"]["points"] == 240
    assert set(out["scoring"]["bands"].values()) == {0}
    assert out["scoring"]["best_round"] is None


def test_unreviewed_flagged_caveat():
    assert summarize([row(geo=0.2)], ALL)["caveats"]["unreviewed_flagged"] == 1
    assert summarize([row(geo=0.2, status="confirmed")], ALL)["caveats"]["unreviewed_flagged"] == 0
    assert summarize([row(geo=1.0, agrees=False)], ALL)["caveats"]["unreviewed_flagged"] == 1
    assert summarize([row(geo=1.0)], ALL)["caveats"]["unreviewed_flagged"] == 0
    assert summarize([row(geo=0.2, status="deleted")], ALL)["caveats"]["unreviewed_flagged"] == 0


def test_positions_are_capped_to_most_recent_and_rounded(monkeypatch):
    monkeypatch.setattr(stats, "MAX_POSITIONS", 3)
    rows = [row(pos=1, seg="S1", board=(1.04, 2.06), t=1),
            row(pos=2, seg="S2", t=2),
            row(pos=3, seg="S3", board=(3.0, 4.0), t=3),
            row(rnd=2, pos=1, seg="S4", board=(5.0, 6.0), t=4),
            row(rnd=2, pos=2, seg="S5", board=(7.0, 8.0), t=5)]
    assert summarize(rows, ALL)["positions"] == [
        [3.0, 4.0, "S3"], [5.0, 6.0, "S4"], [7.0, 8.0, "S5"]]
    rows = rows[:1]
    assert summarize(rows, ALL)["positions"] == [[1.0, 2.1, "S1"]]


def test_accuracy_panel():
    rows = ([row(pos=None, status="confirmed") for _ in range(4)]
            + [row(seg="S20", status="corrected", model="S5") for _ in range(2)]
            + [row(status="unreviewed"), row(status="deleted"),
               row(status="added", model=None)])
    acc = summarize(rows, ALL)["accuracy"]
    assert (acc["scored"], acc["reviewed"], acc["confirmed"], acc["corrected"]) == (8, 6, 4, 2)
    assert acc["deleted"] == 1 and acc["added"] == 1
    assert acc["top_corrections"] == [{"from": "S5", "to": "S20", "count": 2}]


def test_accuracy_by_flag_and_by_model():
    rows = [
        row(status="confirmed"),                                   # none
        row(status="corrected", seg="S1", model="S2"),             # none
        row(status="confirmed", geo=0.1),                          # ?
        row(status="confirmed", geo=0.5),                          # ~ (between MODERATE and HIGH)
        row(status="corrected", seg="S1", model="S2", geo=1.0, agrees=False),   # !geo
        row(status="unreviewed", geo=0.1),                         # not reviewed
        row(status="confirmed", model_name="a.pt", model_kind="segment"),
    ]
    acc = summarize(rows, ALL)["accuracy"]
    assert acc["by_flag"]["none"] == {"reviewed": 3, "confirmed": 2}
    assert acc["by_flag"]["?"] == {"reviewed": 1, "confirmed": 1}
    assert acc["by_flag"]["!geo"] == {"reviewed": 1, "confirmed": 0}
    assert sum(v["reviewed"] for v in acc["by_flag"].values()) == acc["reviewed"]
    assert acc["by_model"] == [
        {"model": "a.pt", "model_kind": "segment", "reviewed": 1, "confirmed": 1},
        {"model": "w.pt", "model_kind": "tip", "reviewed": 5, "confirmed": 3},
    ]
    assert set(acc["by_flag"]) == {"none", "?", "~", "!geo"}


def test_volume_seconds_and_sessions():
    rows = [row(session=1, pos=1, t=0.0), row(session=1, pos=2, t=60.0),
            row(session=2, pos=1, t=1000.0), row(session=2, pos=2, t=1090.0)]
    v = summarize(rows, ALL)["volume"]
    assert v["seconds"] == 150.0 and v["sessions"] == 2 and v["rounds"] == 2


def test_sessions_series_and_best_session_average(monkeypatch):
    monkeypatch.setattr(stats, "MIN_DARTS_FOR_BEST_SESSION", 3)
    rows = (full_round(["S20", "S20", "S20"], session=1)                  # avg 60
            + [row(session=2, pos=1, seg="T20"), row(session=2, pos=2, seg="T20")]  # avg 180, 2 darts
            + full_round(["T20", "S1", "MISS"], session=3))               # avg 61
    out = summarize(rows, ALL)
    assert [s["id"] for s in out["sessions"]] == [1, 2, 3]
    assert out["sessions"][0] == {"id": 1, "started_at": 501.0, "darts": 3,
                                  "three_dart_average": 60.0, "triple_share": 0.0,
                                  "miss_share": 0.0}
    assert out["sessions"][2]["triple_share"] == 0.333 and out["sessions"][2]["miss_share"] == 0.333
    assert out["bests"]["session_average"] == {
        "session_id": 3, "started_at": 503.0, "average": 61.0, "darts": 3}


# -- against a real record ----------------------------------------------


def seeded(tmp_path):
    rec = Record(tmp_path / "r.db")
    sid = rec.start_session("w.pt", "tip")
    r1, r2 = rec.start_round(sid), rec.start_round(sid)
    ids = []
    for rid, segs in ((r1, ["T20", "S20", "S5"]), (r2, ["D16", "S1", "S2"])):
        for s in segs:
            ids.append(rec.add_scored_dart(
                rid, segment=s, tip=(1, 2), yolo_confidence=0.9,
                geo_confidence=1.0, geo_agrees=True)["id"])
    rec.correct(ids[2], "S19")
    rec.delete(ids[5])
    return rec, sid


def test_compute_against_a_real_record(tmp_path):
    rec, sid = seeded(tmp_path)
    total = sum(r["total"] for r in rec.get_session(sid)["rounds"])
    out = stats.compute(rec, "all")
    assert out["scoring"]["points"] == total == 60 + 20 + 19 + 32 + 1
    assert out["volume"]["darts"] == 5
    assert stats.compute(rec, "session:1")["volume"] == out["volume"]
    assert out["accuracy"]["corrected"] == 1 and out["accuracy"]["deleted"] == 1
    with pytest.raises(NotFound):
        stats.compute(rec, "session:99")
    with pytest.raises(ScopeError):
        stats.compute(rec, "nope")


def test_existing_session_without_darts_returns_zero_shape(tmp_path):
    rec = Record(tmp_path / "r.db")
    sid = rec.start_session("w.pt", "tip")
    out = stats.compute(rec, f"session:{sid}")
    assert out["volume"]["darts"] == 0 and out["scope"] == {"kind": "session", "id": sid}


def test_result_is_json_serialisable(tmp_path):
    rec, _ = seeded(tmp_path)
    for text in ("all", "session:1", "day:2000-01-01"):
        json.dumps(stats.compute(rec, text), allow_nan=False)


def test_session_average_is_the_same_number_in_history_and_stats(tmp_path):
    rec = Record(tmp_path / "r.db")
    sid = rec.start_session("w.pt", "tip")
    empty = rec.start_session("w.pt", "tip")
    segs = ["S13"] * 11 + ["S18"]  # 161 points in 12 darts
    for i in range(4):
        rid = rec.start_round(sid)
        for s in segs[i * 3:i * 3 + 3]:
            rec.add_scored_dart(rid, segment=s, tip=(1, 2), yolo_confidence=0.9,
                                geo_confidence=1.0, geo_agrees=True)
    got = rec.get_session(sid)
    assert got["points"] == 161
    assert got["three_dart_average"] == 40.2 == \
        stats.compute(rec, f"session:{sid}")["scoring"]["three_dart_average"]
    listed = {s["id"]: s for s in rec.list_sessions()}
    assert listed[sid]["points"] == 161 and listed[sid]["three_dart_average"] == 40.2
    assert rec.get_session(empty)["three_dart_average"] is None
    assert listed[empty]["points"] == 0 and listed[empty]["three_dart_average"] is None
    assert stats.compute(rec, f"session:{empty}")["scoring"]["three_dart_average"] is None


def test_points_come_from_the_stored_score():
    r = row(seg="S20")
    r["score"] = 7
    assert summarize([r], ALL)["scoring"]["points"] == 7
