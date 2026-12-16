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


# -- schema versions, board position, scoped rows -------------------------

import sqlite3  # noqa: E402

from dartscorer.record import SCHEMA_VERSION  # noqa: E402

V1_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY,
    started_at REAL NOT NULL,
    ended_at REAL,
    model TEXT NOT NULL,
    model_kind TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS rounds (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    number INTEGER NOT NULL,
    started_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS darts (
    id INTEGER PRIMARY KEY,
    round_id INTEGER NOT NULL REFERENCES rounds(id),
    position INTEGER,
    created_at REAL NOT NULL,
    tip_x REAL,
    tip_y REAL,
    model_segment TEXT,
    segment TEXT NOT NULL,
    score INTEGER NOT NULL,
    yolo_confidence REAL,
    geo_confidence REAL,
    geo_agrees INTEGER,
    status TEXT NOT NULL,
    reviewed_at REAL,
    frame_path TEXT,
    prev_status TEXT,
    prev_position INTEGER
);
CREATE TABLE IF NOT EXISTS meta (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    version INTEGER NOT NULL
);
INSERT OR IGNORE INTO meta (id, version) VALUES (1, 0);
CREATE INDEX IF NOT EXISTS darts_round ON darts(round_id);
CREATE INDEX IF NOT EXISTS rounds_session ON rounds(session_id);
"""

DART_ROW_KEYS = {
    "id", "session_id", "session_started_at", "model", "model_kind", "round_id",
    "round_number", "round_started_at", "position", "created_at", "segment", "score",
    "status", "model_segment", "geo_confidence", "geo_agrees", "board_x_mm", "board_y_mm",
}


def make_v1_db(path):
    db = sqlite3.connect(str(path), isolation_level=None)
    db.executescript(V1_SCHEMA)
    db.execute("INSERT INTO sessions (started_at, model, model_kind) VALUES (100.0, 'w.pt', 'tip')")
    db.execute("INSERT INTO rounds (session_id, number, started_at) VALUES (1, 1, 101.0)")
    for pos, seg, score in ((1, "S9", 9), (2, "T20", 60)):
        db.execute(
            "INSERT INTO darts (round_id, position, created_at, model_segment, segment, score,"
            " geo_confidence, geo_agrees, status) VALUES (1, ?, 102.0, ?, ?, ?, 1.0, 1, 'unreviewed')",
            (pos, seg, seg, score),
        )
    db.close()


def user_version(path):
    db = sqlite3.connect(str(path))
    try:
        return db.execute("PRAGMA user_version").fetchone()[0]
    finally:
        db.close()


def test_new_database_is_at_current_schema_version(tmp_path):
    p = tmp_path / "r.db"
    Record(p).close()
    assert user_version(p) == SCHEMA_VERSION
    db = sqlite3.connect(str(p))
    cols = [r[1] for r in db.execute("PRAGMA table_info(darts)")]
    db.close()
    assert "board_x_mm" in cols and "board_y_mm" in cols


def test_part1_database_migrates_and_keeps_data(tmp_path):
    p = tmp_path / "r.db"
    make_v1_db(p)
    assert user_version(p) == 0
    rec = Record(p)
    darts = rec.get_session(1)["rounds"][0]["darts"]
    assert [d["segment"] for d in darts] == ["S9", "T20"]
    assert all(d["board_x_mm"] is None and d["board_y_mm"] is None for d in darts)
    rec.close()
    assert user_version(p) == SCHEMA_VERSION == 2


def index_names(path):
    db = sqlite3.connect(str(path))
    try:
        return {r[1] for r in db.execute("PRAGMA index_list(rounds)")}
    finally:
        db.close()


def test_rounds_started_index_exists_new_and_migrated(tmp_path):
    fresh, old = tmp_path / "a.db", tmp_path / "b.db"
    Record(fresh).close()
    make_v1_db(old)
    Record(old).close()
    assert "rounds_started" in index_names(fresh)
    assert "rounds_started" in index_names(old)


def test_v2_database_that_lost_its_user_version_still_opens(tmp_path):
    p = tmp_path / "r.db"
    rec = Record(p)
    sid = rec.start_session("w.pt", "tip")
    rec.add_scored_dart(rec.start_round(sid), segment="S20", tip=(1, 2), yolo_confidence=0.9,
                        geo_confidence=1.0, geo_agrees=True)
    rec.close()
    db = sqlite3.connect(str(p), isolation_level=None)
    db.execute("PRAGMA user_version = 0")
    db.close()
    rec = Record(p)
    assert rec.get_session(sid)["rounds"][0]["darts"][0]["segment"] == "S20"
    rec.close()
    assert user_version(p) == SCHEMA_VERSION


def test_opening_current_database_does_not_write(tmp_path):
    # A writing open would wait on the lock held below (5 s timeout) instead of returning.
    p = tmp_path / "r.db"
    Record(p).close()
    holder = sqlite3.connect(str(p), isolation_level=None)
    holder.execute("BEGIN IMMEDIATE")
    result = {}

    def work():
        try:
            rec = Record(p)
            result["version"] = rec.version()
            rec.close()
        except Exception as e:  # noqa: BLE001
            result["error"] = e

    t = threading.Thread(target=work)
    t.start()
    t.join(2.0)
    finished = not t.is_alive()
    holder.execute("ROLLBACK")
    holder.close()
    t.join()
    assert finished, "opening a current database waited on the write lock"
    assert result == {"version": 0}


def test_half_failed_migration_rolls_back_and_can_be_retried(tmp_path, monkeypatch):
    import dartscorer.record as record_mod

    p = tmp_path / "r.db"
    make_v1_db(p)
    monkeypatch.setattr(
        record_mod, "_SCHEMA_V2_INDEXES", ("THIS IS NOT SQL",),
    )
    with pytest.raises(sqlite3.Error):
        Record(p)
    monkeypatch.undo()
    assert user_version(p) == 0
    db = sqlite3.connect(str(p))
    cols = [r[1] for r in db.execute("PRAGMA table_info(darts)")]
    n = db.execute("SELECT COUNT(*) FROM darts").fetchone()[0]
    db.close()
    assert "board_x_mm" not in cols and "board_y_mm" not in cols
    assert n == 2
    rec = Record(p)
    assert [d["segment"] for d in rec.get_session(1)["rounds"][0]["darts"]] == ["S9", "T20"]
    rec.close()
    assert user_version(p) == SCHEMA_VERSION


def test_two_threads_open_a_part1_database_together(tmp_path):
    p = tmp_path / "r.db"
    make_v1_db(p)
    errors = []
    start = threading.Barrier(2)

    def work():
        try:
            start.wait()
            Record(p).close()
        except Exception as e:  # noqa: BLE001
            errors.append(e)

    ts = [threading.Thread(target=work) for _ in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert errors == []
    assert user_version(p) == SCHEMA_VERSION


def test_newer_database_is_refused(tmp_path):
    p = tmp_path / "r.db"
    Record(p).close()
    db = sqlite3.connect(str(p))
    db.execute("PRAGMA user_version = 99")
    db.close()
    with pytest.raises(RecordError, match="newer version of dartscorer"):
        Record(p)


def test_scored_dart_stores_board_position(tmp_path):
    rec = Record(tmp_path / "r.db")
    _, rid = new_round(rec)
    d = rec.add_scored_dart(
        rid, segment="T20", tip=(1, 2), yolo_confidence=0.9, geo_confidence=1.0,
        geo_agrees=True, board=(-12.5, -103.0),
    )
    got = rec.get_dart(d["id"])
    assert got["board_x_mm"] == -12.5 and got["board_y_mm"] == -103.0
    plain = scored(rec, rid)
    assert plain["board_x_mm"] is None and plain["board_y_mm"] is None


def test_set_board_position(tmp_path):
    rec = Record(tmp_path / "r.db")
    _, rid = new_round(rec)
    d = scored(rec, rid)
    v = rec.version()
    rec.set_board_position(d["id"], (3.5, -4.25))
    got = rec.get_dart(d["id"])
    assert got["board_x_mm"] == 3.5 and got["board_y_mm"] == -4.25
    assert rec.version() == v + 1
    with pytest.raises(NotFound):
        rec.set_board_position(9999, (0, 0))


def test_dart_rows_shape_order_and_deleted(tmp_path):
    rec = Record(tmp_path / "r.db")
    s1 = rec.start_session("w.pt", "tip")
    r1 = rec.start_round(s1)
    a, b, c = (scored(rec, r1, s) for s in ("S1", "S2", "S3"))
    r2 = rec.start_round(s1)
    d = rec.add_scored_dart(
        r2, segment="T20", tip=(1, 2), yolo_confidence=0.9, geo_confidence=0.5,
        geo_agrees=False, board=(1.0, 2.0),
    )
    rec.delete(b["id"])
    s2 = rec.start_session("v.pt", "segment")
    e = scored(rec, rec.start_round(s2), "D5")
    rows = rec.dart_rows()
    assert all(set(r) == DART_ROW_KEYS for r in rows)
    assert [r["id"] for r in rows] == [a["id"], c["id"], b["id"], d["id"], e["id"]]
    dead = rows[2]
    assert dead["status"] == "deleted" and dead["position"] is None
    assert [r["position"] for r in rows[:2]] == [1, 2]
    row_d = rows[3]
    assert row_d["geo_agrees"] is False and row_d["board_x_mm"] == 1.0
    assert row_d["session_id"] == s1 and row_d["round_number"] == 2
    assert row_d["model"] == "w.pt" and row_d["model_kind"] == "tip"
    assert rows[4]["model_kind"] == "segment" and rows[4]["session_id"] == s2
    assert rows[0]["geo_agrees"] is True


def test_dart_rows_filters(tmp_path):
    p = tmp_path / "r.db"
    rec = Record(p)
    s1 = rec.start_session("w.pt", "tip")
    s2 = rec.start_session("w.pt", "tip")
    ids = {}
    for sid, n in ((s1, 1), (s1, 2), (s2, 1)):
        rid = rec.start_round(sid)
        ids[(sid, n)] = (rid, scored(rec, rid)["id"])
    raw = sqlite3.connect(str(p), isolation_level=None)
    for (sid, n), t in (((s1, 1), 100.0), ((s1, 2), 200.0), ((s2, 1), 300.0)):
        raw.execute("UPDATE rounds SET started_at = ? WHERE id = ?", (t, ids[(sid, n)][0]))
    raw.close()
    dart = lambda key: ids[key][1]  # noqa: E731
    assert [r["id"] for r in rec.dart_rows(session_id=s1)] == [dart((s1, 1)), dart((s1, 2))]
    assert [r["id"] for r in rec.dart_rows(start=200.0)] == [dart((s1, 2)), dart((s2, 1))]
    assert [r["id"] for r in rec.dart_rows(end=200.0)] == [dart((s1, 1))]
    assert [r["id"] for r in rec.dart_rows(start=100.0, end=300.0)] == [
        dart((s1, 1)), dart((s1, 2))]
    assert [r["id"] for r in rec.dart_rows(session_id=s1, start=150.0)] == [dart((s1, 2))]
    assert rec.dart_rows(session_id=s2, end=250.0) == []


def test_session_exists(tmp_path):
    rec = Record(tmp_path / "r.db")
    sid = rec.start_session("w.pt", "tip")
    assert rec.session_exists(sid) is True
    assert rec.session_exists(sid + 1) is False


def test_list_sessions_counts_match_get_session(tmp_path):
    rec = Record(tmp_path / "r.db")
    s1 = rec.start_session("a.pt", "tip")
    r1 = rec.start_round(s1)
    a = scored(rec, r1, "S1", geo=0.1)           # flagged "?"
    b = scored(rec, r1, "S2", geo=1.0, agrees=False)  # flagged "!geo"
    scored(rec, r1, "S3", geo=0.5)               # flagged "~"
    r2 = rec.start_round(s1)
    c = scored(rec, r2, "S4", geo=0.1)           # flagged, then deleted
    rec.delete(c["id"])                          # round 2 is all deleted
    r3 = rec.start_round(s1)
    d = scored(rec, r3, "S5", geo=0.1)
    rec.confirm(d["id"])                         # reviewed: not counted
    rec.add_missed_dart(r3, "t20")               # no geo data
    rec.correct(b["id"], "s7")                   # reviewed: not counted
    rec.start_round(s1)                          # empty round
    s2 = rec.start_session("b.pt", "segment")
    scored(rec, rec.start_round(s2), "D1", geo=0.9)
    rec.start_session("c.pt", "tip")
    assert a["id"]
    for row in rec.list_sessions():
        full = rec.get_session(row["id"])
        live_darts = [d for r in full["rounds"] for d in r["darts"] if d["status"] != "deleted"]
        assert row["darts"] == len(live_darts)
        assert row["rounds"] == full["round_count"]
        assert row["needs_review"] == sum(1 for d in live_darts if d["needs_review"])
    by_id = {r["id"]: r for r in rec.list_sessions()}
    assert by_id[s1]["needs_review"] == 2 and by_id[s1]["rounds"] == 2


def test_list_sessions_uses_one_query_per_call(tmp_path):
    rec = Record(tmp_path / "r.db")
    for i in range(5):
        sid = rec.start_session(f"{i}.pt", "tip")
        scored(rec, rec.start_round(sid), geo=0.1)
    selects = []
    rec._db.set_trace_callback(
        lambda sql: selects.append(sql) if sql.lstrip().upper().startswith("SELECT") else None
    )
    rows = rec.list_sessions()
    rec._db.set_trace_callback(None)
    assert len(rows) == 5
    assert len(selects) <= 2


def test_darts_missing_board_lists_only_unpositioned_scored_darts(tmp_path):
    rec = Record(tmp_path / "r.db")
    sid = rec.start_session("w.pt", "tip")
    rid = rec.start_round(sid)
    a = scored(rec, rid)
    b = rec.add_scored_dart(
        rid, segment="S9", tip=(1, 2), yolo_confidence=0.9, geo_confidence=1.0,
        geo_agrees=True, board=(3.0, 4.0))
    rec.add_missed_dart(rid, "m")
    rows = rec.darts_missing_board()
    assert [r["id"] for r in rows] == [a["id"]]
    assert set(rows[0]) == {"id", "tip_x", "tip_y", "session_started_at"}
    rec.set_board_position(a["id"], (1.0, 2.0))
    assert rec.darts_missing_board() == []
    assert b["id"] not in [r["id"] for r in rec.darts_missing_board()]


def test_round_darts_are_live_in_position_order(tmp_path):
    rec = Record(tmp_path / "r.db")
    _, rid = new_round(rec)
    a, b, c = (scored(rec, rid, s)["id"] for s in ("S1", "S2", "S3"))
    rec.delete(b)
    m = rec.add_missed_dart(rid, "m", position=1)["id"]
    assert [d["id"] for d in rec.round_darts(rid)] == [m, a, c]
    assert rec.round_darts(rid + 99) == []


def test_label_rows_newest_round_first_with_frame_flag(tmp_path):
    rec = Record(tmp_path / "r.db")
    s1 = rec.start_session("w.pt", "tip")
    r1 = rec.start_round(s1)
    a = rec.add_scored_dart(r1, segment="S20", tip=(1, 2), yolo_confidence=.9, geo_confidence=1.0,
                            geo_agrees=True, frame_path="frames/1/a.jpg")
    r2 = rec.start_round(s1)
    b = rec.add_scored_dart(r2, segment="S5", tip=(3, 4), yolo_confidence=.9, geo_confidence=.2,
                            geo_agrees=False)
    rows = rec.label_rows()
    assert [r["id"] for r in rows] == [b["id"], a["id"]]
    assert rows[1]["has_frame"] is True and rows[0]["has_frame"] is False
    assert rows[0]["geo_agrees"] is False and rows[0]["round_number"] == 2
    assert rec.label_rows(session_id=s1 + 1) == []
    rec.close()


def test_label_round_lists_every_dart_in_capture_order(tmp_path):
    rec = Record(tmp_path / "r.db")
    sid, rid = new_round(rec)
    a = scored(rec, rid, "S1")
    b = scored(rec, rid, "S2", geo=0.3, agrees=False)
    rec.delete(a["id"])
    out = rec.label_round(rid)
    assert [d["id"] for d in out["darts"]] == [a["id"], b["id"]]
    assert out["darts"][0]["status"] == "deleted"
    assert out["darts"][1]["flag"] == "!geo" and out["darts"][1]["tip_x"] == 10.0
    assert out["id"] == rid and out["session_id"] == sid and out["number"] == 1
    assert out["session_started_at"] > 0 and out["started_at"] > 0
    assert rec.label_round(rid + 99) is None
    rec.close()


def test_add_missed_dart_keeps_its_frame(tmp_path):
    rec = Record(tmp_path / "r.db")
    rid = rec.start_round(rec.start_session("w.pt", "tip"))
    d = rec.add_missed_dart(rid, "t20", frame_path="frames/s1/r1_1.jpg")
    assert d["frame_path"] == "frames/s1/r1_1.jpg"
    assert d["status"] == "added" and d["tip_x"] is None and d["model_segment"] is None
    assert rec.add_missed_dart(rid, "s1")["frame_path"] is None


def _two_rounds(path):
    rec = Record(path)
    sid = rec.start_session("w.pt", "tip")
    r1 = rec.start_round(sid)
    rec.add_scored_dart(r1, segment="S9", tip=(10, 20), yolo_confidence=0.9,
                        geo_confidence=1.0, geo_agrees=True, frame_path="frames/a.jpg")
    d2 = rec.add_scored_dart(r1, segment="S5", tip=(30, 40), yolo_confidence=0.9,
                             geo_confidence=1.0, geo_agrees=True)
    rec.delete(d2["id"])
    r2 = rec.start_round(sid)
    rec.add_scored_dart(r2, segment="T20", tip=(50, 60), yolo_confidence=0.9,
                        geo_confidence=1.0, geo_agrees=True, frame_path="frames/b.jpg")
    return rec, sid, r1, r2


def test_label_rounds_newest_first_with_darts(tmp_path):
    rec, sid, r1, r2 = _two_rounds(tmp_path / "r.db")
    got = rec.label_rounds()
    assert [r["id"] for r in got] == [r2, r1]
    assert got[1] == rec.label_round(r1)
    assert [d["status"] for d in got[1]["darts"]] == ["unreviewed", "deleted"]
    assert got[1]["session_started_at"] is not None
    other = rec.start_session("w.pt", "tip")
    rec.start_round(other)
    assert [r["id"] for r in rec.label_rounds(sid)] == [r2, r1]
    assert len(rec.label_rounds()) == 3
    rec.close()


def test_read_label_rounds_is_read_only(tmp_path):
    from dartscorer.record import read_label_rounds

    path = tmp_path / "r.db"
    rec, sid, r1, r2 = _two_rounds(path)
    rec.close()
    import os
    before_files = sorted(os.listdir(tmp_path))
    before_bytes = path.read_bytes()
    got = read_label_rounds(path)
    assert [r["id"] for r in got] == [r1, r2]
    assert got[0]["darts"][0]["frame_path"] == "frames/a.jpg"
    assert sorted(os.listdir(tmp_path)) == before_files
    assert path.read_bytes() == before_bytes
    gone = tmp_path / "sub" / "none.db"
    with pytest.raises(FileNotFoundError):
        read_label_rounds(gone)
    assert not gone.parent.exists()


def test_read_label_rounds_beside_an_open_record_sees_its_rows(tmp_path):
    from dartscorer.record import read_label_rounds

    path = tmp_path / "r.db"
    rec, sid, r1, r2 = _two_rounds(path)
    try:
        assert [r["id"] for r in read_label_rounds(path)] == [r1, r2]
    finally:
        rec.close()


def test_a_dart_whose_round_is_not_listed_is_skipped():
    rows_r = [{"id": 1, "session_id": 1, "number": 1, "started_at": 1.0, "session_started_at": 0.5}]
    assert Record._assemble_label_rounds(rows_r, [{"round_id": 2}]) == [{**rows_r[0], "darts": []}]
