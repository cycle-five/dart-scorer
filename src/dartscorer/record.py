"""The dart record: sessions, rounds and scored darts in SQLite.

No cv2, no HTTP. One ``Record`` per thread: it owns a single sqlite3
connection, which must not be shared across threads.
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

from . import config
from .classes_v2 import parse_class_name, segment_shorthand

MAX_ROUND_DARTS = 3


class RecordError(Exception):
    """A refusal; str(e) is shown to the owner."""


class NotFound(RecordError):
    """Unknown session, round or dart id."""


def segment_name(segment: str) -> str:
    """'S9' -> 'Single 9', 'MISS' -> 'Miss'."""
    if segment == "MISS":
        return "Miss"
    return parse_class_name(segment)["label"].split(" → ")[0]


def segment_score(segment: str) -> int:
    if segment == "MISS":
        return 0
    return parse_class_name(segment)["score"]


def flag_for(geo_agrees, geo_confidence) -> str | None:
    """Marker for a dart the model was unsure about."""
    if geo_confidence is None:
        return None
    if geo_agrees is not None and not geo_agrees:
        return "!geo"
    if geo_confidence < config.GEO_CONF_MODERATE:
        return "?"
    if geo_confidence < config.GEO_CONF_HIGH:
        return "~"
    return None


SCHEMA_VERSION = 2  # stored in PRAGMA user_version

# Version 1 (part 1 of the record). Never edit: old databases were built from it.
_SCHEMA_V1 = (
    """CREATE TABLE IF NOT EXISTS sessions (
    id INTEGER PRIMARY KEY,
    started_at REAL NOT NULL,
    ended_at REAL,
    model TEXT NOT NULL,
    model_kind TEXT NOT NULL
)""",
    """CREATE TABLE IF NOT EXISTS rounds (
    id INTEGER PRIMARY KEY,
    session_id INTEGER NOT NULL REFERENCES sessions(id),
    number INTEGER NOT NULL,
    started_at REAL NOT NULL
)""",
    """CREATE TABLE IF NOT EXISTS darts (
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
)""",
    """CREATE TABLE IF NOT EXISTS meta (
    id INTEGER PRIMARY KEY CHECK (id = 1),
    version INTEGER NOT NULL
)""",
    """INSERT OR IGNORE INTO meta (id, version) VALUES (1, 0)""",
    """CREATE INDEX IF NOT EXISTS darts_round ON darts(round_id)""",
    """CREATE INDEX IF NOT EXISTS rounds_session ON rounds(session_id)""",
)

# Version 2: where the tip landed on the board, millimetres from the centre,
# x to the right, y down (20 is at negative y).
_SCHEMA_V2_COLUMNS = (("board_x_mm", "REAL"), ("board_y_mm", "REAL"))
_SCHEMA_V2_INDEXES = (
    "CREATE INDEX IF NOT EXISTS rounds_started ON rounds(started_at)",
)


def three_dart_average(points: int, darts: int) -> float | None:
    """Points per three darts to 1 dp; the one place an average is computed."""
    return round(points / darts * 3, 1) if darts else None


def round_picture_path(frames_dir, session_id: int, round_id: int) -> Path:
    """Where the one picture kept of a round lives (roundpicture.py)."""
    return Path(frames_dir) / str(session_id) / f"round_{round_id}.jpg"


_EXACT_SEGMENTS = (
    {f"{ring}{n}" for ring in "SDT" for n in range(1, 21)} | {"S_BULL", "D_BULL", "MISS"}
)


def is_segment(segment) -> bool:
    return segment in _EXACT_SEGMENTS


def parse_segment(text: str) -> str:
    """Owner-typed segment ('t20', 'S_BULL', 'm') -> canonical name."""
    cleaned = text.strip()
    if cleaned.upper() in _EXACT_SEGMENTS:
        return cleaned.upper()
    seg = segment_shorthand(cleaned)
    if seg is None or (seg not in _EXACT_SEGMENTS):
        raise RecordError(f"'{text}' is not a segment (try t20, d16, s5, sb, db, m)")
    return seg


_FULL = f"round is full ({MAX_ROUND_DARTS} darts); delete one first"


class Record:
    def __init__(self, path=None):
        path = config.RECORD_DB_PATH if path is None else path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None: transactions are explicit (see _write).
        self._db = sqlite3.connect(str(path), timeout=5.0, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        try:
            self._open_schema()
        except BaseException:
            self._db.close()
            raise

    def _user_version(self) -> int:
        return self._db.execute("PRAGMA user_version").fetchone()[0]

    def _open_schema(self) -> None:
        """Bring the database to SCHEMA_VERSION; a current one is not written."""
        version = self._user_version()
        if version == SCHEMA_VERSION:
            return
        self._check_not_newer(version)
        self._db.execute("BEGIN IMMEDIATE")
        try:
            # Another process may have migrated while we waited for the lock.
            version = self._user_version()
            self._check_not_newer(version)
            if version < SCHEMA_VERSION:
                if version == 0 and not self._has_table("sessions"):
                    for stmt in _SCHEMA_V1:
                        self._db.execute(stmt)
                    version = 1
                elif version == 0:
                    version = 1  # a part-1 database never set user_version
                if version == 1:
                    have = {r[1] for r in self._db.execute("PRAGMA table_info(darts)")}
                    for name, kind in _SCHEMA_V2_COLUMNS:
                        if name not in have:
                            self._db.execute(f"ALTER TABLE darts ADD COLUMN {name} {kind}")
                    for stmt in _SCHEMA_V2_INDEXES:
                        self._db.execute(stmt)
                self._db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            self._db.execute("COMMIT")
        except BaseException:
            if self._db.in_transaction:
                self._db.execute("ROLLBACK")
            raise

    @staticmethod
    def _check_not_newer(version: int) -> None:
        if version > SCHEMA_VERSION:
            raise RecordError("record was written by a newer version of dartscorer")

    def _has_table(self, name: str) -> bool:
        return (
            self._db.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)
            ).fetchone()
            is not None
        )

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def _write(self):
        """One write transaction; bumps meta.version before committing."""
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield self._db
            self._db.execute("UPDATE meta SET version = version + 1")
            self._db.execute("COMMIT")
        except BaseException:
            self._db.execute("ROLLBACK")
            raise

    def version(self) -> int:
        return self._db.execute("SELECT version FROM meta").fetchone()[0]

    # -- sessions and rounds -------------------------------------------

    def close_stale_sessions(self) -> int:
        with self._write() as db:
            cur = db.execute(
                """UPDATE sessions SET ended_at = COALESCE(
                       (SELECT MAX(d.created_at) FROM darts d
                          JOIN rounds r ON r.id = d.round_id
                         WHERE r.session_id = sessions.id),
                       started_at)
                   WHERE ended_at IS NULL"""
            )
            return cur.rowcount

    def start_session(self, model: str, model_kind: str) -> int:
        with self._write() as db:
            cur = db.execute(
                "INSERT INTO sessions (started_at, model, model_kind) VALUES (?, ?, ?)",
                (time.time(), model, model_kind),
            )
            return cur.lastrowid

    def end_session(self, session_id: int) -> None:
        with self._write() as db:
            db.execute(
                "UPDATE sessions SET ended_at = ? WHERE id = ?",
                (time.time(), session_id),
            )

    def start_round(self, session_id: int) -> int:
        with self._write() as db:
            if db.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone() is None:
                raise NotFound(f"No session {session_id}")
            number = db.execute(
                "SELECT COALESCE(MAX(number), 0) + 1 FROM rounds WHERE session_id = ?",
                (session_id,),
            ).fetchone()[0]
            cur = db.execute(
                "INSERT INTO rounds (session_id, number, started_at) VALUES (?, ?, ?)",
                (session_id, number, time.time()),
            )
            return cur.lastrowid

    # -- darts ----------------------------------------------------------

    def add_scored_dart(
        self,
        round_id: int,
        *,
        segment: str,
        tip,
        yolo_confidence: float,
        geo_confidence: float,
        geo_agrees: bool,
        frame_path: str | None = None,
        board=None,
    ) -> dict:
        if not is_segment(segment):
            raise RecordError(f"'{segment}' is not a segment")
        tip_x, tip_y = (float(tip[0]), float(tip[1]))
        board_x, board_y = (None, None) if board is None else (float(board[0]), float(board[1]))
        with self._write() as db:
            if db.execute("SELECT 1 FROM rounds WHERE id = ?", (round_id,)).fetchone() is None:
                raise NotFound(f"No round {round_id}")
            position = (
                db.execute(
                    "SELECT COUNT(*) FROM darts WHERE round_id = ? AND status != 'deleted'",
                    (round_id,),
                ).fetchone()[0]
                + 1
            )
            cur = db.execute(
                """INSERT INTO darts (round_id, position, created_at, tip_x, tip_y,
                       model_segment, segment, score, yolo_confidence, geo_confidence,
                       geo_agrees, status, frame_path, board_x_mm, board_y_mm)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'unreviewed', ?, ?, ?)""",
                (
                    round_id,
                    position,
                    time.time(),
                    tip_x,
                    tip_y,
                    segment,
                    segment,
                    segment_score(segment),
                    yolo_confidence,
                    geo_confidence,
                    None if geo_agrees is None else int(bool(geo_agrees)),
                    frame_path,
                    board_x,
                    board_y,
                ),
            )
            dart_id = cur.lastrowid
        return self.get_dart(dart_id)

    def set_board_position(self, dart_id: int, board) -> None:
        board_x, board_y = float(board[0]), float(board[1])
        with self._write() as db:
            self._need_dart(db, dart_id)
            db.execute(
                "UPDATE darts SET board_x_mm = ?, board_y_mm = ? WHERE id = ?",
                (board_x, board_y, dart_id),
            )

    def darts_missing_board(self) -> list[dict]:
        """Scored darts with a tip but no board position, with their session's start."""
        rows = self._db.execute(
            """SELECT d.id, d.tip_x, d.tip_y, s.started_at AS session_started_at
                 FROM darts d JOIN rounds r ON r.id = d.round_id
                 JOIN sessions s ON s.id = r.session_id
                WHERE d.tip_x IS NOT NULL AND d.board_x_mm IS NULL
                ORDER BY d.id"""
        ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _dart_dict(row: sqlite3.Row) -> dict:
        d = dict(row)
        d["geo_agrees"] = None if d["geo_agrees"] is None else bool(d["geo_agrees"])
        d["name"] = segment_name(d["segment"])
        d["model_name"] = None if d["model_segment"] is None else segment_name(d["model_segment"])
        d["flag"] = flag_for(d["geo_agrees"], d["geo_confidence"])
        d["needs_review"] = d["flag"] is not None and d["status"] == "unreviewed"
        return d

    def get_dart(self, dart_id: int) -> dict | None:
        row = self._db.execute("SELECT * FROM darts WHERE id = ?", (dart_id,)).fetchone()
        return None if row is None else self._dart_dict(row)

    def round_darts(self, round_id: int) -> list[dict]:
        """The live darts of a round in position order ([] for an unknown round)."""
        rows = self._db.execute(
            "SELECT * FROM darts WHERE round_id = ? AND status != 'deleted' "
            "ORDER BY position IS NULL, position, id", (round_id,)).fetchall()
        return [self._dart_dict(r) for r in rows]

    # -- owner edits ----------------------------------------------------

    @staticmethod
    def _need_dart(db, dart_id: int) -> sqlite3.Row:
        row = db.execute("SELECT * FROM darts WHERE id = ?", (dart_id,)).fetchone()
        if row is None:
            raise NotFound(f"No dart {dart_id}")
        return row

    @staticmethod
    def _live_count(db, round_id: int) -> int:
        return db.execute(
            "SELECT COUNT(*) FROM darts WHERE round_id = ? AND status != 'deleted'",
            (round_id,),
        ).fetchone()[0]

    @staticmethod
    def _renumber(db, round_id: int) -> None:
        ids = db.execute(
            "SELECT id FROM darts WHERE round_id = ? AND status != 'deleted' "
            "ORDER BY position, id",
            (round_id,),
        ).fetchall()
        for pos, r in enumerate(ids, start=1):
            db.execute("UPDATE darts SET position = ? WHERE id = ?", (pos, r["id"]))

    @staticmethod
    def _open_slot(db, round_id: int, position: int) -> None:
        """Shift live darts at or after ``position`` one place later."""
        db.execute(
            "UPDATE darts SET position = position + 1 "
            "WHERE round_id = ? AND status != 'deleted' AND position >= ?",
            (round_id, position),
        )

    def confirm(self, dart_id: int) -> dict:
        with self._write() as db:
            row = self._need_dart(db, dart_id)
            if row["status"] == "deleted":
                raise RecordError("dart is deleted; restore it first")
            if row["status"] == "corrected":
                raise RecordError(
                    f"already corrected to {segment_name(row['segment'])}; "
                    "correct it again to change it"
                )
            status = "added" if row["status"] == "added" else "confirmed"
            db.execute(
                "UPDATE darts SET status = ?, reviewed_at = ? WHERE id = ?",
                (status, time.time(), dart_id),
            )
        return self.get_dart(dart_id)

    def correct(self, dart_id: int, text: str) -> dict:
        with self._write() as db:
            row = self._need_dart(db, dart_id)
            if row["status"] == "deleted":
                raise RecordError("dart is deleted; restore it first")
            segment = parse_segment(text)
            if row["status"] == "added":
                status = "added"
            elif segment == row["model_segment"]:
                status = "confirmed"
            else:
                status = "corrected"
            db.execute(
                "UPDATE darts SET segment = ?, score = ?, status = ?, reviewed_at = ? "
                "WHERE id = ?",
                (segment, segment_score(segment), status, time.time(), dart_id),
            )
        return self.get_dart(dart_id)

    def delete(self, dart_id: int) -> dict:
        with self._write() as db:
            row = self._need_dart(db, dart_id)
            if row["status"] == "deleted":
                raise RecordError("dart is already deleted")
            db.execute(
                "UPDATE darts SET prev_status = status, prev_position = position, "
                "status = 'deleted', position = NULL WHERE id = ?",
                (dart_id,),
            )
            self._renumber(db, row["round_id"])
        return self.get_dart(dart_id)

    def restore(self, dart_id: int) -> dict:
        with self._write() as db:
            row = self._need_dart(db, dart_id)
            if row["status"] != "deleted":
                raise RecordError("dart is not deleted")
            live = self._live_count(db, row["round_id"])
            if live >= MAX_ROUND_DARTS:
                raise RecordError(_FULL)
            position = min(row["prev_position"] or live + 1, live + 1)
            self._open_slot(db, row["round_id"], position)
            db.execute(
                "UPDATE darts SET status = prev_status, position = ?, "
                "prev_status = NULL, prev_position = NULL WHERE id = ?",
                (position, dart_id),
            )
        return self.get_dart(dart_id)

    def add_missed_dart(self, round_id: int, text: str, position: int | None = None,
                        frame_path: str | None = None, before: int | None = None) -> dict:
        """Add a dart the scorer missed: last, at ``position``, or just before the dart ``before``."""
        with self._write() as db:
            if db.execute("SELECT 1 FROM rounds WHERE id = ?", (round_id,)).fetchone() is None:
                raise NotFound(f"No round {round_id}")
            live = self._live_count(db, round_id)
            if live >= MAX_ROUND_DARTS:
                raise RecordError(_FULL)
            segment = parse_segment(text)
            if before is not None:
                row = db.execute("SELECT position FROM darts WHERE id = ? AND round_id = ? "
                                 "AND status != 'deleted'", (before, round_id)).fetchone()
                if row is None:
                    raise RecordError("that dart is no longer in the round")
                position = row["position"]
            if position is None:
                position = live + 1
            elif not 1 <= position <= live + 1:
                raise RecordError(f"position must be 1 to {live + 1}")
            self._open_slot(db, round_id, position)
            now = time.time()
            cur = db.execute(
                """INSERT INTO darts (round_id, position, created_at, segment, score,
                       status, reviewed_at, frame_path)
                   VALUES (?, ?, ?, ?, ?, 'added', ?, ?)""",
                (round_id, position, now, segment, segment_score(segment), now, frame_path),
            )
            dart_id = cur.lastrowid
        return self.get_dart(dart_id)

    # -- reads ----------------------------------------------------------

    _COUNTS_SQL = f"""
        SELECT r.session_id AS session_id,
               COUNT(*) AS darts,
               COALESCE(SUM(d.score), 0) AS points,
               COUNT(DISTINCT r.id) AS rounds,
               COALESCE(SUM(d.status = 'unreviewed' AND d.geo_confidence IS NOT NULL
                            AND (d.geo_agrees = 0
                                 OR d.geo_confidence < {config.GEO_CONF_HIGH!r})), 0)
                   AS needs_review
          FROM darts d JOIN rounds r ON r.id = d.round_id
         WHERE d.status != 'deleted' {{where}}
         GROUP BY r.session_id"""

    @staticmethod
    def _with_counts(row: sqlite3.Row, counts: dict) -> dict:
        out = dict(row)
        c = counts.get(row["id"])
        out["darts"] = c["darts"] if c else 0
        out["points"] = c["points"] if c else 0
        out["three_dart_average"] = three_dart_average(out["points"], out["darts"])
        out["rounds"] = c["rounds"] if c else 0
        out["needs_review"] = c["needs_review"] if c else 0
        return out

    def _counts(self, session_id: int | None = None) -> dict:
        if session_id is None:
            sql, args = self._COUNTS_SQL.format(where=""), ()
        else:
            sql, args = self._COUNTS_SQL.format(where="AND r.session_id = ?"), (session_id,)
        return {r["session_id"]: r for r in self._db.execute(sql, args)}

    def _session_row(self, row: sqlite3.Row) -> dict:
        return self._with_counts(row, self._counts(row["id"]))

    def list_sessions(self) -> list[dict]:
        rows = self._db.execute("SELECT * FROM sessions ORDER BY id DESC").fetchall()
        counts = self._counts()
        return [self._with_counts(r, counts) for r in rows]

    def session_exists(self, session_id: int) -> bool:
        return (
            self._db.execute("SELECT 1 FROM sessions WHERE id = ?", (session_id,)).fetchone()
            is not None
        )

    def dart_rows(
        self,
        *,
        session_id: int | None = None,
        start: float | None = None,
        end: float | None = None,
    ) -> list[dict]:
        """Every dart in scope, deleted ones included, flattened with its session and round."""
        where, args = [], []
        if session_id is not None:
            where.append("s.id = ?")
            args.append(session_id)
        if start is not None:
            where.append("r.started_at >= ?")
            args.append(start)
        if end is not None:
            where.append("r.started_at < ?")
            args.append(end)
        sql = """SELECT d.id, s.id AS session_id, s.started_at AS session_started_at,
                        s.model, s.model_kind, r.id AS round_id, r.number AS round_number,
                        r.started_at AS round_started_at, d.position, d.created_at,
                        d.segment, d.score, d.status, d.model_segment, d.geo_confidence,
                        d.geo_agrees, d.board_x_mm, d.board_y_mm
                   FROM darts d JOIN rounds r ON r.id = d.round_id
                   JOIN sessions s ON s.id = r.session_id"""
        if where:
            sql += " WHERE " + " AND ".join(where)
        sql += " ORDER BY s.id, r.number, d.position IS NULL, d.position, d.id"
        out = []
        for row in self._db.execute(sql, args):
            d = dict(row)
            d["geo_agrees"] = None if d["geo_agrees"] is None else bool(d["geo_agrees"])
            out.append(d)
        return out

    @staticmethod
    def _assemble_label_rounds(round_rows, dart_rows) -> list[dict]:
        """Rounds with their darts attached; a dart whose round is not listed is skipped."""
        rounds = [dict(r) for r in round_rows]
        by_id = {r["id"]: r for r in rounds}
        for r in rounds:
            r["darts"] = []
        for row in dart_rows:
            owner = by_id.get(row["round_id"])
            if owner is not None:
                owner["darts"].append(Record._dart_dict(row))
        return rounds

    @staticmethod
    def _label_rounds(db, where: str = "", params: tuple = (), newest_first: bool = False) -> list[dict]:
        """Rounds with every dart of every status in capture order (shared by every reader).

        Both SELECTs run in one read transaction, so a round and dart written
        meanwhile by a live scorer cannot appear in one and not the other.
        """
        order = "DESC" if newest_first else "ASC"
        own = not db.in_transaction
        if own:
            db.execute("BEGIN")
        try:
            round_rows = db.execute(
                "SELECT r.id, r.session_id, r.number, r.started_at, "
                "s.started_at AS session_started_at FROM rounds r "
                f"JOIN sessions s ON s.id = r.session_id {where} ORDER BY r.id {order}",
                params,
            ).fetchall()
            dart_rows = db.execute(
                "SELECT d.* FROM darts d JOIN rounds r ON r.id = d.round_id "
                "JOIN sessions s ON s.id = r.session_id " + where + " ORDER BY d.round_id, d.id",
                params,
            ).fetchall()
        finally:
            if own and db.in_transaction:
                db.execute("ROLLBACK")
        return Record._assemble_label_rounds(round_rows, dart_rows)

    def label_round(self, round_id: int) -> dict | None:
        """One round with every dart of every status in capture order, or None."""
        found = self._label_rounds(self._db, "WHERE r.id = ?", (round_id,))
        return found[0] if found else None

    def round_place(self, round_id: int | None = None) -> dict | None:
        """{id, session_id, number, live} of a round (None: of the newest round), or None."""
        where, params = ("", ()) if round_id is None else ("WHERE r.id = ?", (round_id,))
        row = self._db.execute(
            "SELECT r.id, r.session_id, r.number, "
            "(SELECT COUNT(*) FROM darts d WHERE d.round_id = r.id AND d.status != 'deleted') "
            f"AS live FROM rounds r {where} ORDER BY r.id DESC LIMIT 1",
            params,
        ).fetchone()
        return None if row is None else dict(row)

    def label_rounds(self, session_id: int | None = None) -> list[dict]:
        """Every round (of one session, or of all) as label_round shapes it, newest first."""
        if session_id is None:
            return self._label_rounds(self._db, newest_first=True)
        return self._label_rounds(self._db, "WHERE r.session_id = ?", (session_id,), True)

    def default_session_id(self) -> int | None:
        row = self._db.execute(
            "SELECT id FROM sessions WHERE ended_at IS NULL ORDER BY id DESC LIMIT 1"
        ).fetchone()
        if row is None:
            row = self._db.execute("SELECT id FROM sessions ORDER BY id DESC LIMIT 1").fetchone()
        return None if row is None else row["id"]

    def get_session(self, session_id: int) -> dict | None:
        row = self._db.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if row is None:
            return None
        out = self._session_row(row)
        rounds = []
        for r in self._db.execute(
            "SELECT * FROM rounds WHERE session_id = ? ORDER BY number DESC", (session_id,)
        ).fetchall():
            live = self._db.execute(
                "SELECT * FROM darts WHERE round_id = ? AND status != 'deleted' ORDER BY position, id",
                (r["id"],),
            ).fetchall()
            dead = self._db.execute(
                "SELECT * FROM darts WHERE round_id = ? AND status = 'deleted' "
                "ORDER BY prev_position, id",
                (r["id"],),
            ).fetchall()
            darts = [self._dart_dict(d) for d in live] + [self._dart_dict(d) for d in dead]
            rounds.append(
                {
                    "id": r["id"],
                    "number": r["number"],
                    "started_at": r["started_at"],
                    "total": sum(d["score"] for d in darts if d["status"] != "deleted"),
                    "darts": darts,
                }
            )
        out["round_count"] = out["rounds"]  # same rule as list_sessions
        out["rounds"] = rounds
        return out


def read_label_rounds(path) -> list[dict]:
    """Every round as `Record.label_round` shapes it, oldest first, from a read-only view.

    Creates and writes nothing. A database in WAL mode with no `-wal`/`-shm` beside
    it (nobody has it open) is opened with `immutable=1`, because a plain read-only
    connection would create those files. Immutable is only safe while nobody opens
    the file: a scorer starting mid-read can make this raise `sqlite3.DatabaseError`
    or return stale rows, never write. Callers should catch `sqlite3.Error` and say
    "stop the scorer or try again". There is no retry here. With `-wal`/`-shm`
    present the read is a plain read-only one inside a single transaction.
    """
    from urllib.parse import quote

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(str(path))
    base = f"file:{quote(str(path.resolve()))}?mode=ro"
    if not (Path(str(path) + "-wal").exists() or Path(str(path) + "-shm").exists()):
        base += "&immutable=1"
    db = sqlite3.connect(base, uri=True, timeout=5.0, isolation_level=None)
    try:
        db.row_factory = sqlite3.Row
        return Record._label_rounds(db)
    finally:
        db.close()
