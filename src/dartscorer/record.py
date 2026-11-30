"""The dart record: sessions, rounds and scored darts in SQLite.

No cv2, no HTTP. One ``Record`` per thread: it owns a single sqlite3
connection, which must not be shared across threads.
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager

from . import config
from .classes_v2 import parse_class_name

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


_SCHEMA = """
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


class Record:
    def __init__(self, path=None):
        path = config.RECORD_DB_PATH if path is None else path
        from pathlib import Path

        Path(path).parent.mkdir(parents=True, exist_ok=True)
        # isolation_level=None: transactions are explicit (see _write).
        self._db = sqlite3.connect(str(path), timeout=5.0, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.executescript(_SCHEMA)

    def close(self) -> None:
        self._db.close()

    @contextmanager
    def _write(self):
        """One write transaction; bumps meta.version before committing."""
        self._db.execute("BEGIN IMMEDIATE")
        try:
            yield self._db
            self._db.execute("UPDATE meta SET version = version + 1")
        except BaseException:
            self._db.execute("ROLLBACK")
            raise
        self._db.execute("COMMIT")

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
    ) -> dict:
        tip_x, tip_y = (float(tip[0]), float(tip[1]))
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
                       geo_agrees, status, frame_path)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'unreviewed', ?)""",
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
                ),
            )
            dart_id = cur.lastrowid
        return self.get_dart(dart_id)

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

    # -- reads ----------------------------------------------------------

    def _session_row(self, row: sqlite3.Row) -> dict:
        sid = row["id"]
        darts = self._db.execute(
            """SELECT d.* FROM darts d JOIN rounds r ON r.id = d.round_id
                WHERE r.session_id = ? AND d.status != 'deleted'""",
            (sid,),
        ).fetchall()
        n_rounds = self._db.execute(
            """SELECT COUNT(DISTINCT r.id) FROM rounds r JOIN darts d ON d.round_id = r.id
                WHERE r.session_id = ? AND d.status != 'deleted'""",
            (sid,),
        ).fetchone()[0]
        out = dict(row)
        out["darts"] = len(darts)
        out["rounds"] = n_rounds
        out["needs_review"] = sum(1 for d in darts if self._dart_dict(d)["needs_review"])
        return out

    def list_sessions(self) -> list[dict]:
        rows = self._db.execute("SELECT * FROM sessions ORDER BY id DESC").fetchall()
        return [self._session_row(r) for r in rows]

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
        out["rounds"] = rounds
        return out
