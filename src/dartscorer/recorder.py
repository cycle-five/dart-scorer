"""The scorer's write-only view of the dart record.

No method raises: a refused edit prints one line and carries on; any other
failure (sqlite, disk) prints one line and turns the recorder into a no-op so
the camera loop is never disturbed. Create it, and call everything, on the
scorer's main thread: the underlying ``Record`` is opened lazily in ``start``.
"""

import math
import os
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2

from dartscorer import config
from dartscorer.board import apply_homography
from dartscorer.record import (Record, RecordError, is_segment, parse_segment,
                               round_picture_path)


def board_position(tip, mapping) -> tuple[float, float] | None:
    """(x, y) in mm from the board centre, y down; None without a usable mapping."""
    if mapping is None:
        return None
    try:
        x, y = apply_homography((float(tip[0]), float(tip[1])), mapping)
        cx, cy = config.CANONICAL_CENTER
        pos = (float(x) - cx, float(y) - cy)
    except Exception:
        return None
    return pos if all(math.isfinite(v) for v in pos) else None


class SessionRecorder:
    """Writes sessions, rounds and darts; confirms or corrects the last dart."""

    def __init__(self, db_path=None, frames_dir=None, out=print, mapping=None):
        self._db_path = config.RECORD_DB_PATH if db_path is None else Path(db_path)
        self._frames_dir = Path(config.RECORD_FRAMES_DIR if frames_dir is None else frames_dir)
        self._out = out
        self._mapping = mapping
        self._record = None
        self._disabled = False
        self._read_failed = False
        self._round_id = None
        self._round_number = 0
        self.session_id = None
        self.last_dart_id = None

    # -- failure handling ------------------------------------------------

    def _guard(self, fn, failed=None):
        """Run fn; map a refusal to a printed line and any other error to disabled."""
        if self._disabled:
            return failed
        try:
            return fn()
        except RecordError as e:
            self._out(f"record: {e}")
        except Exception as e:
            self._disabled = True
            self._out(f"record: disabled ({e}) — scoring continues")
        return failed

    # -- session ---------------------------------------------------------

    def start(self, model: str, model_kind: str):
        def go():
            self._record = Record(self._db_path)
            self._record.close_stale_sessions()
            self.session_id = self._record.start_session(model, model_kind)
            return self.session_id
        return self._guard(go)

    def end(self) -> None:
        def go():
            if self._record is None:
                return
            try:
                if self.session_id is not None:
                    self._record.end_session(self.session_id)
            finally:
                record, self._record = self._record, None
                record.close()
        self._guard(go)

    # -- darts -----------------------------------------------------------

    def round_over(self) -> None:
        self._round_id = None

    def _save_frame(self, frame) -> str | None:
        if frame is None:
            return None
        try:
            folder = self._frames_dir / str(self.session_id)
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / f"r{self._round_number}_{int(time.time() * 1000)}.jpg"
            if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 92]):
                return None
            return path.relative_to(self._frames_dir.parent).as_posix()
        except Exception:
            return None

    def save_round_picture(self, frame) -> bool:
        """Replace the picture of the round in progress; False without one.

        A failure is raised to the caller (roundpicture.py) and leaves the
        record working.
        """
        if (self._disabled or self._record is None or self.session_id is None
                or self._round_id is None):
            return False
        ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
        if not ok:
            raise OSError("could not encode the picture")
        path = round_picture_path(self._frames_dir, self.session_id, self._round_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_name(path.name + ".tmp")
        try:
            partial.write_bytes(data.tobytes())
            os.replace(partial, path)     # a reader never sees half a picture
        finally:
            partial.unlink(missing_ok=True)
        return True

    def dart_scored(self, det: dict, frame):
        def go():
            if self._record is None or self.session_id is None:
                return None
            if not is_segment(det["segment"]):
                self.last_dart_id = None
                raise RecordError(f"'{det['segment']}' is not a segment; dart not recorded")
            if self._round_id is None:
                self._round_id = self._record.start_round(self.session_id)
                self._round_number += 1
            tip = det.get("tip_f", det["tip"])
            dart = self._record.add_scored_dart(
                self._round_id,
                segment=det["segment"],
                tip=tip,
                yolo_confidence=float(det["yolo_confidence"]),
                geo_confidence=float(det["confidence"]),
                geo_agrees=det.get("geo_agrees", True),
                frame_path=self._save_frame(frame),
                board=board_position(tip, self._mapping),
            )
            self.last_dart_id = dart["id"]
            return self.last_dart_id
        return self._guard(go)

    def dart_typed(self, text: str, frame):
        """Record a dart the model missed, typed by the owner, with its picture."""
        def go():
            if self._record is None or self.session_id is None:
                return None
            try:
                parse_segment(text)     # refuse before a round or a picture exists
            except Exception:
                self.last_dart_id = None
                raise
            if self._round_id is None:
                self._round_id = self._record.start_round(self.session_id)
                self._round_number += 1
            try:
                dart = self._record.add_missed_dart(
                    self._round_id, text, frame_path=self._save_frame(frame))
            except Exception:
                self.last_dart_id = None   # y/n must not edit the previous dart
                raise
            self.last_dart_id = dart["id"]
            return self.last_dart_id
        return self._guard(go)

    # -- y / n -----------------------------------------------------------

    def confirm_last(self) -> bool:
        if self.last_dart_id is None or self._record is None:
            return False
        def go():
            self._record.confirm(self.last_dart_id)
            return True
        return self._guard(go, False)

    def correct_last(self, text: str) -> bool:
        if self.last_dart_id is None or self._record is None:
            return False
        def go():
            self._record.correct(self.last_dart_id, text)
            return True
        return self._guard(go, False)

    # -- x ---------------------------------------------------------------

    def delete_dart(self, dart_id: int | None) -> bool:
        """Delete a dart of the round (it was not a dart)."""
        if dart_id is None or self._record is None:
            return False
        def go():
            self._record.delete(dart_id)
            return True
        deleted = self._guard(go, False)
        if dart_id == self.last_dart_id:
            self.last_dart_id = None   # y/n must not edit a dart that is gone
        return deleted

    # -- reads -----------------------------------------------------------

    def current_round_darts(self) -> list[dict] | None:
        """The live darts of the round in progress ([] before the first dart of
        a round); None when disabled or the read fails. A failed read prints one
        line per outage and never disables writing."""
        if self._disabled or self._record is None:
            return None
        if self._round_id is None:
            return []
        try:
            darts = self._record.round_darts(self._round_id)
        except Exception as e:
            if not self._read_failed:
                self._out(f"record: could not read the round ({e}) — scoring continues")
            self._read_failed = True
            return None
        self._read_failed = False
        return darts
