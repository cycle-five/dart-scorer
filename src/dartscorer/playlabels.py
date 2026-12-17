"""The old per-picture play labels (play_labels.jsonl), read only, plus shared helpers.

Nothing writes play_labels.jsonl any more: dart labels (dartlabels.py) replaced
it. This module keeps what the new code still needs: reading the old file
(`read_labels`), adapting its clicks to darts (`_pair`), the queue filters
(`matches`), the segment under a point (`_segment_at`), the calibration
(`load_calibration`, `_is_calibrated`) and `append_labels`, the one-write
append that dartlabels uses for its own file. Pure Python: no HTTP, no OpenCV.
"""

from __future__ import annotations

import json
import math
import threading
from pathlib import Path

from . import config
from .record import RecordError, flag_for

FILTERS = ("all", "reviewed", "wrong", "unsure", "unsure_right", "unsure_wrong")
STATES = ("labelled", "excluded", "cleared")

_append_lock = threading.Lock()


class LabelError(RecordError):
    """A bad request body or filter; the server answers 400."""


# -- the file ---------------------------------------------------------

def labels_path_for(db_path) -> Path:
    return Path(db_path).parent / config.RECORD_LABELS_NAME


def _line_is_usable(line: dict) -> bool:
    """False for a line the label view could not draw (hand-edited, damaged)."""
    tips = line.get("tips", [])
    if not isinstance(tips, list):
        return False
    for t in tips:
        if not isinstance(t, dict) or not _is_number(t.get("x")) or not _is_number(t.get("y")):
            return False
    if line["state"] == "labelled":
        for k in ("width", "height"):
            if not _is_int(line.get(k)) or line[k] < 1:
                return False
        if not isinstance(line.get("frame"), str) or not line["frame"]:
            return False
        if not _is_number(line.get("taken_at")) or not _is_int(line.get("round_id")):
            return False
    return True


def read_labels(path) -> dict[int, dict]:
    """Newest line per dart id; cleared ones dropped; bad lines skipped."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except (FileNotFoundError, OSError):
        return {}
    newest: dict[int, dict] = {}
    for raw in text.splitlines():
        try:
            line = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(line, dict):
            continue
        dart_id = line.get("dart_id")
        if isinstance(dart_id, bool) or not isinstance(dart_id, int):
            continue
        if line.get("state") not in STATES or not _line_is_usable(line):
            continue
        newest[dart_id] = line
    return {k: v for k, v in newest.items() if v["state"] != "cleared"}


def append_labels(path, entries: list[dict]) -> None:
    """Add lines, all in a single write, creating the directory if needed."""
    if not entries:
        return
    path = Path(path)
    text = "".join(json.dumps(e, separators=(",", ":")) + "\n" for e in entries)
    with _append_lock:
        path.parent.mkdir(parents=True, exist_ok=True)
        # A torn last line (a crash mid-write) must not swallow this one.
        try:
            with open(path, "rb") as f:
                f.seek(0, 2)
                if f.tell():
                    f.seek(-1, 2)
                    if f.read(1) != b"\n":
                        text = "\n" + text
        except FileNotFoundError:
            pass
        with open(path, "a", encoding="utf-8") as f:
            f.write(text)


def append_label(path, entry: dict) -> None:
    """Add one line, in a single write, creating the directory if needed."""
    append_labels(path, [entry])


# -- filters -----------------------------------------------------------

def matches(filter_name: str, dart: dict) -> bool:
    if filter_name not in FILTERS:
        raise LabelError(f"Unknown filter '{filter_name}'")
    status = dart["status"]
    flag = flag_for(dart.get("geo_agrees"), dart.get("geo_confidence"))
    if filter_name == "all":
        return True
    if filter_name == "reviewed":
        return status != "unreviewed"
    if filter_name == "wrong":
        return status in ("corrected", "deleted", "added")
    if filter_name == "unsure":
        return flag is not None
    if filter_name == "unsure_right":
        return flag is not None and status == "confirmed"
    return flag is not None and status in ("corrected", "deleted")  # unsure_wrong


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


# -- pairing old clicks with the model's tips ---------------------------

def _pair(cands: list[dict], tips: list, width: int) -> dict[int, tuple[int, float]]:
    """Greedy nearest-first pairing; {candidate index: (tip index, pixels)}."""
    reach = config.LABEL_MATCH_MAX_FRAC * width
    pairs = sorted(
        (math.hypot(t[0] - d["tip_x"], t[1] - d["tip_y"]), ci, ti)
        for ci, d in enumerate(cands) for ti, t in enumerate(tips))
    used_c, used_t, out = set(), set(), {}
    for dist, ci, ti in pairs:
        if dist > reach:
            break
        if ci in used_c or ti in used_t:
            continue
        used_c.add(ci)
        used_t.add(ti)
        out[ci] = (ti, dist)
    return out


def _segment_at(point, mapping) -> tuple[tuple[float, float], str]:
    """The board point and the segment name (e.g. 'T20', 'MISS') under a picture point."""
    from .board import apply_homography, classify_dart
    from .classes_v2 import parse_class_name

    bx, by = apply_homography((float(point[0]), float(point[1])), mapping)
    if not (math.isfinite(bx) and math.isfinite(by)):
        raise ValueError("point off the board plane")
    geo = classify_dart(bx, by)
    if geo["ring"] == "miss":
        return (bx, by), "MISS"
    return (bx, by), parse_class_name(geo["segment"])["segment"]


# -- calibration ----------------------------------------------------------

def _is_calibrated(round_: dict, mapping, calibrated_at) -> bool:
    return (mapping is not None and calibrated_at is not None
            and round_["session_started_at"] >= calibrated_at)


def load_calibration() -> tuple[object | None, float | None]:
    """(mapping, calibration file mtime), or (None, None); never raises."""
    try:
        from .board import load_board_mapping

        path = Path(config.BOARD_HOMOGRAPHY_PATH)
        mapping = load_board_mapping(path)
        if mapping is None:
            return None, None
        return mapping, path.stat().st_mtime
    except Exception:
        return None, None
