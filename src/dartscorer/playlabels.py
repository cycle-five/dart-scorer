"""Labels for frames saved during play: the click file, filters, queue and check.

A label is a fact about one saved picture: "these are its dart tips", clicked
by the owner. They live in an append-only JSONL file beside the dart record
and never touch it. Pure Python: no HTTP, no OpenCV; the board geometry is
imported only where a check needs it.
"""

from __future__ import annotations

import json
import math
import threading
import time
from pathlib import Path

from . import config
from .record import NotFound, RecordError, flag_for

FILTERS = ("all", "reviewed", "wrong", "unsure", "unsure_right", "unsure_wrong")
STATES = ("labelled", "excluded", "cleared")
DONE_STATES = ("labelled", "excluded")
MAX_SIZE = 10000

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


def _for_picture(line: dict | None, frame_path) -> dict | None:
    """A label belongs to one picture: a line written for another file is not this dart's."""
    if line is not None and line.get("frame") == frame_path:
        return line
    return None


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


# -- filters and the queue ---------------------------------------------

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


def queue(rows: list[dict], labels: dict[int, dict], filter_name: str) -> dict:
    """The rounds holding a matching dart and at least one frame, in row order."""
    if filter_name not in FILTERS:
        raise LabelError(f"Unknown filter '{filter_name}'")
    grouped: dict[int, dict] = {}
    for row in rows:
        g = grouped.get(row["round_id"])
        if g is None:
            g = grouped[row["round_id"]] = {
                "id": row["round_id"], "session_id": row["session_id"],
                "number": row["round_number"], "frames": 0, "done": 0, "hit": False}
        if matches(filter_name, row):
            g["hit"] = True
        if row["has_frame"]:
            g["frames"] += 1
            if (_for_picture(labels.get(row["id"]), row.get("frame_path")) or {}).get("state") in DONE_STATES:
                g["done"] += 1
    counts = {"rounds": 0, "frames": 0, "labelled": 0, "excluded": 0}
    out = []
    for g in grouped.values():
        if not g["hit"] or g["frames"] == 0:
            continue
        out.append({k: g[k] for k in ("id", "session_id", "number", "frames", "done")})
        counts["rounds"] += 1
        counts["frames"] += g["frames"]
    listed = {g["id"] for g in out}
    for row in rows:
        if row["round_id"] in listed and row["has_frame"]:
            state = (_for_picture(labels.get(row["id"]), row.get("frame_path")) or {}).get("state")
            if state in DONE_STATES:
                counts[state] += 1
    return {"filter": filter_name, "rounds": out, "counts": counts}


# -- validating a save --------------------------------------------------

def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def parse_save(body) -> dict:
    if not isinstance(body, dict):
        raise LabelError("Expected a JSON object")
    state = body.get("state")
    if state not in STATES:
        raise LabelError("state must be labelled, excluded or cleared")
    if state != "labelled":
        return {"state": state, "tips": [], "width": None, "height": None}
    width, height = body.get("width"), body.get("height")
    for name, v in (("width", width), ("height", height)):
        if not _is_int(v) or not 1 <= v <= MAX_SIZE:
            raise LabelError(f"{name} must be a whole number from 1 to {MAX_SIZE}")
    tips = body.get("tips")
    if not isinstance(tips, list):
        raise LabelError("tips must be a list")
    if len(tips) > config.LABEL_MAX_TIPS:
        raise LabelError(f"At most {config.LABEL_MAX_TIPS} tips")
    out = []
    for tip in tips:
        if not isinstance(tip, (list, tuple)) or len(tip) != 2 or not all(map(_is_number, tip)):
            raise LabelError("Each tip must be two finite numbers")
        x, y = float(tip[0]), float(tip[1])
        if not (0 <= x < width and 0 <= y < height):
            raise LabelError("A tip lies outside the picture")
        out.append((x, y))
    return {"state": "labelled", "tips": out, "width": width, "height": height}


# -- the check ----------------------------------------------------------

def _candidates(frame_dart: dict, round_darts: list[dict]) -> list[dict]:
    return [d for d in round_darts
            if d.get("tip_x") is not None and d["status"] != "deleted"
            and d["id"] <= frame_dart["id"]]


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


def _num(v):
    return int(v) if float(v).is_integer() else v


def check(frame_dart: dict, round_darts: list[dict], tips: list, width: int, mapping=None) -> dict:
    """Compare clicks with the tips the model recorded for the darts in this picture."""
    tips = [(float(t[0]), float(t[1])) for t in tips]
    cands = _candidates(frame_dart, round_darts)
    paired = _pair(cands, tips, width)
    expected = None if frame_dart["status"] == "deleted" else frame_dart.get("position")

    rows = []
    for ci, d in enumerate(cands):
        row = {"dart_id": d["id"], "name": d["name"], "segment": d["segment"],
               "model": [_num(d["tip_x"]), _num(d["tip_y"])], "click": None,
               "error_px": None, "error_mm": None, "click_segment": None, "agrees": None}
        if ci in paired:
            ti, dist = paired[ci]
            row["click"] = [_num(tips[ti][0]), _num(tips[ti][1])]
            row["error_px"] = round(dist, 2)
        rows.append(row)

    calibrated = False
    if mapping is not None:
        try:
            _segment_at(config.CANONICAL_CENTER, mapping)  # does the mapping work at all?
            solved = []
            for ci, d in enumerate(cands):
                if ci not in paired:
                    solved.append(None)
                    continue
                model_pt, _ = _segment_at((d["tip_x"], d["tip_y"]), mapping)
                click_pt, click_seg = _segment_at(tips[paired[ci][0]], mapping)
                solved.append((math.hypot(click_pt[0] - model_pt[0], click_pt[1] - model_pt[1]),
                               click_seg))
            for row, d, s in zip(rows, cands, solved):
                if s is not None:
                    row["error_mm"] = round(s[0], 2)
                    row["click_segment"] = s[1]
                    row["agrees"] = s[1] == d["segment"]
            calibrated = True
        except Exception:
            for row in rows:
                row["error_mm"] = row["click_segment"] = row["agrees"] = None
    used = {ti for ti, _ in paired.values()}
    extra = [[_num(t[0]), _num(t[1])] for i, t in enumerate(tips) if i not in used]
    return {"calibrated": calibrated, "tips": len(tips), "expected": expected,
            "darts": rows, "extra": extra}


# -- what the page sees --------------------------------------------------

def _is_calibrated(round_: dict, mapping, calibrated_at) -> bool:
    return (mapping is not None and calibrated_at is not None
            and round_["session_started_at"] >= calibrated_at)


def _label_view(line: dict, dart: dict, round_darts: list[dict], mapping) -> dict:
    tips = [[t["x"], t["y"]] for t in line.get("tips", [])]
    chk = None
    if line["state"] == "labelled":
        chk = check(dart, round_darts, tips, line["width"], mapping)
    return {"state": line["state"], "tips": tips, "timestamp": line.get("timestamp"),
            "check": chk}


def _frame_entry(dart: dict, line: dict | None, round_darts: list[dict], mapping) -> dict:
    return {
        "dart_id": dart["id"], "position": dart["position"], "status": dart["status"],
        "segment": dart["segment"], "name": dart["name"],
        "model_segment": dart["model_segment"], "model_name": dart["model_name"],
        "flag": dart["flag"],
        "expected": None if dart["status"] == "deleted" else dart["position"],
        "label": None if line is None else _label_view(line, dart, round_darts, mapping),
    }


def round_view(round_: dict, labels: dict[int, dict], mapping=None,
               calibrated_at: float | None = None) -> dict:
    calibrated = _is_calibrated(round_, mapping, calibrated_at)
    used = mapping if calibrated else None
    darts = round_["darts"]
    frames = [_frame_entry(d, _for_picture(labels.get(d["id"]), d.get("frame_path")), darts, used)
              for d in darts if d.get("frame_path")]
    frameless = [{"dart_id": d["id"], "position": d["position"], "name": d["name"],
                  "status": d["status"]}
                 for d in darts if not d.get("frame_path") and d["status"] != "deleted"]
    return {"id": round_["id"], "session_id": round_["session_id"], "number": round_["number"],
            "started_at": round_["started_at"], "calibrated": calibrated,
            "frames": frames, "frameless": frameless}


def save(path, round_: dict, dart_id: int, body: dict, mapping=None,
         calibrated_at: float | None = None, now=time.time) -> dict:
    """Validate, append one line, and return the frame's entry as round_view shows it."""
    parsed = parse_save(body)
    darts = round_["darts"]
    dart = next((d for d in darts if d["id"] == dart_id), None)
    if dart is None or not dart.get("frame_path"):
        raise NotFound(f"No frame for dart {dart_id}")
    used = mapping if _is_calibrated(round_, mapping, calibrated_at) else None

    tips = []
    if parsed["state"] == "labelled":
        cands = _candidates(dart, darts)
        paired = _pair(cands, parsed["tips"], parsed["width"])
        by_tip = {ti: cands[ci] for ci, (ti, _) in paired.items()}
        for i, (x, y) in enumerate(parsed["tips"]):
            owner = by_tip.get(i)
            seg = owner["segment"] if owner and owner["status"] in ("confirmed", "corrected") else None
            tips.append({"x": round(x, 2), "y": round(y, 2), "segment": seg})
    line = {
        "dart_id": dart_id, "round_id": round_["id"], "session_id": round_["session_id"],
        "frame": dart["frame_path"], "taken_at": dart["created_at"],
        "width": parsed["width"], "height": parsed["height"], "state": parsed["state"],
        "tips": tips, "source": "click", "timestamp": now(),
    }
    append_label(path, line)
    return _frame_entry(dart, None if parsed["state"] == "cleared" else line, darts, used)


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
