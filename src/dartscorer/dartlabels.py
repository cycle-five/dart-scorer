"""Labels that belong to a dart: tip and tail, clicked once, inherited by later pictures.

A new append-only file (`dart_labels.jsonl`) holds one line per (dart, picture)
and per picture. What a picture shows is worked out when read. The old
per-picture file (`play_labels.jsonl`) is read through an adapter and never
written. Pure Python: no HTTP, no OpenCV, no board imports.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections import Counter
from pathlib import Path

from . import config
from . import playlabels
from .record import NotFound, RecordError

MAX_SIZE = 10000
# `needs_you` is listed by `autolabels.needs_you`, not by `queue`
FILTERS = playlabels.FILTERS + ("unlabelled", "needs_you")


class LabelError(RecordError):
    """A bad save body; the server answers 400."""

DART_STATES = ("labelled", "gone", "cleared")
PICTURE_STATES = ("checked", "excluded", "cleared")
REVIEWED = ("confirmed", "corrected", "added")


def labels_path_for(db_path) -> Path:
    return Path(db_path).parent / config.DART_LABELS_NAME


# -- reading the file ------------------------------------------------------

def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _point_ok(p, width, height, need_seen=True) -> bool:
    if not isinstance(p, dict) or not _is_num(p.get("x")) or not _is_num(p.get("y")):
        return False
    if need_seen and not isinstance(p.get("seen"), bool):
        return False
    return 0 <= p["x"] < width and 0 <= p["y"] < height


def _common_ok(line: dict, with_size: bool) -> bool:
    if not isinstance(line.get("frame"), str) or not line["frame"]:
        return False
    if not _is_num(line.get("taken_at")) or not _is_int(line.get("round_id")):
        return False
    if with_size:
        for k in ("width", "height"):
            if not _is_int(line.get(k)) or line[k] < 1:
                return False
    return True


def _dart_line_ok(line: dict) -> bool:
    if not _is_int(line.get("dart_id")) or not _is_int(line.get("picture")):
        return False
    state = line.get("state")
    if state not in DART_STATES:
        return False
    if state == "cleared":
        return True
    if not _common_ok(line, with_size=True):
        return False
    if state == "gone":
        return True
    w, h = line["width"], line["height"]
    if not _point_ok(line.get("tip"), w, h):
        return False
    tail = line.get("tail")
    if tail is None:
        return True
    if isinstance(tail, dict) and tail.get("none") is True and "x" not in tail:
        return True
    return _point_ok(tail, w, h)


def _picture_line_ok(line: dict) -> bool:
    if not _is_int(line.get("picture")):
        return False
    state = line.get("state")
    if state not in PICTURE_STATES:
        return False
    return True if state == "cleared" else _common_ok(line, with_size=True)


def _empty() -> dict:
    return {"darts": {}, "pictures": {}, "cleared": {"darts": set(), "pictures": set()}}


def read(path) -> dict:
    """The newest line per key.

    {"darts": {(dart_id, picture): line}, "pictures": {picture: line},
     "cleared": {"darts": {keys}, "pictures": {picture ids}}}; `cleared` holds the
    keys whose newest line is `cleared`, so that they can hide an adapted old label.
    """
    out = _empty()
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (FileNotFoundError, OSError):
        return out
    darts: dict = {}
    pictures: dict = {}
    for raw in text.splitlines():
        try:
            line = json.loads(raw)
        except ValueError:
            continue
        if not isinstance(line, dict):
            continue
        kind = line.get("kind")
        if kind == "dart" and _dart_line_ok(line):
            darts[(line["dart_id"], line["picture"])] = line
        elif kind == "picture" and _picture_line_ok(line):
            pictures[line["picture"]] = line
    for src, dst, gone in ((darts, out["darts"], out["cleared"]["darts"]),
                           (pictures, out["pictures"], out["cleared"]["pictures"])):
        for k, v in src.items():
            if v["state"] == "cleared":
                gone.add(k)
            else:
                dst[k] = v
    return out


def _cleared(labels: dict) -> dict:
    c = labels.get("cleared") or {}
    return {"darts": set(c.get("darts", ())), "pictures": set(c.get("pictures", ()))}


def merge(new: dict, adapted: dict) -> dict:
    """Lines of the new file win over adapted old ones; a cleared key hides its adapted line."""
    gone = _cleared(new)
    return {
        "darts": {**{k: v for k, v in adapted["darts"].items() if k not in gone["darts"]},
                  **new["darts"]},
        "pictures": {**{k: v for k, v in adapted["pictures"].items()
                        if k not in gone["pictures"]},
                     **new["pictures"]},
        "cleared": gone,
    }


# -- the round's pictures --------------------------------------------------

def pictures(round_: dict) -> list[dict]:
    return [{"picture": d["id"], "frame": d["frame_path"],
             "phantom": d["status"] == "deleted", "position": d.get("position"),
             "taken_at": d["created_at"]}
            for d in round_["darts"] if d.get("frame_path")]


def _pos(d: dict) -> float:
    """Position for ordering; a live dart without one (should not happen) sorts last."""
    p = d.get("position")
    return math.inf if p is None else p


def _contains(picture_dart: dict, d: dict) -> bool:
    """The containment rule, before any `gone`."""
    if d["status"] == "deleted":
        return False
    if picture_dart["status"] == "deleted":
        return d["id"] < picture_dart["id"]
    return _pos(d) <= _pos(picture_dart)


def _picture_darts(round_: dict) -> list[dict]:
    return [d for d in round_["darts"] if d.get("frame_path")]


def for_round(round_: dict, labels: dict) -> dict:
    """Only this round's lines, and only those written for a picture's current frame."""
    frames = {d["id"]: d["frame_path"] for d in _picture_darts(round_)}
    dart_ids = {d["id"] for d in round_["darts"]}
    return {
        "darts": {k: v for k, v in labels["darts"].items()
                  if k[0] in dart_ids and frames.get(k[1]) == v.get("frame")},
        "pictures": {k: v for k, v in labels["pictures"].items()
                     if frames.get(k) == v.get("frame")},
        "cleared": {"darts": {k for k in _cleared(labels)["darts"] if k[0] in dart_ids},
                    "pictures": {k for k in _cleared(labels)["pictures"] if k in frames}},
    }


# -- guesses -------------------------------------------------------------------

def guess_until(round_: dict, picture: int) -> float:
    """Until when a hidden tip placed on this picture counts: a few minutes after the throw.

    A picture is taken as its dart is scored. A dart added by hand carries the time it was
    added, which may be days later, so its picture goes by the darts the scorer found in
    the round, or by the round's start.
    """
    dart = next(d for d in round_["darts"] if d["id"] == picture)
    thrown = dart["created_at"]
    if dart.get("model_segment") is None:
        found = [d["created_at"] for d in round_["darts"] if d.get("model_segment") is not None]
        thrown = min(thrown, max(found, default=round_["started_at"]))
    return thrown + config.GUESS_COUNTS_SECONDS


def late_guess(round_: dict, line: dict) -> bool:
    """Whether a label's tip was guessed so long after the throw that nobody could know it."""
    if line["tip"]["seen"]:
        return False
    stamp = line.get("timestamp")
    return not _is_num(stamp) or stamp > guess_until(round_, line["picture"])


def late_guesses(round_: dict, labels: dict) -> set[tuple[int, int]]:
    """The (dart, picture) keys of this round's labels whose tip is a late guess."""
    return {k for k, line in for_round(round_, labels)["darts"].items()
            if line["state"] == "labelled" and late_guess(round_, line)}


# -- resolution ---------------------------------------------------------------

def _entry(d: dict, line: dict | None) -> dict:
    if line is None:
        return {"dart_id": d["id"], "from": None, "state": None, "tip": None,
                "tail": None, "legacy": False}
    return {"dart_id": d["id"], "from": line["picture"], "state": "labelled",
            "tip": line["tip"], "tail": line.get("tail"),
            "legacy": bool(line.get("legacy"))}


def _resolve_both(round_: dict, mine: dict) -> tuple[dict[int, list[dict]], dict[int, list[dict]]]:
    """Rows per picture, and the darts left out of each by a `gone` line (with that line's picture)."""
    pdarts = _picture_darts(round_)
    live = sorted((d for d in round_["darts"] if d["status"] != "deleted"),
                  key=lambda d: (_pos(d), d["id"]))
    out: dict[int, list[dict]] = {}
    gone: dict[int, list[dict]] = {}
    for i, p in enumerate(pdarts):
        row = []
        away = []
        for d in live:
            if not _contains(p, d):
                continue
            line = None
            for q in reversed(pdarts[: i + 1]):
                if not _contains(q, d):
                    continue
                line = mine["darts"].get((d["id"], q["id"]))
                if line is not None:
                    break
            if line is not None and line["state"] == "gone":
                away.append({"dart_id": d["id"], "name": d["name"], "since": line["picture"]})
                continue
            row.append(_entry(d, line))
        out[p["id"]] = row
        gone[p["id"]] = away
    return out, gone


def _resolve_clean(round_: dict, mine: dict) -> dict[int, list[dict]]:
    return _resolve_both(round_, mine)[0]


def resolve(round_: dict, labels: dict) -> dict[int, list[dict]]:
    return _resolve_clean(round_, for_round(round_, labels))


def gone_pictures(round_: dict, labels: dict) -> set[int]:
    """The pictures from which a dart is missing because a label says it is gone."""
    return {p for p, away in _resolve_both(round_, for_round(round_, labels))[1].items() if away}


def home_picture(round_: dict, labels: dict, dart_id: int) -> int | None:
    d = next((x for x in round_["darts"] if x["id"] == dart_id), None)
    if d is None or d["status"] == "deleted":
        return None
    for p in _picture_darts(round_):
        if _contains(p, d):
            return p["id"]
    return None


# -- status ------------------------------------------------------------------

def status(round_: dict, labels: dict) -> dict:
    mine = for_round(round_, labels)
    resolved = _resolve_clean(round_, mine)
    darts: dict[int, str] = {}
    of = done = unlabelled = 0
    for d in sorted((x for x in round_["darts"] if x["status"] != "deleted"),
                    key=lambda x: (_pos(x), x["id"])):
        home = home_picture(round_, mine, d["id"])
        if home is None:
            darts[d["id"]] = "no_picture"
            continue
        of += 1
        pic = mine["pictures"].get(home)
        if pic is not None and pic["state"] == "excluded":
            state = "excluded"
        else:
            e = next((x for x in resolved[home] if x["dart_id"] == d["id"]), None)
            if e is None or e["state"] is None:
                state = "unlabelled"
            elif e["tail"] is None:
                state = "tip"
            else:
                state = "labelled"
        darts[d["id"]] = state
        if state in ("labelled", "excluded"):
            done += 1
        elif state == "unlabelled":
            unlabelled += 1
    if of == 0:
        rnd = "none"
    elif done == of:
        rnd = "labelled"
    elif unlabelled == of:
        rnd = "unlabelled"
    else:
        rnd = "partial"
    return {"round": rnd, "darts": darts, "labelled": done, "of": of}


# -- what the click says -------------------------------------------------------

def click_segments(round_: dict, labels: dict, mapping, calibrated_at) -> dict[int, str]:
    """The segment each unreviewed dart was clicked in, for the darts where a click says so.

    Only a tip clicked on the real point, on the dart's own first picture: a guess proves
    nothing, and on a later picture the dart may have been knocked from where it scored.
    Empty without a calibration that was there before the session. `labels` is what
    `LabelStore.labels_for` gives.
    """
    if not playlabels._is_calibrated(round_, mapping, calibrated_at):
        return {}
    waiting = [d["id"] for d in round_["darts"] if d["status"] == "unreviewed"]
    if not waiting:
        return {}
    mine = for_round(round_, labels)
    resolved = _resolve_clean(round_, mine)
    out: dict[int, str] = {}
    for did in waiting:
        home = home_picture(round_, mine, did)
        if home is None or mine["pictures"].get(home, {}).get("state") == "excluded":
            continue
        e = next((x for x in resolved[home] if x["dart_id"] == did), None)
        if e is None or e["from"] != home or not e["tip"]["seen"]:
            continue
        try:
            out[did] = playlabels._segment_at((e["tip"]["x"], e["tip"]["y"]), mapping)[1]
        except Exception:  # a point the board mapping cannot place says nothing
            continue
    return out


# -- old labels ----------------------------------------------------------------

def adapt_old(round_: dict, old_labels: dict) -> dict:
    out = _empty()
    for p in _picture_darts(round_):
        old = old_labels.get(p["id"])
        if old is None or old.get("frame") != p["frame_path"]:
            continue
        base = {"picture": p["id"], "round_id": round_["id"],
                "session_id": round_.get("session_id"), "frame": p["frame_path"],
                "taken_at": old["taken_at"] if old["state"] == "labelled" else p["created_at"],
                "legacy": True, "timestamp": old.get("timestamp")}
        if old["state"] == "excluded":
            # an excluded line carries no size; the picture line needs one only when read back
            if _is_int(old.get("width")) and _is_int(old.get("height")):
                base.update(width=old["width"], height=old["height"])
            out["pictures"][p["id"]] = {"kind": "picture", **base, "state": "excluded"}
            continue
        if old["state"] != "labelled":
            continue
        cands = [d for d in round_["darts"] if _contains(p, d)]
        tips = [(t["x"], t["y"]) for t in old.get("tips", [])]
        if len(tips) != len(cands) or any(d.get("tip_x") is None for d in cands):
            continue
        paired = playlabels._pair(cands, tips, old["width"])
        if len(paired) != len(cands):
            continue
        sized = {"width": old["width"], "height": old["height"]}
        for ci, (ti, _) in paired.items():
            t = old["tips"][ti]
            out["darts"][(cands[ci]["id"], p["id"])] = {
                "kind": "dart", **base, **sized, "dart_id": cands[ci]["id"],
                "state": "labelled",
                "tip": {"x": t["x"], "y": t["y"], "seen": True}, "tail": None,
                "segment": t.get("segment"), "source": "click"}
        out["pictures"][p["id"]] = {"kind": "picture", **base, **sized, "state": "checked"}
    return out


# -- training data ---------------------------------------------------------------

def _tip_segment(round_: dict, mine: dict, dart: dict, entry: dict, line: dict) -> str | None:
    """The segment a tip is known to be in, or None.

    A dart's segment says where it scored. That holds for a click on its own first picture,
    where a reviewed dart's record wins over what the line stored (it may be corrected since).
    On a later picture the dart may have been knocked elsewhere, so what a save stored there
    is not used; an old label's segment was judged on its own picture and stays.
    """
    if entry["from"] == home_picture(round_, mine, dart["id"]):
        return dart["segment"] if dart["status"] in REVIEWED else line.get("segment")
    return line.get("segment") if entry["legacy"] else None


def usable_pictures(round_: dict, labels: dict) -> tuple[list[dict], Counter]:
    """The round's pictures that are training data, and why the others are not.

    A picture that holds a tip guessed long after the throw is not (`late_guess`), nor is
    a later one that inherits the guess. The labels themselves are kept.
    """
    mine = for_round(round_, labels)
    resolved = _resolve_clean(round_, mine)
    by_id = {d["id"]: d for d in round_["darts"]}
    skipped: Counter = Counter()
    out = []
    pics_all = pictures(round_)
    # A deleted dart that was labelled was a visible dart: from its picture on, a picture
    # shows a dart nobody clicked on it, so none of them is training data (until cleared).
    deleted = {d["id"] for d in round_["darts"] if d["status"] == "deleted"}
    order = {p["picture"]: i for i, p in enumerate(pics_all)}
    blocked_from = min((order[k[1]] for k, v in mine["darts"].items()
                        if k[0] in deleted and v["state"] == "labelled" and k[1] in order),
                       default=None)
    for idx, pic in enumerate(pics_all):
        pid = pic["picture"]
        pline = mine["pictures"].get(pid)
        if pline is not None and pline["state"] == "excluded":
            skipped["excluded by hand"] += 1
            continue
        if blocked_from is not None and idx >= blocked_from:
            skipped["a deleted dart was labelled here"] += 1
            continue
        row = resolved[pid]
        if any(e["state"] is None for e in row):
            skipped["dart not labelled"] += 1
            continue
        own = mine["darts"].get((pid, pid))
        # a phantom has no dart of its own: only a `checked` line says someone looked
        looked = (own is not None and own["state"] == "labelled" and not pic["phantom"]
                  or (pline is not None and pline["state"] == "checked"))
        if not looked:
            skipped["not looked at"] += 1
            continue
        if any(late_guess(round_, mine["darts"][(e["dart_id"], e["from"])]) for e in row):
            skipped["hidden tip guessed after the throw"] += 1
            continue
        sizes = set()
        if pline is not None and pline["state"] == "checked":
            sizes.add((pline["width"], pline["height"]))
        tips = []
        for e in row:
            line = mine["darts"][(e["dart_id"], e["from"])]
            sizes.add((line["width"], line["height"]))
            tips.append({"x": e["tip"]["x"], "y": e["tip"]["y"], "seen": e["tip"]["seen"],
                         "segment": _tip_segment(round_, mine, by_id[e["dart_id"]], e, line),
                         "dart_id": e["dart_id"]})
        if len(sizes) != 1:
            skipped["sizes differ" if sizes else "not looked at"] += 1
            continue
        w, h = next(iter(sizes))
        out.append({"picture": pid, "frame": pic["frame"], "taken_at": pic["taken_at"],
                    "width": w, "height": h, "round_id": round_["id"], "tips": tips})
    return out, skipped


# -- saving ------------------------------------------------------------------------

def _whole(v) -> int | None:
    if isinstance(v, bool):
        return None
    if isinstance(v, int):
        return v
    if isinstance(v, float) and math.isfinite(v) and v.is_integer():
        return int(v)
    return None


def _parse_point(raw, width: int, height: int, what: str) -> dict:
    if (not isinstance(raw, (list, tuple)) or len(raw) != 3 or not _is_num(raw[0])
            or not _is_num(raw[1]) or not isinstance(raw[2], bool)):
        raise LabelError(f"{what} must be [x, y, seen]")
    x, y = float(raw[0]), float(raw[1])
    if not (0 <= x < width and 0 <= y < height):
        raise LabelError(f"{what} is outside the picture")
    return {"x": round(x, 2), "y": round(y, 2), "seen": raw[2]}


def parse_save(round_: dict, picture_id: int, body) -> list[dict]:
    """Validate one save for one picture; the lines to append, without `timestamp`.

    Dart lines first, then at most one picture line. Raises NotFound when the
    picture is not a dart of the round with a frame, LabelError for a bad body.
    A dart is allowed here when the containment rule puts it in the picture, whatever
    its `gone` lines say, so no label is needed to clear or re-click it.
    """
    pdart = next((d for d in _picture_darts(round_) if d["id"] == picture_id), None)
    if pdart is None:
        raise NotFound(f"No picture for dart {picture_id}")
    if not isinstance(body, dict):
        raise LabelError("the body must be an object")
    width, height = _whole(body.get("width")), _whole(body.get("height"))
    if width is None or not 1 <= width <= MAX_SIZE:
        raise LabelError(f"width must be a whole number from 1 to {MAX_SIZE}")
    if height is None or not 1 <= height <= MAX_SIZE:
        raise LabelError(f"height must be a whole number from 1 to {MAX_SIZE}")
    entries = body.get("darts")
    if not isinstance(entries, list):
        raise LabelError("darts must be a list")
    if len(entries) > config.LABEL_MAX_DARTS:
        raise LabelError(f"at most {config.LABEL_MAX_DARTS} darts in one save")
    base = {"picture": picture_id, "round_id": round_["id"],
            "session_id": round_.get("session_id"), "frame": pdart["frame_path"],
            "taken_at": pdart["created_at"]}
    by_id = {d["id"]: d for d in round_["darts"]}
    seen: set[int] = set()
    lines = []
    for entry in entries:
        if not isinstance(entry, dict):
            raise LabelError("each dart must be an object")
        did = entry.get("dart_id")
        d = by_id.get(did) if _is_int(did) else None
        if d is None or not _contains(pdart, d):
            raise LabelError(f"dart {did!r} is not in this picture")
        if did in seen:
            raise LabelError(f"dart {did} is repeated")
        seen.add(did)
        state = entry.get("state")
        if state not in DART_STATES:
            raise LabelError(f"state must be one of {', '.join(DART_STATES)}")
        line = {"kind": "dart", "dart_id": did, **base}
        if state == "labelled":
            if entry.get("tip") is None:
                raise LabelError(f"dart {did}: a labelled dart needs a tip")
            tail = entry.get("tail")
            line.update(width=width, height=height, state="labelled",
                        tip=_parse_point(entry["tip"], width, height, "tip"))
            if tail is None:
                line["tail"] = None
            elif tail == "none":
                line["tail"] = {"none": True}
            else:
                line["tail"] = _parse_point(tail, width, height, "tail")
            line["segment"] = d["segment"] if d["status"] in REVIEWED else None
            line["source"] = "click"
        elif state == "gone":
            if home_picture(round_, None, did) == picture_id:
                raise LabelError(f"dart {did} cannot be gone from its own picture; "
                                 "clear its label or skip the picture instead")
            line.update(width=width, height=height, state="gone")
        else:
            line["state"] = "cleared"
        lines.append(line)
    pic = body.get("picture")
    if pic is not None:
        if pic not in PICTURE_STATES:
            raise LabelError(f"picture must be one of {', '.join(PICTURE_STATES)} or null")
        extra = {} if pic == "cleared" else {"width": width, "height": height}
        lines.append({"kind": "picture", **base, **extra, "state": pic})
    return lines


def save(path, round_: dict, picture_id: int, body, now=time.time) -> int:
    """parse_save, stamp, append every line in one write; how many lines were written."""
    lines = parse_save(round_, picture_id, body)
    if not lines:
        return 0
    stamp = now()
    for ln in lines:
        ln["timestamp"] = stamp
    playlabels.append_labels(path, lines)
    return len(lines)


# -- what the pages see ------------------------------------------------------------------

def _num(v):
    return int(v) if float(v).is_integer() else v


def _check(tip: dict, dart: dict, calibrated: bool, mapping) -> dict | None:
    if dart.get("tip_x") is None or dart.get("tip_y") is None:
        return None
    out = {"error_px": None, "error_mm": None, "click_segment": None, "agrees": None}
    try:
        out["error_px"] = round(math.hypot(tip["x"] - dart["tip_x"], tip["y"] - dart["tip_y"]), 2)
        if calibrated:
            model_pt, _ = playlabels._segment_at((dart["tip_x"], dart["tip_y"]), mapping)
            click_pt, seg = playlabels._segment_at((tip["x"], tip["y"]), mapping)
            out["error_mm"] = round(math.hypot(click_pt[0] - model_pt[0],
                                               click_pt[1] - model_pt[1]), 2)
            out["click_segment"] = seg
            out["agrees"] = seg == dart.get("segment")
    except Exception:
        out["error_mm"] = out["click_segment"] = out["agrees"] = None
    return out


def _old_picture(round_: dict, pid: int, frame: str, old_labels, adapted: dict,
                 mine: dict) -> bool:
    if not old_labels:
        return False
    # once the new file says anything about this picture, the old label is no longer "left alone"
    c = mine["cleared"]
    own_pic = mine["pictures"].get(pid)
    if ((own_pic is not None and not own_pic.get("legacy")) or pid in c["pictures"]
            or any(k[1] == pid and not v.get("legacy") for k, v in mine["darts"].items())
            or any(k[1] == pid for k in c["darts"])):
        return False
    old = old_labels.get(pid)
    if old is None or old.get("state") != "labelled" or old.get("frame") != frame:
        return False
    return not any(k[1] == pid for k in adapted["darts"])


def round_view(round_: dict, labels: dict, mapping=None, calibrated_at: float | None = None,
               old_labels: dict | None = None) -> dict:
    """The round as the kit draws it. `labels` is what `LabelStore.labels_for` gives.

    A dart's model tip is in a picture's row only when the dart resolves to a labelled
    entry there.
    `old_labels` is `playlabels.read_labels` output; it only marks old pictures.
    """
    calibrated = playlabels._is_calibrated(round_, mapping, calibrated_at)
    used = mapping if calibrated else None
    mine = for_round(round_, labels)
    resolved, gone = _resolve_both(round_, mine)
    st = status(round_, mine)
    by_id = {d["id"]: d for d in round_["darts"]}
    adapted = adapt_old(round_, old_labels) if old_labels else _empty()
    darts = []
    for d in sorted((x for x in round_["darts"] if x["status"] != "deleted"),
                    key=lambda x: (_pos(x), x["id"])):
        darts.append({"dart_id": d["id"], "position": d.get("position"), "name": d["name"],
                      "segment": d["segment"], "status": st["darts"].get(d["id"]),
                      "record_status": d["status"], "flag": d.get("flag"),
                      "home": home_picture(round_, mine, d["id"])})
    pics = []
    for p in pictures(round_):
        pid = p["picture"]
        pline = mine["pictures"].get(pid)
        rows = []
        for e in resolved[pid]:
            d = by_id[e["dart_id"]]
            has_model = (e["state"] == "labelled" and d.get("tip_x") is not None
                         and d.get("tip_y") is not None)
            rows.append({
                **e, "name": d["name"], "own": e["from"] == pid,
                "late": e["state"] is not None
                and late_guess(round_, mine["darts"][(e["dart_id"], e["from"])]),
                "model": [_num(d["tip_x"]), _num(d["tip_y"])] if has_model else None,
                "check": _check(e["tip"], d, calibrated, used)
                if has_model and e["tip"] is not None else None,
            })
        pics.append({"picture": pid, "phantom": p["phantom"], "position": p["position"],
                     "state": pline["state"] if pline is not None else None,
                     "guess_until": guess_until(round_, pid),
                     "old": _old_picture(round_, pid, p["frame"], old_labels, adapted, mine),
                     "darts": rows, "gone": gone[pid]})
    return {"id": round_["id"], "session_id": round_["session_id"], "number": round_["number"],
            "started_at": round_["started_at"], "calibrated": calibrated,
            "status": st, "darts": darts, "pictures": pics}


# -- the cache -------------------------------------------------------------------------

def labels_for_round(round_: dict, new: dict, old: dict) -> dict:
    """The labels of one round: the new file's lines over the adapted old ones, cut to the round.

    The one place that decides this. The label server (through `LabelStore`) and the
    dataset builder both call it, so they cannot read a picture differently.
    `new` is `read` output (the whole file, or any superset of this round's lines);
    `old` is `playlabels.read_labels` output.
    """
    return for_round(round_, merge(new, adapt_old(round_, old)))


def file_stamp(path) -> tuple | None:
    try:
        s = Path(path).stat()
    except OSError:
        return None
    return (s.st_size, s.st_mtime_ns)


def _index(new: dict) -> dict:
    """The new file's lines grouped by dart id, so one round reads only its own lines."""
    by_dart: dict[int, list] = {}
    for k in new["darts"]:
        by_dart.setdefault(k[0], []).append(k)
    cleared: dict[int, list] = {}
    for k in new["cleared"]["darts"]:
        cleared.setdefault(k[0], []).append(k)
    return {"darts": by_dart, "cleared_darts": cleared}


def _slice(new: dict, index: dict, round_: dict) -> dict:
    """The part of `new` that `for_round` could keep for this round (same result, less work)."""
    ids = [d["id"] for d in round_["darts"]]
    darts_keys = [k for i in ids for k in index["darts"].get(i, ())]
    cleared_keys = {k for i in ids for k in index["cleared_darts"].get(i, ())}
    return {
        "darts": {k: new["darts"][k] for k in darts_keys},
        "pictures": {i: new["pictures"][i] for i in ids if i in new["pictures"]},
        "cleared": {"darts": cleared_keys,
                    "pictures": {i for i in ids if i in new["cleared"]["pictures"]}},
    }


class LabelStore:
    """Both label files, parsed once and re-read only when a file's size or time changes.

    The new file's lines are indexed by dart id at each re-read, so the labels of one
    round cost that round's lines, not the whole file's.
    """

    def __init__(self, path, old_path) -> None:
        self.path = Path(path)
        self.old_path = Path(old_path)
        self._lock = threading.Lock()
        self._new = (None, None, None)   # (stamp, parsed, index)
        self._old = (None, None)

    def _fresh(self) -> tuple[dict, dict, dict]:
        with self._lock:
            ns, os_ = file_stamp(self.path), file_stamp(self.old_path)
            if self._new[1] is None or self._new[0] != ns:
                parsed = read(self.path)
                self._new = (ns, parsed, _index(parsed))
            if self._old[1] is None or self._old[0] != os_:
                self._old = (os_, playlabels.read_labels(self.old_path))
            return self._new[1], self._new[2], self._old[1]

    def old_labels(self) -> dict:
        """The old per-picture labels (`playlabels.read_labels`), the cached dict itself.

        Callers must not mutate it.
        """
        return self._fresh()[2]

    def said_for(self, round_: dict) -> tuple[dict, dict]:
        """This round's lines of each file, unmerged: `read` output and `read_labels` output.

        The values are the cached ones; callers must not mutate them.
        """
        new, index, old = self._fresh()
        ids = [d["id"] for d in round_["darts"]]
        return _slice(new, index, round_), {i: old[i] for i in ids if i in old}

    def labels_for(self, round_: dict) -> dict:
        new, index, old = self._fresh()
        return labels_for_round(round_, _slice(new, index, round_), old)

    def status_for(self, round_: dict) -> dict:
        return status(round_, self.labels_for(round_))


# -- the queue ---------------------------------------------------------------------------

def queue(rounds: list[dict], store: LabelStore, filter_name: str) -> dict:
    """The rounds with a picture and a dart matching the filter, in the order given.

    `unlabelled` lists every round with a picture whose status is not `labelled`.
    `counts.darts` and `counts.labelled` sum `of` and `labelled` over the listed rounds.
    """
    if filter_name not in FILTERS or filter_name == "needs_you":
        raise LabelError(f"Unknown filter '{filter_name}'")
    out = []
    counts = {"rounds": 0, "darts": 0, "labelled": 0}
    for r in rounds:
        n_pictures = len(pictures(r))
        if n_pictures == 0:
            continue
        st = store.status_for(r)
        if filter_name == "unlabelled":
            hit = st["round"] != "labelled"
        else:
            hit = any(playlabels.matches(filter_name, d) for d in r["darts"])
        if not hit:
            continue
        out.append({"id": r["id"], "session_id": r["session_id"], "number": r["number"],
                    "pictures": n_pictures, "labelled": st["labelled"], "of": st["of"],
                    "status": st["round"]})
        counts["rounds"] += 1
        counts["darts"] += st["of"]
        counts["labelled"] += st["labelled"]
    return {"filter": filter_name, "rounds": out, "counts": counts}
