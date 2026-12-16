"""Labels that belong to a dart: tip and tail, clicked once, inherited by later pictures.

A new append-only file (`dart_labels.jsonl`) holds one line per (dart, picture)
and per picture. What a picture shows is worked out when read. The old
per-picture file (`play_labels.jsonl`) is read through an adapter and never
written. Pure Python: no HTTP, no OpenCV, no board imports.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from . import config
from . import playlabels

DART_STATES = ("labelled", "gone", "cleared")
PICTURE_STATES = ("checked", "excluded", "cleared")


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


def read(path) -> dict:
    """{"darts": {(dart_id, picture): line}, "pictures": {picture: line}}; newest wins."""
    out = {"darts": {}, "pictures": {}}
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
    out["darts"] = {k: v for k, v in darts.items() if v["state"] != "cleared"}
    out["pictures"] = {k: v for k, v in pictures.items() if v["state"] != "cleared"}
    return out


def merge(new: dict, adapted: dict) -> dict:
    return {"darts": {**adapted["darts"], **new["darts"]},
            "pictures": {**adapted["pictures"], **new["pictures"]}}


# -- the round's pictures --------------------------------------------------

def pictures(round_: dict) -> list[dict]:
    return [{"picture": d["id"], "frame": d["frame_path"],
             "phantom": d["status"] == "deleted", "position": d.get("position"),
             "taken_at": d["created_at"]}
            for d in round_["darts"] if d.get("frame_path")]


def _contains(picture_dart: dict, d: dict) -> bool:
    """The containment rule, before any `gone`."""
    if d["status"] == "deleted":
        return False
    if picture_dart["status"] == "deleted":
        return d["id"] < picture_dart["id"]
    return d["position"] <= picture_dart["position"]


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
    }


# -- resolution ---------------------------------------------------------------

def _entry(d: dict, line: dict | None) -> dict:
    if line is None:
        return {"dart_id": d["id"], "from": None, "state": None, "tip": None,
                "tail": None, "legacy": False}
    return {"dart_id": d["id"], "from": line["picture"], "state": "labelled",
            "tip": line["tip"], "tail": line.get("tail"),
            "legacy": bool(line.get("legacy"))}


def _resolve_clean(round_: dict, mine: dict) -> dict[int, list[dict]]:
    pdarts = _picture_darts(round_)
    live = sorted((d for d in round_["darts"] if d["status"] != "deleted"),
                  key=lambda d: (d["position"], d["id"]))
    out: dict[int, list[dict]] = {}
    for i, p in enumerate(pdarts):
        row = []
        for d in live:
            if not _contains(p, d):
                continue
            line = None
            for q in reversed(pdarts[: i + 1]):
                line = mine["darts"].get((d["id"], q["id"]))
                if line is not None:
                    break
            if line is not None and line["state"] == "gone":
                continue
            row.append(_entry(d, line))
        out[p["id"]] = row
    return out


def resolve(round_: dict, labels: dict) -> dict[int, list[dict]]:
    return _resolve_clean(round_, for_round(round_, labels))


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
                    key=lambda x: (x["position"], x["id"])):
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


# -- old labels ----------------------------------------------------------------

def adapt_old(round_: dict, old_labels: dict) -> dict:
    out = {"darts": {}, "pictures": {}}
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

def usable_pictures(round_: dict, labels: dict) -> tuple[list[dict], Counter]:
    mine = for_round(round_, labels)
    resolved = _resolve_clean(round_, mine)
    skipped: Counter = Counter()
    out = []
    for pic in pictures(round_):
        pid = pic["picture"]
        pline = mine["pictures"].get(pid)
        if pline is not None and pline["state"] == "excluded":
            skipped["excluded by hand"] += 1
            continue
        row = resolved[pid]
        if any(e["state"] is None for e in row):
            skipped["dart not labelled"] += 1
            continue
        looked = (pid, pid) in mine["darts"] or (pline is not None and pline["state"] == "checked")
        if not looked:
            skipped["not looked at"] += 1
            continue
        sizes = set()
        if pline is not None and pline["state"] == "checked":
            sizes.add((pline["width"], pline["height"]))
        tips = []
        for e in row:
            line = mine["darts"][(e["dart_id"], e["from"])]
            sizes.add((line["width"], line["height"]))
            tips.append({"x": e["tip"]["x"], "y": e["tip"]["y"], "seen": e["tip"]["seen"],
                         "segment": line.get("segment"), "dart_id": e["dart_id"]})
        if len(sizes) != 1:
            skipped["sizes differ" if sizes else "not looked at"] += 1
            continue
        w, h = next(iter(sizes))
        out.append({"picture": pid, "frame": pic["frame"], "taken_at": pic["taken_at"],
                    "width": w, "height": h, "round_id": round_["id"], "tips": tips})
    return out, skipped
