"""Automatic labels: their file, and which pictures a person has already spoken about.

`auto_labels.jsonl` holds one line per picture, saying where every tip in it is,
or why that is not settled. It is append-only and the newest line wins. A line is
a program's guess: it never stands for a picture a person has said anything
about. Pure Python: no HTTP, no OpenCV, no network.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

from . import config
from . import dartlabels
from . import playlabels

CHECK_VERSION = 1  # of the questions and rules that made a line
STATES = ("labelled", "no_darts", "open")
BY = ("haiku", "sonnet", "click")  # who settled a tip


def labels_path_for(db_path) -> Path:
    return Path(db_path).parent / config.AUTO_LABELS_NAME


def answers_path_for(db_path) -> Path:
    return Path(db_path).parent / config.AUTO_ANSWERS_NAME


# -- the file --------------------------------------------------------------

def _tip_ok(tip, width: int, height: int) -> bool:
    return (dartlabels._point_ok(tip, width, height, need_seen=False)
            and isinstance(tip.get("covered"), bool) and tip.get("by") in BY)


def _strings(v) -> bool:
    return isinstance(v, list) and all(isinstance(s, str) for s in v)


def _line_ok(line: dict) -> bool:
    if line.get("kind") != "picture" or line.get("source") != "auto":
        return False
    if not all(dartlabels._is_int(line.get(k)) for k in ("picture", "session_id", "check")):
        return False
    if not dartlabels._common_ok(line, with_size=True) or line.get("state") not in STATES:
        return False
    tips = line.get("tips")
    return (isinstance(tips, list)
            and all(_tip_ok(t, line["width"], line["height"]) for t in tips)
            and _strings(line.get("reasons")) and _strings(line.get("weights"))
            and dartlabels._is_num(line.get("timestamp")))


def read(path) -> dict[int, dict]:
    """The newest valid line per picture; {} when there is no file to read."""
    try:
        data = Path(path).read_bytes()
    except OSError:
        return {}
    out: dict[int, dict] = {}
    # a damaged byte spoils its own line only
    for raw in data.decode("utf-8", errors="replace").split("\n"):
        try:
            line = json.loads(raw)
        except ValueError:
            continue
        if isinstance(line, dict) and _line_ok(line):
            out[line["picture"]] = line
    return out


def make_line(round_: dict, picture_id: int, size, state: str, tips, reasons, weights,
              now: float) -> dict:
    """The line for one picture of `round_`; `size` is (width, height)."""
    picture = {p["picture"]: p for p in dartlabels.pictures(round_)}[picture_id]
    width, height = size
    # plain lists and dicts, so that a line compares equal to itself read back
    return {"kind": "picture", "source": "auto", "picture": picture_id,
            "round_id": round_["id"], "session_id": round_["session_id"],
            "frame": picture["frame"], "taken_at": picture["taken_at"],
            "width": int(width), "height": int(height), "state": state,
            "tips": [dict(t) for t in tips], "reasons": list(reasons),
            "weights": list(weights), "check": CHECK_VERSION, "timestamp": now}


def _without_time(line: dict) -> dict:
    return {k: v for k, v in line.items() if k != "timestamp"}


def append(path, lines: list[dict], existing: dict[int, dict]) -> int:
    """Write, in one go, the lines that say something `existing` does not; how many."""
    changed = [ln for ln in lines
               if ln["picture"] not in existing
               or _without_time(ln) != _without_time(existing[ln["picture"]])]
    playlabels.append_labels(path, changed)
    return len(changed)


class AutoStore:
    """The file, parsed once and read again only when its size or time changes."""

    def __init__(self, path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._stamp: tuple | None = None
        self._lines: dict[int, dict] | None = None

    def lines(self) -> dict[int, dict]:
        with self._lock:
            stamp = dartlabels.file_stamp(self.path)
            if self._lines is None or stamp != self._stamp:
                self._stamp, self._lines = stamp, read(self.path)
            return self._lines


# -- what counts -----------------------------------------------------------

def current(round_: dict, auto: dict[int, dict]) -> dict[int, dict]:
    """This round's lines that were written for the picture each dart has now."""
    return {p["picture"]: auto[p["picture"]] for p in dartlabels.pictures(round_)
            if p["picture"] in auto and auto[p["picture"]]["frame"] == p["frame"]}


def spoken_for(round_: dict, new: dict, old: dict) -> set[int]:
    """The pictures of this round a person has said anything about.

    `new` is `dartlabels.read` output, `old` is `playlabels.read_labels` output.
    """
    frames = {p["picture"]: p["frame"] for p in dartlabels.pictures(round_)}
    lines = [*new["darts"].values(), *new["pictures"].values()]
    lines += [{**line, "picture": dart_id} for dart_id, line in old.items()]
    spoken = {ln["picture"] for ln in lines
              if ln["picture"] in frames and ln.get("frame") == frames[ln["picture"]]}
    # a cleared line's frame is not kept, so the picture's id has to do
    cleared = new["cleared"]["pictures"] | {picture for _, picture in new["cleared"]["darts"]}
    trained_on, _ = dartlabels.usable_pictures(
        round_, dartlabels.labels_for_round(round_, new, old))
    return spoken | (cleared & frames.keys()) | {p["picture"] for p in trained_on}


def usable(round_: dict, auto: dict[int, dict], spoken: set[int]) -> list[dict]:
    """The automatic labels of this round that may be trained on."""
    return [line for picture, line in current(round_, auto).items()
            if line["state"] == "labelled" and picture not in spoken]
