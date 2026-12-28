"""Automatic labels: their file, and which pictures a person has already spoken about.

`auto_labels.jsonl` holds one line per picture, saying where every tip in it is,
or why that is not settled. It is append-only and the newest line wins. A line is
a program's guess: it never stands for a picture a person has said anything
about. Pure Python: no HTTP, no OpenCV, no network.
"""

from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path

from . import config
from . import dartlabels
from . import playlabels
from .record import MAX_ROUND_DARTS

CHECK_VERSION = 1  # of the questions and rules that made a line
STATES = ("labelled", "no_darts", "open")
BY = ("haiku", "sonnet", "click")  # who settled a tip
REASONS = ("record", "hidden", "unmarked", "unsure", "short", "unanswered")  # why open, most wanted first
ENLARGE = 8  # an answer's x, y are pixels of the spot enlarged this many times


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
    if line["state"] == "labelled" and not tips or line["state"] == "no_darts" and tips:
        return False
    return (isinstance(tips, list)
            and all(_tip_ok(t, line["width"], line["height"]) for t in tips)
            and _strings(line.get("reasons")) and _strings(line.get("weights"))
            and dartlabels._is_num(line.get("timestamp")))


def read(path) -> dict[int, dict]:
    """The newest valid line per picture; {} when there is no file.

    A file that is there and cannot be read raises `OSError`.
    """
    try:
        data = Path(path).read_bytes()
    except FileNotFoundError:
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
        """`read` of the file; the dict is the cached one, so do not change it.

        A read that fails is not remembered: the last good value (or {}) is
        returned and the next call reads again.
        """
        with self._lock:
            stamp = dartlabels.file_stamp(self.path)
            if self._lines is None or stamp != self._stamp:
                try:
                    self._stamp, self._lines = stamp, read(self.path)
                except OSError:
                    return self._lines or {}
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
    # a guard, unreachable today: a usable picture always has a line keyed to it
    trained_on, _ = dartlabels.usable_pictures(
        round_, dartlabels.labels_for_round(round_, new, old))
    return spoken | (cleared & frames.keys()) | {p["picture"] for p in trained_on}


def person_says(round_: dict, new: dict, old: dict) -> dict[int, list[tuple] | None]:
    """Per picture, the tips a person's labels put there (`known_tips`), or None
    where a person says a dart is gone: such a picture gets no automatic label."""
    gone = dartlabels.gone_pictures(round_, dartlabels.labels_for_round(round_, new, old))
    return {**known_tips(round_, new, old), **dict.fromkeys(gone)}


def agrees(line: dict, said: dict) -> bool:
    """Whether a line holds every tip a person's word puts on its picture, one for
    one within `AUTO_SAME_DART_PX`. `said` is `person_says` of the line's round: a
    click on an earlier picture counts, and so does one made after the run."""
    tips = said.get(line["picture"], [])
    if tips is None:
        return False
    found = _pairs(tips, [(t["x"], t["y"]) for t in line["tips"]], config.AUTO_SAME_DART_PX)
    return len(found) == len(tips)


def _clicks_count(line: dict, said: dict) -> bool:
    """Whether every tip the line took from a click is still a person's word there."""
    clicked = [(t["x"], t["y"]) for t in line["tips"] if t["by"] == "click"]
    found = _pairs(clicked, said.get(line["picture"]) or [], config.AUTO_SAME_DART_PX)
    return len(found) == len(clicked)


def stands(round_: dict, line: dict, said: dict) -> bool:
    """Whether a current line still decides its picture: not open, not against a
    person's word, not built on a click that no longer counts, and the record, which may
    have been edited since, holds nothing against its tips."""
    return (line["state"] != "open" and agrees(line, said) and _clicks_count(line, said)
            and not record_doubts(round_, line["picture"], line["tips"]))


def for_the_owner(line: dict) -> bool:
    """Whether an open line is worth the owner's time; the others are dropped silently.

    Yes where the picture is clear and only the record differs. Not where a tip was never
    visible: long after the throw a person can only guess at it too (`dartlabels.late_guess`).
    """
    reasons = [r for r in line["reasons"] if r != "short"]  # which hides nothing
    return line["state"] == "open" and reasons == ["record"]


def _right_as_a_round(round_: dict, picture: int, tips: list[dict]) -> bool:
    """Whether the record is right about these tips, if not about when.

    Every dart the record puts in the picture has a tip of its own, and every
    further tip is another live dart of the round, scored only after the picture
    was taken. One for one within `SCORER_MATCH_RADIUS_PX`; a dart added by hand
    has no point, and stands for one tip that no recorded point explains.
    """
    holder = next(d for d in round_["darts"] if d["id"] == picture)
    live = [d for d in round_["darts"] if d["status"] != "deleted"]
    inside = [d for d in live if dartlabels._contains(holder, d)]
    points = [(t["x"], t["y"]) for t in tips]

    def take(darts):
        """Give each dart with a point its tip; the number that found none."""
        recorded = [(d["tip_x"], d["tip_y"]) for d in darts if d["tip_x"] is not None]
        found = _pairs(recorded, points, config.SCORER_MATCH_RADIUS_PX)
        points[:] = [p for i, p in enumerate(points) if i not in found.values()]
        return len(recorded) - len(found)

    if take(inside):
        return False
    take([d for d in live if d not in inside])
    by_hand = sum(d["tip_x"] is None for d in live)
    return sum(d["tip_x"] is None for d in inside) <= len(points) <= by_hand


def _owner_reason(round_: dict, line: dict) -> str | None:
    """Why a current line is worth the owner's time now: "record" or None.

    The record is asked again, as it may have been edited since the run. Only its
    "record" doubt counts ("unsure" alone leaves nothing for the owner to fix), and
    not where the round as a whole is right (`_right_as_a_round`).
    """
    if line["state"] == "open" and not for_the_owner(line):
        return None
    if ("record" not in record_doubts(round_, line["picture"], line["tips"])
            or _right_as_a_round(round_, line["picture"], line["tips"])):
        return None
    return "record"


def needs_you(rounds: list[dict], label_store, auto: dict[int, dict]) -> dict:
    """The rounds worth the owner's time, in the shape of `dartlabels.queue`.

    `rounds` are newest first, and stay so; `label_store` is a
    `dartlabels.LabelStore`. Each listed round has a `reason`; `more` is how many the limit left out.
    """
    found = []  # (reason, round)
    for round_ in rounds:
        reasons = {picture: _owner_reason(round_, line)
                   for picture, line in current(round_, auto).items()}
        reasons = {picture: why for picture, why in reasons.items() if why}
        if not reasons:
            continue
        new, old = label_store.said_for(round_)
        # most rounds have not been spoken of at all, and are spared the work
        if old or any((new["darts"], new["pictures"], *new["cleared"].values())):
            if label_store.status_for(round_)["round"] == "labelled":
                continue
            for picture in spoken_for(round_, new, old):
                reasons.pop(picture, None)
            # a line against a person's word is decided again, not a record mistake,
            # and a picture with a dart said to be gone is not the owner's to look at
            said, lines = person_says(round_, new, old), current(round_, auto)
            reasons = {p: why for p, why in reasons.items()
                       if said.get(p, []) is not None
                       and (why != "record" or agrees(lines[p], said))}
        if reasons:
            found.append((min(reasons.values(), key=REASONS.index), round_))
    listed = []
    for reason, round_ in found[:config.AUTO_LIST_MAX]:
        status = label_store.status_for(round_)
        listed.append({"id": round_["id"], "session_id": round_["session_id"],
                       "number": round_["number"],
                       "pictures": len(dartlabels.pictures(round_)),
                       "labelled": status["labelled"], "of": status["of"],
                       "status": status["round"], "reason": reason})
    counts = {"rounds": len(listed), "darts": sum(r["of"] for r in listed),
              "labelled": sum(r["labelled"] for r in listed)}
    return {"filter": "needs_you", "rounds": listed, "counts": counts,
            "more": len(found) - len(listed)}


def usable(round_: dict, auto: dict[int, dict], spoken: set[int], said: dict) -> list[dict]:
    """The automatic labels of this round that may be trained on."""
    return [line for picture, line in current(round_, auto).items()
            if line["state"] == "labelled" and picture not in spoken
            and stands(round_, line, said)]


# -- the spots ----------------------------------------------------------------

def _near(point, others, limit: float) -> bool:
    """Whether `point` is within `limit` px of any of `others`; only x and y count."""
    return any(math.dist(point, o[:2]) <= limit for o in others)


def _pairs(points: list, others: list, limit: float,
           allowed=lambda i, j: True) -> dict[int, int]:
    """{index in `points`: index in `others`} within `limit` px, one to one, nearest first.

    Only x and y count. `allowed(i, j)` can rule a pair out.
    """
    found = sorted((math.dist(p[:2], o[:2]), i, j)
                   for i, p in enumerate(points) for j, o in enumerate(others))
    out: dict[int, int] = {}
    for distance, i, j in found:
        if distance <= limit and i not in out and j not in out.values() and allowed(i, j):
            out[i] = j
    return out


def merge_proposals(per_model: list[list[tuple]]) -> list[tuple]:
    """One list of (x, y, conf) from several models' lists.

    A proposal near one an earlier model made is that one: it keeps the earlier
    point and the higher confidence. An earlier point takes one proposal of each
    later model, the nearest; a model's own proposals stay apart.
    """
    out: list[tuple] = []
    for proposals in per_model:
        same = _pairs(proposals, out, config.AUTO_SAME_PROPOSAL_PX)
        for i, j in same.items():
            out[j] = (*out[j][:2], max(out[j][2], proposals[i][2]))
        out += [p for i, p in enumerate(proposals) if i not in same]
    return out


@dataclass
class Spot:
    """One place on the board that the models proposed, over a round's pictures."""

    picture: int  # the earliest one it was proposed on
    x: float  # its point there
    y: float
    conf: float  # the highest any picture gave it
    at: dict[int, tuple[float, float]]  # its point on each picture that proposed it


def cluster(order: list[int], proposals: dict[int, list[tuple]],
            known: dict[int, list[tuple]]) -> list[Spot]:
    """The spots to ask about. `order` is the round's pictures, earliest first.

    A proposal on a tip a person clicked (`known_tips`) is settled already: each
    such tip takes the nearest proposal of its picture, and a second one beside
    it is still asked about.
    """
    spots: list[Spot] = []
    for picture in order:
        here = proposals.get(picture, [])
        clicked = _pairs(here, known.get(picture, []), config.AUTO_SAME_DART_PX)
        here = [p for i, p in enumerate(here) if i not in clicked]
        # one to one: two proposals on one picture are two darts, not one spot
        same = _pairs(here, [(s.x, s.y) for s in spots], config.AUTO_SAME_SPOT_PX)
        for i, (x, y, conf) in enumerate(here):
            if i not in same:
                spots.append(Spot(picture, x, y, conf, {picture: (x, y)}))
                continue
            spot = spots[same[i]]
            spot.at[picture] = (x, y)
            spot.conf = max(spot.conf, conf)
    return spots


def known_tips(round_: dict, new: dict, old: dict) -> dict[int, list[tuple]]:
    """Per picture, (x, y, seen, from_picture) of every dart a person's label puts there.

    `from_picture` is the one the click was made on. A hidden tip guessed long after the
    throw (`dartlabels.late_guess`) says nothing about where the dart is, and is left out.
    """
    labels = dartlabels.labels_for_round(round_, new, old)
    late = dartlabels.late_guesses(round_, labels)
    resolved = dartlabels.resolve(round_, labels)
    return {picture: [(r["tip"]["x"], r["tip"]["y"], r["tip"]["seen"], r["from"])
                      for r in rows if r["tip"] is not None and (r["dart_id"], r["from"]) not in late]
            for picture, rows in resolved.items()}


# -- the answers --------------------------------------------------------------

def read_answer(answer: dict | None, origin: tuple[int, int], spot: Spot) -> str:
    """What one look at a spot said: "yes", "off", "hidden", "no" or "none".

    `origin` is the picture pixel at the top left of the enlargement.
    """
    if answer is None:
        return "none"
    if not answer["is_dart_tip"]:
        return "no"
    if not answer["tip_visible"]:
        return "hidden"
    point = [o + (answer[k] + 0.5) / ENLARGE - 0.5 for o, k in zip(origin, ("x", "y"))]
    return "yes" if math.dist(point, (spot.x, spot.y)) <= config.AUTO_AGREE_PX else "off"


def _unsure_model_says_no(spot: Spot, look: str) -> bool:
    return look == "no" and spot.conf < config.AUTO_SURE_CONF


def needs_second_look(spot: Spot, first: str) -> bool:
    """A spot the first model did not answer waits for the next run."""
    return first not in ("yes", "none") and not _unsure_model_says_no(spot, first)


def judge(spot: Spot, first: str, second: str) -> str:
    """"settled", "not_tip", "hidden", "unsure" or "unanswered", from both looks.

    `second` is "none" when there was no second look.
    """
    if first == "yes":
        return "settled"
    if _unsure_model_says_no(spot, first):
        return "not_tip"
    if first == "none":
        return "unanswered"
    if second == "yes":
        return "settled"
    if _unsure_model_says_no(spot, second):
        return "not_tip"
    if "hidden" in (first, second):
        return "hidden"
    return "unanswered" if second == "none" else "unsure"


# -- the pictures -------------------------------------------------------------

def _tip(x, y, covered: bool, by: str) -> dict:
    return {"x": x, "y": y, "covered": covered, "by": by}


def _answered(carried: list, clicked: list, known: dict) -> set[int]:
    """The indexes of the carried spots that the clicks of a picture stand for."""
    out: set[int] = set()
    free = list(clicked)
    for settled in (True, False):  # a settled tip left over would be listed twice
        group = [i for i, c in enumerate(carried) if (c[2] is not None) == settled]

        def new_to_spot(i, j):
            began = known.get(carried[group[i]][3].picture, ())
            return free[j][:2] not in [k[:2] for k in began]

        pairs = _pairs([carried[i][0] for i in group], free, config.AUTO_SAME_DART_PX,
                       new_to_spot)
        out |= {group[i] for i in pairs}
        free = [c for j, c in enumerate(free) if j not in pairs.values()]
    return out


def _one_dart_once(here: list, carried: list, place: dict) -> tuple[list[dict], bool]:
    """The settled tips of a picture, a dart that is two spots counted once.

    `here` and `carried` are (point, result, tip, spot), by whether the picture
    proposed the spot. Returns the tips, and whether two of them cannot be told
    apart. Spots that any picture of the round proposed side by side are two darts.
    Of the others, within `AUTO_SAME_DART_PX` and one for one, a carried tip gives
    way to a carried one that began later, then to one the picture proposed; two
    left within `SCORER_MATCH_RADIUS_PX`, one of them carried, cannot be told.
    """
    def may_be_one(a, b):
        return a[3].at.keys().isdisjoint(b[3].at)

    def drop_those_in(others, group, allowed):
        same = _pairs([c[0] for c in group], [c[0] for c in others],
                      config.AUTO_SAME_DART_PX, allowed)
        return [c for i, c in enumerate(group) if i not in same]

    own = [c for c in here if c[2] is not None]
    old = [c for c in carried if c[2] is not None]
    old = drop_those_in(old, old, lambda i, j: may_be_one(old[i], old[j])
                        and place[old[i][3].picture] < place[old[j][3].picture])
    old = drop_those_in(own, old, lambda i, j: may_be_one(old[i], own[j]))
    doubt = any(may_be_one(a, b) and math.dist(a[0], b[0]) <= config.SCORER_MATCH_RADIUS_PX
                for i, a in enumerate(old) for b in old[i + 1:] + own)
    return [c[2] for c in own + old], doubt


def picture_tips(order: list[int], spots: list[Spot], verdicts: list[tuple[str, str]],
                 known: dict[int, list[tuple]], covered) -> dict[int, dict]:
    """Per picture, its tips and why it is open.

    `verdicts` holds (`judge` result, "haiku" or "sonnet") for each spot.
    `covered(point, from_picture, to_picture)` says whether the picture has
    changed around `point`; it is asked about later pictures only.
    A settled tip stays in every later picture of the round, and an unsettled spot
    keeps those pictures open. A clicked tip stands for one spot near it, settled
    or not (a settled one first), that the picture did not propose beside the click
    and that was not beside the same click where the spot began.

    One dart can be two spots, a little apart (`_one_dart_once`).
    """
    place = {picture: i for i, picture in enumerate(order)}
    out: dict[int, dict] = {}
    for picture in order:
        clicked = known.get(picture, ())
        tips = [_tip(x, y, not seen or (source != picture
                                        and covered((x, y), source, picture)), "click")
                for x, y, seen, source in clicked]
        here, carried = [], []  # (point, result, tip, spot), by whether proposed here
        for spot, (result, by) in zip(spots, verdicts):
            if result == "not_tip" or place[spot.picture] > place[picture]:
                continue
            point, tip = spot.at.get(picture, (spot.x, spot.y)), None
            if result == "settled":
                hidden = picture != spot.picture and covered(
                    (spot.x, spot.y), spot.picture, picture)
                if hidden:
                    point = (spot.x, spot.y)
                tip = _tip(*point, hidden, by)
            # proposed here and not taken by a click in `cluster`: another dart
            (here if picture in spot.at else carried).append((point, result, tip, spot))
        # clicked only on a later picture, so `cluster` did not see it as known; a
        # click already there where the spot began was judged another dart by it
        answered = _answered(carried, clicked, known)
        carried = [c for i, c in enumerate(carried) if i not in answered]
        undecided = [(point, result) for point, result, tip, _ in here + carried if tip is None]
        settled, doubt = _one_dart_once(here, carried, place)
        tips += settled
        # near a covered tip, an unsettled spot is that dart guessed again; one
        # without an answer is kept, for no label may rest on a missing answer
        under = [(t["x"], t["y"]) for t in tips if t["covered"]]
        reasons = {result for point, result in undecided
                   if result == "unanswered"
                   or not _near(point, under, config.AUTO_COVERED_DROP_PX)}
        if doubt:
            reasons.add("unsure")
        out[picture] = {"tips": tips, "open": [r for r in REASONS if r in reasons]}
    return out


def record_doubts(round_: dict, picture: int, tips: list[dict]) -> set[str]:
    """What the dart record holds against `tips` as this picture's: reason codes.

    "record": the tips are not as many as the live darts the picture holds, or a
    dart's recorded tip has none of them within `SCORER_MATCH_RADIUS_PX`, one for
    one (a dart added by hand has no point, and only counts). "unsure": two tips
    are that close and the record's points do not back both of them.
    "short": the round does not hold `MAX_ROUND_DARTS` live darts, or one added by
    hand (no point) is placed after this picture. A dart the scorer missed may be
    on the picture and hidden, and then nothing else can object.
    """
    holder = next(d for d in round_["darts"] if d["id"] == picture)
    darts = [d for d in round_["darts"]
             if d["status"] != "deleted" and dartlabels._contains(holder, d)]
    recorded = [(d["tip_x"], d["tip_y"]) for d in darts if d["tip_x"] is not None]
    points = [(t["x"], t["y"]) for t in tips]
    found = _pairs(recorded, points, config.SCORER_MATCH_RADIUS_PX)
    doubts = set()
    live = [d for d in round_["darts"] if d["status"] != "deleted"]
    if len(live) != MAX_ROUND_DARTS or any(
            d["tip_x"] is None and not dartlabels._contains(holder, d) for d in live):
        doubts.add("short")
    if len(points) != len(darts) or len(found) < len(recorded):
        doubts.add("record")
    backed = set(found.values())
    if any(math.dist(a, b) <= config.SCORER_MATCH_RADIUS_PX and not {i, j} <= backed
           for i, a in enumerate(points) for j, b in enumerate(points) if i < j):
        doubts.add("unsure")
    return doubts


def verdict(tips: list[dict], open_reasons: list[str],
            count: dict | None) -> tuple[str, list[str]]:
    """A picture's (state, reasons). `count` is the answer to the last question.

    None means it was not answered, which matters only when nothing else is open
    but "short": an open picture is not counted, and a short round's is.
    """
    reasons = set(open_reasons)
    if count is None:
        if reasons <= {"short"}:
            reasons.add("unanswered")
    else:
        if not count["every_dart_marked"]:
            reasons.add("unmarked")
        if not count["every_ring_has_a_dart"]:
            reasons.add("unsure")
    if reasons:
        return "open", [r for r in REASONS if r in reasons]
    return ("labelled" if tips else "no_darts"), []
