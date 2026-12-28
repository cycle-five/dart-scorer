"""Measuring `uv run autolabel` on pictures the owner has clicked (``--test``).

Which rounds are used, and how the lines of a run compare with the clicks. The
run itself is `autolabelcli.run_rounds`, told that nobody has labelled anything,
so nothing here may reach it but the choice of rounds.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from . import autocheck  # first: it sets the Qt platform before cv2 is imported
from . import autolabels, dartlabels

import cv2

EXACT_PX = 6.0  # a tip this close to a click is that tip
_SEED = 0  # the same N measures the same pictures


# why a round with clicks cannot be measured; a round is counted under the first that fits
LEFT_OUT = (("dart not labelled", "a picture not labelled"),
             ("excluded by hand", "a picture skipped"),
             ("not looked at", "a picture not looked at"),
             ("hidden tip guessed after the throw", "a hidden tip guessed later"),
             ("a deleted dart was labelled here", "a deleted dart was labelled"),
             ("sizes differ", "picture sizes differ"))


class Choice(NamedTuple):
    """What a measurement runs on, and what it is compared with."""

    rounds: list[dict]
    truth: dict[int, list[tuple]]  # picture id -> the clicked (x, y)
    guessed: dict[int, list[tuple]]  # those of them never visible, where there are any
    left_out: Counter  # rounds with clicks that cannot be measured, by reason


def _clicked(rounds: list[dict],
             person: tuple[dict, dict]) -> tuple[list[tuple[dict, list[dict]]], Counter]:
    """(round, its pictures with the clicked tips) where the owner labelled every one.

    Deleted darts' pictures count too. Beside them, why the other rounds with
    clicks are not among these.
    """
    new, old = person
    out, left_out = [], Counter()
    for round_ in sorted(rounds, key=lambda r: r["id"]):
        usable, skipped = dartlabels.usable_pictures(
            round_, dartlabels.labels_for_round(round_, new, old))
        if usable and len(usable) == len(dartlabels.pictures(round_)):
            out.append((round_, usable))
        elif any(autolabels.known_tips(round_, new, old).values()):
            left_out[next(words for key, words in LEFT_OUT if skipped[key])] += 1
    return out, left_out


def _covered_later(pictures: list[dict], db_dir: Path) -> bool:
    """Whether a clicked tip is covered in a later picture of its round."""
    @lru_cache(maxsize=None)
    def load(frame):
        return cv2.imread(str(db_dir / frame), cv2.IMREAD_COLOR)

    places: dict[int, list[tuple]] = {}  # dart id -> (x, y, frame) where it was first there
    for picture in pictures:
        for tip in picture["tips"]:
            seen_at = places.setdefault(tip["dart_id"], [])
            here = (tip["x"], tip["y"])
            first = next((p for p in seen_at if math.dist(p[:2], here) <= EXACT_PX), None)
            if first is None:
                seen_at.append((*here, picture["frame"]))
                continue
            earlier, later = load(first[2]), load(picture["frame"])
            if (earlier is not None and later is not None
                    and autocheck.is_covered(earlier, later, *first[:2])):
                return True
    return False


def choose(rounds: list[dict], person: tuple[dict, dict], db_dir: Path, n: int) -> Choice:
    """The rounds to measure on, and what was clicked on their pictures.

    Whole rounds until there are `n` pictures, so there may be a few more. Rounds
    with a covered tip come first, up to half of `n`: they are where it goes wrong.
    On top of those, every round with a tip the owner could only guess: there are
    few, and they are the hardest.
    """
    candidates, left_out = _clicked(rounds, person)
    hard = [c for c in candidates if any(not t["seen"] for p in c[1] for t in p["tips"])]
    candidates = [c for c in candidates if c not in hard]
    random.Random(_SEED).shuffle(candidates)
    covered, plain = [], []
    for candidate in candidates:
        (covered if _covered_later(candidate[1], db_dir) else plain).append(candidate)
    chosen: list = []
    size = 0
    while covered and size < n / 2:
        chosen.append(covered.pop(0))
        size += len(chosen[-1][1])
    for candidate in plain + covered:  # covered ones again only if the others run out
        if size >= n:
            break
        chosen.append(candidate)
        size += len(candidate[1])
    chosen += hard
    pictures = [p for _, usable in chosen for p in usable]
    truth = {p["picture"]: [(t["x"], t["y"]) for t in p["tips"]] for p in pictures}
    guessed = {p["picture"]: [(t["x"], t["y"]) for t in p["tips"] if not t["seen"]]
               for p in pictures if any(not t["seen"] for t in p["tips"])}
    return Choice([round_ for round_, _ in chosen], truth, guessed, left_out)


def _matched(line: dict, clicked: list[tuple],
             limit: float = EXACT_PX) -> dict[int, tuple[int, float]]:
    """{index of an automatic tip: (index of the click it is matched to, distance)}."""
    tips = [(t["x"], t["y"]) for t in line["tips"]]
    return {i: (j, math.dist(tips[i], clicked[j]))
            for i, j in autolabels._pairs(tips, clicked, limit).items()}


def score(lines: list[dict], truth: dict[int, list[tuple]], numbers: dict[int, int],
          hidden=frozenset()) -> dict:
    """How the lines of a run compare with the clicks; `numbers` is {round id: number}.

    Exact: as many tips as were clicked, each within `EXACT_PX` of its own click.
    Only `labelled` pictures are compared; `no_darts` is wrong where darts were
    clicked. The pictures in `hidden`, which hold a tip that was never visible,
    are in none of the figures but those under "hidden": left open is right there.
    """
    never = {"pictures": 0, "open": 0, "labelled": [], "no_darts": []}
    out = {"pictures": 0, "labelled": 0, "exact": 0, "covered": 0, "covered_exact": 0,
           "errors_px": [], "open": Counter(), "no_darts": 0, "no_darts_wrong": 0,
           "wrong": [], "hidden": never}
    for line in lines:
        place = (line["session_id"], numbers[line["round_id"]], line["picture"])
        if line["picture"] in hidden:
            never["pictures"] += 1
            if line["state"] == "open":
                never["open"] += 1
            else:
                never[line["state"]].append(place)
            continue
        out["pictures"] += 1
        clicked = truth[line["picture"]]
        if line["state"] == "open":
            out["open"][line["reasons"][0]] += 1  # counted under its first reason
        elif line["state"] == "no_darts":
            out["no_darts"] += 1
            if clicked:
                out["no_darts_wrong"] += 1
                out["wrong"].append(place)
        else:
            matched = _matched(line, clicked)
            out["labelled"] += 1
            out["errors_px"] += [distance for _, distance in matched.values()]
            for i, tip in enumerate(line["tips"]):
                if tip["covered"]:
                    out["covered"] += 1
                    out["covered_exact"] += i in matched
            if len(matched) == len(line["tips"]) == len(clicked):
                out["exact"] += 1
            else:
                out["wrong"].append(place)
    return out


def _point(x: float, y: float) -> str:
    return f"({x:.0f}, {y:.0f})"


def differences(line: dict, clicked: list[tuple]) -> str:
    """In words, how the tips of a line differ from the clicks, with the points."""
    matched = _matched(line, clicked)
    found = {j for j, _ in matched.values()}
    missing = [_point(*c) for j, c in enumerate(clicked) if j not in found]
    extra = [_point(t["x"], t["y"]) + (" covered" if t["covered"] else "")
             for i, t in enumerate(line["tips"]) if i not in matched]
    tips = len(line["tips"])
    words = (f"{tips} tip{'' if tips == 1 else 's'}, you clicked {len(clicked)}; "
             + ", ".join(" ".join([f"{len(points)} {what}", *points])
                         for what, points in (("missing", missing), ("extra", extra))))
    apart = [distance for _, distance in _matched(line, clicked, math.inf).values()]
    return f"{words}, largest distance {max(apart):.1f} px" if apart else words
