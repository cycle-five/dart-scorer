"""Measuring `uv run autolabel` on pictures the owner has clicked (``--test``).

Which rounds are used, and how the lines of a run compare with the clicks. The
run itself is `autolabelcli.run_rounds`, told that nobody has labelled anything,
so nothing here may reach it but the choice of rounds.
"""

from __future__ import annotations

import math
import random
from functools import lru_cache
from pathlib import Path

from . import autocheck  # first: it sets the Qt platform before cv2 is imported
from . import autolabels, dartlabels

import cv2

EXACT_PX = 6.0  # a tip this close to a click is that tip
_SEED = 0  # the same N measures the same pictures


def _clicked(rounds: list[dict], person: tuple[dict, dict]) -> list[tuple[dict, list[dict]]]:
    """(round, its pictures with the clicked tips) where the owner labelled every one.

    Deleted darts' pictures count too, and a round with a guessed tip is left out.
    """
    new, old = person
    out = []
    for round_ in sorted(rounds, key=lambda r: r["id"]):
        usable, _ = dartlabels.usable_pictures(
            round_, dartlabels.labels_for_round(round_, new, old))
        if (usable and len(usable) == len(dartlabels.pictures(round_))
                and all(t["seen"] for p in usable for t in p["tips"])):
            out.append((round_, usable))
    return out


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


def choose(rounds: list[dict], person: tuple[dict, dict], db_dir: Path,
           n: int) -> tuple[list[dict], dict[int, list[tuple]]]:
    """The rounds to measure on, and {picture id: clicked (x, y)} of their pictures.

    Whole rounds until there are `n` pictures, so there may be a few more. Rounds
    with a covered tip come first, up to half of `n`: they are where it goes wrong.
    """
    candidates = _clicked(rounds, person)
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
    truth = {p["picture"]: [(t["x"], t["y"]) for t in p["tips"]]
             for _, pictures in chosen for p in pictures}
    return [round_ for round_, _ in chosen], truth


def _matched(line: dict, clicked: list[tuple],
             limit: float = EXACT_PX) -> dict[int, float]:
    """{index of an automatic tip: its distance from the click it is matched to}."""
    tips = [(t["x"], t["y"]) for t in line["tips"]]
    return {i: math.dist(tips[i], clicked[j])
            for i, j in autolabels._pairs(tips, clicked, limit).items()}


def score(lines: list[dict], truth: dict[int, list[tuple]], numbers: dict[int, int]) -> dict:
    """How the lines of a run compare with the clicks; `numbers` is {round id: number}.

    Exact: as many tips as were clicked, each within `EXACT_PX` of its own click.
    Only `labelled` pictures are compared.
    """
    out = {"pictures": len(lines), "labelled": 0, "exact": 0, "covered": 0,
           "covered_exact": 0, "errors_px": [], "wrong": []}
    for line in lines:
        if line["state"] != "labelled":
            continue
        clicked = truth[line["picture"]]
        matched = _matched(line, clicked)
        out["labelled"] += 1
        out["errors_px"] += matched.values()
        for i, tip in enumerate(line["tips"]):
            if tip["covered"]:
                out["covered"] += 1
                out["covered_exact"] += i in matched
        if len(matched) == len(line["tips"]) == len(clicked):
            out["exact"] += 1
        else:
            out["wrong"].append((line["session_id"], numbers[line["round_id"]], line["picture"]))
    return out


def differences(line: dict, clicked: list[tuple]) -> str:
    """In words, how the tips of a line differ from the clicks."""
    tips, matched = len(line["tips"]), len(_matched(line, clicked))
    words = (f"{tips} tip{'' if tips == 1 else 's'}, you clicked {len(clicked)}; "
             f"{len(clicked) - matched} missing, {tips - matched} extra")
    apart = _matched(line, clicked, math.inf).values()
    return f"{words}, largest distance {max(apart):.1f} px" if apart else words
