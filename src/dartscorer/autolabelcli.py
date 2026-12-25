"""``uv run autolabel``: label the play pictures nobody has labelled.

The tip model proposes points, Claude checks them within a spending limit, the
rules in `autolabels` decide, and the result goes into `auto_labels.jsonl`. The
dart record and the owner's label files are only read. `--test N` does the same
on pictures the owner has clicked, as if nobody had, writes no labels and says
how often it was right (`autolabeltest` chooses the pictures and compares).
"""

from __future__ import annotations

import argparse
import fcntl
import http.client
import json
import math
import os
import random
import sqlite3
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from functools import lru_cache, partial
from pathlib import Path
from typing import Callable, Sequence

from . import autocheck  # first: it sets the Qt platform before cv2 is imported
from . import autolabels, autolabeltest, config, dartlabels, playlabels, record
from .weights import WeightsError, file_sha256

import cv2
import numpy as np

TILE = (390, 360)  # one example on the sample sheet: width, height
_ACROSS = 5
_RING = 8
_PLAIN = (0, 255, 0)
_COVERED = (0, 165, 255)
_WHITE = (255, 255, 255)
_BATCH = 16  # pictures the tip model sees at once
_PROGRESS_EVERY = 500  # pictures
_STOPPED = "Stopped; run it again to go on."


# -- the proposals ------------------------------------------------------------

def _propose(paths: list[Path], weights: list[Path], out: Callable[[str], None] = print) -> list:
    """[picture][model] lists of (x, y, confidence). One model is loaded at a time."""
    from ultralytics import YOLO

    from .yolo_detector import tips_from_result

    found: list[list] = [[] for _ in paths]
    for number, path in enumerate(weights, 1):
        model = YOLO(str(path))
        said = 0
        for start in range(0, len(paths), _BATCH):
            batch = paths[start:start + _BATCH]
            # read by OpenCV, as everywhere else: ultralytics would open a path
            # with PIL, which refuses a half-written JPEG
            read = [(start + i, cv2.imread(str(p), cv2.IMREAD_COLOR)) for i, p in enumerate(batch)]
            read = [(i, image) for i, image in read if image is not None]
            tips = {}
            if read:
                results = model.predict([image for _, image in read], conf=config.AUTO_PROPOSE_CONF,
                                        iou=config.TIP_NMS_IOU, verbose=False)
                tips = {i: [tip[:3] for tip in tips_from_result(result)]
                        for (i, _), result in zip(read, results)}
            done = start + len(batch)
            for i in range(start, done):
                found[i].append(tips.get(i, []))
            if done - said >= _PROGRESS_EVERY or done == len(paths):
                said = done
                out(f"looking for tips, model {number} of {len(weights)}: "
                    f"{done} of {len(paths)} pictures")
    return found


# -- the run ------------------------------------------------------------------

@dataclass
class _Round:
    """One round with pictures left to label."""

    round_: dict
    order: list[int]  # its readable pictures, earliest first
    frames: dict[int, str]
    paths: dict[int, Path]
    sizes: dict[int, tuple[int, int]]  # width, height
    unspoken: list[int]  # proposed on
    todo: set[int]  # get a line
    known: dict[int, list[tuple]]
    gone: set[int] = field(default_factory=set)  # a person says a dart is gone there
    spots: list[autolabels.Spot] = field(default_factory=list)
    covered: dict = field(default_factory=dict)  # (point, from, to): has it changed there


def _open_round(round_: dict, new: dict, old: dict, auto: dict, db_dir: Path,
                tally: Counter) -> _Round | None:
    pictures = dartlabels.pictures(round_)
    spoken = autolabels.spoken_for(round_, new, old)
    said = autolabels.person_says(round_, new, old)
    settled = {picture for picture, line in autolabels.current(round_, auto).items()
               if autolabels.stands(round_, line, said)}
    wanted = {p["picture"] for p in pictures} - spoken - settled
    if not wanted:
        return None
    frames = {p["picture"]: p["frame"] for p in pictures}
    paths, sizes = {}, {}
    for picture, frame in frames.items():
        image = cv2.imread(str(db_dir / frame), cv2.IMREAD_COLOR)
        if image is None:
            tally["unreadable"] += picture in wanted
            continue
        paths[picture] = db_dir / frame
        sizes[picture] = (image.shape[1], image.shape[0])
    order = [p["picture"] for p in pictures if p["picture"] in paths]
    if not wanted & paths.keys():
        return None
    return _Round(round_, order, frames, paths, sizes,
                  [p for p in order if p not in spoken], wanted & paths.keys(),
                  autolabels.known_tips(round_, new, old),
                  {picture for picture, tips in said.items() if tips is None})


def _covered(work: _Round):
    """The `covered` of `autolabels.picture_tips`.

    What it finds is kept on the round, so that the pictures, which are not, are
    loaded again only for a question that has not come up.
    """
    @lru_cache(maxsize=None)
    def load(picture):
        if picture not in work.paths:
            return None
        return cv2.imread(str(work.paths[picture]), cv2.IMREAD_COLOR)

    def covered(point, from_picture, to_picture) -> bool:
        key = point, from_picture, to_picture
        if key not in work.covered:
            earlier, later = load(from_picture), load(to_picture)
            # what cannot be seen is not vouched for
            work.covered[key] = (earlier is None or later is None
                                 or autocheck.is_covered(earlier, later, *point))
        return work.covered[key]

    return covered


def _look(work: _Round, spot: autolabels.Spot, model: str,
          answers: autocheck.Answers) -> str:
    """What the stored answer of `model` says about the spot."""
    entry = answers.tip(work.frames[spot.picture], spot.x, spot.y, model)
    if entry is None:
        return "none"
    return autolabels.read_answer(entry["answer"], entry["origin"], spot)


def _judged(work: _Round, answers: autocheck.Answers) -> tuple[int, dict[int, dict]]:
    """From the stored answers: how many spots still lack a look, and the pictures."""
    verdicts, missing = [], 0
    for spot in work.spots:
        first = _look(work, spot, config.AUTO_FIRST_MODEL, answers)
        second, waiting = "none", first == "none"
        if autolabels.needs_second_look(spot, first):
            second = _look(work, spot, config.AUTO_SECOND_MODEL, answers)
            waiting = second == "none"
        missing += waiting
        # "hidden" from one look alone is not settled either: the second may say yes
        result = "unanswered" if waiting else autolabels.judge(spot, first, second)
        by = "sonnet" if result == "settled" and first != "yes" else "haiku"
        verdicts.append((result, by))
    judged = autolabels.picture_tips(work.order, work.spots, verdicts, work.known,
                                     _covered(work))
    for picture, result in judged.items():
        # the record can withhold a label: such a picture is not counted either
        held = {*result["open"],
                *autolabels.record_doubts(work.round_, picture, result["tips"])}
        if picture in work.gone:  # left open, and not the owner's to look at
            held = {"unsure"} | (held & {"unanswered"})
        result["open"] = [r for r in autolabels.REASONS if r in held]
    return missing, judged


def _tip_points(tips: list[dict]) -> tuple:
    return tuple((t["x"], t["y"]) for t in tips)


def _stored_count(work: _Round, picture: int, tips: list[dict],
                  answers: autocheck.Answers) -> dict | None:
    entry = answers.count(work.frames[picture], _tip_points(tips), config.AUTO_FIRST_MODEL)
    return None if entry is None else entry["answer"]


def _to_count(open_: list[str]) -> bool:
    """Whether a picture is counted: nothing is open, or only that its round is
    short, which may be put right in History later."""
    return set(open_) <= {"short"}


def _still_to_ask(work: list[_Round], answers: autocheck.Answers) -> tuple[int, int]:
    """(spots, pictures) that something is still to be asked about."""
    spots = pictures = 0
    for w in work:
        missing, judged = _judged(w, answers)
        spots += missing
        for picture in w.todo:
            open_, tips = judged[picture]["open"], judged[picture]["tips"]
            pictures += ("unanswered" in open_
                         or _to_count(open_) and _stored_count(w, picture, tips, answers) is None)
    return spots, pictures


def _ask(work: list[_Round], asker: autocheck.Asker) -> None:
    """First looks, second looks, then counts; `asker` skips what is stored."""
    def job(w, spot):
        return autocheck.TipJob(w.frames[spot.picture], w.paths[spot.picture], spot.x, spot.y)

    asker.tips([job(w, s) for w in work for s in w.spots], config.AUTO_FIRST_MODEL)
    asker.tips([job(w, s) for w in work for s in w.spots
                if autolabels.needs_second_look(
                    s, _look(w, s, config.AUTO_FIRST_MODEL, asker.answers))],
               config.AUTO_SECOND_MODEL)
    counts = []
    for w in work:
        judged = _judged(w, asker.answers)[1]
        counts += [autocheck.CountJob(w.frames[p], w.paths[p], _tip_points(judged[p]["tips"]))
                   for p in w.order if p in w.todo and _to_count(judged[p]["open"])]
    asker.counts(counts)


def run_rounds(rounds: list[dict], person: tuple[dict, dict], auto: dict[int, dict], db_dir: Path,
               asker: autocheck.Asker, propose, weights: list[Path], confirm,
               now: Callable[[], float] = time.time,
               tally: Counter | None = None) -> list[dict] | None:
    """The new lines for the pictures of `rounds` that are still to be labelled.

    `person` is (`dartlabels.read`, `playlabels.read_labels`) output, `auto` is
    `autolabels.read` output, and pictures are under `db_dir`. `confirm(spots,
    pictures, usd)` is asked before anything is; when it says no, the result is
    None. A stop (`asker.stopped` says why, Ctrl+C included) leaves the lines
    that the answers at hand decide. `tally` counts the pictures that were
    "unreadable" or are still "unanswered"; neither gets a line.
    """
    new, old = person
    tally = Counter() if tally is None else tally
    hashes = [file_sha256(w) for w in weights]
    work = []
    for round_ in sorted(rounds, key=lambda r: r["id"], reverse=True):
        opened = _open_round(round_, new, old, auto, Path(db_dir), tally)
        if opened:
            work.append(opened)

    paths = [w.paths[p] for w in work for p in w.unspoken]
    found = iter(propose(paths, weights) if paths else [])
    for w in work:
        proposals = {p: autolabels.merge_proposals(next(found)) for p in w.unspoken}
        w.spots = autolabels.cluster(w.order, proposals, w.known)

    n_spots, n_pictures = _still_to_ask(work, asker.answers)
    if not confirm(n_spots, n_pictures, autocheck.estimate(n_spots, n_pictures)):
        return None
    try:
        _ask(work, asker)
    except KeyboardInterrupt:
        asker.stopped = _STOPPED

    lines = []
    for w in work:
        judged = _judged(w, asker.answers)[1]
        for picture in w.order:
            if picture not in w.todo:
                continue
            tips, open_ = judged[picture]["tips"], judged[picture]["open"]
            count = (_stored_count(w, picture, tips, asker.answers)
                     if _to_count(open_) else None)
            state, reasons = autolabels.verdict(tips, open_, count)
            if "unanswered" in reasons:  # not done yet; an older line stays
                tally["unanswered"] += 1
                continue
            lines.append(autolabels.make_line(w.round_, picture, w.sizes[picture], state, tips,
                                              reasons, hashes, now()))
    return lines


# -- the sample sheet ---------------------------------------------------------

def _tile(image: np.ndarray, line: dict, name: str) -> np.ndarray:
    """The picture, shrunk to fit a tile, with a ring on every tip and its name."""
    scale = min(1.0, TILE[0] / image.shape[1], TILE[1] / image.shape[0])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    tile = np.zeros((TILE[1], TILE[0], 3), np.uint8)
    tile[:image.shape[0], :image.shape[1]] = image[:TILE[1], :TILE[0]]
    for tip in line["tips"]:
        centre = (round(tip["x"] * scale), round(tip["y"] * scale))
        cv2.circle(tile, centre, _RING, _COVERED if tip["covered"] else _PLAIN, 1)
    cv2.putText(tile, name, (6, TILE[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, _WHITE, 1, cv2.LINE_AA)
    return tile


def _write_sheet(path: Path, lines: list[dict], rounds: list[dict], db_dir: Path) -> int:
    """Random examples of `lines` on one picture; how many are on it (0: no file).

    Raises OSError when the file cannot be written.
    """
    numbers = {r["id"]: r["number"] for r in rounds}
    tiles = []
    for line in random.sample(lines, min(len(lines), config.AUTO_SAMPLE_COUNT)):
        image = cv2.imread(str(db_dir / line["frame"]), cv2.IMREAD_COLOR)
        if image is not None:
            name = f"s{line['session_id']} r{numbers[line['round_id']]}"
            tiles.append(_tile(image, line, name))
    if not tiles:
        return 0
    blank = np.zeros_like(tiles[0])
    cells = tiles + [blank] * (-len(tiles) % _ACROSS)
    sheet = np.vstack([np.hstack(cells[i:i + _ACROSS]) for i in range(0, len(cells), _ACROSS)])
    if not cv2.imwrite(str(path), sheet):
        raise OSError(f"Could not write the sample sheet {path}.")
    return len(tiles)


# -- measuring itself ---------------------------------------------------------

def _left_out(left_out: Counter, out) -> None:
    if left_out:
        why = ", ".join(f"{reason} {left_out[reason]}"
                        for _, reason in autolabeltest.LEFT_OUT if left_out[reason])
        out(f"rounds with your clicks left out: {left_out.total()} ({why})")


def _report_test(lines: list[dict], choice: autolabeltest.Choice, tally: Counter,
                 asker: autocheck.Asker, out) -> None:
    rounds, truth = choice.rounds, choice.truth
    result = autolabeltest.score(lines, truth, {r["id"]: r["number"] for r in rounds},
                                 choice.guessed.keys())
    by_picture = {line["picture"]: line for line in lines}
    order = {r["id"]: [p["picture"] for p in dartlabels.pictures(r)] for r in rounds}

    def describe(place) -> str:
        session, number, picture = place
        line = by_picture[picture]
        pictures = order[line["round_id"]]
        return (f"session {session} round {number}, "
                f"picture {pictures.index(picture) + 1} of {len(pictures)}, "
                f"/?label={line['round_id']}: "
                f"{autolabeltest.differences(line, truth[picture])}")

    out(f"{_n(len(truth), 'picture')} from {_n(len(rounds), 'round')} you have labelled, "
        "as if nobody had labelled them")
    out("(the tip model may have been trained on these pictures)")
    out("(rounds with a covered tip were picked on purpose, up to half, so this is not the "
        "rate to expect over all pictures)")
    out("(the dart record was used too, with your corrections in it: in rounds you have not "
        "looked at, a few more pictures may be left open or be wrong)")
    _left_out(choice.left_out, out)
    if asker.stopped:
        out("The run stopped early: these figures are partial.")
    labelled, exact = result["labelled"], result["exact"]
    out(f"labelled automatically: {labelled} of {result['pictures']}")
    share = f" ({exact / labelled:.1%})" if labelled else ""
    out(f"exactly right: {exact} of {labelled}{share}")
    right = f", right: {result['covered_exact']}" if result["covered"] else ""
    out(f"covered tips: {result['covered']}{right}")
    if result["errors_px"]:
        middle, most = np.percentile(result["errors_px"], [50, 90])
        out(f"distance from your click: middle {middle:.1f} px, 9 in 10 within {most:.1f} px")
    why = result["open"]
    listed = ", ".join(f"{r} {why[r]}" for r in autolabels.REASONS if why[r])
    out(f"left open: {why.total()}" + (f" ({listed})" if listed else ""))
    if result["no_darts"]:
        wrong = result["no_darts_wrong"]
        out(f"no darts found: {result['no_darts']}"
            + (f", wrong where you clicked darts: {wrong}" if wrong else ""))
    for count, what in ((tally["unreadable"], "could not be read"),
                        (tally["unanswered"], "got no answer")):
        if count:
            out(f"{_n(count, 'picture')} {what} and {'is' if count == 1 else 'are'} not counted")
    if tally["unanswered"] and not asker.stopped:
        out(_why(asker))
    for place in result["wrong"]:
        out(f"wrong: {describe(place)}")
    hidden = result["hidden"]
    if hidden["pictures"]:
        nothing = hidden["no_darts"]
        out(f"tips that were never visible: {_n(hidden['pictures'], 'picture')}; "
            f"left open (right): {hidden['open']}; labelled anyway: {len(hidden['labelled'])}"
            + (f"; said no darts: {len(nothing)}" if nothing else ""))
        for place in hidden["labelled"] + nothing:
            points = " ".join(f"({x:.0f}, {y:.0f})" for x, y in choice.guessed[place[2]])
            out(f"  {describe(place)}; you guessed {points}")
    out(f"{_money(asker.spent)} spent")


# -- the command --------------------------------------------------------------

def _scorer_running(port: int) -> bool:
    """Whether a scorer is serving on `port`; the history page alone does not count."""
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"http://127.0.0.1:{port}/api/overlay/geometry", timeout=1):
            return True
    except urllib.error.HTTPError as e:
        try:
            return not (e.code == 503 and json.loads(e.read())["error"] == "overlay not running")
        except http.client.HTTPException:
            return False
        except (OSError, ValueError, KeyError, TypeError):
            return True
    except (OSError, http.client.HTTPException):  # nothing, or something else, answers
        return False


class _Client:
    """A `ClaudeClient` made at the first question, so that nothing needs it before."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._client = None

    def ask(self, *question):
        with self._lock:
            if self._client is None:
                self._client = autocheck.ClaudeClient()
        return self._client.ask(*question)


def _limit(text: str) -> float:
    value = float(text)
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError("must be more than 0")
    return value


def _pictures(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return value


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="autolabel",
        description="Label the play pictures nobody has labelled: the tip model proposes, "
                    "Claude checks. It asks before spending.")
    p.add_argument("--db", metavar="PATH", help="the dart record (default: the real one)")
    p.add_argument("--weights", action="append", metavar="PATH",
                   help="tip model weights; give it again to use several (default: the current ones)")
    p.add_argument("--limit", type=_limit, default=config.AUTO_LIMIT_USD, metavar="USD",
                   help="stop when this much is spent (default %(default)s)")
    p.add_argument("--yes", action="store_true", help="do not ask before spending")
    p.add_argument("--dry-run", action="store_true", help="only estimate; write nothing")
    p.add_argument("--session", type=int, metavar="ID", help="only this session")
    p.add_argument("--test", type=_pictures, metavar="N",
                   help="measure on about N pictures you have labelled, as if you had not; "
                        "writes no labels")
    return p


def _money(usd: float) -> str:
    if usd > 0 and f"{usd:.2f}" == "0.00":
        return "less than $0.01"
    return f"${usd:.2f}"


def _n(count: int, word: str) -> str:
    return f"{count} {word}{'' if count == 1 else 's'}"


class _NoOneToAsk(Exception):
    """The question had no terminal to be answered on."""


def _confirm(args, out, ask, n_spots: int, n_pictures: int, usd: float) -> bool:
    if not n_spots and not n_pictures:
        if args.dry_run:
            out("Nothing new to ask about.")
        return not args.dry_run
    out(f"{_n(n_pictures, 'new picture')}, about {_n(n_spots, 'spot')} to check")
    cost = _money(usd) if _money(usd).startswith("less") else f"about {_money(usd)}"
    money = f"{cost}, limit {_money(args.limit)}."
    if args.dry_run or args.yes:
        out(money)
        return not args.dry_run
    try:
        return ask(f"{money} Go ahead? [y/N] ").strip().lower() in ("y", "yes")
    except EOFError as e:
        raise _NoOneToAsk from e


def _why(asker: autocheck.Asker) -> str:
    """Why pictures were left undone when nothing stopped the run."""
    return f"Why: {asker.last_error or 'Claude gave no usable answer.'}"


def _report(lines: list[dict], rounds: list[dict], db_dir: Path, tally: Counter,
            asker: autocheck.Asker, out) -> None:
    labelled = [line for line in lines if line["state"] == "labelled"]
    listed = len({line["round_id"] for line in lines if autolabels.for_the_owner(line)})
    left_out = sum(line["state"] == "open" and not autolabels.for_the_owner(line)
                   for line in lines)
    if lines or asker.stopped or tally["unanswered"]:
        parts = [f"{_n(len(labelled), 'picture')} labelled automatically"]
        if listed:
            parts.append(f"{_n(listed, 'round')} worth a look")
        if left_out:
            parts.append(f"{_n(left_out, 'picture')} left out")
        out(", ".join([*parts, f"{_money(asker.spent)} spent"]))
    else:
        out("Nothing new to label.")
    if tally["unreadable"]:
        n = tally["unreadable"]
        out(f"{_n(n, 'picture')} could not be read and {'was' if n == 1 else 'were'} skipped")
    if tally["unanswered"] and not asker.stopped:
        n = tally["unanswered"]
        out(f"{_n(n, 'picture')} {'is' if n == 1 else 'are'} not done yet; run it again to go on.")
        out(_why(asker))
    sheet = db_dir / config.AUTO_SAMPLE_NAME
    try:
        shown = _write_sheet(sheet, labelled, rounds, db_dir)
    except (OSError, cv2.error):
        out(f"Could not write the sample sheet {sheet}.")
    else:
        if shown:
            out(f"{_n(shown, 'random example')}: {sheet}")
    if listed:
        out(f"http://127.0.0.1:{config.WEB_PORT}/label?filter=needs_you")


def main(argv: Sequence[str] | None = None, *, client=None, propose=None,
         out: Callable[[str], None] = print, ask: Callable[[str], str] = input,
         scorer_running: Callable[[int], bool] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 2
    if args.test is not None and args.session is not None:
        out("--test cannot be used together with --session.")
        return 2
    db = Path(args.db or config.RECORD_DB_PATH)
    weights = [Path(w) for w in args.weights or [config.TIP_WEIGHTS_PATH]]
    for path in weights:
        if not path.is_file():
            out(f"No weights at {path}: train the tip model, or name one with --weights.")
            return 2
    lock = None
    try:
        if (scorer_running or _scorer_running)(config.WEB_PORT):
            out("The scorer is running: close the scorer, then try again "
                "(the history page alone may stay open).")
            return 1
        try:
            rounds = record.read_label_rounds(db)
        except FileNotFoundError:
            out(f"No dart record at {db}.")
            return 1
        except sqlite3.Error as e:
            out(f"Cannot read the dart record ({e}). Stop the scorer, or try again in a moment.")
            return 1
        # released when the file is closed, and so by a crash as well
        lock = open(db.parent / config.AUTO_LOCK_NAME, "a")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            out("Another autolabel run is going.")
            return 1
        if args.session is not None:
            rounds = [r for r in rounds if r["session_id"] == args.session]
            if not rounds:
                out(f"No session {args.session} with rounds in the record.")
                return 2
        person = (dartlabels.read(dartlabels.labels_path_for(db)),
                  playlabels.read_labels(playlabels.labels_path_for(db)))
        labels_path = autolabels.labels_path_for(db)
        if args.test is None:
            auto = autolabels.read(labels_path)
        else:
            choice = autolabeltest.choose(rounds, person, db.parent, args.test)
            rounds = choice.rounds
            if not rounds:
                _left_out(choice.left_out, out)
                out("No round has every picture labelled by you: nothing to measure on.")
                return 0
            # as if nobody had labelled anything, by hand or by this command
            person, auto = (dartlabels.read(os.devnull), {}), {}
        asker = autocheck.Asker(client or _Client(),
                                autocheck.Answers(autolabels.answers_path_for(db)), args.limit)
        tally: Counter = Counter()
        out("Reading the pictures...")
        lines = run_rounds(rounds, person, auto, db.parent, asker,
                           propose or partial(_propose, out=out), weights,
                           partial(_confirm, args, out, ask), tally=tally)
        if lines is None:
            return 0
        if args.test is None:
            autolabels.append(labels_path, lines, auto)
            _report(lines, rounds, db.parent, tally, asker, out)
        else:
            _report_test(lines, choice, tally, asker, out)
        if asker.stopped:
            out(asker.stopped)
            return 1
        return 1 if tally["unanswered"] else 0
    except KeyboardInterrupt:
        out(_STOPPED)
        return 1
    except _NoOneToAsk:
        out("Nothing was asked: there is no one to say yes. Use --yes.")
        return 1
    except (OSError, WeightsError) as e:
        out(str(e))
        return 1
    except cv2.error:
        out("OpenCV could not work on a picture; the answers so far are kept. "
            "Run it again to go on.")
        return 1
    finally:
        if lock:
            lock.close()


if __name__ == "__main__":
    raise SystemExit(main())
