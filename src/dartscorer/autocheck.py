"""Asking Claude about dart pictures: the crops, the questions and the money.

Every paid answer goes to `auto_answers.jsonl` as soon as it arrives, so a run
that stops half way goes on from there, and no question is started that could
take the spending past the limit. What is sent is pictures and the question:
no name, path or session. `anthropic` is imported only when a `ClaudeClient` is
made, so nothing else needs it.
"""

from __future__ import annotations

import base64
import json
import math
import os
import queue
import random
import threading
import time
from pathlib import Path
from typing import NamedTuple

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import numpy as np

from . import config
from . import playlabels
from .autolabels import ENLARGE

TIP_VERSION = 1  # of the tip question and its pictures; a change asks again
COUNT_VERSION = 1

TIP_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["what_is_there", "is_dart_tip", "tip_visible", "x", "y"],
    "properties": {
        "what_is_there": {
            "type": "string",
            "description": "One short sentence: what is inside the cyan ring in image 1, "
                           "and which dart it belongs to"},
        "is_dart_tip": {"type": "boolean"},
        "tip_visible": {"type": "boolean"},
        "x": {"type": "integer"},
        "y": {"type": "integer"},
    },
}

# measured: do not reword
TIP_PROMPT = """\
Both images show the same spot on a steel-tip dartboard, seen by a fixed camera.
Image 1 is the surroundings (570x570). A cyan ring marks a spot where a detector believes a dart's tip enters the board.
Image 2 (560x560) is the area around that spot enlarged; the spot is somewhere near its middle, not exactly at it.

How a dart looks from this camera: the steel tip enters the board at the UPPER LEFT end of the dart. From there the dart runs down and to the right: a short steel point, the metal barrel (thick, often ringed), a thin shaft, and at the lower right end the flight (wide, flat, brightly coloured or patterned wings). In image 1 a whole dart is about 340 pixels long.

The detector makes one typical mistake: it marks the edge or corner of a FLIGHT, or a point along the shaft or barrel, as if it were a tip. Such a spot has the rest of its dart up and to the left of it, and no barrel starts there.

Decide:
- is_dart_tip: true only if a dart really begins at the ring, with its own barrel running down and to the right from there. A dart may begin under or beside another dart's flight, so look for a separate barrel leaving the spot. False if the ring is on a flight, shaft or barrel of a dart whose tip is elsewhere, on a hand, or on bare board.
- tip_visible: false if the exact entry point is covered by another dart.
- x, y: the pixel in IMAGE 2 where the steel point enters the board (a little up and left of the thick barrel's end). If it is not a dart tip, give 0, 0."""

COUNT_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "required": ["darts", "every_dart_marked", "every_ring_has_a_dart", "unmarked_x", "unmarked_y"],
    "properties": {
        "darts": {
            "type": "string",
            "description": "List every dart you can see, one short phrase each: flight colour, "
                           "where, and its ring number or UNMARKED"},
        "every_dart_marked": {"type": "boolean"},
        "every_ring_has_a_dart": {"type": "boolean"},
        "unmarked_x": {"type": "integer"},
        "unmarked_y": {"type": "integer"},
    },
}

COUNT_PROMPT = """\
A steel-tip dartboard seen by a fixed camera, holding zero to four darts. Numbered cyan rings mark the dart tips found so far (there may be none).
Each dart enters the board at its UPPER LEFT end (the tip) and runs down and to the right: metal barrel, thin shaft, then a flight (wide coloured or patterned wings) at the lower right end. A whole dart is about 230 pixels long here. Darts may overlap: one dart's tip can be hidden under another's flight, and then its ring lies on that flight.
Find every dart by looking for its flight and barrel, then follow it up and left to its tip and see whether a ring is there. Every dart has one flight; count the flights.
every_dart_marked is true only if each dart in the board has its own ring at its tip. If a dart has none, give the pixel of its tip (or best guess) in unmarked_x and unmarked_y; otherwise 0, 0.
every_ring_has_a_dart is true only if a dart of its own leads down and to the right from every ring. A ring on another dart's flight is right when a separate barrel or shaft comes out from under that flight in line with the ring. It is false for a ring on bare board, or for a second ring on one dart.
If a hand is in the picture or you are not sure, answer false to both."""

_MAX_TOKENS = {config.AUTO_FIRST_MODEL: 6000, config.AUTO_SECOND_MODEL: 8000}
_WORST_TOKENS_IN = 4000  # more than any question's pictures and words
_SAME_QUESTION_PX = 1.5  # a stored answer this close is about the same spot
_FAILURES_IN_A_ROW = 5

_AROUND_HALF, _AROUND_SCALE, _AROUND_RING = 95, 3, 26
_CLOSE_HALF, _CLOSE_SHIFT = 35, 8
_COUNT_SCALE, _COUNT_RING = 2, 11
_CYAN = (255, 255, 0)
_JPEG_QUALITY = 92


# -- the pictures -------------------------------------------------------------

def _crop(picture: np.ndarray, cx: int, cy: int, half: int) -> np.ndarray:
    """`half` px each way around (cx, cy), black where that is outside the picture."""
    out = np.zeros((2 * half, 2 * half, 3), np.uint8)
    left, top = cx - half, cy - half
    height, width = picture.shape[:2]
    x0, y0 = max(left, 0), max(top, 0)
    x1, y1 = min(cx + half, width), min(cy + half, height)
    if x0 < x1 and y0 < y1:
        out[y0 - top:y1 - top, x0 - left:x1 - left] = picture[y0:y1, x0:x1]
    return out


def _scaled(picture: np.ndarray, scale: int) -> np.ndarray:
    return cv2.resize(picture, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)


def _jpeg(picture: np.ndarray) -> bytes:
    ok, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, _JPEG_QUALITY])
    if not ok:
        raise ValueError("a picture could not be encoded")
    return data.tobytes()


def tip_images(picture: np.ndarray, x: float, y: float, seed) -> tuple[bytes, bytes, tuple[int, int]]:
    """The two JPEGs of a tip question, and the enlargement's origin.

    The first is the surroundings with a ring on the spot. The second is the
    spot enlarged, shifted by `seed` so that "the middle" is not an answer;
    the origin is the picture pixel at its top left.
    """
    cx, cy = round(x), round(y)
    around = _scaled(_crop(picture, cx, cy, _AROUND_HALF), _AROUND_SCALE)
    middle = _AROUND_HALF * _AROUND_SCALE
    cv2.circle(around, (middle, middle), _AROUND_RING, _CYAN, 2, cv2.LINE_AA)
    shift = random.Random(seed)
    cx += shift.randint(-_CLOSE_SHIFT, _CLOSE_SHIFT)
    cy += shift.randint(-_CLOSE_SHIFT, _CLOSE_SHIFT)
    close = _scaled(_crop(picture, cx, cy, _CLOSE_HALF), ENLARGE)
    return _jpeg(around), _jpeg(close), (cx - _CLOSE_HALF, cy - _CLOSE_HALF)


def count_image(picture: np.ndarray, tips) -> bytes:
    """The whole picture at twice the size, with a numbered ring on every tip."""
    out = _scaled(picture, _COUNT_SCALE)
    for number, (x, y) in enumerate(tips, 1):
        cx, cy = (round((v + 0.5) * _COUNT_SCALE - 0.5) for v in (x, y))
        cv2.circle(out, (cx, cy), _COUNT_RING, _CYAN, 2, cv2.LINE_AA)
        cv2.putText(out, str(number), (cx + _COUNT_RING + 2, cy - _COUNT_RING),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, _CYAN, 2, cv2.LINE_AA)
    return _jpeg(out)


def is_covered(earlier: np.ndarray, later: np.ndarray, x: float, y: float) -> bool:
    """Whether the picture around (x, y) has changed between the two."""
    if earlier.shape != later.shape:
        return True
    half = config.AUTO_COVERED_HALF_PX
    cx, cy = round(x), round(y)
    area = (slice(max(cy - half, 0), max(cy + half + 1, 0)),
            slice(max(cx - half, 0), max(cx + half + 1, 0)))
    a, b = earlier[area], later[area]
    return a.size == 0 or float(cv2.absdiff(a, b).mean()) > config.AUTO_COVERED_DIFF


# -- the client ---------------------------------------------------------------

class Reply(NamedTuple):
    text: str | None  # None unless the model finished
    stop: str
    tokens_in: int
    tokens_out: int


class AskError(Exception):
    """A question that got no reply; the message is for the owner."""

    def __init__(self, message: str, fatal: bool = False) -> None:
        super().__init__(message)
        self.fatal = fatal  # no later question can succeed either


_SIGN_IN = "Not signed in to Claude: run `ant auth login`, then try again."
_NO_CREDIT = "The Claude account has no credit left: add some in the Claude Console, then try again."


class ClaudeClient:
    def __init__(self) -> None:
        try:
            import anthropic
        except ImportError as e:
            raise AskError("The `anthropic` library is not installed.", fatal=True) from e
        self._lib = anthropic
        try:
            self._client = anthropic.Anthropic(max_retries=6)
        except Exception as e:
            raise AskError(_SIGN_IN, fatal=True) from e

    def ask(self, model: str, max_tokens: int, schema: dict, content: list) -> Reply:
        try:
            message = self._client.messages.create(
                model=model, max_tokens=max_tokens,
                output_config={"effort": "medium",
                               "format": {"type": "json_schema", "schema": schema}},
                messages=[{"role": "user", "content": content}])
        except Exception as e:
            raise self._explain(e, model) from e
        text = None
        if message.stop_reason == "end_turn":
            text = next((b.text for b in message.content if b.type == "text"), None)
        return Reply(text, message.stop_reason,
                     message.usage.input_tokens, message.usage.output_tokens)

    def _explain(self, e: Exception, model: str) -> AskError:
        lib = self._lib
        said = " ".join(str(e).split())[:200]
        passing = AskError(f"Claude did not answer: {said}")
        # before the rest: a failed connection for a token is also a sign-in error
        if isinstance(e, lib.APIConnectionError):
            return AskError("Could not reach Claude: check the network.")
        if isinstance(e, lib.APIStatusError):
            if "credit balance is too low" in str(e) or e.status_code == 402:
                return AskError(_NO_CREDIT, fatal=True)
            if e.status_code == 401:
                return AskError(_SIGN_IN, fatal=True)
            if e.status_code == 403:
                return AskError(f"This sign-in is not allowed to use {model}.", fatal=True)
            if e.status_code == 404:
                return AskError(f"Claude has no model called {model}.", fatal=True)
            return passing
        # a library too old to know a profile has no CredentialsError
        if isinstance(e, getattr(lib, "CredentialsError", ())):
            return AskError(_SIGN_IN, fatal=True)
        if isinstance(e, TypeError) and "authentication method" in str(e):
            return AskError(_SIGN_IN, fatal=True)
        # a refused token renewal, which the library does not export by name
        if isinstance(e, lib.AnthropicError) and hasattr(e, "status_code"):
            status = e.status_code
            if status is None or (status < 500 and status != 429):
                return AskError(_SIGN_IN, fatal=True)
        return passing


# -- the answers --------------------------------------------------------------

_TYPES = {"string": str, "boolean": bool, "integer": int}


def _fits(answer, schema: dict) -> bool:
    """Whether `answer` has every field of `schema`, each of its type."""
    return (isinstance(answer, dict)
            and all(type(answer.get(k)) is _TYPES[v["type"]]
                    for k, v in schema["properties"].items()))


def _is_num(v) -> bool:
    return type(v) in (int, float) and math.isfinite(v)


def _points(v) -> bool:
    return isinstance(v, (list, tuple)) and all(
        isinstance(p, (list, tuple)) and len(p) == 2 and all(map(_is_num, p)) for p in v)


def _entry_ok(e) -> bool:
    """Whether a stored line is an answer that can be looked up and used."""
    if not (isinstance(e, dict) and isinstance(e.get("frame"), str)
            and isinstance(e.get("model"), str) and type(e.get("version")) is int):
        return False
    if e.get("q") == "tip":
        return (_is_num(e.get("x")) and _is_num(e.get("y")) and _points([e.get("origin")])
                and _fits(e.get("answer"), TIP_SCHEMA))
    return e.get("q") == "count" and _points(e.get("tips")) and _fits(e.get("answer"), COUNT_SCHEMA)


def _apart(tips, others) -> float | None:
    """The summed distance of two tip lists matched one to one; None if they are not alike."""
    if len(tips) != len(others):
        return None
    left = list(others)
    total = 0.0
    for tip in tips:
        best = min(left, key=lambda o: math.dist(tip, o))
        distance = math.dist(tip, best)
        if distance > _SAME_QUESTION_PX:
            return None
        total += distance
        left.remove(best)
    return total


class Answers:
    """`auto_answers.jsonl`: read once, appended to as answers arrive.

    A file that is there and cannot be read raises `OSError`, so that nothing in
    it is paid for again.
    """

    def __init__(self, path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self._found: dict[tuple[str, str, str], list[dict]] = {}  # (q, model, frame)
        try:
            data = self.path.read_bytes()
        except FileNotFoundError:
            return
        for raw in data.decode("utf-8", errors="replace").split("\n"):
            try:
                entry = json.loads(raw)
            except ValueError:
                continue
            self._index(entry)

    def _index(self, entry) -> None:
        if _entry_ok(entry):
            key = (entry["q"], entry["model"], entry["frame"])
            self._found.setdefault(key, []).append(entry)

    def check_writable(self) -> None:
        """Raise `OSError` now if an answer could not be stored; creates the file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "ab"):
            pass

    def add(self, entry: dict) -> None:
        with self._lock:
            playlabels.append_labels(self.path, [entry])
            self._index(entry)

    def _nearest(self, key, version: int, apart) -> dict | None:
        with self._lock:
            near = [(d, -i, e) for i, e in enumerate(self._found.get(key, []))
                    if e["version"] == version and (d := apart(e)) is not None]
        return min(near, key=lambda n: n[:2])[2] if near else None

    def tip(self, frame: str, x: float, y: float, model: str) -> dict | None:
        def apart(e):
            distance = math.dist((x, y), (e["x"], e["y"]))
            return distance if distance <= _SAME_QUESTION_PX else None

        return self._nearest(("tip", model, frame), TIP_VERSION, apart)

    def count(self, frame: str, tips, model: str) -> dict | None:
        return self._nearest(("count", model, frame), COUNT_VERSION,
                             lambda e: _apart(tips, e["tips"]))


# -- asking -------------------------------------------------------------------

class TipJob(NamedTuple):
    frame: str  # the record's name for the picture; never sent
    path: Path
    x: float
    y: float


class CountJob(NamedTuple):
    frame: str
    path: Path
    tips: tuple[tuple[float, float], ...]


def _once(jobs: list, same) -> list:
    """`jobs` without those that ask what an earlier one asks: its answer serves both."""
    kept: dict[str, list] = {}  # by picture
    out = []
    for job in jobs:
        earlier = kept.setdefault(job.frame, [])
        if not any(same(job, k) for k in earlier):
            earlier.append(job)
            out.append(job)
    return out


def _image(data: bytes) -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(data).decode("ascii")}}


def _text(text: str) -> dict:
    return {"type": "text", "text": text}


def _tip_question(job: TipJob, picture) -> tuple[list, dict]:
    """What to send, and what to store beside the answer."""
    around, close, origin = tip_images(picture, job.x, job.y,
                                       f"{job.frame}:{round(job.x)}:{round(job.y)}")
    content = [_text("Image 1:"), _image(around), _text("Image 2:"), _image(close),
               _text(TIP_PROMPT)]
    return content, {"x": float(job.x), "y": float(job.y), "origin": list(origin)}


def _count_question(job: CountJob, picture) -> tuple[list, dict]:
    content = [_image(count_image(picture, job.tips)), _text(COUNT_PROMPT)]
    return content, {"tips": [[float(x), float(y)] for x, y in job.tips]}


def _price(model: str, tokens_in: int, tokens_out: int) -> float:
    per_in, per_out = config.AUTO_PRICES[model]
    return (tokens_in * per_in + tokens_out * per_out) / 1e6


def _read(reply: Reply, schema: dict) -> dict | None:
    if reply.stop != "end_turn" or reply.text is None:
        return None
    try:
        answer = json.loads(reply.text)
    except ValueError:
        return None
    return answer if _fits(answer, schema) else None


class Asker:
    """Asks what has no stored answer, several at once, within `limit` dollars.

    Once `stopped` says why, nothing more is asked.
    """

    def __init__(self, client, answers: Answers, limit: float) -> None:
        self.client = client
        self.answers = answers
        self.limit = limit
        self.spent = 0.0
        self.stopped: str | None = None
        self.unreadable = 0  # jobs whose picture could not be loaded
        self.last_error: str | None = None  # why the latest failed question did
        self._lock = threading.Lock()
        self._reserved = 0.0  # the worst case of the questions in flight
        self._failures = 0  # in a row
        self._crash: BaseException | None = None

    def tips(self, jobs, model: str) -> None:
        todo = _once([j for j in jobs if self.answers.tip(j.frame, j.x, j.y, model) is None],
                     lambda a, b: math.dist((a.x, a.y), (b.x, b.y)) <= _SAME_QUESTION_PX)
        self._run(todo, "tip", TIP_VERSION, model, TIP_SCHEMA, _tip_question)

    def counts(self, jobs) -> None:
        model = config.AUTO_FIRST_MODEL
        todo = _once([j for j in jobs if self.answers.count(j.frame, j.tips, model) is None],
                     lambda a, b: _apart(a.tips, b.tips) is not None)
        self._run(todo, "count", COUNT_VERSION, model, COUNT_SCHEMA, _count_question)

    def _run(self, jobs, q: str, version: int, model: str, schema: dict, question) -> None:
        if jobs:
            self.answers.check_writable()  # before paying for what could not be kept
        worst = _price(model, _WORST_TOKENS_IN, _MAX_TOKENS[model])
        done: queue.Queue = queue.Queue()
        running: set[threading.Thread] = set()
        started: list[threading.Thread] = []
        waiting = list(reversed(jobs))
        try:
            while True:
                while waiting and len(running) < config.AUTO_PARALLEL and self._reserve(worst):
                    # daemon: a second Ctrl+C may leave it behind
                    thread = threading.Thread(
                        target=self._work, daemon=True,
                        args=(waiting.pop(), q, version, model, schema, question, worst, done))
                    started.append(thread)
                    running.add(thread)
                    thread.start()
                if not running:
                    break
                running.discard(done.get())
        except KeyboardInterrupt:
            # what is in flight is paid for: let it arrive and be stored
            for thread in started:
                if thread.is_alive():
                    thread.join()
            raise
        if self._crash is not None:
            crash, self._crash = self._crash, None
            raise crash
        if waiting and self.stopped is None:
            self.stopped = f"The spending limit of ${self.limit:.2f} was reached."

    def _reserve(self, worst: float) -> bool:
        with self._lock:
            # "not <=", so that a limit that is no number allows nothing
            if self.stopped is not None or not self.spent + self._reserved + worst <= self.limit:
                return False
            self._reserved += worst
            return True

    def _work(self, job, q, version, model, schema, question, worst, done) -> None:
        try:
            self._ask(job, q, version, model, schema, question)
        except BaseException as e:  # an answer that cannot be stored must end the run
            with self._lock:
                self._crash = e
                self.stopped = self.stopped or f"The run failed: {e}"
        finally:
            with self._lock:
                self._reserved -= worst
            done.put(threading.current_thread())

    def _ask(self, job, q, version, model, schema, question) -> None:
        picture = cv2.imread(str(job.path), cv2.IMREAD_COLOR)
        if picture is None:
            with self._lock:
                self.unreadable += 1
            return
        content, asked = question(job, picture)
        try:
            reply = self.client.ask(model, _MAX_TOKENS[model], schema, content)
        except AskError as e:
            self._failed(e)
            return
        usd = _price(model, reply.tokens_in, reply.tokens_out)
        with self._lock:
            self.spent += usd
            self._failures = 0
        self.answers.add({"q": q, "version": version, "model": model, "frame": job.frame,
                          **asked, "answer": _read(reply, schema), "stop": reply.stop,
                          "tokens_in": reply.tokens_in, "tokens_out": reply.tokens_out,
                          "usd": usd, "timestamp": time.time()})

    def _failed(self, e: AskError) -> None:
        with self._lock:
            self._failures += 1
            self.last_error = str(e)
            if self.stopped is not None:
                return
            if e.fatal:
                self.stopped = str(e)
            elif self._failures >= _FAILURES_IN_A_ROW:
                self.stopped = f"Five questions in a row failed, the last with: {e}"


def estimate(n_spots: int, n_pictures: int) -> float:
    """What asking about this much should cost, in dollars."""
    usd = config.AUTO_TYPICAL_USD
    return (n_spots * (usd["first"] + config.AUTO_SECOND_SHARE * usd["second"])
            + n_pictures * usd["count"])
