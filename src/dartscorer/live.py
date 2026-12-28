"""The live hub: what the scorer's camera loop publishes for the stream overlay.

The scorer side (``frame``, ``board``, ``set_session``, ``set_round``,
``set_warnings``, ``round_ended``, ``close``) never raises and never blocks on a reader: on the
first internal failure one ``overlay: disabled (...)`` line is printed and every later
scorer-side call is a no-op.

The darts' pictures (``board``, see ``dartcut``) are made on a worker thread,
started by the first ``board`` call. A failure there prints one
``overlay: darts disabled (...)`` line and stops only that: the state and the
lights go on without the pictures and colours. The reader side (the web server's threads) waits
on the same condition for the next JPEG or the next state line. The one thing
it can tell the scorer is to drop the picture warnings (``dismiss_warnings``).

Geometry goes only through ``BoardMapping.to_image_many``; the calibration is
in cropped-frame pixels, so no crop offset is ever added.
"""

import importlib.metadata
import json
import math
import os
import threading
import time
from contextlib import contextmanager
from typing import NamedTuple

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import numpy as np

from dartscorer import config, dartcut
from dartscorer.board import as_mapping
from dartscorer.boardfx import RING_BOUNDS_MM, cell_polygon_mm, cells_for, tier_for
from dartscorer.record import is_segment
from dartscorer.stats import ring_of


def short_label(segment: str) -> str:
    if segment == "D_BULL":
        return "BULL"
    if segment == "S_BULL":
        return "25"
    if segment == "MISS":
        return "MISS"
    if segment[0] == "S":
        return segment[1:]
    return segment


def cell_key(ring: str, number: int | None) -> str:
    return ring if number is None else f"{ring}:{number}"


def _point(x, y):
    """[x, y] to one decimal, or None when it is not a place."""
    if x is None or y is None:
        return None
    try:
        x, y = float(x), float(y)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return [round(x, 1), round(y, 1)]


def _tip(d: dict):
    return _point(d.get("tip_x"), d.get("tip_y"))


def _seen(seen, dart_id):
    """(tail, hidden) of a dart, as the scorer's tracker has it."""
    said = (seen or {}).get(dart_id) or {}
    tail = said.get("tail")
    return (None if tail is None else _point(*tail)), bool(said.get("hidden"))


def round_state(darts: list[dict], seen: dict | None = None) -> dict:
    """The state of a round. ``seen`` is {dart id: {"tail": (x, y) | None,
    "hidden": bool}}; colours come later, from the cut-out."""
    out = []
    total = 0
    for d in darts:
        segment = d["segment"]
        if not is_segment(segment):
            continue
        bx, by = d.get("board_x_mm"), d.get("board_y_mm")
        xy = None if bx is None or by is None else (bx, by)
        score = int(d.get("score") or 0)
        total += score
        tip = _tip(d)
        # A dart with no place (typed, or added in History) has nothing to draw.
        tail, hidden = (None, False) if tip is None else _seen(seen, d["id"])
        out.append({
            "id": d["id"],
            "segment": segment,
            "label": short_label(segment),
            "score": score,
            "ring": ring_of(segment),
            "cells": [cell_key(r, n) for r, n in cells_for(segment, xy)],
            "tip": tip,
            "miss": segment == "MISS",
            "tail": tail,
            "colours": None,
            "hidden": hidden,
        })
    return {"darts": out, "total": total, "tier": tier_for(total)}


def _path(points) -> str | None:
    if not np.all(np.isfinite(points)):
        return None
    body = " L ".join(f"{x:.2f} {y:.2f}" for x, y in points)
    return f"M {body} Z"


def _cell_path(mapping, ring, number) -> str | None:
    canon = cell_polygon_mm(ring, number, config.OVERLAY_ARC_STEP_DEG) \
        + np.array(config.CANONICAL_CENTER, dtype=np.float64)
    pts = np.asarray(mapping.to_image_many(canon), dtype=np.float64).reshape(-1, 2)
    if ring == "outer_bull":  # outer circle then inner circle, for fill-rule evenodd
        half = len(pts) // 2
        parts = [_path(pts[:half]), _path(pts[half:])]
        return None if None in parts else " ".join(parts)
    return _path(pts)


def _edge_path(mapping) -> str | None:
    """The board's rim in picture pixels; may run past the picture, never clipped."""
    angles = np.deg2rad(np.arange(0.0, 360.0, config.OVERLAY_ARC_STEP_DEG))
    r = config.OVERLAY_BOARD_EDGE_MM
    canon = np.stack([r * np.cos(angles), r * np.sin(angles)], axis=1) \
        + np.array(config.CANONICAL_CENTER, dtype=np.float64)
    pts = np.asarray(mapping.to_image_many(canon), dtype=np.float64).reshape(-1, 2)
    return _path(pts)


def _flat(mapping, px_per_mm: float) -> dict | None:
    """The head-on view: the matrix (row-major 3x3) taking picture pixels to a
    square `size` pixels wide, centred on the bull, 20 straight up.

    Fitted to the whole mapping over the board's face, so it also takes up as
    much of the lens term as one homography can. Number wires are left out: this
    straightens a picture and must not lean towards uneven wires.
    """
    if hasattr(mapping, "without_wires"):
        mapping = mapping.without_wires()
    half = config.OVERLAY_BOARD_EDGE_MM + config.OVERLAY_EDGE_FEATHER_MM
    size = int(round(2 * half * px_per_mm))
    if size < 2:
        return None
    angles = np.deg2rad(np.arange(0.0, 360.0, 15.0))
    mm = [[0.0, 0.0]] + [[r * np.cos(a), r * np.sin(a)]
                         for r in np.linspace(0.0, half, 9)[1:] for a in angles]
    mm = np.array(mm, dtype=np.float64)
    img = np.asarray(mapping.to_image_many(mm + np.array(config.CANONICAL_CENTER, dtype=np.float64)),
                     dtype=np.float64).reshape(-1, 2)
    flat = (mm + half) * (size / (2 * half))
    if not np.all(np.isfinite(img)):
        return None
    m, _ = cv2.findHomography(img, flat, 0)
    if m is None or not np.all(np.isfinite(m)) or abs(m[2, 2]) < 1e-12:
        return None
    m = m / m[2, 2]
    return {"size": size, "matrix": [float(f"{v:.10g}") for v in m.ravel()]}


def build_geometry(mapping, width: int, height: int) -> dict:
    geo = {"width": width, "height": height, "centre": None, "px_per_mm": None, "cells": {},
           "edge": None, "feather": None, "flat": None}
    if mapping is None:
        return geo
    mapping = as_mapping(mapping)
    centre_c = np.array(config.CANONICAL_CENTER, dtype=np.float64)
    ref = np.array([centre_c, centre_c - [0.0, 100.0]])
    a, b = np.asarray(mapping.to_image_many(ref), dtype=np.float64).reshape(-1, 2)
    geo["centre"] = [round(float(a[0]), 2), round(float(a[1]), 2)]
    geo["px_per_mm"] = round(float(np.hypot(*(a - b))) / 100.0, 4)
    cells = {}
    for ring in RING_BOUNDS_MM:
        numbers = [None] if ring in ("bull", "outer_bull") else config.SECTOR_ORDER
        for number in numbers:
            path = _cell_path(mapping, ring, number)
            if path is not None:
                cells[cell_key(ring, number)] = path
    geo["cells"] = cells
    try:  # a failure here must not lose the cells
        geo["edge"] = _edge_path(mapping)
        if geo["edge"] is not None:
            geo["feather"] = round(config.OVERLAY_EDGE_FEATHER_MM * geo["px_per_mm"], 2)
    except Exception:  # noqa: BLE001
        geo["edge"] = geo["feather"] = None
    try:  # without it the page shows the picture as the camera sees it
        geo["flat"] = _flat(mapping, geo["px_per_mm"])
    except Exception:  # noqa: BLE001
        geo["flat"] = None
    return geo


def _lean(mapping):
    """lean(tip) for ``dartcut.cut``: the tail of a dart nothing is known of,
    so far from the tip on the board. Without a mapping, a pixel is a millimetre."""
    mapping = None if mapping is None else as_mapping(mapping)
    dx, dy = config.CUT_USUAL_LEAN_MM

    def lean(tip):
        if mapping is None:
            return tip[0] + dx, tip[1] + dy
        x, y = mapping.to_board(tip)
        x, y = mapping.to_image((x + dx, y + dy))
        return float(x), float(y)

    return lean


def _encode(extension, picture, params) -> bytes:
    ok, buf = cv2.imencode(extension, picture, params)
    if not ok:
        raise RuntimeError(f"{extension} encode failed")
    return buf.tobytes()


class _Held(NamedTuple):
    """What a standing dart looks like, held so that it neither turns nor
    changes colour when another lands."""

    tip: tuple
    tail: list                  # the scorer's last, else the first cut's
    colours: list
    from_picture: bool          # the tail these colours were read by was the cut's own


def _default_build() -> str:
    try:
        version = importlib.metadata.version("dartscorer")
    except Exception:  # noqa: BLE001 - not installed as a package
        version = "dev"
    return f"{version}+{int(time.time())}"


class LiveHub:
    def __init__(self, mapping=None, out=print, build: str | None = None):
        self._mapping = mapping
        self._out = out
        self._build = build if build is not None else _default_build()
        lock = threading.RLock()
        self._cond = threading.Condition(lock)     # readers
        self._wake = threading.Condition(lock)     # the darts' worker, and who waits for it
        # -- the darts' pictures; all under the lock --
        self._cuts = True           # off after the worker's first failure
        self._worker = None
        self._job = None            # (picture, its number, clear) the worker has in hand
        self._given = 0             # pictures board() was given
        self._cut_after = None      # a cut is due, on a picture with a higher number
        self._key = ()              # (id, tip, tail) of the darts to cut
        self._looks = {}            # dart id -> _Held
        self._base = round_state([])    # the round without the looks
        self._empty_jpeg = None
        self._darts_png = None
        self._picture_n = 0
        self._pictures = {"empty": None, "darts": None, "of": []}
        # -- the worker's own --
        self._empty = dartcut.EmptyBoard()
        self._shape = None
        self.enabled = True
        self.closed = False
        self.viewers = 0
        self._announced = False
        self._warned_outlines = False
        self._frame_seq = 0
        self._jpeg = None
        self._geometry = None
        self._session_id = None
        self._round = round_state([])
        self._ended = None
        self._last_total = None
        self._warnings = []
        self.on_dismiss = None      # the scorer sets the picture check's dismiss
        self._state_seq = 0
        self._state = b""
        self._fields = None
        with self._cond:
            self._publish()

    # -- scorer side: never raise ------------------------------------------

    def _fail(self, error):
        if not self._announced:
            self._announced = True
            try:
                self._out(f"overlay: disabled ({error})")
            except Exception:  # noqa: BLE001
                pass
        self.enabled = False
        try:  # a dead hub must not leave a frozen picture on stream: close and wake every waiter
            with self._cond:
                self.closed = True
                self._cond.notify_all()
                self._wake.notify_all()
        except Exception:  # noqa: BLE001
            pass

    def _darts_fail(self, error):
        """The darts' pictures stop for good; everything else goes on."""
        try:
            with self._cond:
                if not self._cuts:
                    return
                self._cuts = False
                self._job = self._cut_after = None
                self._looks = {}
                self._empty_jpeg = self._darts_png = None
                self._pictures = {"empty": None, "darts": None, "of": []}
                self._round = self._base
                self._publish()
                self._wake.notify_all()
            self._out(f"overlay: darts disabled ({' '.join(str(error).split())})")
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def _publish(self):
        """Bump the state sequence if anything changed. Caller holds the lock."""
        fields = {"build": self._build, "session_id": self._session_id, "round": self._round,
                  "ended": self._ended, "last_total": self._last_total,
                  "warnings": self._warnings, "pictures": self._pictures}
        if fields == self._fields:
            return
        self._fields = fields
        self._state_seq += 1
        self._state = json.dumps({"build": self._build, "seq": self._state_seq,
                                  **{k: v for k, v in fields.items() if k != "build"}},
                                 separators=(",", ":")).encode()
        self._cond.notify_all()

    def frame(self, frame) -> None:
        if not self.enabled:
            return
        try:
            h, w = frame.shape[:2]
            with self._cond:
                known = self._geometry is not None and (self._geometry["width"], self._geometry["height"]) == (w, h)
            if not known:
                try:
                    geo = build_geometry(self._mapping, w, h)
                except Exception as e:  # noqa: BLE001 - a picture without cells beats no picture
                    geo = build_geometry(None, w, h)
                    if not self._warned_outlines:
                        self._warned_outlines = True
                        self._out(f"overlay: no cell outlines ({e})")
                with self._cond:
                    self._geometry = geo
                self._out(f"overlay: picture {w}x{h}, OBS browser source size {2 * w}x{2 * h}")
            if self.viewers > 0:
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, config.OVERLAY_JPEG_QUALITY])
                if not ok:
                    raise RuntimeError("JPEG encode failed")
                with self._cond:
                    self._jpeg = buf.tobytes()
                    self._frame_seq += 1
                    self._cond.notify_all()
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def set_session(self, session_id) -> None:
        if not self.enabled:
            return
        try:
            with self._cond:
                if session_id != self._session_id:
                    # Forget the darts' looks and cut; the next set_round asks again.
                    self._looks = {}
                    self._key, self._cut_after = (), None
                    self._drop_cut()
                    self._round = self._base
                self._session_id = session_id
                self._publish()
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def board(self, frame, clear: bool) -> None:
        """One camera picture, after the models have looked at it. ``clear``:
        they report nothing and no dart is scored.

        It is handed to the worker only when the worker is idle, and dropped
        otherwise: the camera loop never waits."""
        if not self.enabled or not self._cuts or self.closed:
            return
        try:
            with self._cond:
                self._given += 1
                if self._job is not None:
                    return
                number = self._given
            copy = frame.copy()     # the camera loop uses its buffer again
            with self._cond:
                if not self._cuts or self.closed:
                    return
                self._job = (copy, number, bool(clear))
                if self._worker is None:
                    self._worker = threading.Thread(target=self._work, daemon=True,
                                                    name="overlay-darts")
                    self._worker.start()
                self._wake.notify_all()
        except Exception as e:  # noqa: BLE001
            self._darts_fail(e)

    def wait_worker(self, timeout: float) -> bool:
        """True once the worker has nothing in hand (for tests and previews)."""
        with self._cond:
            return self._wake.wait_for(lambda: self._job is None or self.closed, timeout)

    def set_round(self, darts, seen=None) -> None:
        """``darts`` from the record; ``seen`` what the tracker knows of them
        (see ``round_state``)."""
        if not self.enabled or darts is None:
            return
        try:
            darts = list(darts)
            with self._cond:
                try:
                    state = round_state(darts, seen)
                except Exception as e:  # noqa: BLE001 - what the tracker said is extra
                    state, unread = round_state(darts), e
                else:
                    unread = None
                self._new_round(state)
                if state["darts"]:
                    self._ended = None
                self._publish()
            if unread is not None:
                self._darts_fail(unread)
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def _new_round(self, state: dict) -> None:
        """Take `state` as the round. Caller holds the lock.

        The scorer's tails are taken, and a new cut asked for, only when the
        darts with a place, or their places, change. A tail that moves alone is
        most likely a hand over a flight, and a cut made then would keep the
        hand on the stream."""
        placed = [d for d in state["darts"] if d["tip"] is not None]
        pairs = tuple((d["id"], tuple(d["tip"])) for d in placed)
        if pairs != tuple((dart_id, tip) for dart_id, tip, _ in self._key):
            key = tuple((d["id"], tuple(d["tip"]), d["tail"] and tuple(d["tail"])) for d in placed)
            self._looks = {dart_id: self._looks[dart_id] for dart_id, tip, _ in key
                           if dart_id in self._looks and self._looks[dart_id].tip == tip}
            self._key = key
            self._cut_after = self._given if key else None
            if not key:
                self._drop_cut()
        else:
            tails = {dart_id: tail and list(tail) for dart_id, _, tail in self._key}
            state = {**state, "darts": [d if d["tip"] is None else {**d, "tail": tails[d["id"]]}
                                        for d in state["darts"]]}
        self._base = state
        self._round = self._with_looks(state)

    def _drop_cut(self) -> None:
        self._darts_png = None
        self._pictures = {**self._pictures, "darts": None, "of": []}

    def _with_looks(self, state: dict) -> dict:
        darts = []
        for d in state["darts"]:
            held = self._looks.get(d["id"])
            if held is not None:
                # A tail from the scorer is the newer one.
                d = {**d, "tail": d["tail"] or held.tail, "colours": held.colours}
            darts.append(d)
        return {**state, "darts": darts}

    def set_warnings(self, problems) -> None:
        """``problems`` is what ``PictureCheck.problems()`` returns."""
        if not self.enabled:
            return
        try:
            warnings = [{"text": str(p.text), "fix": str(p.fix)} for p in problems]
            with self._cond:
                self._warnings = warnings
                self._publish()
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def round_ended(self, flash: bool = True) -> None:
        if not self.enabled:
            return
        try:
            with self._cond:
                if not self._round["darts"]:
                    return
                total, tier = self._round["total"], self._round["tier"]
                self._ended = {"how": "pulled" if flash else "reset", "total": total,
                               "tier": tier, "darts": len(self._round["darts"])}
                if flash:
                    self._last_total = total
                self._new_round(round_state([]))
                self._publish()
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def close(self) -> None:
        try:
            with self._cond:
                self.closed = True
                self._cond.notify_all()
                self._wake.notify_all()
            if self._worker is not None:
                self._worker.join(1.0)
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    # -- the darts' worker ---------------------------------------------------

    def _work(self):
        try:
            while True:
                with self._cond:
                    self._wake.wait_for(lambda: self._job is not None or self.closed
                                        or not self._cuts)
                    if self.closed or not self._cuts:
                        return
                    frame, number, clear = self._job
                self._keep_empty(frame, clear)
                self._cut(frame, number)
                with self._cond:
                    self._job = None
                    self._wake.notify_all()
        except Exception as e:  # noqa: BLE001 - never escapes a thread
            self._darts_fail(e)

    def _keep_empty(self, frame, clear: bool) -> None:
        if frame.shape != self._shape:      # pictures of another size fit nothing
            self._shape = frame.shape
            with self._cond:
                self._empty_jpeg = self._darts_png = None
                self._looks = {}
                self._cut_after = self._given if self._key else None
                self._pictures = {"empty": None, "darts": None, "of": []}
                self._round = self._base
                self._publish()
        if not self._empty.frame(frame, clear):
            return
        jpeg = _encode(".jpg", self._empty.picture,
                       [cv2.IMWRITE_JPEG_QUALITY, config.OVERLAY_JPEG_QUALITY])
        with self._cond:
            if not self._cuts:
                return
            self._empty_jpeg = jpeg
            self._picture_n += 1
            self._pictures = {**self._pictures, "empty": self._picture_n}
            self._publish()

    def _hold(self, key: tuple, looks: dict) -> None:
        """Take from a cut's looks what is not held yet: the first look of a
        dart, and new colours when the scorer's tail replaces one from the
        picture. Caller holds the lock."""
        for dart_id, tip, given in key:
            held, look = self._looks.get(dart_id), looks[dart_id]
            if given is not None:
                colours = list(look.colours) if held is None or held.from_picture else held.colours
                self._looks[dart_id] = _Held(tip, list(given), colours, False)
            elif held is None:
                self._looks[dart_id] = _Held(tip, _point(*look.tail), list(look.colours), True)

    def _cut(self, frame, number: int) -> None:
        """Cut the round's darts out of `frame`, when that is due."""
        with self._cond:
            empty = self._empty.picture
            if empty is None or self._cut_after is None or number <= self._cut_after:
                return
            key = self._key
            hidden = {d["id"]: d["hidden"] for d in self._base["darts"]}
        darts = [dartcut.Seen(dart_id, tip, tail, hidden[dart_id]) for dart_id, tip, tail in key]
        picture, looks = dartcut.cut(frame, empty, darts, _lean(self._mapping))
        png = _encode(".png", picture, [cv2.IMWRITE_PNG_COMPRESSION, 1])
        with self._cond:
            if not self._cuts or key != self._key:    # the round has moved on
                return
            if number > self._cut_after:
                self._cut_after = None
            self._hold(key, looks)
            self._darts_png = png
            self._picture_n += 1
            self._pictures = {**self._pictures, "darts": self._picture_n,
                              "of": [d.id for d in darts]}
            self._round = self._with_looks(self._base)
            self._publish()

    # -- reader side --------------------------------------------------------

    def dismiss_warnings(self) -> bool:
        """Dismiss the picture warnings; False when nobody can be told. Never raises."""
        try:
            tell = self.on_dismiss
            if self.closed or tell is None:
                return False
            tell()              # outside our lock: the check takes its own
            with self._cond:
                self._warnings = []
                self._publish()
            return True
        except Exception:  # noqa: BLE001 - a web request must not disable the overlay
            return False

    @contextmanager
    def viewer(self):
        with self._cond:
            if self.viewers == 0:       # nothing was encoded without a viewer: what is held is old
                self._jpeg, self._frame_seq = None, 0
            self.viewers += 1
        try:
            yield
        finally:
            with self._cond:
                self.viewers -= 1

    def wait_frame(self, after: int, timeout: float) -> tuple[int, bytes | None]:
        with self._cond:
            self._cond.wait_for(lambda: self._frame_seq != after or self.closed, timeout)
            return self._frame_seq, self._jpeg

    def wait_state(self, after: int, timeout: float) -> tuple[int, bytes]:
        with self._cond:
            self._cond.wait_for(lambda: self._state_seq != after or self.closed, timeout)
            return self._state_seq, self._state

    def geometry(self) -> dict | None:
        with self._cond:
            return self._geometry

    def empty_jpeg(self) -> bytes | None:
        with self._cond:
            return self._empty_jpeg

    def darts_png(self) -> bytes | None:
        with self._cond:
            return self._darts_png
