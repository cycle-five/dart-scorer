"""The live hub: what the scorer's camera loop publishes for the stream overlay.

The scorer side (``frame``, ``set_session``, ``set_round``, ``set_warnings``,
``round_ended``, ``close``) never raises and never blocks on a reader: on the first internal
failure one ``overlay: disabled (...)`` line is printed and every later
scorer-side call is a no-op. The reader side (the web server's threads) waits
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

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import numpy as np

from dartscorer import config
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


def _tip(d: dict):
    x, y = d.get("tip_x"), d.get("tip_y")
    if x is None or y is None:
        return None
    try:
        x, y = float(x), float(y)
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return [round(x, 1), round(y, 1)]


def round_state(darts: list[dict]) -> dict:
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
        out.append({
            "id": d["id"],
            "segment": segment,
            "label": short_label(segment),
            "score": score,
            "ring": ring_of(segment),
            "cells": [cell_key(r, n) for r, n in cells_for(segment, xy)],
            "tip": _tip(d),
            "miss": segment == "MISS",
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
    much of the lens term as one homography can.
    """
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
        self._cond = threading.Condition()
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
        except Exception:  # noqa: BLE001
            pass

    def _publish(self):
        """Bump the state sequence if anything changed. Caller holds the lock."""
        fields = {"build": self._build, "session_id": self._session_id, "round": self._round,
                  "ended": self._ended, "last_total": self._last_total,
                  "warnings": self._warnings}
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
                self._session_id = session_id
                self._publish()
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def set_round(self, darts) -> None:
        if not self.enabled or darts is None:
            return
        try:
            state = round_state(darts)
            with self._cond:
                self._round = state
                if state["darts"]:
                    self._ended = None
                self._publish()
        except Exception as e:  # noqa: BLE001
            self._fail(e)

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
                self._round = round_state([])
                self._publish()
        except Exception as e:  # noqa: BLE001
            self._fail(e)

    def close(self) -> None:
        try:
            with self._cond:
                self.closed = True
                self._cond.notify_all()
        except Exception as e:  # noqa: BLE001
            self._fail(e)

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
