"""
picturecheck.py — Decide when the scorer warns that the picture no longer
matches the calibration, and draw the warning.

The measuring and comparing is `conditions`; this object is the memory around
it: how often to measure, how many bad measurements in a row make a warning
show, and which warnings the player has dismissed. Like `BoardFX` it never
raises: on its first internal failure it prints one
`picture check: disabled (...)` line and becomes a no-op.
"""

import threading
import time

import cv2

from dartscorer import conditions, config

AMBER = (0, 170, 255)  # BGR
BLACK = (0, 0, 0)
BOTTOM_CLEAR_PX = 22   # the scorer's state line lives here
MAX_PROBLEMS = 3
MAX_SCALE = 0.5
MARGIN_PX = 6
IMMEDIATE = ("crop", "size")  # these show on the first measurement that reports them
FONT = cv2.FONT_HERSHEY_SIMPLEX


class PictureCheck:
    def __init__(self, mapping, baseline, crop_roi, crop_rotation,
                 clock=time.monotonic, out=print, measure=conditions.measure,
                 background=False):
        self._clock = clock
        self._out = out
        self._measure = measure
        self._mapping = mapping
        self._baseline = baseline
        self._crop_roi = crop_roi
        self._crop_rotation = crop_rotation
        self._background = background
        self._lock = threading.Lock()   # guards everything the worker and the caller share
        self._busy = False              # a background measurement is in flight
        self._announced = False
        self._next_at = None
        self._bad = {k: 0 for k in conditions.KINDS}    # consecutive measurements reporting it
        self._clean = {k: 0 for k in conditions.KINDS}  # consecutive measurements without it
        self._showing = {}      # kind -> Problem, newest text
        self._dismissed = set()
        self.enabled = mapping is not None and baseline is not None

    def _disable(self, error):
        """Never call with the lock held."""
        with self._lock:
            say = self.enabled and not self._announced
            self._announced = True
            self.enabled = False
        if say:
            try:
                self._out(f"picture check: disabled ({error})")
            except Exception:  # noqa: BLE001 - a broken out must not escape either
                pass

    def frame(self, image_bgr):
        if not self.enabled:
            return None
        try:
            now = self._clock()
            if self._next_at is not None and now < self._next_at:
                return None
            if not self._background:
                self._next_at = now + config.PICTURE_CHECK_SECONDS
                self._work(image_bgr)
                return None
            with self._lock:
                if self._busy:
                    return None
                self._busy = True
            self._next_at = now + config.PICTURE_CHECK_SECONDS
            try:
                threading.Thread(target=self._work, args=(image_bgr.copy(),),
                                 daemon=True, name="picture-check").start()
            except BaseException:
                with self._lock:
                    self._busy = False
                raise
        except Exception as e:  # noqa: BLE001 - must never raise into the caller
            self._disable(e)
        return None

    def _work(self, image_bgr):
        """Measure, compare and apply the result. Runs on the caller or a worker."""
        try:
            measured = self._measure(image_bgr, self._mapping)
            found = {p.kind: p for p in conditions.compare(
                measured, self._baseline, self._crop_roi, self._crop_rotation,
                (image_bgr.shape[1], image_bgr.shape[0]))}
            strikes = config.PICTURE_CHECK_STRIKES
            with self._lock:
                for kind in conditions.KINDS:
                    problem = found.get(kind)
                    if problem is not None:
                        self._bad[kind] += 1
                        self._clean[kind] = 0
                        if kind in self._showing:
                            self._showing[kind] = problem
                        elif self._bad[kind] >= (1 if kind in IMMEDIATE else strikes):
                            self._showing[kind] = problem
                            if kind not in self._dismissed:
                                self._out(f"picture: {problem.text} {problem.fix}")
                    else:
                        self._clean[kind] += 1
                        self._bad[kind] = 0
                        if kind in self._showing and self._clean[kind] >= strikes:
                            del self._showing[kind]
        except Exception as e:  # noqa: BLE001 - never escapes, least of all from a thread
            self._disable(e)
        finally:
            with self._lock:
                self._busy = False

    def problems(self):
        if not self.enabled:
            return []
        try:
            with self._lock:
                return [self._showing[k] for k in conditions.KINDS
                        if k in self._showing and k not in self._dismissed][:MAX_PROBLEMS]
        except Exception as e:  # noqa: BLE001
            self._disable(e)
            return []

    def dismiss(self):
        if not self.enabled:
            return None
        try:
            with self._lock:
                self._dismissed.update(self._showing)
        except Exception as e:  # noqa: BLE001
            self._disable(e)
        return None

    def close(self):
        """Nothing to stop: workers are short-lived daemon threads."""
        return None

    def draw(self, display):
        if not self.enabled:
            return None
        try:
            height, width = display.shape[:2]
            problems = self.problems()
            if not problems:
                return None
            lines = []
            for p in problems:
                lines.append(f"! {p.text}")
                lines.append(f"  {p.fix}")
            lines.append("w = dismiss")
            avail = width - 2 * MARGIN_PX
            widest = max(cv2.getTextSize(s, FONT, 1.0, 1)[0][0] for s in lines)
            scale = max(0.1, min(MAX_SCALE, avail / widest))
            (_, th), base = cv2.getTextSize("Ag", FONT, scale, 1)
            step = th + base + 4
            band_h = step * len(lines) + 6
            bottom = height - BOTTOM_CLEAR_PX
            top = bottom - band_h
            if top < 0:
                return None  # no room for the band: leave the picture alone
            display[top:bottom, :] = AMBER
            y = top + 3 + th
            for s in lines:
                cv2.putText(display, s, (MARGIN_PX, y), FONT, scale, BLACK, 1, cv2.LINE_AA)
                y += step
        except Exception as e:  # noqa: BLE001
            self._disable(e)
        return None
