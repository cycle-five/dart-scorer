"""The picture kept of each round: the one that best shows every dart of it.

A dart the model missed is added later, on the History page, often after the
darts have been pulled; the picture kept here is what that dart is saved with.
A dart's own picture is taken at once. After that a new picture takes its place
once the board has been still, when it looks different and the scored darts are
still found in it (so not a hand in front, and not a board being cleared).

Only small grey copies are kept: the scorer reuses its frame buffers. No method
raises; the first failure prints one line and stops it for the session.
"""

import time

import cv2
import numpy as np

from dartscorer import config


def _small(frame):
    """The frame as it is compared: grey and narrow, the same shape."""
    height, width = frame.shape[:2]
    size = (config.ROUND_PICTURE_WIDTH,
            max(1, round(height * config.ROUND_PICTURE_WIDTH / width)))
    return cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), size,
                      interpolation=cv2.INTER_AREA)


def _differs(a, b):
    """True when two (frame shape, small picture) pairs do not show the same."""
    if a[0] != b[0]:
        return True
    changed = np.count_nonzero(cv2.absdiff(a[1], b[1]) > config.ROUND_PICTURE_LEVEL)
    return changed >= config.ROUND_PICTURE_POINTS


class RoundPicture:
    """Decides which camera frames are saved as the round's picture."""

    def __init__(self, save, out=print, clock=time.monotonic):
        """save(frame) writes the round's picture and says whether it did."""
        self._save = save
        self._out = out
        self._clock = clock
        self._disabled = False
        self.round_ended()

    def round_ended(self):
        """Forget everything about the round."""
        self._started = False
        self._still = None        # the frame the board has not changed from
        self._still_since = 0.0
        self._kept = None         # the picture in the file
        self._kept_seen = 0       # scored darts found in it

    def dart_recorded(self, frame, seen: int):
        """A dart has just been recorded with this frame: keep it at once."""
        if self._disabled:
            return
        self._started = True
        try:
            self._keep(frame, (frame.shape, _small(frame)), seen)
        except Exception as e:  # noqa: BLE001 - scoring must go on
            self._disable(e)

    def frame(self, frame, seen: int, placed: int):
        """One camera frame, with `seen` of the `placed` scored darts found in it."""
        if self._disabled or not self._started:
            return
        try:
            picture = (frame.shape, _small(frame))
            now = self._clock()
            # Against where the stillness began, not the frame before: slow
            # movement would pass that one frame at a time.
            if self._still is None or _differs(self._still, picture):
                self._still, self._still_since = picture, now
            # A dart undetected in the frame that was kept must not lower the bar for good.
            if self._kept is not None and not _differs(self._kept, picture):
                self._kept_seen = max(self._kept_seen, seen)
            if (now - self._still_since >= config.ROUND_PICTURE_STILL_SECONDS
                    and seen >= 1 and seen >= min(self._kept_seen, placed)
                    and (self._kept is None or _differs(self._kept, picture))):
                self._keep(frame, picture, seen)
        except Exception as e:  # noqa: BLE001
            self._disable(e)

    def _keep(self, frame, picture, seen):
        if self._save(frame):
            self._kept, self._kept_seen = picture, seen

    def _disable(self, error):
        self._disabled = True
        self._out(f"round picture: disabled ({error})")
