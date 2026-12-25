"""The darts cut out of the camera's picture, against the empty board.

For the stream overlay: a kept picture of the empty board, and from it and the
current picture, one transparent picture of the darts, each dart's direction and
the two strongest colours of its flight. Everything is in pixels of the cropped
picture, nothing here draws a page or starts a thread.
"""

import colorsys
import math
import time
from collections.abc import Callable
from typing import NamedTuple

import cv2
import numpy as np

from dartscorer import config
from dartscorer.roundpicture import differs, small

TIP_TOUCH_PX = 8          # a changed patch this near the tip is the dart's
TAIL_LENGTH_PX = (40, 200)  # a found tail outside this is not one dart
TAIL_FAR_SHARE = 0.85     # the pixels this far out, of the farthest, give the tail
TAIL_GAP_PX = 12          # a break this wide (a thin shaft over black) is still one patch
OTHER_TIP_PX = 12         # another tip this near the line: the patch ran into that dart

HUE_APART_DEG = 36
HUE_WINDOW_DEG = 15       # pixels this near a peak make up its hue
MIN_SATURATION = 96       # 0..255: below this a pixel has no colour of its own
MIN_VALUE = 71            # 0..255: nor when it is this dark
MIN_COLOUR_SHARE = 0.06   # of the flight's pixels that must have colour
MIN_SECOND_SHARE = 0.25   # the second colour's strength, of the first's
NEON_LIGHTNESS = 0.62
NEON_WHITE = "#eef4ff"
NEON_GREY = "#8fa3c8"


class Seen(NamedTuple):
    """A dart of the round, in picture pixels."""

    id: int
    tip: tuple[float, float]
    tail: tuple[float, float] | None   # from the whole-dart model
    hidden: bool


class Look(NamedTuple):
    tail: tuple[float, float]
    colours: tuple[str, str]           # "#rrggbb", the flight's two strongest


class EmptyBoard:
    """Keeps the picture of the board with nothing in it."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self.picture = None
        self._shape = None
        self._start_over()

    def _start_over(self):
        self._still = None        # (shape, small picture) the stillness began with
        self._still_since = 0.0
        self._taken = False       # already replaced in this clear spell

    def frame(self, frame, clear: bool) -> bool:
        """One camera picture; True when `picture` has just been replaced.

        clear: no model reports anything and no dart is scored.
        """
        if frame.shape != self._shape:
            self._shape = frame.shape
            self.picture = None
            self._start_over()
        if not clear:
            self._start_over()
            return False
        if self._taken:
            return False
        now = self._clock()
        current = (frame.shape, small(frame))
        # Against where the stillness began: slow movement would pass a frame at a time.
        if self._still is None or differs(self._still, current):
            self._still, self._still_since = current, now
            return False
        if now - self._still_since < config.EMPTY_BOARD_STILL_SECONDS:
            return False
        self.picture = frame.copy()
        self._taken = True
        return True


def cut(frame, empty, darts: list[Seen], lean: Callable[[tuple], tuple]) -> tuple[np.ndarray, dict[int, Look]]:
    """The darts of `frame` on a transparent picture, and a Look for each.

    lean(tip) gives the tail of a dart that shows none.
    """
    if frame.shape != empty.shape:
        raise ValueError(f"pictures of different size: {frame.shape} and {empty.shape}")
    height, width = frame.shape[:2]
    out = np.zeros((height, width, 4), np.uint8)
    if not darts:
        return out, {}
    changed = _changed(frame, empty)
    tails = {d.id: d.tail if d.tail is not None else _tail(changed, d, darts, lean) for d in darts}
    flights = {d.id: _along(d.tip, tails[d.id], config.CUT_FLIGHT_AT) for d in darts}

    near = np.zeros((height, width), np.uint8)
    for d in darts:
        cv2.line(near, _pixel(d.tip), _pixel(tails[d.id]), 255, 2 * config.CUT_NEAR_SHAFT_PX)
        cv2.circle(near, _pixel(flights[d.id]), config.CUT_NEAR_FLIGHT_PX, 255, -1)
    alpha = cv2.GaussianBlur(changed & near, (3, 3), 0)
    shown = alpha > 0
    out[shown, :3] = frame[shown]
    out[:, :, 3] = alpha

    solid = (changed & near) > 0
    looks = {d.id: Look(tails[d.id], _colours(frame, solid, d.id, flights)) for d in darts}
    return out, looks


def _changed(frame, empty):
    """255 where the pictures differ, the light and exposure of the whole taken out."""
    difference = cv2.GaussianBlur(frame, (3, 3), 0).astype(np.int16)
    difference -= cv2.GaussianBlur(empty, (3, 3), 0)
    # Every second pixel is plenty for the median of the whole picture.
    shift = np.median(difference[::2, ::2].reshape(-1, 3), axis=0)
    difference -= np.rint(shift).astype(np.int16)
    mask = (np.abs(difference).max(axis=2) > config.CUT_LEVEL).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))


def _tail(changed, dart, darts, lean):
    """The far end of the changed patch at the tip, else the usual lean."""
    found = _far_end(changed, dart.tip)
    if found is not None:
        shortest, longest = TAIL_LENGTH_PX
        if (shortest <= math.dist(dart.tip, found) <= longest
                and not any(_from_line(other.tip, dart.tip, found) <= OTHER_TIP_PX
                            for other in darts if other.id != dart.id)):
            return found
    return lean(dart.tip)


def _far_end(changed, tip):
    """The far end of what changed at the tip, or None when nothing did."""
    bridged = cv2.dilate(changed, np.ones((TAIL_GAP_PX + 1,) * 2, np.uint8))
    count, labels = cv2.connectedComponents(bridged)
    labels[changed == 0] = 0      # joined through the bridge, measured without it
    x, y = _pixel(tip)
    r = TIP_TOUCH_PX
    top, left = max(0, y - r), max(0, x - r)
    window = labels[top:max(0, y + r + 1), left:max(0, x + r + 1)]
    rows, columns = np.nonzero(window)
    near = (columns + left - tip[0]) ** 2 + (rows + top - tip[1]) ** 2 <= r * r
    touching = np.unique(window[rows[near], columns[near]])
    if not len(touching):
        return None
    wanted = np.zeros(count, bool)
    wanted[touching] = True
    rows, columns = np.nonzero(wanted[labels])
    distance = np.hypot(columns - tip[0], rows - tip[1])
    # The middle of the far end, not its outermost pixel: that is a flight corner.
    far = distance >= distance.max() * TAIL_FAR_SHARE
    return float(columns[far].mean()), float(rows[far].mean())


def _colours(frame, solid, number, flights):
    """The two strongest hues round this dart's flight point, as neon colours."""
    centre = flights[number]
    radius = config.CUT_NEAR_FLIGHT_PX / 2
    rows, columns = np.nonzero(solid)
    own = np.hypot(columns - centre[0], rows - centre[1])
    mine = own <= radius
    for other, point in flights.items():
        if other != number:
            mine &= own <= np.hypot(columns - point[0], rows - point[1])
    if not mine.any():
        return NEON_WHITE, NEON_GREY
    pixels = frame[rows[mine], columns[mine]]
    hsv = cv2.cvtColor(pixels[None], cv2.COLOR_BGR2HSV)[0].astype(np.float64)
    coloured = (hsv[:, 1] >= MIN_SATURATION) & (hsv[:, 2] >= MIN_VALUE)
    if coloured.sum() < max(1, MIN_COLOUR_SHARE * len(pixels)):
        return NEON_WHITE, NEON_GREY
    hues = hsv[coloured, 0] * 2.0            # OpenCV halves the degrees
    weights = hsv[coloured, 1] * hsv[coloured, 2]
    first, strength = _strongest(hues, weights)
    rest = _apart(hues, first) >= HUE_APART_DEG
    if not rest.any():
        return _neon(first), NEON_WHITE
    second, weaker = _strongest(hues[rest], weights[rest])
    if weaker < MIN_SECOND_SHARE * strength:
        return _neon(first), NEON_WHITE
    return _neon(first), _neon(second)


def _strongest(hues, weights):
    """(the hue with the most weight round it, that weight)."""
    bins = np.bincount((hues // 2).astype(int), weights=weights, minlength=180)
    reach = HUE_WINDOW_DEG // 2
    totals = sum(np.roll(bins, shift) for shift in range(-reach, reach + 1))
    peak = int(np.argmax(totals)) * 2.0
    window = _apart(hues, peak) <= HUE_WINDOW_DEG
    angle = np.radians(hues[window])
    mean = math.atan2(float((np.sin(angle) * weights[window]).sum()),
                      float((np.cos(angle) * weights[window]).sum()))
    return math.degrees(mean) % 360, float(weights[window].sum())


def _apart(hues, hue):
    return np.abs((hues - hue + 180) % 360 - 180)


def _neon(hue):
    rgb = colorsys.hls_to_rgb(hue / 360, NEON_LIGHTNESS, 1.0)
    return "#" + "".join(f"{round(v * 255):02x}" for v in rgb)


def _along(start, end, share):
    return (start[0] + (end[0] - start[0]) * share, start[1] + (end[1] - start[1]) * share)


def _from_line(point, start, end):
    """Distance of a point from the line segment start..end."""
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = dx * dx + dy * dy
    share = 0.0 if not length else ((point[0] - start[0]) * dx + (point[1] - start[1]) * dy) / length
    return math.dist(point, _along(start, end, min(1.0, max(0.0, share))))


def _pixel(point):
    return int(round(point[0])), int(round(point[1]))
