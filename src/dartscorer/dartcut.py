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

TIP_TOUCH_PX = 8          # a changed patch this near the tip, or a given line, is the dart's
TAIL_SHORTEST_PX = 40     # a found tail nearer the tip than this is not a dart's
TAIL_FAR_SHARE = 0.85     # the pixels this far out, of the farthest, give the tail
WIRE_PX = 5               # changes thinner than this are not a dart, off a dart's line
SHAFT_LOOK_PX = 70        # what changed this near the tip shows the dart's line
SHAFT_AXIS_PX = 8         # its middle nearer the tip than this shows no direction
GAP_PX = 12               # a break this wide (a thin shaft over black) is still one patch
OTHER_TIP_PX = 12         # another tip this near the line: the patch ran into that dart
OTHER_TIP_FROM = 0.15     # but not one this little way along it, or behind the tip

LIGHT_STEP = 6            # every sixth pixel each way is plenty to find the light
CLIPPED = 4               # this near 0 or 255 a value is clipped
LIGHT_FEWEST = 100        # fewer unclipped points than this: use them all
LIGHT_SPREAD = 10         # shades closer together than this give no gain
LIGHT_CLOSE = 6           # a point this near the fit always counts towards it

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
    """Keeps the picture of the board with nothing in it.

    Replaced once in each clear spell. In the same spell it is replaced again
    only when more than a quarter of the picture has come to differ from the
    kept one and holds still (a lamp switched on while nobody throws). Less is
    left alone: a dart that no model sees must not become part of the board.
    """

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self.picture = None
        self._shape = None
        self._kept = None             # `picture` as it is compared
        self._start_over()

    def _start_over(self):
        self._still = None        # (shape, small picture) the stillness began with
        self._still_since = 0.0
        self._taken = False       # replaced in this clear spell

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
        now = self._clock()
        current = (frame.shape, small(frame))
        # Against where the stillness began: slow movement would pass a frame at a time.
        if self._still is None or differs(self._still, current):
            self._still, self._still_since = current, now
            return False
        if now - self._still_since < config.EMPTY_BOARD_STILL_SECONDS:
            return False
        if self._taken and not _broadly_differs(self._kept, current):
            return False
        self.picture = frame.copy()
        self._taken = True
        self._kept = current
        return True


def _broadly_differs(a, b):
    """True when much of two small pictures of one size has changed, as under a lamp."""
    changed = cv2.absdiff(a[1], b[1]) > config.ROUND_PICTURE_LEVEL
    return np.count_nonzero(changed) > config.EMPTY_BOARD_NEW_SHARE * changed.size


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
    difference = _difference(frame, empty)
    changed = _with_shafts(_changed(difference), difference, darts)
    patches = _patches(changed)
    tails = {d.id: _floats(d.tail if d.tail is not None else _tail(patches, d, darts, lean))
             for d in darts}
    flights = {d.id: _along(d.tip, tails[d.id], config.CUT_FLIGHT_AT) for d in darts}

    # The whole patch, not a shape round the direction: a guessed one cuts flights off.
    own = np.zeros((height, width), np.uint8)
    reach = np.empty_like(own)
    for d in darts:
        labels = _at_tip(patches, d.tip)
        if d.tail is not None:
            line = np.zeros_like(own)
            cv2.line(line, _pixel(d.tip), _pixel(d.tail), 255, 2 * TIP_TOUCH_PX + 1)
            labels = np.union1d(labels, patches[line > 0])
        reach[:] = 0
        cv2.circle(reach, _pixel(d.tip), config.CUT_REACH_PX, 255, -1)
        own |= reach & _pixels_of(patches, labels)
    alpha = cv2.GaussianBlur(own, (3, 3), 0)
    shown = alpha > 0
    out[shown, :3] = frame[shown]
    out[:, :, 3] = alpha

    solid = own > 0
    looks = {d.id: Look(tails[d.id], _colours(frame, solid, d.id, flights)) for d in darts}
    return out, looks


def _difference(frame, empty):
    """How far each pixel is from the empty board, the light of the whole taken out."""
    now = cv2.GaussianBlur(frame, (3, 3), 0)
    then = cv2.GaussianBlur(empty, (3, 3), 0)
    # What the empty board would look like in this light.
    steps = np.arange(256.0)
    table = np.stack([np.clip(np.rint(gain * steps + offset), 0, 255)
                      for gain, offset in _light(now, then)], axis=1).astype(np.uint8)
    return cv2.absdiff(now, cv2.LUT(then, table[:, None, :])).max(axis=2)


def _changed(difference):
    """255 where the pictures differ, without what is thin."""
    mask = (difference > config.CUT_LEVEL).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    # A pixel of camera movement leaves wires and ring edges as thin lines, and a
    # patch runs along them across the board: keep what is near something thicker.
    core = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (WIRE_PX,) * 2))
    return mask & cv2.dilate(core, np.ones((3, 3), np.uint8))


def _with_shafts(changed, difference, darts):
    """`changed` with each dart's thin shaft put back.

    A shaft is thin and can be nearly the board's own colour, but it runs from
    the tip along the dart's line: only there, and no farther than something
    thick lies on that line, are thin and fainter changes taken.
    """
    count, pieces = cv2.connectedComponents(changed)
    rows, columns = np.nonzero(changed)
    numbers = pieces[rows, columns]
    corridor = np.zeros_like(changed)
    half = config.CUT_SHAFT_HALF_PX
    for d in darts:
        x, y = columns - d.tip[0], rows - d.tip[1]
        wanted = np.zeros(count, bool)
        wanted[_at_tip(pieces, d.tip)] = True
        mine = wanted[numbers]                     # what changed at this tip
        for dx, dy in _lines(columns[mine], rows[mine], d):
            length = math.hypot(dx, dy)
            along = (x * dx + y * dy) / length
            on = (np.abs(y * dx - x * dy) / length <= half) & (along >= 0) & (along <= config.CUT_TAIL_REACH_PX)
            if on.any():
                end = along[on].max() / length
                cv2.line(corridor, _pixel(d.tip), _pixel((d.tip[0] + dx * end, d.tip[1] + dy * end)),
                         255, 2 * half + 1)
    faint = (difference > config.CUT_SHAFT_LEVEL).astype(np.uint8) * 255
    shafts = cv2.morphologyEx((faint | changed) & corridor, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    return changed | (shafts & corridor)


def _lines(columns, rows, dart):
    """The ways from a dart's tip its shaft may run, as (dx, dy).

    columns, rows: the changed pixels of what reaches the tip.

    Towards the middle of what changed at the tip, which does not depend on a
    tail being right, and towards a given tail, for a barrel that hardly shows.
    """
    ways = []
    near = np.hypot(columns - dart.tip[0], rows - dart.tip[1]) <= SHAFT_LOOK_PX
    if near.any():
        way = (float(columns[near].mean()) - dart.tip[0], float(rows[near].mean()) - dart.tip[1])
        if math.hypot(*way) > SHAFT_AXIS_PX:
            ways.append(way)
    if dart.tail is not None and dart.tail != dart.tip:
        ways.append((dart.tail[0] - dart.tip[0], dart.tail[1] - dart.tip[1]))
    return ways


def _light(now, then):
    """(gain, offset) for each channel, with now close to gain * then + offset.

    Fitted on a grid over the whole picture, leaving out what fits badly: darts
    and hands are a small part of it.
    """
    now = now[::LIGHT_STEP, ::LIGHT_STEP].reshape(-1, 3).astype(np.float64)
    then = then[::LIGHT_STEP, ::LIGHT_STEP].reshape(-1, 3).astype(np.float64)
    return [_fit(then[:, channel], now[:, channel]) for channel in range(3)]


def _fit(x, y):
    # A pixel clipped to black or white no longer says what the light did.
    unclipped = (x > CLIPPED) & (x < 255 - CLIPPED) & (y > CLIPPED) & (y < 255 - CLIPPED)
    if unclipped.sum() >= LIGHT_FEWEST:
        x, y = x[unclipped], y[unclipped]
    low, high = np.percentile(x, (25, 75))
    if high - low < LIGHT_SPREAD:
        return 1.0, float(np.median(y - x))     # one shade: no gain to be found
    # Brighter or darker keeps the order of the shades, so the percentiles pair up.
    bottom, top = np.percentile(y, (25, 75))
    gain = (top - bottom) / (high - low)
    # But a dart can move one across to another shade: then "only an offset" fits
    # better. Start from whichever leaves half the points closest.
    starts = [(g, float(np.median(y - g * x))) for g in (gain, 1.0)]
    gain, offset = min(starts, key=lambda s: float(np.median(np.abs(y - s[0] * x - s[1]))))
    for _ in range(2):
        off = np.abs(y - gain * x - offset)
        good = off <= max(LIGHT_CLOSE, 2 * float(np.median(off)))
        across = x[good] - x[good].mean()
        spread = float(across @ across)
        if not spread:
            break
        gain = float(across @ y[good]) / spread
        offset = float(y[good].mean() - gain * x[good].mean())
    return float(gain), offset


def _patches(changed):
    """The changed pixels numbered by patch, breaks of GAP_PX bridged; 0 elsewhere."""
    bridged = cv2.dilate(changed, np.ones((GAP_PX + 1,) * 2, np.uint8))
    _, labels = cv2.connectedComponents(bridged)
    labels[changed == 0] = 0      # joined through the bridge, measured without it
    return labels


def _at_tip(patches, tip):
    """The numbers of the patches with a changed pixel at the tip."""
    height, width = patches.shape
    x, y = _pixel(tip)
    r = TIP_TOUCH_PX
    top, left = max(0, y - r), max(0, x - r)
    window = patches[top:max(0, y + r + 1), left:max(0, x + r + 1)]
    rows, columns = np.nonzero(window)
    near = (columns + left - tip[0]) ** 2 + (rows + top - tip[1]) ** 2 <= r * r
    return np.unique(window[rows[near], columns[near]])


def _pixels_of(patches, labels):
    """255 on the pixels of these patches."""
    wanted = np.zeros(int(patches.max()) + 1, np.uint8)
    wanted[labels] = 255
    wanted[0] = 0
    return wanted[patches]


def _tail(patches, dart, darts, lean):
    """The far end of what changed at the tip, else the usual lean."""
    usual = lean(dart.tip)
    found = _far_end(patches, dart.tip, usual)
    if (found is not None and math.dist(dart.tip, found) >= TAIL_SHORTEST_PX
            and not any(_run_into(other.tip, dart.tip, found)
                        for other in darts if other.id != dart.id)):
        return found
    return usual


def _run_into(other, tip, tail):
    """True when another dart's tip is on the way from this tip to the found tail."""
    dx, dy = tail[0] - tip[0], tail[1] - tip[1]
    place = ((other[0] - tip[0]) * dx + (other[1] - tip[1]) * dy) / (dx * dx + dy * dy)
    # One beside or behind this tip is a neighbour, not something the patch ran into.
    return place > OTHER_TIP_FROM and _from_line(other, tip, tail) <= OTHER_TIP_PX


def _far_end(patches, tip, usual):
    """The far end of the patches at the tip, near the direction of `usual`."""
    rows, columns = np.nonzero(_pixels_of(patches, _at_tip(patches, tip)))
    dx, dy = columns - tip[0], rows - tip[1]
    distance = np.hypot(dx, dy)
    off = np.degrees(np.arctan2(dy, dx)) - math.degrees(math.atan2(usual[1] - tip[1], usual[0] - tip[0]))
    # A shadow or a neighbour's patch lies off the lean or farther than a dart is long.
    near = (distance <= config.CUT_TAIL_REACH_PX) & (np.abs((off + 180) % 360 - 180) <= config.CUT_TAIL_CONE_DEG)
    if not near.any():
        return None
    # The middle of the far end, not its outermost pixel: that is a flight corner.
    far = near & (distance >= distance[near].max() * TAIL_FAR_SHARE)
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


def _floats(point):
    return float(point[0]), float(point[1])


def _pixel(point):
    return int(round(point[0])), int(round(point[1]))
