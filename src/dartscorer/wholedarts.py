"""
wholedarts.py — one list of darts from the tip model and the whole-dart model.

The whole-dart model finds each dart as a box with two keypoints, the tip and
the tail. It decides which darts are there; the tip model, when it sees the
tip, decides where the point is. Pure functions on points and boxes: nothing
here loads or runs a model.
"""

import math
from typing import NamedTuple

from dartscorer import config


class WholeDart(NamedTuple):
    """One dart as the whole-dart model sees it."""

    tip: tuple[float, float]
    tail: tuple[float, float]
    conf: float
    bbox: tuple[float, float, float, float]


class Found(NamedTuple):
    """One dart from both models together."""

    tip: tuple[float, float]  # the tip model's point, or the whole-dart model's guess
    tail: tuple[float, float] | None
    conf: float  # the tip's confidence when there is a tip, else the whole dart's
    bbox: tuple[float, float, float, float]  # the tip's box, else the dart's
    hidden: bool  # no tip was seen: `tip` is a guess
    weak: bool = False  # a tip too unsure to be a new dart, but something is there


def is_whole_dart_model(model) -> bool:
    """True for a pose model with one class, "dart", and two keypoints."""
    if getattr(model, "task", None) != "pose":
        return False
    names = getattr(model, "names", None)
    if not names or len(names) != 1 or "dart" not in names.values():
        return False
    net = getattr(model, "model", None)
    # A trained model carries kpt_shape itself; a new one only in its yaml.
    shape = (getattr(net, "kpt_shape", None)
             or (getattr(net, "yaml", None) or {}).get("kpt_shape"))
    return bool(shape) and shape[0] == 2


def read(result) -> list[WholeDart]:
    """The darts in one ultralytics result; keypoint 0 is the tip, 1 the tail."""
    keypoints = getattr(result, "keypoints", None)
    if result.boxes is None or keypoints is None or keypoints.xy is None:
        return []
    darts = []
    for box, points in zip(result.boxes, keypoints.xy.tolist()):
        if len(points) < 2:
            continue
        tip, tail = tuple(points[0]), tuple(points[1])
        conf, bbox = float(box.conf[0]), tuple(box.xyxy[0].tolist())
        # A NaN would raise later, in the camera loop.
        if all(map(math.isfinite, (*tip, *tail, conf, *bbox))):
            darts.append(WholeDart(tip, tail, conf, bbox))
    return darts


def _same_dart(a: WholeDart, b: WholeDart) -> bool:
    tails = math.dist(a.tail, b.tail)
    return (tails <= config.WHOLE_SAME_TAIL_PX
            or (tails <= config.WHOLE_TWIN_TAIL_PX
                and math.dist(a.tip, b.tip) <= config.WHOLE_TWIN_TIP_PX))


def one_each(darts: list[WholeDart]) -> list[WholeDart]:
    """Each dart once, the surest first."""
    kept = []
    for dart in sorted(darts, key=lambda d: d.conf, reverse=True):
        if not any(_same_dart(dart, other) for other in kept):
            kept.append(dart)
    return kept


def _off_usual(tip, tail):
    """How far from the usual length a tail is from this tip, or None when it
    cannot be the tail of a dart with its tip there."""
    dx, dy = tail[0] - tip[0], tail[1] - tip[1]
    length = math.hypot(dx, dy)
    shortest, longest = config.WHOLE_LENGTH_PX
    lean = math.degrees(math.atan2(dy, dx)) - config.WHOLE_LEAN_DEG
    if (not shortest <= length <= longest
            or abs((lean + 180) % 360 - 180) > config.WHOLE_LEAN_WITHIN_DEG):
        return None
    return abs(length - config.WHOLE_USUAL_LENGTH_PX)


def combine(tips, darts, lone_conf=config.WHOLE_LONE_TIP_CONF) -> list[Found]:
    """Join the tip model's tips with the whole darts.

    Args:
        tips: (x, y, conf, bbox), as yolo_detector.tips_from_result returns.
        darts: whole darts, already one each.
        lone_conf: how sure a tip with no whole dart must be to count, and a
            tip that joins a hidden dart from further than WHOLE_PAIR_PX, by
            its guess or by its tail. A lone tip under it is marked `weak`.

    Returns:
        The whole darts in the order given, then the lone tips in theirs,
        then the weak ones. A lone tip within WHOLE_LONE_APART_PX of a whole
        dart or of a surer lone tip is left out, and so is a hidden dart whose
        guess is within WHOLE_GHOST_PX of another dart's tip.
    """
    tip_of = {}  # dart index -> tip index
    paired = set()

    def pinned(t):
        """True for a second box on a dart that already has its tip."""
        return any(math.dist(tips[t][:2], tips[u][:2]) <= config.WHOLE_LONE_APART_PX
                   for u in paired)

    def pair(reach, floor, second=False):
        """Give the tipless darts their tips, nearest first, one to one."""
        near = sorted(
            (math.dist(tip[:2], dart.tip), t, d)
            for t, tip in enumerate(tips) if tip[2] >= floor
            for d, dart in enumerate(darts))
        for distance, t, d in near:
            if (distance <= reach and t not in paired and d not in tip_of
                    and not (second and pinned(t))):
                tip_of[d] = t
                paired.add(t)

    pair(config.WHOLE_PAIR_PX, 0.0)
    # A covered dart can also show as a sure tip further from its guess.
    pair(config.WHOLE_GUESS_PX, lone_conf, second=True)
    # The guess can be at the wrong end of the dart, or nowhere near it: then
    # the tail says which dart the tip is.
    by_tail = sorted(
        (off, t, d)
        for t, tip in enumerate(tips) if tip[2] >= lone_conf
        for d, dart in enumerate(darts)
        # A guess further off is more likely a covered dart of its own.
        if math.dist(tip[:2], dart.tip) <= config.WHOLE_JOIN_PX
        and (off := _off_usual(tip[:2], dart.tail)) is not None)
    for _, t, d in by_tail:
        if t not in paired and d not in tip_of and not pinned(t):
            tip_of[d] = t
            paired.add(t)

    found = []
    for d, dart in enumerate(darts):
        if d in tip_of:
            x, y, conf, bbox = tips[tip_of[d]]
            found.append(Found((x, y), dart.tail, conf, bbox, False))
        else:
            found.append(Found(dart.tip, dart.tail, dart.conf, dart.bbox, True))

    for weak in (False, True):
        points = [f.tip for f in found]
        for t, (x, y, conf, bbox) in enumerate(tips):
            if (t not in paired and (conf < lone_conf) == weak
                    and all(math.dist((x, y), p) > config.WHOLE_LONE_APART_PX
                            for p in points)):
                found.append(Found((x, y), None, conf, bbox, False, weak))
        if not weak:
            # Two darts close together can show a third across them: its
            # guess is on another dart's barrel. No dart too many.
            seen = [f.tip for f in found if not f.hidden]
            found = [f for f in found if not f.hidden
                     or all(math.dist(f.tip, p) > config.WHOLE_GHOST_PX
                            for p in seen)]
    return found
