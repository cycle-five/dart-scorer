"""
yolo_detector.py — YOLO dart detection + scoring.

Two kinds of model are supported, told apart by their class list:

  Tip model (1 class, "dart") — preferred. The model only finds the dart tip;
  the board homography turns that point into a segment. Works for a detect
  model trained on tip-centred boxes and for a pose model with a tip keypoint.

  Segment model (62 classes) — the model predicts the segment directly and
  geometry is only a confidence check.

MISS is always decided by geometry (tip outside the double ring).

The tip model can have a second model beside it that finds whole darts, tip to
tail (see wholedarts.py): it also finds a dart whose tip is covered.
"""

import math
from pathlib import Path

import cv2
import numpy as np

from dartscorer import config, wholedarts
from dartscorer.board import classify_dart, apply_homography, image_from_board
from dartscorer.classes_v2 import ID_TO_CLASS, parse_class_name, NUM_CLASSES


def find_best_weights():
    """Return the weights to score with, or None if nothing is trained.

    Explicit preference order, no guessing from file times: the tip model if
    it has been trained, otherwise the 62-class segment model.
    """
    for path in (config.TIP_WEIGHTS_PATH, config.SEGMENT_WEIGHTS_PATH):
        if path.exists():
            return path
    return None


DEFAULT_WEIGHTS = find_best_weights() or config.TIP_WEIGHTS_PATH


def is_tip_model(names):
    """True if a model's class names describe the 1-class tip model."""
    return len(names) == 1


def tips_from_result(result):
    """Extract dart tips from one ultralytics result of a tip model.

    Uses the first keypoint when the model is a pose model, otherwise the box
    centre (tip-centred boxes).

    Returns:
        list of (tip_x, tip_y, confidence, (x1, y1, x2, y2)) with float coords.
    """
    out = []
    if result.boxes is None or len(result.boxes) == 0:
        return out
    kpts = None
    if getattr(result, "keypoints", None) is not None and result.keypoints.xy is not None:
        kpts = result.keypoints.xy.tolist()
    for i, box in enumerate(result.boxes):
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        if kpts is not None and i < len(kpts) and len(kpts[i]) > 0:
            tx, ty = kpts[i][0]
        else:
            tx, ty = (x1 + x2) / 2, (y1 + y2) / 2
        out.append((tx, ty, float(box.conf[0]), (x1, y1, x2, y2)))
    return out


def is_edge_artifact(bbox, frame_shape, classification):
    """True for a box the tip model drew on the picture's edge, off the board.

    Where the crop cuts through the board's rim the model reports a dart that
    is not there. Such a box is cut off by the picture's edge and lies beyond
    the rim; a real dart high in the number ring is cut off too, but is on the
    board, and is kept. Without geometry the edge alone decides.

    Args:
        bbox: (x1, y1, x2, y2) in picture pixels.
        frame_shape: the picture's shape, (height, width, ...).
        classification: dict from board.classify_dart (its "r" is millimetres
            from the board centre), or None.
    """
    x1, y1, x2, y2 = bbox
    height, width = frame_shape[:2]
    margin = config.EDGE_BOX_MARGIN_PX
    cut_off = (x1 <= margin or y1 <= margin
               or x2 >= width - margin or y2 >= height - margin)
    if not cut_off:
        return False
    if classification is None:
        return True
    return classification["r"] > config.BOARD_RIM_RADIUS_MM


def score_tip(tip, homography, crop_offset=(0, 0)):
    """Score a tip position with board geometry.

    Args:
        tip: (x, y) in crop-pixel space.
        homography: 3x3 board homography, or None.

    Returns:
        dict with segment, score, label, confidence, classification.
        Without a homography the segment is "unknown".
    """
    if homography is None:
        return {"segment": "unknown", "score": 0, "label": "Unknown",
                "confidence": 0.0, "classification": None}
    can = apply_homography((tip[0] + crop_offset[0], tip[1] + crop_offset[1]), homography)
    geo = classify_dart(can[0], can[1])
    if geo["ring"] == "miss":
        return {"segment": "MISS", "score": 0, "label": "Miss → 0",
                "confidence": geo["confidence"], "classification": geo}
    info = parse_class_name(geo["segment"])
    return {"segment": info["segment"], "score": info["score"], "label": info["label"],
            "confidence": geo["confidence"], "classification": geo}


def segment_fields(segment):
    """The segment, score and label of a segment name ("T20", "MISS", ...)."""
    info = parse_class_name(segment)
    return {"segment": info["segment"], "score": info["score"], "label": info["label"]}


def hand_dart(segment):
    """A dart entered by hand: no tip, no model behind it."""
    return {"tip": None, "yolo_confidence": 0.0, "confidence": 0.0,
            "geo_agrees": True, "classification": None, "yolo_class": "typed",
            **segment_fields(segment)}


def _estimate_tip(bbox, board_center):
    """Estimate dart tip position from bounding box.

    The tip is the point on the bbox edge closest to the board center,
    since darts point roughly toward the center.

    Args:
        bbox: (x1, y1, x2, y2) bounding box.
        board_center: (cx, cy) board center in pixel coordinates.

    Returns:
        (tip_x, tip_y) integer pixel coordinates.
    """
    x1, y1, x2, y2 = bbox
    bcx, bcy = board_center

    # Bbox center
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2

    # Direction from bbox center toward board center
    dx = bcx - cx
    dy = bcy - cy
    dist = math.sqrt(dx * dx + dy * dy)
    if dist < 1:
        return int(cx), int(cy)

    dx /= dist
    dy /= dist

    # Walk from bbox center toward board center until we hit the bbox edge
    # The tip is the closest edge point to the board center
    # Find intersection with bbox boundary
    candidates = []

    # Right/left edge
    if dx > 0:
        t = (x2 - cx) / dx if dx != 0 else float('inf')
    elif dx < 0:
        t = (x1 - cx) / dx if dx != 0 else float('inf')
    else:
        t = float('inf')
    # Wait — we want to go TOWARD center, not away. The tip is the edge closest
    # to center. So we go in the direction of (dx, dy) and find the bbox edge.
    # Actually, the tip IS the part closest to the board center.
    # Simplest approach: find the bbox corner/edge point closest to board center.

    # Sample points along bbox edges and find closest to board center
    best_pt = (int(cx), int(cy))
    best_dist = dist

    # Check midpoints of each edge + corners
    edge_points = [
        ((x1 + x2) / 2, y1),  # top mid
        ((x1 + x2) / 2, y2),  # bottom mid
        (x1, (y1 + y2) / 2),  # left mid
        (x2, (y1 + y2) / 2),  # right mid
        (x1, y1), (x2, y1),   # top corners
        (x1, y2), (x2, y2),   # bottom corners
    ]

    for px, py in edge_points:
        d = math.sqrt((px - bcx) ** 2 + (py - bcy) ** 2)
        if d < best_dist:
            best_dist = d
            best_pt = (int(px), int(py))

    return best_pt


def pick_forced(detections, confirmed, exclusion_radius):
    """The strongest detection further than exclusion_radius from every
    confirmed dart's tip, or None."""
    tips = [d["tip"] for d in confirmed if d.get("tip") is not None]
    best = None
    for det in detections:
        if any(math.hypot(det["tip"][0] - t[0], det["tip"][1] - t[1]) <= exclusion_radius
               for t in tips):
            continue
        if best is None or det["yolo_confidence"] > best["yolo_confidence"]:
            best = det
    return best


class DartTracker:
    """Decides which detections are newly landed darts.

    Detections arrive every frame. A new dart is reported once. An ordinary
    one needs config.SCORER_CONFIRM_FRAMES pictures with its tip seen in one
    place and none missing, so a detection that flickers (a dart in flight, a
    flight end, a hand) is not one. Darts already scored are matched by
    position so they are not reported again, even when another dart lands a
    few pixels away.

    A detection may carry the dart's "tail" and "hidden" (the tip is covered
    and "tip" is a guess). A dart is known by its tail as well as its tip. A
    dart whose tip is not seen well enough is scored as hidden once it has
    been found in config.WHOLE_HIDDEN_FRAMES pictures; with a tail it may be
    missing for up to config.WHOLE_MISSED_FRAMES pictures in a row, without
    one for none. A guess within config.WHOLE_GHOST_PX of a scored or removed
    dart's tip is that dart, never a new one, and seen tips at such a tip are
    not counted for another dart.

    A detection marked "weak" (a tip too unsure to be a new dart) never
    starts, continues or completes one. It still counts as something seen: at
    a scored or removed dart, and for the round end.

    A scored dart can be removed (it was not a dart); its place is then
    ignored until the round ends.
    """

    def __init__(self, confirm_frames=None, confirm_radius=None, match_radius=None,
                 max_darts=3, score_fn=None):
        self.confirm_frames = confirm_frames or config.SCORER_CONFIRM_FRAMES
        self.confirm_radius = confirm_radius or config.SCORER_CONFIRM_RADIUS_PX
        self.match_radius = match_radius or config.SCORER_MATCH_RADIUS_PX
        self.max_darts = max_darts
        # score_fn((x, y)) -> dict of fields to overwrite on the detection.
        # Used to score a dart ONCE, from its tip averaged over the frames it
        # held still, instead of from whichever single frame confirmed it.
        self.score_fn = score_fn
        self.confirmed = {}    # ordinal (1..) -> detection dict
        # [{"tip", "tail", "hits", "missed", "on_tip",
        #   "seen": [tips], "guessed": [tips], "det"}]
        # "hits": pictures it was found in. "seen": seen tips that count
        # towards an ordinary dart. "on_tip": "tip" is a seen one.
        self.candidates = []
        self.removed = []      # detection dicts taken out of this round

    @property
    def count(self):
        return len(self.confirmed)

    def reset(self):
        self.confirmed = {}
        self.candidates = []
        self.removed = []

    @staticmethod
    def _dist(a, b):
        return math.hypot(a[0] - b[0], a[1] - b[1])

    @staticmethod
    def _exact_tip(det):
        return det.get("tip_f", det["tip"])

    def _apart(self, dart, det):
        """How far a scored or removed dart is from a detection, or None when
        they are not the same dart."""
        if dart["tip"] is None:
            return None
        tip_d = self._dist(dart["tip"], det["tip"])
        tail, seen_tail = dart.get("tail"), det.get("tail")
        d = tip_d
        if tail is not None and seen_tail is not None:
            d = min(d, self._dist(tail, seen_tail))
        if d <= self.match_radius:
            return d
        if det.get("hidden") and tip_d <= config.WHOLE_GHOST_PX:
            return tip_d
        # A guessed tip can be far off, and here there is no tail to go by.
        if ((dart.get("hidden") or det.get("hidden"))
                and (tail is None or seen_tail is None)
                and tip_d <= config.WHOLE_GUESS_PX):
            return tip_d
        return None

    def _beside(self, tip, reach):
        """True within `reach` of a scored or removed dart's tip."""
        return any(d["tip"] is not None and self._dist(d["tip"], tip) <= reach
                   for d in (*self.confirmed.values(), *self.removed))

    def _ghost(self, det):
        """True for a guess beside a scored or removed dart's tip. It is that
        dart, even when another detection is that dart too."""
        return (bool(det.get("hidden"))
                and self._beside(det["tip"], config.WHOLE_GHOST_PX))

    @staticmethod
    def _mean(points):
        """(mean, mean rounded to a pixel) of some tips."""
        xs, ys = zip(*points)
        mean = (sum(xs) / len(xs), sum(ys) / len(ys))
        return mean, (int(round(mean[0])), int(round(mean[1])))

    def _own_tips(self, cand):
        """A candidate's seen tips, or none when they are those of a dart
        already scored or removed, picked up by this one."""
        seen = cand["seen"]
        if not seen:
            return seen
        if len(seen) < self.confirm_frames:
            reach = self.match_radius
        elif any(d.get("tail") is not None
                 for d in (*self.confirmed.values(), *self.removed)):
            # Enough to be a dart of its own a few px off, not in one place.
            reach = self.confirm_radius
        else:
            return seen
        return [] if self._beside(self._mean(seen)[1], reach) else seen

    def _nearest(self, darts, det):
        """(dart, distance) of the nearest of `darts` that det can be."""
        best, best_d = None, math.inf
        for dart in darts:
            d = self._apart(dart, det)
            if d is not None and d <= best_d:
                best, best_d = dart, d
        return best, best_d

    def confirmed_for(self, det):
        """The scored dart this detection belongs to, or None if it is new."""
        return self._nearest(self.confirmed.values(), det)[0]

    def ignores(self, det):
        """True if this detection sits where a removed dart was.

        A box at least as near to a scored dart is that dart's.
        """
        removed = self._nearest(self.removed, det)[1]
        return removed < self._nearest(self.confirmed.values(), det)[1]

    @property
    def removed_seen_dart(self):
        """True if a removed dart was one the model itself had confirmed."""
        return any(not d.get("forced") for d in self.removed)

    def _number(self, darts):
        """Make `darts` the round, numbered 1.. in the order given."""
        self.confirmed = {}
        for ordinal, dart in enumerate(darts, 1):
            dart["ordinal"] = ordinal
            self.confirmed[ordinal] = dart

    def remove(self, ordinal):
        """Take a scored dart out of the round and ignore its place.

        Returns the dart, or None when there is no such ordinal.
        """
        dart = self.confirmed.pop(ordinal, None)
        if dart is None:
            return None
        self.removed.append(dart)
        self._number(list(self.confirmed.values()))
        # What is seen next must settle afresh.
        self.candidates = []
        return dart

    def follow(self, rows):
        """Make the round match the record's live darts.

        Args:
            rows: dicts with "id" and "segment", in position order
                (Record.round_darts). Darts with no "dart_id" are kept.

        Returns:
            list of (kind, dart) in the order made; kind is "removed",
            "restored", "added" or "changed".
        """
        by_row = {row["id"]: row for row in rows}
        darts = list(self.confirmed.values())
        changes = []
        for dart in list(darts):
            if dart.get("dart_id") is not None and dart["dart_id"] not in by_row:
                darts.remove(dart)
                self.removed.append(dart)
                changes.append(("removed", dart))
        for dart in list(self.removed):
            if dart.get("dart_id") in by_row:
                self.removed.remove(dart)
                darts.append(dart)
                changes.append(("restored", dart))

        known = {d.get("dart_id") for d in darts}
        for row in rows:
            if row["id"] in known:
                continue
            dart = {**hand_dart(row["segment"]), "forced": True, "dart_id": row["id"],
                    "tail": None, "hidden": False}
            darts.append(dart)
            changes.append(("added", dart))

        for dart in darts:
            row = by_row.get(dart.get("dart_id"))
            if row is not None and dart["segment"] != row["segment"]:
                dart.update(segment_fields(row["segment"]))
                changes.append(("changed", dart))

        if any(kind != "changed" for kind, _ in changes):
            self.candidates = []
        order = {row_id: i for i, row_id in enumerate(by_row)}
        # Stable sort: darts the record does not know stay last, in their order.
        darts.sort(key=lambda d: order.get(d.get("dart_id"), len(order)))
        self._number(darts)
        return changes

    @property
    def has_seen_dart(self):
        """True once the model itself has confirmed a dart (not only forced ones)."""
        return any(not d.get("forced") for d in self.confirmed.values())

    def force(self, det):
        """Take a dart as confirmed at once (the model missed it, or it was typed).

        det["tip"] may be None. Returns the dart with "ordinal" and "forced"
        set, or None when the round already holds max_darts.
        """
        if self.count >= self.max_darts:
            return None
        det["ordinal"] = self.count + 1
        det["forced"] = True
        det.setdefault("tail", None)
        det.setdefault("hidden", False)
        self.confirmed[det["ordinal"]] = det
        if det.get("tip") is not None:
            self.candidates = [c for c in self.candidates
                               if self._goes_on(c, det) is None]
        return det

    def _goes_on(self, cand, det):
        """How far a candidate is from a detection, or None when the detection
        is not that candidate's next picture."""
        tip_d = self._dist(cand["tip"], det["tip"])
        d = tip_d if tip_d <= self.confirm_radius else None
        if cand["tail"] is not None and det.get("tail") is not None:
            tail_d = self._dist(cand["tail"], det["tail"])
            if tail_d <= config.WHOLE_STILL_TAIL_PX:
                d = tail_d if d is None else min(d, tail_d)
        return d

    def _claim(self, darts, detections, free):
        """Give each dart the nearest detection that can be it.

        First the sure pairs, nearest first: tails that agree, and a
        detection without a tail at a dart's tip. So another dart's guess or
        tail cannot take a dart's own place. Then the rest, dart by dart.
        Takes the indices used out of `free`; returns (dart, detection) pairs.
        """
        darts = list(darts)
        # With no tails at all there are no sure pairs: dart by dart only.
        tailed = any(x.get("tail") is not None for x in (*darts, *detections))
        sure = []
        for n, dart in enumerate(darts):
            if not tailed or dart["tip"] is None:
                continue
            for i in free:
                tail = detections[i].get("tail")
                if tail is None:
                    d = self._dist(dart["tip"], detections[i]["tip"])
                elif dart.get("tail") is not None:
                    d = self._dist(dart["tail"], tail)
                else:
                    continue
                if d <= self.match_radius:
                    sure.append((d, n, i))
        claimed, done = [], set()
        for _, n, i in sorted(sure):
            if n not in done and i in free:
                done.add(n)
                free.remove(i)
                claimed.append((darts[n], detections[i]))
        for n, dart in enumerate(darts):
            if n in done:
                continue
            best, best_d = None, math.inf
            for i in free:
                d = self._apart(dart, detections[i])
                if d is not None and d <= best_d:
                    best, best_d = i, d
            if best is not None:
                free.remove(best)
                claimed.append((dart, detections[best]))
        return claimed

    @property
    def placed(self):
        """Scored darts that have a tip, so can be found in a picture."""
        return sum(d["tip"] is not None for d in self.confirmed.values())

    def visible(self, detections):
        """How many scored darts are found in these detections."""
        free = [i for i, det in enumerate(detections) if not self.ignores(det)]
        return len(self._claim(self.confirmed.values(), detections, free))

    def update(self, detections):
        """Feed one frame of detections; return darts that just became confirmed.

        Returned dicts are the input detections with "ordinal" added.
        """
        # 1. Detections that are darts we already scored, or places we ignore.
        # Weak ones are left out altogether: they have no tail to give a scored
        # dart, and must not take the place of its own detection.
        free = [i for i, det in enumerate(detections) if not det.get("weak")]
        darts = [*self.confirmed.values(), *self.removed]
        removed = {id(d) for d in self.removed}
        for dart, det in self._claim(darts, detections, free):
            # The tail follows, so a dart nudged a little stays the same dart.
            # A claim by the tip may be another dart's: its tail is not taken.
            tail = det.get("tail")
            if tail is None:
                continue
            old = dart.get("tail")
            if old is None:
                # A removed false tip must not take the dart beside it along.
                if id(dart) not in removed:
                    dart["tail"] = tail
            elif self._dist(old, tail) <= self.match_radius:
                dart["tail"] = tail

        free = [i for i in free if not self._ghost(detections[i])]

        # 2. Advance candidates that are still there. One without a tail that is
        #    not there is dropped; one with a tail may miss a few pictures.
        survivors = []
        for cand in self.candidates:
            best, best_d = None, math.inf
            for i in free:
                d = self._goes_on(cand, detections[i])
                if d is not None and d <= best_d:
                    best, best_d = i, d
            if best is not None:
                free.remove(best)
                survivors.append(self._seen_again(cand, detections[best]))
            elif cand["tail"] is not None and cand["missed"] < config.WHOLE_MISSED_FRAMES:
                # The six seen tips of an ordinary dart start again.
                survivors.append({**cand, "missed": cand["missed"] + 1, "seen": []})
        for i in free:
            det = detections[i]
            fresh = {"tip": det["tip"], "tail": det.get("tail"), "hits": 0,
                     "on_tip": False, "seen": [], "guessed": []}
            survivors.append(self._seen_again(fresh, det))
        self.candidates = survivors

        # 3. Candidates that have held still long enough are new darts: seen
        #    tips count at once, a tip never seen enough waits much longer.
        new = []
        for cand in sorted(self.candidates, key=lambda c: -c["hits"]):
            seen = self._own_tips(cand)
            hidden = len(seen) < self.confirm_frames
            if hidden and cand["hits"] < config.WHOLE_HIDDEN_FRAMES:
                continue
            if self.count >= self.max_darts:
                break
            points = seen or cand["guessed"]
            if not points:
                continue       # no tip of its own and no guess: nothing to score
            mean_tip, tip = self._mean(points)
            # Two guesses side by side: the first scored is the only dart. A
            # tip of its own that was seen is a dart, however close.
            if not seen and self._beside(tip, config.WHOLE_GHOST_PX):
                continue
            det = cand["det"]
            det["tip_f"] = mean_tip
            det["tip"] = tip
            det["tail"] = cand["tail"]
            det["hidden"] = hidden
            if self.score_fn is not None:
                det.update(self.score_fn(mean_tip))
            if hidden:
                det["confidence"] = 0.0
            det["ordinal"] = self.count + 1
            self.confirmed[det["ordinal"]] = det
            new.append(det)
        self.candidates = [c for c in self.candidates if "ordinal" not in c["det"]]
        return new

    def _seen_again(self, cand, det):
        """The candidate after one more picture. Its place stays, except that
        the first seen tip replaces a guess, and a seen tip too far off starts
        the count again from there. The first tail met is kept."""
        tip, seen, guessed = cand["tip"], cand["seen"], cand["guessed"]
        on_tip = cand["on_tip"]
        if det.get("hidden"):
            guessed = guessed + [self._exact_tip(det)]
        else:
            if not on_tip or self._dist(tip, det["tip"]) > self.confirm_radius:
                tip, on_tip, seen = det["tip"], True, []
            seen = seen + [self._exact_tip(det)]
        tail = cand["tail"] if cand["tail"] is not None else det.get("tail")
        return {"tip": tip, "tail": tail, "hits": cand["hits"] + 1, "missed": 0,
                "on_tip": on_tip, "seen": seen, "guessed": guessed, "det": det}


class YOLODartDetector:
    # The whole-dart model: None when not asked for, or after it failed.
    whole_model = None
    whole_weights = None

    def __init__(self, weights=None, conf=config.YOLO_DEFAULT_CONF,
                 iou=config.YOLO_DEFAULT_IOU, device=None,
                 homography=None, crop_offset=(0, 0), whole_weights=None):
        """
        Args:
            weights: Path to YOLO weights file (tip or segment model).
            conf: Confidence threshold for detections.
            iou: IoU threshold for NMS. The tip model always uses
                config.TIP_NMS_IOU instead.
            device: Inference device ('cpu', '0', etc).
            homography: 3x3 numpy array for board homography.
            crop_offset: (x, y) offset from crop ROI to full frame.
            whole_weights: Path to a whole-dart model to run beside the tip
                model, or None.

        Raises:
            FileNotFoundError: a weights file is not there.
            ValueError: whole_weights was given and cannot be used.
        """
        from ultralytics import YOLO

        weights = weights or DEFAULT_WEIGHTS
        if not Path(weights).exists():
            raise FileNotFoundError(
                f"YOLO weights not found at {weights}.\n"
                "Run 'uv run train --tip' (tip model) or 'uv run train' (segment model)."
            )
        if whole_weights is not None and not Path(whole_weights).exists():
            raise FileNotFoundError(f"Whole-dart weights not found at {whole_weights}.")

        self.model = YOLO(str(weights))
        self.weights = Path(weights)
        self.tip_model = is_tip_model(self.model.names)
        self.conf = conf
        self.iou = config.TIP_NMS_IOU if self.tip_model else iou
        self.device = device
        self.homography = homography
        self.crop_offset = crop_offset
        if whole_weights is not None:
            self._load_whole(YOLO, Path(whole_weights))

        # Board center in crop-pixel space (for tip estimation)
        self.board_center = None
        if homography is not None:
            try:
                bx, by = image_from_board(config.CANONICAL_CENTER, homography)
                bcx, bcy = bx - crop_offset[0], by - crop_offset[1]
                self.board_center = (bcx, bcy)
            except Exception:
                pass

        # Tracks which detections are darts scored in the current round
        self.tracker = DartTracker(score_fn=self._score_settled if self.tip_model else None)

    def _load_whole(self, load, path):
        """Take the whole-dart model in `path`, or say why not (ValueError)."""
        if not self.tip_model:
            raise ValueError(
                f"Whole darts need the tip model, and {self.weights} is not one.")
        try:
            model = load(str(path))
        except Exception as e:
            raise ValueError(f"{path} could not be loaded as a whole-dart model.") from e
        if not wholedarts.is_whole_dart_model(model):
            raise ValueError(f"{path} is not a whole-dart model.")
        self.whole_model = model
        self.whole_weights = path

    def _tips(self, frame, conf):
        """The tip model's (x, y, conf, bbox) at confidence `conf`."""
        results = self.model.predict(
            frame, conf=conf, iou=self.iou, device=self.device, verbose=False,
        )
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return []
        return tips_from_result(results[0])

    def _detection(self, shape, x, y, conf, bbox):
        """The detection dict for a tip at (x, y), or None for an edge phantom."""
        scored = self._score_settled((x, y))
        if is_edge_artifact(bbox, shape, scored["classification"]):
            return None
        return {
            "tip": (int(round(x)), int(round(y))),
            "tip_f": (x, y),
            "bbox": tuple(int(v) for v in bbox),
            "yolo_confidence": conf,
            "yolo_class": "dart",
            "classification": scored["classification"],
            "segment": scored["segment"],
            "score": scored["score"],
            "label": scored["label"],
            "confidence": scored["confidence"],
            "geo_agrees": True,
        }

    def _tip_detections(self, frame, conf, lone_conf=config.WHOLE_LONE_TIP_CONF):
        """Detection dicts at tip confidence `conf`, edge phantoms dropped.

        With the whole-dart model they also carry "tail", "hidden" and "weak",
        and `lone_conf` is how sure a tip with no whole dart must be to be
        more than weak.
        """
        tips = [(tip, det) for tip in self._tips(frame, conf)
                if (det := self._detection(frame.shape, *tip)) is not None]
        found = self._with_whole(frame, [tip for tip, _ in tips], lone_conf)
        if found is None:
            return [det for _, det in tips]

        detections = []
        for dart in found:
            det = self._detection(frame.shape, *dart.tip, dart.conf, dart.bbox)
            if det is None:
                continue
            det["tail"] = dart.tail
            det["hidden"] = dart.hidden
            det["weak"] = dart.weak
            if dart.hidden:
                det["confidence"] = 0.0
            detections.append(det)
        return detections

    def _with_whole(self, frame, tips, lone_conf):
        """The darts of both models, or None without the whole-dart model.

        Never raises: a failure drops that model for good.
        """
        if self.whole_model is None:
            return None
        try:
            results = self.whole_model.predict(
                frame, conf=config.WHOLE_CONF, iou=config.WHOLE_NMS_IOU,
                device=self.device, verbose=False,
            )
            darts = wholedarts.one_each(wholedarts.read(results[0])) if results else []
            return wholedarts.combine(tips, darts, lone_conf=lone_conf)
        except Exception as e:
            self._drop_whole(e)
            return None

    def _drop_whole(self, error):
        """Do without the whole-dart model from here on, and say why once."""
        self.whole_model = None
        why = " ".join(str(error).split())
        print(f"whole darts: disabled ({why}); the tip model goes on alone")

    def tracker_failed(self, error, scored):
        """The tracker raised with the whole-dart model in use: drop that model
        and what is settling. The first `scored` darts stay; one confirmed in
        the failed call was never handed on, so it is taken back."""
        self._drop_whole(error)
        self.tracker.candidates = []
        for ordinal in [o for o in self.tracker.confirmed if o > scored]:
            del self.tracker.confirmed[ordinal]

    def force_dart(self, frame):
        """Record the dart the scorer missed: look again at a very low
        confidence, take the strongest box that is not a scored or removed
        dart. A dart seen whole goes before a tip on its own.

        Tip model only. Never raises; returns the confirmed dart or None.
        """
        if not self.tip_model:
            return None
        try:
            dets = self._tip_detections(frame, config.FORCE_DART_CONF,
                                        lone_conf=config.FORCE_DART_CONF)
            # One tip box wide: a ghost box on a scored dart's barrel must not
            # be scored again, and a typed prompt is the cheap outcome.
            radius = max(self.tracker.match_radius, config.TIP_BOX_FRAC * frame.shape[1])
            taken = [*self.tracker.confirmed.values(), *self.tracker.removed]
            dets = [d for d in dets if self.tracker.confirmed_for(d) is None
                    and not self.tracker.ignores(d)]
            whole = [d for d in dets if d.get("tail") is not None]
            det = (pick_forced(whole, taken, radius)
                   or pick_forced(dets, taken, radius))
            if det is None:
                return None
            return self.tracker.force(det)
        except Exception as e:
            if not getattr(self, "_force_failure_told", False):
                self._force_failure_told = True
                print(f"force dart: the second look failed ({e})")
            return None

    def process_frame(self, frame):
        """Run YOLO inference + geometry classification on a frame.

        Args:
            frame: BGR uint8 image (cropped).

        Returns:
            List of detection dicts, each with:
                tip: (x, y) estimated tip position
                bbox: (x1, y1, x2, y2)
                yolo_confidence: YOLO detection confidence
                classification: dict from board.classify_dart (or None)
                segment: segment name (e.g., "T20") or "unknown"
                score: point value
                label: human-readable label
                confidence: geometry confidence (0-1)
        """
        if self.tip_model:
            return self._tip_detections(frame, self.conf)

        results = self.model.predict(
            frame,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )

        detections = []
        if not results or len(results) == 0:
            return detections

        result = results[0]
        if result.boxes is None or len(result.boxes) == 0:
            return detections

        for box in result.boxes:
            yolo_conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            bbox = (int(x1), int(y1), int(x2), int(y2))

            # Estimate tip position
            if self.board_center is not None:
                tip = _estimate_tip(bbox, self.board_center)
            else:
                tip = (int((x1 + x2) / 2), int((y1 + y2) / 2))

            # Primary classification from YOLO (62-class model)
            cls_name = ID_TO_CLASS.get(cls_id, "unknown")
            info = parse_class_name(cls_name) if cls_name != "unknown" else None
            segment = info["segment"] if info else "unknown"
            score = info["score"] if info else 0
            label = info["label"] if info else "Unknown"

            # Geometry as confidence check + MISS override
            # MISS is not a YOLO class — it's determined by geometry
            # (radius > DOUBLE_OUTER_RADIUS in canonical mm space)
            geo_classification = None
            geo_confidence = 1.0  # default: trust YOLO
            geo_agrees = True

            if self.homography is not None:
                tip_full = (tip[0] + self.crop_offset[0],
                            tip[1] + self.crop_offset[1])
                try:
                    can = apply_homography(tip_full, self.homography)
                    geo_classification = classify_dart(can[0], can[1])
                    geo_confidence = geo_classification["confidence"]

                    # MISS override: geometry says outside the board
                    if geo_classification["ring"] == "miss":
                        segment = "MISS"
                        score = 0
                        label = "Miss → 0"
                        geo_agrees = True
                    else:
                        geo_agrees = geo_classification["segment"] == segment
                except Exception:
                    pass

            detections.append({
                "tip": tip,
                "bbox": bbox,
                "yolo_confidence": yolo_conf,
                "yolo_class": cls_name,
                "classification": geo_classification,
                "segment": segment,
                "score": score,
                "label": label,
                "confidence": geo_confidence,
                "geo_agrees": geo_agrees,
            })

        return detections

    def _score_settled(self, tip):
        """Score a settled dart from its averaged tip (tip model only)."""
        try:
            return score_tip(tip, self.homography, self.crop_offset)
        except Exception:
            return score_tip(tip, None)

    def get_new_darts(self, detections):
        """Return darts that have just been confirmed (see DartTracker).

        Each returned detection already carries its "ordinal".
        """
        return self.tracker.update(detections)

    def confirm_dart(self, detection):
        """Kept for callers of the old API: get_new_darts now confirms."""
        return detection

    @property
    def confirmed_darts(self):
        return self.tracker.confirmed

    @property
    def round_dart_count(self):
        return self.tracker.count

    def reset(self):
        """Reset for a new round (darts pulled from board)."""
        self.tracker.reset()

    def _draw_tip_model(self, out, detections):
        """Debug overlay for the tip model.

        Scored darts are drawn from what was locked in when they were scored
        (position, segment, confidence), so nothing moves or changes between
        frames. Detections that are not scored darts are shown in grey, and
        only while the round still has room for another dart; those on a
        removed dart's place are not shown, nor are weak ones. A dart with a
        tail has a line from tip to tail; a scored dart whose tip was not seen
        has the unsure colour.
        """
        half = max(6, int(round(config.TIP_BOX_FRAC * out.shape[1] / 2)))
        for ordinal, dart in self.tracker.confirmed.items():
            if dart["tip"] is None:
                continue
            tx, ty = dart["tip"]
            geo_conf = dart["confidence"]
            sure = geo_conf > config.GEO_CONF_MODERATE and not dart.get("hidden")
            color = (0, 255, 0) if sure else (0, 255, 255)
            self._draw_tail(out, dart, color)
            cv2.rectangle(out, (tx - half, ty - half), (tx + half, ty + half), color, 2)
            cv2.circle(out, (tx, ty), 3, color, -1)
            cv2.putText(out, f"{ordinal}: {dart['segment']}", (tx - half, ty - half - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            ring = config.DART_ORDINAL_COLORS.get(ordinal, (255, 255, 255))
            cv2.circle(out, (tx, ty), 8, ring, 2)

        if self.tracker.count < self.tracker.max_darts:
            for det in detections:
                if (det.get("weak") or self.tracker.confirmed_for(det) is not None
                        or self.tracker.ignores(det)):
                    continue
                tx, ty = det["tip"]
                self._draw_tail(out, det, (160, 160, 160))
                cv2.rectangle(out, (tx - half, ty - half), (tx + half, ty + half), (160, 160, 160), 1)
                cv2.putText(out, "settling...", (tx - half, ty - half - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1)
        return out

    @staticmethod
    def _draw_tail(out, dart, color):
        tail = dart.get("tail")
        if tail is not None:
            end = (int(round(tail[0])), int(round(tail[1])))
            cv2.line(out, dart["tip"], end, color, 1)

    def get_debug_frame(self, frame, detections):
        """Annotate frame with detection boxes, tips, and classifications."""
        out = frame.copy()

        # Draw board center
        if self.board_center is not None:
            bcx, bcy = int(self.board_center[0]), int(self.board_center[1])
            cv2.drawMarker(out, (bcx, bcy), (255, 0, 255),
                          cv2.MARKER_CROSS, 20, 1)

        if self.tip_model:
            return self._draw_tip_model(out, detections)

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            conf = det["yolo_confidence"]
            shown = det
            geo_conf = shown["confidence"]
            segment = shown["segment"]
            geo_agrees = shown.get("geo_agrees", True)
            label_text = f"{segment} ({conf:.0%})"
            if not geo_agrees:
                geo_seg = shown["classification"]["segment"] if shown.get("classification") else "?"
                label_text += f" [geo:{geo_seg}]"

            # Color: green if YOLO+geo agree, yellow if geo unsure, red if disagree
            if geo_agrees and geo_conf > config.GEO_CONF_MODERATE:
                color = (0, 255, 0)    # green — YOLO + geo agree
            elif not geo_agrees:
                color = (0, 0, 255)    # red — YOLO and geo disagree
            else:
                color = (0, 255, 255)  # yellow — geo unsure

            cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
            cv2.putText(out, label_text, (x1, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # Tip marker
            tx, ty = shown["tip"]
            cv2.circle(out, (tx, ty), 4, color, -1)

            # Score text
            if shown["score"] > 0:
                cv2.putText(out, str(shown["score"]), (tx + 8, ty - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Draw confirmed darts
        for ordinal, dart in self.confirmed_darts.items():
            if dart["tip"] is None:
                continue   # a typed dart has no tip to mark
            tx, ty = dart["tip"]
            color = config.DART_ORDINAL_COLORS.get(ordinal, (255, 255, 255))
            cv2.circle(out, (tx, ty), 8, color, 2)

        return out
