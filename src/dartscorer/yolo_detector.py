"""
yolo_detector.py — YOLO dart detection + scoring.

Two kinds of model are supported, told apart by their class list:

  Tip model (1 class, "dart") — preferred. The model only finds the dart tip;
  the board homography turns that point into a segment. Works for a detect
  model trained on tip-centred boxes and for a pose model with a tip keypoint.

  Segment model (62 classes) — the model predicts the segment directly and
  geometry is only a confidence check.

MISS is always decided by geometry (tip outside the double ring).
"""

import math
from pathlib import Path

import cv2
import numpy as np

from dartscorer import config
from dartscorer.board import classify_dart, apply_homography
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


class YOLODartDetector:
    def __init__(self, weights=None, conf=config.YOLO_DEFAULT_CONF,
                 iou=config.YOLO_DEFAULT_IOU, device=None,
                 homography=None, crop_offset=(0, 0)):
        """
        Args:
            weights: Path to YOLO weights file (tip or segment model).
            conf: Confidence threshold for detections.
            iou: IoU threshold for NMS. The tip model always uses
                config.TIP_NMS_IOU instead.
            device: Inference device ('cpu', '0', etc).
            homography: 3x3 numpy array for board homography.
            crop_offset: (x, y) offset from crop ROI to full frame.
        """
        from ultralytics import YOLO

        weights = weights or DEFAULT_WEIGHTS
        if not Path(weights).exists():
            raise FileNotFoundError(
                f"YOLO weights not found at {weights}.\n"
                "Run 'uv run train --tip' (tip model) or 'uv run train' (segment model)."
            )

        self.model = YOLO(str(weights))
        self.weights = Path(weights)
        self.tip_model = is_tip_model(self.model.names)
        self.conf = conf
        self.iou = config.TIP_NMS_IOU if self.tip_model else iou
        self.device = device
        self.homography = homography
        self.crop_offset = crop_offset

        # Board center in crop-pixel space (for tip estimation)
        self.board_center = None
        if homography is not None:
            try:
                H_inv = np.linalg.inv(homography)
                cx, cy = config.CANONICAL_CENTER
                pts = np.array([[[cx, cy]]], dtype=np.float32)
                transformed = cv2.perspectiveTransform(pts, H_inv)
                bcx = float(transformed[0][0][0]) - crop_offset[0]
                bcy = float(transformed[0][0][1]) - crop_offset[1]
                self.board_center = (bcx, bcy)
            except Exception:
                pass

        # Track confirmed darts in current round
        self.confirmed_darts = {}  # ordinal (1-3) -> detection dict
        self.round_dart_count = 0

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

        if self.tip_model:
            for tx, ty, yolo_conf, (x1, y1, x2, y2) in tips_from_result(result):
                tip = (int(round(tx)), int(round(ty)))
                try:
                    scored = score_tip((tx, ty), self.homography, self.crop_offset)
                except Exception:
                    scored = score_tip((tx, ty), None)
                detections.append({
                    "tip": tip,
                    "bbox": (int(x1), int(y1), int(x2), int(y2)),
                    "yolo_confidence": yolo_conf,
                    "yolo_class": "dart",
                    "classification": scored["classification"],
                    "segment": scored["segment"],
                    "score": scored["score"],
                    "label": scored["label"],
                    "confidence": scored["confidence"],
                    "geo_agrees": True,
                })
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

    def get_new_darts(self, detections):
        """Filter detections to find newly thrown darts.

        Uses detection count: if YOLO sees more darts than we've confirmed,
        the extras are new. This works even when darts are in a tight cluster
        (a few pixels apart) where proximity matching would fail.

        To identify WHICH detections are new, we match confirmed darts to
        their nearest detection and return the unmatched ones.

        Args:
            detections: List from process_frame().

        Returns:
            List of new detection dicts (subset of input).
        """
        if len(detections) <= self.round_dart_count:
            return []  # no new darts (same or fewer than confirmed)

        if self.round_dart_count == 0:
            # No confirmed darts yet — all detections are new
            return list(detections)

        # Match each confirmed dart to its nearest detection (greedy)
        import math
        matched_indices = set()
        for confirmed in self.confirmed_darts.values():
            cx, cy = confirmed["tip"]
            best_idx = None
            best_dist = float('inf')
            for i, det in enumerate(detections):
                if i in matched_indices:
                    continue
                tx, ty = det["tip"]
                d = math.sqrt((tx - cx) ** 2 + (ty - cy) ** 2)
                if d < best_dist:
                    best_dist = d
                    best_idx = i
            if best_idx is not None:
                matched_indices.add(best_idx)

        # Unmatched detections are new darts
        return [det for i, det in enumerate(detections)
                if i not in matched_indices]

    def confirm_dart(self, detection):
        """Mark a detection as a confirmed dart in this round.

        Assigns the next ordinal (1, 2, or 3).
        """
        ordinal = self.round_dart_count + 1
        detection["ordinal"] = ordinal
        self.confirmed_darts[ordinal] = detection
        self.round_dart_count = ordinal

    def reset(self):
        """Reset for a new round (darts pulled from board)."""
        self.confirmed_darts = {}
        self.round_dart_count = 0

    def get_debug_frame(self, frame, detections):
        """Annotate frame with detection boxes, tips, and classifications."""
        out = frame.copy()

        # Draw board center
        if self.board_center is not None:
            bcx, bcy = int(self.board_center[0]), int(self.board_center[1])
            cv2.drawMarker(out, (bcx, bcy), (255, 0, 255),
                          cv2.MARKER_CROSS, 20, 1)

        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            conf = det["yolo_confidence"]
            geo_conf = det["confidence"]
            segment = det["segment"]
            geo_agrees = det.get("geo_agrees", True)
            label_text = f"{segment} ({conf:.0%})"
            if not geo_agrees:
                geo_seg = det["classification"]["segment"] if det.get("classification") else "?"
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
            tx, ty = det["tip"]
            cv2.circle(out, (tx, ty), 4, color, -1)

            # Score text
            if det["score"] > 0:
                cv2.putText(out, str(det["score"]), (tx + 8, ty - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

        # Draw confirmed darts
        for ordinal, dart in self.confirmed_darts.items():
            tx, ty = dart["tip"]
            color = config.DART_ORDINAL_COLORS.get(ordinal, (255, 255, 255))
            cv2.circle(out, (tx, ty), 8, color, 2)

        return out
