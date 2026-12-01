"""
tipdata.py — Dataset helpers shared by the split and tip-dataset scripts.

Two jobs, both pure (no file IO, no cv2) so they can be unit-tested:

1. Round grouping. A dart stays in the board for every later frame of its
   round, so frames of one round are near-duplicates of each other. Splitting
   train/val per *frame* leaks those duplicates across the split and inflates
   validation scores. Everything here splits per *round* instead.

2. Tip labels. The tip model has one class ("dart") and learns where the tip
   is; the board homography turns that point into a segment. Labels are built
   from the exact tip clicks stored in annotations.jsonl.
"""

import random
import re
import time
from collections import Counter, defaultdict

# Frames further apart than this are never the same round.
ROUND_MAX_GAP_S = 120.0
# With no darts to compare (an all-miss or empty frame), fall back to time.
ROUND_EMPTY_GAP_S = 30.0
# Two points this close (normalised units) are the same dart in two frames.
SAME_DART_TOL = 0.006

_STEM_RE = re.compile(r"^(\d{8})_(\d{6})_(\d{3})_(?:raw|undistort|play)_(\d+)x(\d+)$")


def play_stem(taken_at, width, height):
    """Stem for a frame saved during play: YYYYMMDD_HHMMSS_mmm_play_WxH.

    Same layout as config.training_frame_stem (local time), tagged "play".
    """
    total_ms = int(round(taken_at * 1000))
    lt = time.localtime(total_ms // 1000)
    return f"{time.strftime('%Y%m%d_%H%M%S', lt)}_{total_ms % 1000:03d}_play_{width}x{height}"


def parse_stem(stem):
    """Parse a training frame stem written by config.training_frame_stem.

    Returns (epoch_seconds, width, height), or None for legacy names such as
    "frame_00138" that carry no timestamp or size.
    """
    m = _STEM_RE.match(stem)
    if not m:
        return None
    day, clock, ms, w, h = m.groups()
    t = time.mktime(time.strptime(day + clock, "%Y%m%d%H%M%S")) + int(ms) / 1000.0
    return t, int(w), int(h)


def stem_day(stem):
    """Return the YYYYMMDD prefix of a stem, or None for legacy names."""
    m = _STEM_RE.match(stem)
    return m.group(1) if m else None


def _contains_all(prev_pts, cur_pts, tol):
    """True if every point in prev_pts has a counterpart in cur_pts."""
    remaining = list(cur_pts)
    for px, py in prev_pts:
        hit = None
        for i, (cx, cy) in enumerate(remaining):
            if abs(px - cx) <= tol and abs(py - cy) <= tol:
                hit = i
                break
        if hit is None:
            return False
        remaining.pop(hit)
    return True


def group_rounds(frames, max_gap=ROUND_MAX_GAP_S, empty_gap=ROUND_EMPTY_GAP_S,
                 tol=SAME_DART_TOL):
    """Assign each frame to a round.

    Args:
        frames: iterable of (stem, points) where points is a list of
            normalised (x, y) dart positions in that frame.

    Returns:
        dict stem -> group id (int). Frames of one round share an id. Legacy
        stems without a timestamp each get their own group.
    """
    timed, groups = [], {}
    next_id = 0
    for stem, pts in frames:
        parsed = parse_stem(stem)
        if parsed is None:
            groups[stem] = next_id
            next_id += 1
        else:
            timed.append((parsed[0], parsed[1:], stem, list(pts)))
    timed.sort(key=lambda f: (f[0], f[2]))

    prev = None
    for t, size, stem, pts in timed:
        same = False
        if prev is not None and size == prev[1]:
            gap = t - prev[0]
            if prev[3]:
                same = (gap <= max_gap and len(pts) >= len(prev[3])
                        and _contains_all(prev[3], pts, tol))
            else:
                same = gap <= empty_gap
        if not same:
            next_id += 1
        groups[stem] = next_id
        prev = (t, size, stem, pts)
    return groups


def split_by_group(groups, stem_classes, val_fraction=0.2, seed=42, holdout_from=None):
    """Split stems into train/val (and an optional temporal holdout) by round.

    Whole rounds go to one side. Rounds are assigned rarest-class-first so
    every class that has at least two rounds appears in both train and val.

    Args:
        groups: dict stem -> group id from group_rounds().
        stem_classes: dict stem -> set of hashable class keys in that frame.
        val_fraction: target share of each class's rounds that goes to val.
        seed: RNG seed.
        holdout_from: "YYYYMMDD"; frames on or after this day are returned as
            a separate test set and never used for train or val.

    Returns:
        (train_stems, val_stems, test_stems), each sorted.
    """
    rng = random.Random(seed)
    test = set()
    if holdout_from:
        for stem in groups:
            day = stem_day(stem)
            if day is not None and day >= holdout_from:
                test.add(stem)

    members = defaultdict(list)
    for stem, gid in groups.items():
        if stem not in test:
            members[gid].append(stem)

    group_classes = {
        gid: set().union(*(stem_classes.get(s, set()) for s in stems))
        for gid, stems in members.items()
    }
    class_groups = defaultdict(list)
    for gid in sorted(group_classes):
        for c in group_classes[gid]:
            class_groups[c].append(gid)

    assigned = {}
    for c in sorted(class_groups, key=lambda k: (len(class_groups[k]), str(k))):
        gids = class_groups[c]
        if len(gids) < 2:
            target_val = 0  # a class with one round must stay trainable
        else:
            target_val = min(len(gids) - 1, max(1, round(len(gids) * val_fraction)))
        need = max(0, target_val - sum(1 for g in gids if assigned.get(g) == "val"))
        unassigned = [g for g in gids if g not in assigned]
        rng.shuffle(unassigned)
        for i, g in enumerate(unassigned):
            assigned[g] = "val" if i < need else "train"

    # Rounds with no classes at all (empty boards): plain random share.
    for gid in sorted(members):
        if gid not in assigned:
            assigned[gid] = "val" if rng.random() < val_fraction else "train"

    train = sorted(s for g, ss in members.items() if assigned[g] == "train" for s in ss)
    val = sorted(s for g, ss in members.items() if assigned[g] == "val" for s in ss)
    return train, val, sorted(test)


# ---------------------------------------------------------------------------
# Tip labels
# ---------------------------------------------------------------------------

TIP_FORMATS = ("tipbox", "pose")

# annotations.jsonl "source" value meaning every tip in the frame was clicked
# by a person. Records without a source predate the field: some of their
# tips are the centre of an auto-accepted model box, and nothing tells which.
TRUSTED_SOURCE = "click"


def latest_annotations(records, trusted_only=True):
    """Reduce annotation records to the newest usable one per frame.

    Args:
        records: iterable of dicts from annotations.jsonl, in file order.
        trusted_only: keep a frame only if its newest record has
            source == "click".

    Returns:
        dict stem -> list of dart dicts ({"tip_x", "tip_y", "segment"}).
    """
    latest = {}
    for rec in records:
        latest[rec["filename"].rsplit(".", 1)[0]] = rec
    out = {}
    for stem, rec in latest.items():
        if "darts" not in rec:
            continue
        if trusted_only and rec.get("source") != TRUSTED_SOURCE:
            continue
        out[stem] = rec["darts"]
    return out


def _clip01(v):
    return min(1.0, max(0.0, v))


def tipbox_line(tip_x, tip_y, img_w, img_h, box_frac):
    """YOLO detect label: a small square box centred on the tip.

    The box centre IS the tip, so the box-regression loss directly trains tip
    position. The side is box_frac of the image width, clipped to the image
    symmetrically so the centre never moves.
    """
    want = box_frac * img_w / 2.0
    half_x = max(1.0, min(want, tip_x, img_w - tip_x))
    half_y = max(1.0, min(want, tip_y, img_h - tip_y))
    return (f"0 {_clip01(tip_x / img_w):.6f} {_clip01(tip_y / img_h):.6f} "
            f"{2 * half_x / img_w:.6f} {2 * half_y / img_h:.6f}")


def pose_line(tip_x, tip_y, img_w, img_h, box):
    """YOLO pose label: dart box (cx, cy, w, h normalised) + one tip keypoint."""
    cx, cy, bw, bh = box
    return (f"0 {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f} "
            f"{_clip01(tip_x / img_w):.6f} {_clip01(tip_y / img_h):.6f} 2")


def radial_box(tip_x, tip_y, img_w, img_h, away_frac, toward_frac, lateral_frac):
    """Fallback dart box for the pose format: extend from the tip away from
    the image centre (darts fan outward from the board middle).

    Returns (cx, cy, w, h) normalised.
    """
    dx, dy = img_w / 2.0 - tip_x, img_h / 2.0 - tip_y
    dist = (dx * dx + dy * dy) ** 0.5
    dx, dy = (dx / dist, dy / dist) if dist > 1 else (0.0, -1.0)
    px, py = -dy, dx
    away, toward, lat = away_frac * img_w, toward_frac * img_w, lateral_frac * img_h
    xs = [tip_x + dx * toward, tip_x - dx * away, tip_x + px * lat, tip_x - px * lat]
    ys = [tip_y + dy * toward, tip_y - dy * away, tip_y + py * lat, tip_y - py * lat]
    x1, x2 = max(0.0, min(xs)), min(float(img_w), max(xs))
    y1, y2 = max(0.0, min(ys)), min(float(img_h), max(ys))
    return ((x1 + x2) / (2 * img_w), (y1 + y2) / (2 * img_h),
            (x2 - x1) / img_w, (y2 - y1) / img_h)


def match_boxes(tips_norm, boxes, margin=0.003):
    """Pair each tip with an existing label box that contains it.

    Args:
        tips_norm: list of normalised (x, y).
        boxes: list of (cx, cy, w, h) normalised.

    Returns:
        list aligned with tips_norm: the matched box, or None.
    """
    free = list(range(len(boxes)))
    out = []
    for tx, ty in tips_norm:
        hit = None
        for i in free:
            cx, cy, bw, bh = boxes[i]
            if abs(tx - cx) <= bw / 2 + margin and abs(ty - cy) <= bh / 2 + margin:
                hit = i
                break
        if hit is None:
            out.append(None)
        else:
            free.remove(hit)
            out.append(boxes[hit])
    return out


def summarize_split(train, val, test, groups):
    """Return a dict of frame and round counts per split, for printing."""
    out = {}
    for name, stems in (("train", train), ("val", val), ("test", test)):
        out[name] = (len(stems), len({groups[s] for s in stems}))
    return out


def count_leaks(train, val, groups):
    """Number of rounds that appear on both sides of a split (should be 0)."""
    return len({groups[s] for s in train} & {groups[s] for s in val})


def class_round_counts(stems, groups, stem_classes):
    """Counter: class -> number of distinct rounds containing it."""
    seen = defaultdict(set)
    for s in stems:
        for c in stem_classes.get(s, ()):
            seen[c].add(groups[s])
    return Counter({c: len(g) for c, g in seen.items()})
