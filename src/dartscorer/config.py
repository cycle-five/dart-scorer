"""
config.py — Tunable constants for the webcam dart scoring system.

All file paths are resolved relative to the project root (the directory
containing this file) so the project can be run from any working directory.
"""

import os
import cv2
from pathlib import Path

# ---------------------------------------------------------------------------
# Project root — every path below is anchored here
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(os.path.dirname(__file__)).parent.parent

# ---------------------------------------------------------------------------
# Camera
# ---------------------------------------------------------------------------

# The dartboard camera is found by NAME, never by /dev/videoN: device numbers
# reshuffle whenever a camera (or the OBS virtual camera) comes or goes.
# Any substring of the name V4L2 reports, case-insensitive.
CAMERA_NAME = "C950"

# Set DARTSCORER_CAMERA=/dev/videoN to force a specific device for one run.
CAMERA_DEVICE_ENV = "DARTSCORER_CAMERA"


def list_cameras(sysfs_root="/sys/class/video4linux"):
    """Return [(device_path, name)] for V4L2 capture nodes.

    Each USB camera exposes several nodes; only index 0 delivers frames.
    """
    out = []
    root = Path(sysfs_root)
    if not root.is_dir():
        return out
    for node in sorted(root.glob("video*"), key=lambda p: int(p.name[5:] or 0)):
        try:
            if (node / "index").read_text().strip() != "0":
                continue
            out.append((f"/dev/{node.name}", (node / "name").read_text().strip()))
        except (OSError, ValueError):
            continue
    return out


def resolve_camera_device(name=None, sysfs_root="/sys/class/video4linux", env=None):
    """Find the dartboard camera's device path by name.

    Raises:
        LookupError: no camera, or more than one, matches. The message lists
            the cameras that are present.
    """
    env = os.environ if env is None else env
    forced = env.get(CAMERA_DEVICE_ENV)
    if forced:
        return forced
    name = name or CAMERA_NAME
    cameras = list_cameras(sysfs_root)
    hits = [dev for dev, cam in cameras if name.lower() in cam.lower()]
    if len(hits) == 1:
        return hits[0]
    present = ", ".join(f"{dev} ({cam})" for dev, cam in cameras) or "none"
    problem = "No camera" if not hits else "More than one camera"
    raise LookupError(
        f"{problem} matching '{name}'. Present: {present}. "
        f"Plug in the dartboard camera, change config.CAMERA_NAME, "
        f"or set {CAMERA_DEVICE_ENV}=/dev/videoN.")

# Capture resolution — 1024x576 MJPG is near 1:1 with YOLO's 640px input.
# The eMeet C950 sensor upscales to 1080p with no real detail gain.
CAMERA_WIDTH = 1024
CAMERA_HEIGHT = 576

# ---------------------------------------------------------------------------
# Data / calibration file paths
# ---------------------------------------------------------------------------

# OpenCV camera-intrinsics (lens distortion) produced by checkerboard calibration
LENS_PARAMS_PATH = PROJECT_ROOT / "data" / "lens_params.npz"

# Homography matrix that maps the distortion-corrected frame to the canonical
# top-down dartboard view
BOARD_HOMOGRAPHY_PATH = PROJECT_ROOT / "data" / "board_homography.npz"

# Crop region (x, y, w, h) saved by calibrate.py --crop
# Applied before all processing to reduce frame to just the dartboard area
CROP_ROI_PATH = PROJECT_ROOT / "data" / "crop_roi.npz"

# ---------------------------------------------------------------------------
# Training data
# ---------------------------------------------------------------------------

# Current dataset version — all collection and training uses this path.
DATASET_VERSION = "v3"
DATASET_DIR = PROJECT_ROOT / "data" / DATASET_VERSION
DATASET_IMAGES_DIR = DATASET_DIR / "images"
DATASET_LABELS_DIR = DATASET_DIR / "labels"
DATASET_YAML_PATH = DATASET_DIR / "dataset.yaml"
DATASET_ANNOTATIONS_PATH = DATASET_DIR / "annotations.jsonl"


def training_frame_stem(timestamp_ms, undistorted, width, height):
    """Build a training frame filename stem (no extension).

    Format: YYYYMMDD_HHMMSS_fff_{undistort|raw}_{W}x{H}
    Timestamps are unique — no frame counter needed.

    Args:
        timestamp_ms: time.time() * 1000 or similar epoch milliseconds.
        undistorted: bool — whether lens undistortion was applied.
        width: frame width in pixels.
        height: frame height in pixels.

    Returns:
        Filename stem string, e.g. "20260325_143052_123_undistort_674x569"
    """
    import time as _time

    t = timestamp_ms / 1000.0
    lt = _time.localtime(t)
    ms = int(timestamp_ms % 1000)
    distort_tag = "undistort" if undistorted else "raw"
    return (
        f"{_time.strftime('%Y%m%d_%H%M%S', lt)}_{ms:03d}_{distort_tag}_{width}x{height}"
    )


# ---------------------------------------------------------------------------
# Checkerboard calibration
# ---------------------------------------------------------------------------

# Number of *inner* corner intersections (columns, rows) on the calibration
# checkerboard — not the number of squares
CHECKERBOARD_SIZE = (9, 6)

# Physical size of each checkerboard square in millimetres; used to recover
# real-world scale for the lens-distortion model
CHECKERBOARD_SQUARE_SIZE = 25.0  # mm

# Minimum number of accepted checkerboard frames required before the
# calibration is considered valid
MIN_CALIBRATION_FRAMES = 20

# Minimum time in seconds that must elapse between successive automatic
# frame captures during the calibration procedure
CALIBRATION_DELAY = 1.0  # seconds

# ---------------------------------------------------------------------------
# Dartboard geometry  (WDF standard dimensions, all in millimetres unless
# noted)
# ---------------------------------------------------------------------------

# WDF standard ring radii — measured to wire BASE (board surface).
INNER_BULL_RADIUS = 6.35  # mm
OUTER_BULL_RADIUS = 15.9  # mm
TRIPLE_INNER_RADIUS = 99.0  # mm
TRIPLE_OUTER_RADIUS = 107.0  # mm
DOUBLE_INNER_RADIUS = 162.0  # mm
DOUBLE_OUTER_RADIUS = 170.0  # mm


# Side length of the square canonical top-down image in pixels.
# Chosen so that 1 pixel ≈ 1 mm at the board surface, giving
# CANONICAL_DIAMETER = 2 × DOUBLE_OUTER_RADIUS = 340 px.
CANONICAL_DIAMETER = 340  # pixels

# Pixel coordinates of the bullseye in the canonical top-down view
CANONICAL_CENTER = (170, 170)  # (x, y) pixels

# ---------------------------------------------------------------------------
# Sector order
# ---------------------------------------------------------------------------

# Standard dartboard sector sequence, listed clockwise starting from the top
# (12 o'clock position).  There are 20 sectors; index 0 is the topmost sector.
SECTOR_ORDER = [20, 1, 18, 4, 13, 6, 10, 15, 2, 17, 3, 19, 7, 16, 8, 11, 14, 9, 12, 5]

# ---------------------------------------------------------------------------
# Board geometry (derived constants)
# ---------------------------------------------------------------------------

# A standard dartboard has 20 sectors, each spanning 18° (360/20).
NUM_SECTORS = 20
SECTOR_SPAN_DEG = 360.0 / NUM_SECTORS  # 18°
SECTOR_BOUNDARY_OFFSET = SECTOR_SPAN_DEG / 2  # 9° — half-sector for boundary alignment

# ---------------------------------------------------------------------------
# Bounding box expansion (auto_expand_bbox)
# ---------------------------------------------------------------------------

# Resolution-relative fractions for expanding a tip coordinate to a full-dart
# bounding box. Expressed as fractions of frame width (or height for lateral),
# calibrated at 1371x1080 where 80/15/25/60 px worked well.
BBOX_EXPAND_AWAY_FRAC = 0.0584  # fraction of frame width (shaft + flights)
BBOX_EXPAND_TOWARD_FRAC = 0.0109  # fraction of frame width (tip margin)
BBOX_EXPAND_LATERAL_FRAC = 0.0231  # fraction of frame height (perpendicular)
BBOX_MIN_SIZE_FRAC = 0.0438  # fraction of frame width (minimum box side)

# ---------------------------------------------------------------------------
# Classification confidence
# ---------------------------------------------------------------------------

# Wire proximity model — both sector and ring confidence use physical
# distance in mm from the nearest wire.  Sector angular distance is
# converted to arc length at the dart's radius so both axes are in the
# same units.  Wire width is ~1.6mm (SWB standard).
RING_MARGIN_MM = 3.0  # mm — ring boundary tolerance for candidates
WIRE_CONF_DIVISOR_MM = 3.0  # mm — confidence = min(dist / divisor, 1.0)
WIRE_AMBIGUITY_THRESHOLD_MM = 3.0  # mm — arc-length threshold for sector candidates

# Geo-confidence thresholds used for display markers and debug color-coding.
GEO_CONF_HIGH = 0.75  # above this: confident (green)
GEO_CONF_MODERATE = 0.4  # above this: moderate (yellow), below: ambiguous (red)

# ---------------------------------------------------------------------------
# YOLO defaults
# ---------------------------------------------------------------------------

YOLO_DEFAULT_CONF = 0.25  # detection confidence threshold
YOLO_DEFAULT_IOU = 0.45  # NMS IoU threshold

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

# Weights are named explicitly. Nothing picks "the newest file in runs/":
# that once selected a 250-image warm-up model for live scoring.

# Tip model: one class ("dart"), finds the tip; the homography scores it.
TIP_DATASET_DIR = PROJECT_ROOT / "data" / "tip"
TIP_RUNS_DIR = PROJECT_ROOT / "runs" / "tip"
TIP_RUN_NAME = "darttip"
TIP_WEIGHTS_PATH = TIP_RUNS_DIR / TIP_RUN_NAME / "weights" / "best.pt"

# Files beside published weights, and where they are published.
TRAINED_ON_NAME = "trained_on.json"
EVAL_JSON_NAME = "eval.json"
WEIGHTS_INFO_NAME = "weights.json"
HF_REPO_ID = "cyclefive/dart-tip"
PROJECT_URL = "https://github.com/cycle-five/dart-scorer"

# Segment model: 62 classes, predicts the segment directly from appearance.
SEGMENT_WEIGHTS_PATH = PROJECT_ROOT / "runs" / "detect" / "dartscorer" / "weights" / "best.pt"

# Side of the square training box centred on each tip, as a fraction of image
# width (~31 px on a 625 px crop).
TIP_BOX_FRAC = 0.05

# NMS IoU for the tip model: two boxes overlapping more than this are one
# dart. Measured on 91 held-out frames (181 darts):
#   0.7 -> 170 found, 6 false (two of them a second box 4-5 px from a real tip)
#   0.5 -> 170 found, 4 false (those two gone)
# The price: at 0.5, two tips within about 10 px (7 mm) are reported as one.
TIP_NMS_IOU = 0.5

# ---------------------------------------------------------------------------
# Scorer state machine
# ---------------------------------------------------------------------------

# Number of consecutive empty frames before darts are considered removed
EMPTY_FRAME_REMOVAL_THRESHOLD = 10
# The same when the only boxes left are on places of removed darts. Much longer
# (about 3 s at 30 fps): such a box may be a dart that is still in the board.
IGNORED_BOX_REMOVAL_FRAMES = 90

# A detection is only scored once it has stayed put for this many consecutive
# frames. A dart in flight, or its flights fluttering after impact, shows up
# for a frame or two and must not be locked in as a score.
SCORER_CONFIRM_FRAMES = 6
# ...moving no more than this between those frames (pixels).
SCORER_CONFIRM_RADIUS_PX = 4.0
# A dart already scored is assumed to be the detection within this distance
# (pixels). Kept tight so a mis-scored dart cannot absorb a real one elsewhere.
SCORER_MATCH_RADIUS_PX = 12.0
# Confidence floor for the extra look when the player forces a dart the scorer
# missed. A weaker box opens the typed prompt instead. It was 0.02 until
# 0.12.1: both darts forced from a box below 0.15 were ghosts on another
# dart's barrel and had to be corrected.
FORCE_DART_CONF = 0.2
FORCE_DART_COOLDOWN_S = 1.5   # SPACE is ignored this long after the last SPACE press (held key, double tap)
# A box cut off by the picture's edge AND lying beyond the board's rim is not a
# dart: where the crop cuts through the rim the tip model sees a dart that is
# not there (0.26-0.55 confidence on an empty board, 2026-12-12; the same spot
# in an older crop, 2026-11-30). Confidence does not separate these from real
# darts, which go as low as 0.27. Measured on the 2279 darts recorded before:
# 3 boxes were cut off beyond the rim (all phantoms, 238-239 mm out) and 2 were
# cut off on the board (both real, 201-203 mm out, top of the number ring).
# The cost: a dart in the wall within half a box of the picture's edge is not
# counted.
BOARD_RIM_RADIUS_MM = 225.5   # outer edge of a standard 451 mm board
EDGE_BOX_MARGIN_PX = 1.0      # a box this close to the picture's edge is cut off
# Known limit: the detector itself cannot report two tips closer than about
# 10 px (7 mm) — its overlap suppression (TIP_NMS_IOU) merges them — so a dart
# landing on top of another is not seen as a second dart. Measured on 305
# clicked darts: one pair that close. Telling such darts apart needs the
# before/after frame difference, not a smaller radius.

# --- Whole darts: a second model that finds each dart as a box with its tip
# and tail (wholedarts.py). Distances are in picture pixels.
WHOLE_CONF = 0.25             # confidence floor for whole darts
WHOLE_NMS_IOU = 0.95          # overlap suppression for whole darts
WHOLE_SAME_TAIL_PX = 12.0     # tails this close are one dart
WHOLE_TWIN_TIP_PX = 8.0       # tips this close and ...
WHOLE_TWIN_TAIL_PX = 25.0     # ... tails this close are one dart
WHOLE_PAIR_PX = 15.0          # a tip this close to a dart's tip end is its tip
WHOLE_LONE_TIP_CONF = 0.6     # a tip with no whole dart must be this sure
WHOLE_LONE_APART_PX = 12.0    # ... and further than this from every other dart
WHOLE_HIDDEN_FRAMES = 30      # pictures in a row before a hidden dart is scored
WHOLE_GUESS_PX = 30.0         # how far off a guessed tip can be
WHOLE_MISSED_FRAMES = 2       # pictures a waiting dart with a tail may be missing
WHOLE_STILL_TAIL_PX = 8.0     # ... and how far its tail may move while waiting
# A dart's tail as seen from its tip: how far, and in which direction
# (degrees below level, to the right). A lone tip can find its dart by these.
WHOLE_LENGTH_PX = (60.0, 195.0)
WHOLE_USUAL_LENGTH_PX = 118.0
WHOLE_LEAN_DEG = 36.0
WHOLE_LEAN_WITHIN_DEG = 40.0
WHOLE_GHOST_PX = 20.0         # a guess this close to a seen tip is no other dart
WHOLE_JOIN_PX = 60.0          # a tail joins a tip only to a guess this close to it

# BGR color for each dart ordinal (1st, 2nd, 3rd)
DART_ORDINAL_COLORS = {
    1: (0, 255, 0),  # green
    2: (0, 255, 255),  # yellow
    3: (0, 0, 255),  # red
}

# ---------------------------------------------------------------------------
# Board effects (overlay drawn on the live picture)
# ---------------------------------------------------------------------------

# BGR fill colour per cell kind: warm for the valuable beds, calmer for singles.
FX_RING_COLORS = {
    "triple": (0, 70, 255),
    "bull": (0, 30, 255),
    "outer_bull": (0, 160, 255),
    "double": (230, 40, 255),
    "inner_single": (255, 140, 0),
    "outer_single": (255, 140, 0),
}
FX_HIT_ALPHAS = (0.62, 0.80, 0.94)  # 1, 2, 3+ darts in one cell
FX_HALO_MM = 2.5  # soft glow spilling past the wires (blur sigma)
FX_HALO_STRENGTH = 0.8  # halo opacity relative to the fill
FX_OUTLINE_PX = 2
FX_OUTLINE_ALPHA = 0.95
FX_OUTLINE_LIGHTEN = 0.55  # outline colour: the fill colour this far toward white
FX_PULSE_SECONDS = 0.45  # a new dart's extra glow fades over this long
FX_PULSE_EXTRA_ALPHA = 0.30
FX_REFRESH_SECONDS = 0.3  # how often the scorer re-reads the round

# Round-total flash
FX_FLASH_SECONDS = 2.6  # total time on screen
FX_FLASH_IN_SECONDS = 0.25  # scale-in
FX_FLASH_OUT_SECONDS = 0.5  # fade-out at the end
FX_FONT_PATH = None  # set to a .ttf/.otf path to force a font
FX_TIERS = {  # name: (fraction of frame height for the text, BGR fill)
    "low": (0.22, (235, 235, 235)),  # under 60
    "good": (0.26, (120, 230, 120)),  # 60-99
    "ton": (0.30, (60, 200, 255)),  # 100-139
    "high": (0.34, (60, 130, 255)),  # 140-179
    "max": (0.40, (60, 60, 255)),  # 180
}

# ---------------------------------------------------------------------------
# Stream overlay (browser-source pages served by the scorer)
# ---------------------------------------------------------------------------

OVERLAY_JPEG_QUALITY = 85
OVERLAY_HEARTBEAT_SECONDS = 10.0  # state stream keep-alive interval
OVERLAY_ARC_STEP_DEG = 1.5  # arc resolution of the cell outlines sent to the page
# Where the picture is cut: about 6 mm inside the rim of a standard board (451 mm across, rim at 225.5),
# because the calibration is fitted out to the double wire and is a few mm out this far from it; a sliver
# of wall shows more than a few mm of black border lost. Raise it to cut looser, lower it to cut tighter.
OVERLAY_BOARD_EDGE_MM = 219.0
OVERLAY_EDGE_FEATHER_MM = 2.0  # width of the soft edge of the picture's mask
OVERLAY_CUT_WAIT_MS = 300  # how long a page waits for a new dart's cut-out or colours

# ---------------------------------------------------------------------------
# The picture kept of each round (roundpicture.py)
# ---------------------------------------------------------------------------

ROUND_PICTURE_STILL_SECONDS = 1.0  # unchanged this long before it may be kept
ROUND_PICTURE_WIDTH = 150  # pictures are compared in grey, this wide
ROUND_PICTURE_LEVEL = 20  # a point has changed when it differs by more than this
ROUND_PICTURE_POINTS = 20  # this many changed points make a different picture

# ---------------------------------------------------------------------------
# The darts cut out of the picture (dartcut.py); pixels of the cropped picture
# ---------------------------------------------------------------------------

CUT_LEVEL = 20  # a pixel differs from the empty board by more than this in some channel
CUT_SHAFT_LEVEL = 10  # the level along a dart's own line, where its thin shaft lies
CUT_SHAFT_HALF_PX = 6  # half the width of that corridor
CUT_REACH_PX = 150  # a changed patch at a dart is shown this far from its tip
CUT_TAIL_REACH_PX = 140  # a tail is looked for only this near the tip
CUT_TAIL_CONE_DEG = 35  # and only this far off the usual lean
CUT_NEAR_FLIGHT_PX = 34  # colours are read within half of this of the flight point
CUT_FLIGHT_AT = 0.84  # where the flight is, from tip (0) to tail (1)
CUT_USUAL_LEAN_MM = (95.0, 70.0)  # tip to tail of a dart nothing is known of: x right, y down
EMPTY_BOARD_STILL_SECONDS = 1.0  # no dart and unchanged this long: the empty board
EMPTY_BOARD_NEW_SHARE = 0.25  # in one clear spell, renewed only when more of the picture changed

# ---------------------------------------------------------------------------
# Video trigger
# ---------------------------------------------------------------------------

VIDEO_TRIGGER_THUMB_SIZE = (160, 120)  # downsampled frame size
VIDEO_TRIGGER_CELL_THRESHOLD = 15  # per-pixel diff threshold
VIDEO_TRIGGER_SUPPRESS_CALM = 15  # calm frames to exit PULL_DARTS
VIDEO_TRIGGER_COOLDOWN = 1.5  # seconds between triggers
VIDEO_TRIGGER_WARMUP = 5.0  # warmup period in seconds
VIDEO_TRIGGER_HISTORY_MAX = 200  # rolling diff history buffer

# ---------------------------------------------------------------------------
# Homography guessing tolerances (collect.py annotation helper)
# ---------------------------------------------------------------------------

# Generous radial tolerances (mm) for segment guessing from click position.
# Clicking precision at ring boundaries is inherently imprecise.
GUESS_BULL_TOLERANCE = 2  # mm added to bull radii
GUESS_TRIPLE_TOLERANCE = 5  # mm tolerance around triple ring
GUESS_DOUBLE_TOLERANCE_INNER = 5  # mm inside double ring
GUESS_DOUBLE_TOLERANCE_OUTER = 10  # mm outside double ring
GUESS_MISS_TOLERANCE = 10  # mm beyond double outer = miss

# ---------------------------------------------------------------------------
# Detection constants
# ---------------------------------------------------------------------------

# Minimum per-pixel intensity difference (0–255) between the current frame
# and the background model for a pixel to be classified as "changed".
# Raised from 30 to reject wire reflections and camera sensor noise.
DIFF_THRESHOLD = 51

# Minimum contour area in pixels for a detected blob to be considered a
# potential dart tip.  At 1080p a dart shaft produces a blob of ~300–2000 px²;
# wire glints are typically < 200 px².
MIN_BLOB_AREA = 150  # pixels²

# Maximum contour area in pixels; blobs larger than this are rejected as
# environmental noise or large motion events (e.g. a hand passing through)
MAX_BLOB_AREA = 4500  # pixels²

# Number of consecutive frames a candidate blob must appear in before it is
# accepted as a real dart.  Wire noise can persist for a few frames due to
# camera auto-exposure adjustments, so require more frames.
PERSISTENCE_FRAMES = 4  # frames

# Maximum distance (pixels) between blob centroids to merge them into one
# dart.  Dart shafts and flights often appear as separate blobs; merging
# prevents double-counting and ensures the tip is found on the shaft, not
# the flight.
BLOB_MERGE_DISTANCE = 150  # pixels

# Gaussian blur kernel size (must be odd).  Applied to both background and
# current frame before differencing to suppress wire detail and sensor noise.
BLUR_KSIZE = 3

# Morphological opening kernel size (must be odd).  Removes small noise
# speckles (wire glints) from the diff mask.
OPEN_KSIZE = 3

# Morphological closing kernel size (must be odd).  Fills gaps within
# dart-shaped blobs in the diff mask.
CLOSE_KSIZE = 19

# Number of frames kept in the rolling buffer used to compute the median
# background image.  Larger values produce a more stable background at the
# cost of slower adaptation to slow illumination changes.
BACKGROUND_HISTORY = 30  # frames

# Mean frame-to-frame intensity change (across all pixels) that triggers a
# "lighting shift" event, causing the background model to be reset.
ILLUMINATION_CHANGE_THRESHOLD = 20.0  # mean pixel intensity units (0–255)

# Number of frames to ignore after a motion event before resuming background
# model updates, preventing motion blur from corrupting the background.
MOTION_COOLDOWN_FRAMES = 5  # frames

# ---------------------------------------------------------------------------
# ROI (Region of Interest) cropping
# ---------------------------------------------------------------------------

# Pixels of padding around the board bounding box when cropping the
# undistorted frame to just the dartboard region.  Keeps a margin so darts
# at the outer edge are not clipped.
ROI_PADDING = 60  # pixels

# ---------------------------------------------------------------------------
# Game constants
# ---------------------------------------------------------------------------

# Default game mode at startup.  None means the system runs in raw-detection
# mode without enforcing any game rules.
DEFAULT_GAME = None

# Checkout / start-score variants that the game engine supports
SUPPORTED_GAMES = [301, 501]

# ---------------------------------------------------------------------------
# CSV logging
# ---------------------------------------------------------------------------

# Path to the CSV file where every detected dart throw is appended for
# offline review and model training
LOG_FILE = PROJECT_ROOT / "data" / "detections.csv"

# Dart record (SQLite) and the page that edits it
RECORD_DB_PATH = PROJECT_ROOT / "data" / "dartscorer.db"
RECORD_FRAMES_DIR = PROJECT_ROOT / "data" / "frames"
RECORD_LABELS_NAME = "play_labels.jsonl"
RECORD_LABELS_PATH = RECORD_DB_PATH.parent / RECORD_LABELS_NAME
LABEL_MATCH_MAX_FRAC = 0.06  # of the picture width: a click pairs with a model tip this close
DART_LABELS_NAME = "dart_labels.jsonl"
LABEL_MAX_DARTS = 12
GUESS_COUNTS_SECONDS = 300.0  # a tip nobody can see is known only while throwing: later guesses do not train

# Automatic labels (autolabels.py): both files sit beside the record. Distances are
# picture pixels.
AUTO_LABELS_NAME = "auto_labels.jsonl"
AUTO_ANSWERS_NAME = "auto_answers.jsonl"
AUTO_LOCK_NAME = "autolabel.lock"  # held for a run: two would pay twice
AUTO_PROPOSE_CONF = 0.2  # low, so that the tip model misses little
AUTO_SAME_PROPOSAL_PX = 7.0  # two models' proposals this close are one
AUTO_SAME_SPOT_PX = 3.5  # proposals on a round's pictures this close are one spot
# A tip this close to a click, or to one the picture itself proposed, is that dart
# (the model was up to 5.5 px off a click)
AUTO_SAME_DART_PX = 6.0
AUTO_AGREE_PX = 3.0  # a checker's point this close to the model's agrees
AUTO_SURE_CONF = 0.6  # at or above this a checker's "no" does not settle a spot
AUTO_COVERED_DIFF = 22.0  # mean difference around a tip that means it is covered
AUTO_COVERED_HALF_PX = 7  # half the side of the patch compared
AUTO_COVERED_DROP_PX = 20.0  # an unsettled spot this near a covered tip is dropped
AUTO_LIST_MAX = 30  # rounds the Label page lists as needing the owner
AUTO_LIMIT_USD = 5.0  # a run's spending limit unless one is given
AUTO_SAMPLE_NAME = "auto_sample.jpg"  # random results of a run, beside the record
AUTO_SAMPLE_COUNT = 20  # pictures on it at most
AUTO_FIRST_MODEL = "claude-haiku-5-5"  # looks at every spot, and counts
AUTO_SECOND_MODEL = "claude-sonnet-5-6"  # looks again at what the first left open
# $ per million tokens in / out, checked 2026-12-24
AUTO_PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-6": (2.00, 10.00)}
# a question's measured cost, for the estimate, and the share that needs a second look
AUTO_TYPICAL_USD = {"first": 0.0005, "second": 0.0073, "count": 0.0005}
AUTO_SECOND_SHARE = 0.35
AUTO_PARALLEL = 12  # questions in flight at once
WEB_PORT = 8766

# ---------------------------------------------------------------------------
# Debug
# ---------------------------------------------------------------------------

# Set to True to enable verbose console output, intermediate frame windows,
# and other developer aids.  Keep False in production.
DEBUG = True

# ---------------------------------------------------------------------------
# Fonts
# ---------------------------------------------------------------------------
# Path to the TTF font file used for rendering text overlays on frames.
DEFAULT_FONT = cv2.FONT_HERSHEY_SIMPLEX


# ---------------------------------------------------------------------------
# Picture check
# ---------------------------------------------------------------------------
PICTURE_CHECK_SECONDS = 5.0        # how often the scorer measures the picture
PICTURE_CHECK_STRIKES = 3          # consecutive bad (or clean) measurements before a warning shows (or clears)
PICTURE_MOVED_MM = 1.0             # median ring error above this: the board has moved
PICTURE_RING_POINTS_SHARE = 0.5    # ring edge points below this share of the baseline: moved
PICTURE_RING_POINTS_FLOOR = 400    # the same limit when the calibration has no baseline
PICTURE_MIN_RING_POINTS = 30       # fewer edge points than this: no ring error is reported
PICTURE_LIGHT_BAND = 0.25          # brightness outside baseline * (1 +/- this)
PICTURE_COLOUR_SHARE = 0.75        # colour strength below this share of baseline
PICTURE_FOCUS_SHARE = 0.60         # sharpness below this share of baseline


# ---------------------------------------------------------------------------
# Snapshot store
# ---------------------------------------------------------------------------
STORE_REMOTES_PATH = PROJECT_ROOT / "store.toml"
STORE_INDEX_PATH = PROJECT_ROOT / ".store-index.json"
STORE_SETTLE_SECONDS = 10.0        # a picture or sound modified more recently than this waits for the next snapshot
STORE_WRITE_ONCE_SUFFIXES = (".png", ".jpg", ".jpeg", ".wav")
STORE_BATCH_BYTES = 256 * 1024 * 1024   # pictures and sound are copied and sent in batches of about this size

# Root-relative glob patterns; a directory contributes every file under it.
STORE_INCLUDE = (
    "data/v3/images",
    "data/v3/labels",
    "data/v3/annotations.jsonl",
    "data/v3/unlabeled.jsonl",
    "data/frames",
    "data/play_labels.jsonl",
    "data/dart_labels.jsonl",
    "data/auto_labels.jsonl",
    "data/auto_answers.jsonl",
    "data/audio",
    "data/verified",
    "data/verified.jsonl",
    "data/detections.csv",
    "data/board_homography*.npz",
    "data/crop_roi*.npz",
    "data/lens_params.npz",
    TIP_WEIGHTS_PATH.relative_to(PROJECT_ROOT).as_posix(),
    SEGMENT_WEIGHTS_PATH.relative_to(PROJECT_ROOT).as_posix(),
)
# Rebuilt from the above, or live files the store copies itself.
STORE_EXCLUDE = (
    "data/tip",
    "data/v3/train",
    "data/v3/val",
    "data/v3/_balanced",
    "data/v3/_focused",
    "*.cache",
    "data/v3/dataset.yaml",
    "data/demo",
    "data/dartscorer.db*",
    "data/frames/*.tmp",     # a round picture being written
)
