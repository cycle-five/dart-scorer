#!/usr/bin/env python3
"""Preview the stream overlay pages with no camera.

    uv run python scripts/preview_overlay.py [--frame F --calibration C] [--port 8799]
        [--scene NAME | --loop] [--segments t20,s5,d16] [--shots DIR] [--shot-wait MS]

Serves /overlay, /overlay/neon and /overlay/score from a real LiveHub fed a saved
picture (or a drawn board when no --frame is given, with drawn darts in it so
that the real cut and colours run) and scripted rounds. Default: hold one
scene and print the page URLs. --loop: play every scene, forever. --shots DIR:
take a headless-browser screenshot of each planned moment (the pages freeze at
?still=<ms>) and exit. Nothing here touches the real record or the camera.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preview_fx import build_darts  # noqa: E402

from dartscorer import config  # noqa: E402
from dartscorer.board import BoardMapping, load_board_mapping  # noqa: E402
from dartscorer.boardfx import cell_polygon_mm  # noqa: E402
from dartscorer.classes_v2 import segment_shorthand  # noqa: E402
from dartscorer.live import LiveHub  # noqa: E402
from dartscorer.record import Record  # noqa: E402
from dartscorer.webapp import make_server  # noqa: E402

SCENES = {
    "empty": {"darts": [], "end": None},
    "one": {"darts": ["t20"], "end": None},
    "three": {"darts": ["t20", "s20", "s5"], "end": None},
    "ton": {"darts": ["t20", "s20", "s20"], "end": None},
    "high": {"darts": ["t20", "t20", "s20"], "end": None},
    "max": {"darts": ["t20", "t20", "t20"], "end": None},
    "spread": {"darts": ["d16", "s11", "db"], "end": None},
    "miss": {"darts": ["s1", "m", "sb"], "end": None},
    "short": {"darts": ["s19", "t19"], "end": "pulled"},
    # each shaft lies on the next dart's tip: placed by hand, in board mm
    "inline": {"darts": ["t12", "s5", "s1"], "end": None,
               "at": [(-60.0, -80.0), (-23.8, -53.3), (12.4, -26.6)], "lean": [0, 0, 0]},
    "dark": {"darts": ["s20", "t19", "d6"], "end": None, "flights": "dark"},
    # the second dart was added by hand (no place), the third is partly covered
    "typed": {"darts": ["t20", "s5", "s11"], "end": None, "typed": [1], "hidden": [2]},
}

_PX_PER_MM = 1.4
_BLACK, _CREAM, _RED, _GREEN, _SURROUND = (20, 20, 20), (200, 225, 235), (40, 40, 200), (60, 140, 40), (45, 40, 35)
_BROWSERS = ("chromium", "google-chrome-stable", "chromium-browser", "google-chrome")
_BOARD_BG, _SCORE_BG = "00000000", "2b2420ff"
_LEANS_DEG = [18, -10, 4]                     # how each drawn dart is turned from the usual lean
_FLIGHTS = {                                  # the two colours of each drawn flight, BGR
    "bright": [[(0, 140, 255), (255, 255, 255)], [(235, 110, 40), (200, 60, 255)],
               [(60, 210, 60), (0, 225, 255)]],
    "dark": [[(62, 62, 62), (74, 74, 74)]] * 3,
}
_APART_DEG = [0, -7, 7]                       # round the board, for darts in one bed
_HOUSE_ROUNDS = [["s20", "s5", "s1"], ["t20", "s19", "s3"], ["d16", "s11", "s14"], ["s20", "t5", "s12"]]


def draw_board(width=632, height=557):
    """A plain dartboard picture and the mapping that places it (for running with no files)."""
    cx, cy = width / 2, height / 2
    ccx, ccy = config.CANONICAL_CENTER
    s = 1 / _PX_PER_MM
    mapping = BoardMapping(np.array([[s, 0, ccx - cx * s], [0, s, ccy - cy * s], [0, 0, 1.0]]))
    frame = np.full((height, width, 3), _SURROUND, np.uint8)

    def fill(ring, number, colour):
        pts = cell_polygon_mm(ring, number, 1.5) + np.array(config.CANONICAL_CENTER, np.float64)
        px = np.asarray(mapping.to_image_many(pts)).reshape(-1, 2)
        cv2.fillPoly(frame, [np.round(px).astype(np.int32)], colour)

    for k, number in enumerate(config.SECTOR_ORDER):
        even = k % 2 == 0
        fill("inner_single", number, _BLACK if even else _CREAM)
        fill("outer_single", number, _BLACK if even else _CREAM)
        fill("double", number, _RED if even else _GREEN)
        fill("triple", number, _RED if even else _GREEN)
    # outer bull is a ring cell (outer then inner outline): fill the disc, then the bull on top
    r = config.OUTER_BULL_RADIUS
    pts = np.array([[ccx + r * np.cos(a), ccy + r * np.sin(a)] for a in np.linspace(0, 2 * np.pi, 72)])
    px = np.asarray(mapping.to_image_many(pts)).reshape(-1, 2)
    cv2.fillPoly(frame, [np.round(px).astype(np.int32)], _GREEN)
    fill("bull", None, _RED)
    return frame, mapping


def scene_darts(scene, mapping):
    """The scene's darts as the record gives them."""
    darts = build_darts(scene["darts"], mapping)
    cx, cy = config.CANONICAL_CENTER
    # two darts cannot share a point: a bed hit again is hit a little to one side
    hits = {}
    for d in darts:
        turn = np.radians(_APART_DEG[hits.get(d["segment"], 0) % len(_APART_DEG)])
        hits[d["segment"]] = hits.get(d["segment"], 0) + 1
        if turn:
            x, y = d["board_x_mm"], d["board_y_mm"]
            x, y = x * np.cos(turn) - y * np.sin(turn), x * np.sin(turn) + y * np.cos(turn)
            tip = mapping.to_image((x + cx, y + cy))
            d.update(board_x_mm=float(x), board_y_mm=float(y), tip_x=float(tip[0]), tip_y=float(tip[1]))
    for d, (x, y) in zip(darts, scene.get("at", [])):
        tip = mapping.to_image((x + cx, y + cy))
        d.update(board_x_mm=x, board_y_mm=y, tip_x=float(tip[0]), tip_y=float(tip[1]))
    for i in scene.get("typed", []):
        if i < len(darts):
            darts[i].update(board_x_mm=None, board_y_mm=None, tip_x=None, tip_y=None)
    return darts


def draw_dart(frame, mapping, dart, lean_deg, colours):
    """Paint a dart from its tip towards its tail, its flight in the two colours."""
    cx, cy = config.CANONICAL_CENTER
    a = np.radians(lean_deg)
    x, y = config.CUT_USUAL_LEAN_MM
    dx, dy = x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)
    tip = np.array([dart["tip_x"], dart["tip_y"]])
    tail = np.array(mapping.to_image((dart["board_x_mm"] + dx + cx, dart["board_y_mm"] + dy + cy)), np.float64)

    def at(t):
        return tuple(int(v) for v in np.round(tip + (tail - tip) * t))

    cv2.line(frame, at(0.0), at(0.8), (175, 175, 180), 3, cv2.LINE_AA)        # point and shaft
    cv2.line(frame, at(0.12), at(0.45), (140, 150, 160), 9, cv2.LINE_AA)      # barrel
    along = np.degrees(np.arctan2(*(tail - tip)[::-1]))
    for half, colour in enumerate(colours):
        cv2.ellipse(frame, at(0.84), (26, 17), along, 180 * half, 180 * half + 180, colour, -1)


class _Picture:
    """What the preview's camera shows: the empty board, or with drawn darts in it."""

    def __init__(self, hub, frame, mapping, paint):
        self.hub, self.empty, self.mapping, self.paint = hub, frame, mapping, paint
        self.frame, self.clear = frame, True
        self.lock = threading.Lock()
        threading.Thread(target=self._feed, name="preview-feed", daemon=True).start()

    def _feed(self):
        while not self.hub.closed:
            with self.lock:       # a picture and the round it shows go to the hub together
                self.hub.frame(self.frame)
                self.hub.board(self.frame, self.clear)
            time.sleep(0.1)

    def _wait(self, ready, what, timeout=10.0):
        end = time.monotonic() + timeout
        while not ready(json.loads(self.hub.wait_state(0, 0)[1])):
            if time.monotonic() > end or self.hub.closed:
                print(f"preview: {what} did not come", file=sys.stderr)
                return
            time.sleep(0.05)

    def wait_empty(self):
        self._wait(lambda s: s["pictures"]["empty"] is not None, "the picture of the empty board")

    def show(self, scene, darts, count=None):
        """Put the first `count` darts of the scene on the board and into the round,
        and wait until the hub has cut them out."""
        darts = darts if count is None else darts[:count]
        frame = self.empty.copy() if self.paint else self.empty
        flights = _FLIGHTS[scene.get("flights", "bright")]
        leans = scene.get("lean", _LEANS_DEG)
        for i, d in enumerate(darts):
            if self.paint and d["tip_x"] is not None and d["segment"] != "MISS":
                draw_dart(frame, self.mapping, d, leans[i % len(leans)], flights[i % len(flights)])
        seen = {darts[i]["id"]: {"tail": None, "hidden": True} for i in scene.get("hidden", []) if i < len(darts)}
        with self.lock:
            self.frame, self.clear = frame, not darts
            self.hub.set_round(darts, seen)
        placed = [d["id"] for d in darts if d["tip_x"] is not None]
        self._wait(lambda s: s["pictures"]["of"] == placed, "the cut")

    def take_darts_out(self):
        with self.lock:
            self.frame, self.clear = self.empty, True


def apply_scene(hub, name, mapping, segments=None):
    """Show a scene now; the previous one is cleared first so they do not bleed."""
    scene = {"darts": list(segments), "end": None} if name == "custom" and segments else SCENES[name]
    picture = getattr(hub, "preview_picture", None)
    if picture is not None:
        picture.wait_empty()
    hub.round_ended(flash=False)
    darts = scene_darts(scene, mapping)
    if picture is None:
        hub.set_round(darts)
    else:
        picture.show(scene, darts)
    if scene["end"] is not None:
        hub.round_ended(flash=scene["end"] == "pulled")
        if picture is not None:
            picture.take_darts_out()


def _fill_record(db_path):
    rec = Record(db_path)
    sid = rec.start_session("preview", "tip")
    for round_ in _HOUSE_ROUNDS:
        rid = rec.start_round(sid)
        for text in round_:
            rec.add_scored_dart(rid, segment=segment_shorthand(text), tip=(100.0, 100.0),
                                yolo_confidence=0.9, geo_confidence=0.9, geo_agrees=True)
    return sid


def start(frame, mapping, port, workdir, paint=False):
    """Serve the pages from a throwaway record and a hub fed `frame` ten times a second.
    paint: draw each scene's darts into the picture (for a picture with none of its own)."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    db_path = workdir / "preview.db"
    session_id = _fill_record(db_path)
    hub = LiveHub(mapping)
    try:
        httpd = make_server(port, db_path, workdir / "frames", live=hub)
    except OSError as e:
        hub.close()
        print(f"cannot listen on port {port}: {e} (is the scorer running?)", file=sys.stderr)
        raise SystemExit(1)
    hub.set_session(session_id)

    hub.preview_picture = _Picture(hub, frame, mapping, paint)
    threading.Thread(target=httpd.serve_forever, name="preview-web", daemon=True).start()
    return httpd, hub


def shot_plan():
    """(file stem, scene, url path, window size or None for twice the picture)."""
    plan = []

    def board(scene, times):
        plan.extend((f"board-{scene}-{t:04d}", scene, f"/overlay?still={t}", None) for t in times)

    def neon(scene, times):
        plan.extend((f"neon-{scene}-{t:04d}", scene, f"/overlay/neon?still={t}", (640, 640)) for t in times)

    def score(scene, times):
        plan.extend((f"score-{scene}-{t:04d}", scene, f"/overlay/score?still={t}", (1200, 360)) for t in times)

    score("empty", [0])  # first: only an untouched hub has no ended round or last total
    board("one", [60, 180, 600, 2000])
    for scene in ("spread", "three", "ton", "high", "max", "short"):
        board(scene, [350, 900, 2400])
    board("one", [350, 900, 2400])
    board("inline", [60, 350, 900, 2400])
    for scene in ("three", "spread"):
        board(scene, [60])
    board("miss", [900])
    if "custom" in SCENES:
        board("custom", [180, 900, 2400])
    for scene in ("one", "three", "max"):
        score(scene, [300, 1500])
    score("short", [1500])
    neon("one", [60, 180, 600, 2000])
    for scene in ("three", "max", "short", "miss", "inline", "dark"):
        neon(scene, [350, 900, 2400])
    return plan


def missing_shots(written):
    """The planned PNG file names that are not among `written`."""
    have = {Path(p).name for p in written}
    return [f"{stem}.png" for stem, *_ in shot_plan() if f"{stem}.png" not in have]


def _find_browser():
    for name in _BROWSERS:
        found = shutil.which(name)
        if found:
            return found
    raise SystemExit("No headless browser found (tried " + ", ".join(_BROWSERS) + ")")


def take_shots(base_url, hub, mapping, picture_size, out_dir, wait_ms=3000):
    """Screenshot every planned moment; returns the PNGs that were written."""
    browser = _find_browser()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pw, ph = picture_size
    written = []
    for stem, scene, path, size in shot_plan():
        w, h = size or (2 * pw, 2 * ph)
        bg = _SCORE_BG if path.startswith("/overlay/score") else _BOARD_BG
        png = out_dir / f"{stem}.png"
        png.unlink(missing_ok=True)
        apply_scene(hub, scene, mapping)
        cmd = [browser, "--headless=new", "--disable-gpu", "--hide-scrollbars",
               f"--window-size={w},{h}", f"--default-background-color={bg}",
               f"--timeout={wait_ms}", f"--screenshot={png}", base_url + path]
        try:
            subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           timeout=wait_ms / 1000 + 30)
        except subprocess.TimeoutExpired:
            print(f"{stem}: browser did not exit in time")
        if png.is_file():
            written.append(png)
            print(png)
        else:
            print(f"{stem}: NO PNG WRITTEN")
    return written


def _loop(hub, mapping, names):
    picture = hub.preview_picture
    picture.wait_empty()
    while True:
        for name in names:
            hub.round_ended(flash=False)
            darts = scene_darts(SCENES[name], mapping)
            for n in range(1, len(darts) + 1):
                picture.show(SCENES[name], darts, n)
                time.sleep(1.5)
            time.sleep(4)
            hub.round_ended(flash=True)
            picture.take_darts_out()
            time.sleep(3)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Preview the stream overlay with no camera")
    ap.add_argument("--frame", type=Path, help="a camera frame (cropped, as the scorer sees it)")
    ap.add_argument("--calibration", type=Path, help="the board calibration .npz")
    ap.add_argument("--port", type=int, default=8799)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--scene", default="three", help="scene to hold (default three)")
    group.add_argument("--loop", action="store_true", help="play every scene, forever")
    ap.add_argument("--segments", help="comma-separated darts for an extra scene named custom")
    ap.add_argument("--shots", type=Path, help="write screenshots of the planned moments here, then exit")
    ap.add_argument("--shot-wait", type=int, default=3000, help="ms the browser waits per shot")
    args = ap.parse_args(argv)

    if (args.frame is None) != (args.calibration is None):
        ap.error("--frame and --calibration go together")
    if args.segments:
        SCENES["custom"] = {"darts": [s.strip() for s in args.segments.split(",")], "end": None}
    if args.scene == "custom" and "custom" not in SCENES:
        raise SystemExit("--scene custom needs --segments (for example --segments t20,s5,d16)")
    if args.scene not in SCENES and args.scene != "custom":
        ap.error(f"unknown scene '{args.scene}' (try {', '.join(SCENES)})")

    if args.frame is not None:
        frame = cv2.imread(str(args.frame)) if args.frame.is_file() else None
        if frame is None:
            raise SystemExit(f"Cannot read the frame {args.frame}")
        mapping = load_board_mapping(args.calibration) if args.calibration.is_file() else None
        if mapping is None:
            raise SystemExit(f"No calibration at {args.calibration}")
    else:
        frame, mapping = draw_board()

    try:
        build_darts([s for sc in SCENES.values() for s in sc["darts"]], mapping)
    except ValueError as e:
        raise SystemExit(str(e))

    failed = False
    with tempfile.TemporaryDirectory() as workdir:
        httpd, hub = start(frame, mapping, args.port, Path(workdir), paint=args.frame is None)
        port = httpd.server_address[1]
        base = f"http://127.0.0.1:{port}"
        try:
            if args.shots is not None:
                h, w = frame.shape[:2]
                shots = take_shots(base, hub, mapping, (w, h), args.shots, args.shot_wait)
                print(f"{len(shots)} of {len(shot_plan())} screenshots in {args.shots}")
                missing = missing_shots(shots)
                if missing:
                    print("missing: " + ", ".join(missing), file=sys.stderr)
                    failed = True
            else:
                print(f"Board:      {base}/overlay\nNeon board: {base}/overlay/neon\n"
                      f"Scoreboard: {base}/overlay/score\nCtrl-C to stop")
                if args.loop:
                    _loop(hub, mapping, list(SCENES))
                else:
                    apply_scene(hub, args.scene, mapping)
                    while True:
                        time.sleep(3600)
        except KeyboardInterrupt:
            pass
        finally:
            hub.close()
            httpd.shutdown()
            httpd.server_close()
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()
