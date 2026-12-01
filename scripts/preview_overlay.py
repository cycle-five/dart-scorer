#!/usr/bin/env python3
"""Preview the stream overlay pages with no camera.

    uv run python scripts/preview_overlay.py [--frame F --calibration C] [--port 8799]
        [--scene NAME | --loop] [--segments t20,s5,d16] [--shots DIR] [--shot-wait MS]

Serves /overlay and /overlay/score from a real LiveHub fed a saved picture (or
a drawn board when no --frame is given) and scripted rounds. Default: hold one
scene and print the page URLs. --loop: play every scene, forever. --shots DIR:
take a headless-browser screenshot of each planned moment (the pages freeze at
?still=<ms>) and exit. Nothing here touches the real record or the camera.
"""

import argparse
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
}

_PX_PER_MM = 1.4
_BLACK, _CREAM, _RED, _GREEN, _SURROUND = (20, 20, 20), (200, 225, 235), (40, 40, 200), (60, 140, 40), (45, 40, 35)
_BROWSERS = ("chromium", "google-chrome-stable", "chromium-browser", "google-chrome")
_BOARD_BG, _SCORE_BG = "00000000", "2b2420ff"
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


def apply_scene(hub, name, mapping, segments=None):
    """Show a scene now; the previous one is cleared first so they do not bleed."""
    scene = {"darts": list(segments), "end": None} if name == "custom" and segments else SCENES[name]
    hub.round_ended(flash=False)
    hub.set_round(build_darts(scene["darts"], mapping))
    if scene["end"] is not None:
        hub.round_ended(flash=scene["end"] == "pulled")


def _fill_record(db_path):
    rec = Record(db_path)
    sid = rec.start_session("preview", "tip")
    for round_ in _HOUSE_ROUNDS:
        rid = rec.start_round(sid)
        for text in round_:
            rec.add_scored_dart(rid, segment=segment_shorthand(text), tip=(100.0, 100.0),
                                yolo_confidence=0.9, geo_confidence=0.9, geo_agrees=True)
    return sid


def start(frame, mapping, port, workdir):
    """Serve the pages from a throwaway record and a hub fed `frame` ten times a second."""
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

    def feed():
        while not hub.closed:
            hub.frame(frame)
            time.sleep(0.1)

    threading.Thread(target=feed, name="preview-feed", daemon=True).start()
    threading.Thread(target=httpd.serve_forever, name="preview-web", daemon=True).start()
    return httpd, hub


def shot_plan():
    """(file stem, scene, url path, window size or None for twice the picture)."""
    plan = []

    def board(scene, times):
        plan.extend((f"board-{scene}-{t:04d}", scene, f"/overlay?still={t}", None) for t in times)

    def score(scene, times):
        plan.extend((f"score-{scene}-{t:04d}", scene, f"/overlay/score?still={t}", (1200, 360)) for t in times)

    score("empty", [0])  # first: only an untouched hub has no ended round or last total
    board("one", [60, 180, 600, 2000])
    for scene in ("spread", "three", "ton", "high", "max", "short"):
        board(scene, [350, 900, 2400])
    board("miss", [900])
    if "custom" in SCENES:
        board("custom", [180, 900, 2400])
    for scene in ("one", "three", "max"):
        score(scene, [300, 1500])
    score("short", [1500])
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
    while True:
        for name in names:
            hub.round_ended(flash=False)
            darts = SCENES[name]["darts"]
            for n in range(1, len(darts) + 1):
                hub.set_round(build_darts(darts[:n], mapping))
                time.sleep(1.5)
            time.sleep(4)
            hub.round_ended(flash=True)
            time.sleep(2)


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
        httpd, hub = start(frame, mapping, args.port, Path(workdir))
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
                print(f"Board:      {base}/overlay\nScoreboard: {base}/overlay/score\nCtrl-C to stop")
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
