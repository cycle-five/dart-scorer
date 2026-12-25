#!/usr/bin/env python3
"""Play the live page with no camera.

    uv run python scripts/preview_live.py [--port 8799] [--folder DIR] [--every S]

Serves /live (and every other page) from a throwaway record, written by the
scorer's own recorder, and a real LiveHub fed a drawn board. Run as a script it
throws rounds slowly until stopped. Nothing here touches the real record or the
camera; a folder inside data/ is refused.

``Stage`` is the same for a script or a test: throw, throw_missed, throw_ghost,
pull, warn, restart, stop.
"""

import argparse
import itertools
import json
import math
import os
import queue
import random
import sys
import tempfile
import threading
import time
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from preview_fx import build_darts  # noqa: E402
from preview_overlay import draw_board  # noqa: E402

from dartscorer import config  # noqa: E402
from dartscorer.live import LiveHub  # noqa: E402
from dartscorer.recorder import SessionRecorder  # noqa: E402
from dartscorer.webapp import make_server  # noqa: E402

FOLLOW_SECONDS = 0.3


def _draw_dart(picture, tip):
    x, y = int(tip[0]), int(tip[1])
    cv2.line(picture, (x, y), (x + 34, y + 26), (225, 220, 215), 3, cv2.LINE_AA)
    cv2.line(picture, (x + 34, y + 26), (x + 50, y + 38), (60, 60, 225), 11, cv2.LINE_AA)


class Stage:
    """The pages served from <folder>, played by hand.

    The recorder may only be used by one thread, so everything happens on the
    stage's own thread: it also feeds the hub the picture and, as the scorer
    does, follows the record (an edit on a page reaches the board).
    """

    def __init__(self, folder, port=8799):
        folder = Path(folder).resolve()
        if folder.is_relative_to(config.RECORD_DB_PATH.parent.resolve()):
            raise ValueError(f"{folder} is inside the real data folder")
        folder.mkdir(parents=True, exist_ok=True)
        self._db = folder / "live.db"
        self._frames = folder / "frames"
        self._board, self._mapping = draw_board(660, 660)     # the whole rim is in it
        self._random = random.Random(1)
        self._jobs = queue.Queue()
        self._port = port
        self._http = None
        self.hub = None
        self._thread = threading.Thread(target=self._work, name="preview-live", daemon=True)
        self._thread.start()
        self._start()

    @property
    def url(self):
        return f"http://127.0.0.1:{self._port}/"

    # -- what happens at the board ----------------------------------------

    def throw(self, segment, unsure=False):
        """A dart lands and is scored; with the round full it waits for a free place."""
        self._call(lambda: self._throw(segment, unsure))

    def throw_missed(self, segment="s5"):
        """A dart lands and the scorer does not see it."""
        self._call(lambda: self._land(self._dart(segment)))

    def throw_ghost(self, segment="s1"):
        """The scorer records a dart where there is none."""
        self._call(lambda: self._score(self._dart(segment), unsure=True))

    def pull(self):
        self._call(self._pull)

    def warn(self, text, fix):
        self._call(lambda: self.hub.set_warnings([SimpleNamespace(text=text, fix=fix)]))

    def restart(self):
        """Stop the scorer and start it again: a new session, the same record and address."""
        self._call(self._down)
        self._start()

    def stop(self):
        if self._thread.is_alive():
            self._call(self._down)
            self._jobs.put(None)
            self._thread.join()

    def _start(self):
        """Start the scorer, and wait until it has its picture of the empty board,
        as at the oche: no dart is thrown in the first second."""
        self._call(self._up)
        end = time.monotonic() + 10
        while json.loads(self.hub.wait_state(0, 0)[1])["pictures"]["empty"] is None:
            if time.monotonic() > end:
                print("preview: no picture of the empty board", file=sys.stderr)
                return
            time.sleep(0.05)

    # -- the stage's thread -------------------------------------------------

    def _call(self, job):
        done = Future()
        self._jobs.put((job, done))
        return done.result(timeout=30)

    def _work(self):
        followed = 0.0
        while True:
            try:
                item = self._jobs.get(timeout=0.1)
            except queue.Empty:
                item = ()
            if item is None:
                return
            if item:
                job, done = item
                try:
                    done.set_result(job())
                except Exception as e:  # noqa: BLE001 - raised in the caller
                    done.set_exception(e)
            if self.hub is None:
                continue
            self.hub.frame(self._picture)
            self.hub.board(self._picture, not self._up_darts)     # for the new look
            if time.monotonic() - followed >= FOLLOW_SECONDS:
                followed = time.monotonic()
                self._follow()

    def _up(self):
        self.hub = LiveHub(self._mapping, out=lambda *_: None)
        self._picture = self._board.copy()
        self._up_darts, self._waiting = 0, []
        self._recorder = SessionRecorder(self._db, self._frames, mapping=self._mapping)
        if self._recorder.start("preview", "tip") is None:
            raise RuntimeError("could not start a session")
        self.hub.on_dismiss = lambda: None      # the warnings are set once, not every frame
        self._http = make_server(self._port, self._db, self._frames, live=self.hub,
                                 mapping=self._mapping, calibrated_at=time.time() - 1)
        self._port = self._http.server_address[1]
        self.hub.set_session(self._recorder.session_id)
        self.hub.frame(self._picture)
        threading.Thread(target=self._http.serve_forever, name="preview-web", daemon=True).start()

    def _down(self):
        if self.hub is None:
            return
        self.hub.close()
        self._http.shutdown()
        self._http.server_close()
        self._recorder.end()
        self.hub = self._http = None

    def _dart(self, segment):
        dart = build_darts([segment], self._mapping)[0]
        turn = self._random.uniform(0, 2 * math.pi)     # two darts in a bed stay two
        dart["tip"] = (dart["tip_x"] + 5 * math.cos(turn), dart["tip_y"] + 5 * math.sin(turn))
        return dart

    def _land(self, dart):
        _draw_dart(self._picture, dart["tip"])
        self._up_darts += 1
        self._recorder.save_round_picture(self._picture)

    def _throw(self, segment, unsure):
        dart = self._dart(segment)
        _draw_dart(self._picture, dart["tip"])
        self._up_darts += 1
        if len(self._recorder.current_round_darts() or []) >= 3:
            self._waiting.append((dart, unsure))
            self._recorder.save_round_picture(self._picture)
        else:
            self._score(dart, unsure)

    def _score(self, dart, unsure):
        self._recorder.dart_scored({
            "segment": dart["segment"], "tip": dart["tip"], "yolo_confidence": 0.9,
            "confidence": 0.3 if unsure else 0.95, "geo_agrees": True,
        }, self._picture)
        self._recorder.save_round_picture(self._picture)
        self._follow()

    def _pull(self):
        self._follow()
        self.hub.round_ended(flash=True)
        self._recorder.round_over()
        self._picture = self._board.copy()
        self._up_darts, self._waiting = 0, []

    def _follow(self):
        darts = self._recorder.current_round_darts()
        if darts is None:
            return
        if self._waiting and len(darts) < 3:        # the scorer looks again
            self._score(*self._waiting.pop(0))
            return
        self.hub.set_round(darts)


def _play(stage, every):
    beds = ["t20", "s20", "s5", "s1", "t19", "d16", "s18", "sb", "t5", "m"]
    pick = random.Random()
    for n in itertools.count(1):
        for _ in range(3):
            time.sleep(every)
            stage.throw(pick.choice(beds), unsure=pick.random() < 0.15)
        time.sleep(every * 2)
        stage.pull()
        if n % 5 == 0:
            stage.warn("The camera has moved since the calibration.",
                       "Calibrate again with the board empty.")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Play the live page with no camera")
    ap.add_argument("--port", type=int, default=8799)
    ap.add_argument("--folder", type=Path, help="keep the record here (default: a temporary folder)")
    ap.add_argument("--every", type=float, default=3.0, help="seconds between darts")
    args = ap.parse_args(argv)
    with tempfile.TemporaryDirectory() as temporary:
        try:
            stage = Stage(args.folder or temporary, args.port)
        except ValueError as e:
            raise SystemExit(str(e))
        except OSError as e:
            raise SystemExit(f"cannot listen on port {args.port}: {e} (is the scorer running?)")
        print(f"Live page: {stage.url}live\nCtrl-C to stop", flush=True)
        try:
            _play(stage, args.every)
        except KeyboardInterrupt:
            pass
        finally:
            stage.stop()


if __name__ == "__main__":
    main()
