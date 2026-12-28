#!/usr/bin/env python3
"""
scorer.py — Live dart scoring: YOLO detection + board geometry.

Prefers the tip model (finds each dart tip; the board homography turns the
tip into a segment). Falls back to the 62-class segment model if no tip
model has been trained. Darts are numbered by order of appearance.

Usage:
    python scorer.py                    # Raw detection mode
    python scorer.py --game 501         # Track a 501 game
    python scorer.py --game 301         # Track a 301 game
    python scorer.py --no-debug         # Without the detection details
    python scorer.py --conf 0.3         # Custom confidence threshold
    python scorer.py --darts PATH       # A second model for whole darts
    python scorer.py --no-web           # No history page and no stream overlay
"""

import argparse
import csv
import os
import sys
import time
from datetime import datetime
from enum import Enum, auto

os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

import cv2
import numpy as np
from dartscorer import config
from dartscorer.recorder import SessionRecorder
from dartscorer.roundpicture import RoundPicture
from dartscorer.yolo_detector import YOLODartDetector, hand_dart, segment_fields


class State(Enum):
    WAITING = auto()             # No new darts, waiting for throw
    WAITING_FOR_REMOVAL = auto() # Dart(s) on board, waiting for removal


def init_csv_log():
    """Initialize the CSV log file with headers if it doesn't exist."""
    log_path = config.LOG_FILE
    log_path.parent.mkdir(parents=True, exist_ok=True)
    if not log_path.exists():
        with open(log_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['timestamp', 'tip_x', 'tip_y',
                           'segment', 'yolo_confidence', 'geo_confidence',
                           'score', 'label',
                           'ordinal', 'game_mode', 'remaining'])


def log_detection(det, game_mode=None, remaining=None):
    """Append a detection to the CSV log."""
    with open(config.LOG_FILE, 'a', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            datetime.now().isoformat(),
            *(det["tip"] if det.get("tip") is not None else ("", "")),
            det["segment"],
            f"{det['yolo_confidence']:.3f}",
            f"{det['confidence']:.3f}",
            det["score"], det["label"],
            det.get("ordinal", ""),
            game_mode or '',
            remaining if remaining is not None else '',
        ])


class GameTracker:
    """Tracks score for 301/501 games."""

    def __init__(self, starting_score):
        self.starting_score = starting_score
        self.remaining = starting_score
        self.darts_thrown = 0
        self.history = []

    def add_score(self, points):
        """Add a dart score. Returns (remaining, bust)."""
        self.darts_thrown += 1
        self.history.append(points)

        new_remaining = self.remaining - points
        if new_remaining < 0:
            print(f"  BUST! {self.remaining} - {points} = {new_remaining}")
            return self.remaining, True

        self.remaining = new_remaining
        return self.remaining, False

    def replace_round(self, old_count, points):
        """Replace the last `old_count` darts by `points` and recompute what remains.

        A round's darts are always the tail of the history.
        """
        self.history[len(self.history) - old_count:] = points
        self.darts_thrown = len(self.history)
        self.remaining = self.starting_score
        for p in self.history:
            if self.remaining - p >= 0:
                self.remaining -= p
        return self.remaining

    def is_finished(self):
        return self.remaining == 0

    def reset(self):
        self.remaining = self.starting_score
        self.darts_thrown = 0
        self.history = []

    def get_display_text(self):
        return f"Remaining: {self.remaining}  |  Darts: {self.darts_thrown}"


def apply_correction(det, text):
    """Rewrite a scored dart from typed shorthand (t20, d16, s5, sb, db, m).

    Returns True if the text was a valid segment.
    """
    from dartscorer.classes_v2 import segment_shorthand
    seg = segment_shorthand(text)
    if seg is None:
        return False
    det.update(segment_fields(seg))
    return True


def ends_on_empty(dart_count, has_seen_dart, pulled=False):
    """May a run of empty frames end the round?

    Only when the round holds a dart the model found by itself, or the owner
    pressed `p` (darts being pulled): a round made only of forced or typed
    darts has nothing the model can see go away.
    """
    return dart_count > 0 and (has_seen_dart or pulled)


def space_allowed(now, last_space):
    """False for a SPACE press that follows another within the cooldown.

    The caller records every press, accepted or not, so a held key (which
    auto-repeats) fires once and never again until it has been let go.
    """
    return last_space is None or now - last_space >= config.FORCE_DART_COOLDOWN_S


def typed_det(text):
    """A detection for a dart the owner typed: no tip, no model behind it.

    Returns None when the text is not a segment.
    """
    from dartscorer.classes_v2 import segment_shorthand
    seg = segment_shorthand(text)
    return None if seg is None else hand_dart(seg)


def force_refusal(state_is_waiting, dart_count, typing):
    """Why SPACE does nothing now, or None when it may go ahead."""
    if typing:
        return "finish typing first (ENTER or ESC)"
    if not state_is_waiting:
        return "darts are waiting to be pulled (p = darts pulled)"
    if dart_count >= 3:
        return "the round already holds three darts"
    return None


def state_after_edit(count, pulled):
    """The state once the round's darts have been removed, restored or added."""
    return State.WAITING_FOR_REMOVAL if pulled or count >= 3 else State.WAITING


def removal_prompt(confirmed):
    """The `x` prompt: the round's darts by the number that removes each."""
    darts = "  ".join(f"{n}={det['segment']}" for n, det in sorted(confirmed.items()))
    return f"remove which dart?  {darts}   ESC=cancel"


def main():
    parser = argparse.ArgumentParser(description="Live dart scoring: YOLO + geometry")
    parser.add_argument("--game", type=int, choices=config.SUPPORTED_GAMES,
                       help="Game mode (301 or 501)")
    parser.add_argument("--debug", action=argparse.BooleanOptionalAction, default=True,
                       help="Show detection details and bboxes (on by default; d toggles it)")
    parser.add_argument("--conf", type=float, default=config.YOLO_DEFAULT_CONF,
                       help=f"YOLO confidence threshold (default: {config.YOLO_DEFAULT_CONF})")
    parser.add_argument("--weights", type=str, default=None,
                       help="Path to YOLO weights file")
    parser.add_argument("--darts", type=str, default=None, metavar="PATH",
                       help="Path to a whole-dart model that decides which darts are there")
    parser.add_argument("--undistort", action=argparse.BooleanOptionalAction, default=False,
                       help="Undo the lens distortion with the old checkerboard file "
                            "(off by default; the calibration must use the same setting)")
    parser.add_argument("--no-web", action="store_true",
                       help="Do not serve the history page or the stream overlay (the record is still written)")
    parser.add_argument("--no-browser", action="store_true",
                       help="Serve the pages but do not open a browser tab")
    parser.add_argument("--port", type=int, default=config.WEB_PORT,
                       help=f"Port for the history page (default: {config.WEB_PORT})")
    parser.add_argument("--no-fx", action="store_true",
                       help="Do not draw the board effects")
    parser.add_argument("--no-picture-check", action="store_true",
                       help="Do not check the picture against the calibration")
    args = parser.parse_args()

    # --- Load homography ---
    from dartscorer.board import load_board_mapping
    homography = load_board_mapping()
    if homography is not None:
        print(f"Board calibration loaded (lens k1={homography.k1:+.4f}).")
        if homography.wires is not None:
            print("Number wires: as measured on the board.")
        else:
            print("Number wires: evenly spaced (uv run calibrate --auto measures them).")
    else:
        print("WARNING: No board calibration found. Scoring will not work.")
        print("Run: uv run calibrate --auto")

    # --- Crop ROI ---
    from dartscorer.calibrate import open_camera, load_crop_roi, load_crop_rotation, apply_crop
    crop_roi = load_crop_roi()
    crop_rotation = load_crop_rotation()
    # The board calibration is made on the cropped frame, like collection,
    # so tips need no offset. (Adding the crop origin here shifted every
    # live score sideways whenever the crop did not start at x=0.)
    crop_offset = (0, 0)
    if crop_roi is not None:
        x, y, w, h = crop_roi
        rot_str = f" rot={crop_rotation}°" if crop_rotation else ""
        print(f"Crop ROI: ({x}, {y}) {w}x{h}{rot_str}")

    # --- Picture check: warn when the picture no longer matches the calibration ---
    check = None
    if not args.no_picture_check:
        try:
            from dartscorer import conditions
            from dartscorer.picturecheck import PictureCheck
            baseline = conditions.load_baseline()
            check = PictureCheck(homography, baseline, crop_roi, crop_rotation,
                                background=True)
            if baseline is not None and baseline.brightness is None:
                print("Picture check: this calibration has no lighting baseline; recalibrate "
                      "with the board empty to turn the lighting and focus checks on.")
        except Exception as e:  # noqa: BLE001 - the check is optional
            print(f"picture check: disabled ({e})")
            check = None

    # --- Load YOLO model (resolution-aware) ---
    weights = args.weights
    if weights is None:
        from dartscorer.yolo_detector import find_best_weights
        weights = find_best_weights()

    try:
        detector = YOLODartDetector(
            weights=weights,
            conf=args.conf,
            homography=homography,
            crop_offset=crop_offset,
            whole_weights=args.darts,
        )
    except (FileNotFoundError, ValueError) as e:
        print(f"ERROR: {e}")
        sys.exit(1)

    kind = "tip model + geometry" if detector.tip_model else "62-class segment model"
    print(f"Model: {detector.weights} ({kind})")
    if detector.tip_model:
        try:
            from dartscorer import weights as published_weights
            print(f"Weights version: {published_weights.describe_local(detector.weights)}")
        except Exception:
            pass
    if detector.whole_weights is not None:
        print(f"Whole darts: {detector.whole_weights}")
    if detector.tip_model and homography is None:
        print("ERROR: the tip model needs a board homography to score.")
        sys.exit(1)

    recorder = SessionRecorder(mapping=homography)
    picture = RoundPicture(recorder.save_round_picture)
    fx = None
    if not args.no_fx:
        from dartscorer.boardfx import BoardFX
        fx = BoardFX(homography)
    live = None
    if not args.no_web:
        from dartscorer.live import LiveHub
        live = LiveHub(homography)
        if check is not None:
            live.on_dismiss = check.dismiss
    fx_dirty = True
    fx_refreshed = float("-inf")

    # --- Optional lens undistortion ---
    lens_params = None
    if args.undistort and config.LENS_PARAMS_PATH.exists():
        from dartscorer.calibrate import load_lens_params, undistort_frame
        lens_params = load_lens_params()
        print("Lens undistortion enabled.")

    # --- Setup ---
    cap = open_camera()
    init_csv_log()

    game = None
    game_mode = args.game
    if game_mode:
        game = GameTracker(game_mode)
        print(f"\n=== {game_mode} Game Started ===")
        print(f"Remaining: {game.remaining}\n")

    state = State.WAITING
    last_score_label = None
    empty_frames = 0      # frames in a row with no box at all
    ignored_frames = 0    # frames in a row with no box but on ignored places
    review = None     # {"det": dart awaiting y/n, "status": str}
    removing = False      # `x` pressed: the next number removes that dart
    following = True      # the tracker follows the record's round; off once that fails
    typing = None     # text being typed (a correction, or a missed dart), or None
    pending_frame = None  # picture taken at SPACE while a missed dart is typed; None = a correction
    pulled = False        # `p` pressed: end the round as soon as the board looks empty
    last_space = None     # time of the last SPACE press, accepted or not

    def end_round(message):
        """The darts are off the board: close the round. Never touches the game."""
        nonlocal review, typing, pending_frame, state, last_score_label, pulled
        nonlocal removing, empty_frames, ignored_frames
        print(message)
        detector.reset()
        if fx is not None:
            fx.round_ended()
        if live is not None:
            live.round_ended()
        recorder.round_over()
        picture.round_ended()
        review = typing = None
        pending_frame = None
        pulled = False
        removing = False
        state = State.WAITING
        last_score_label = None
        empty_frames = ignored_frames = 0

    def board_cleared(watching, detections):
        """Count one frame towards the end of the round; True when it is over.

        `watching`: the round may end by the board looking empty.
        """
        nonlocal empty_frames, ignored_frames
        if not watching or any(not detector.tracker.ignores(d) for d in detections):
            empty_frames = ignored_frames = 0
            return False
        empty_frames = 0 if detections else empty_frames + 1
        ignored_frames += 1
        return (empty_frames >= config.EMPTY_FRAME_REMOVAL_THRESHOLD
                or ignored_frames >= config.IGNORED_BOX_REMOVAL_FRAMES)

    def round_points():
        return [det["score"] for _, det in sorted(detector.confirmed_darts.items())]

    def after_edit(changes, count_before, failed=False):
        """Everything that follows darts removed, restored, added or changed.

        `failed`: following the record raised part way, so trust nothing but
        what the tracker holds now.
        """
        nonlocal review, typing, state, empty_frames, ignored_frames, fx_dirty, last_score_label
        if not changes and not failed:
            return
        if game:
            game.replace_round(count_before, round_points())
        if failed or any(kind != "changed" for kind, _ in changes):
            state = state_after_edit(detector.round_dart_count, pulled)
            empty_frames = ignored_frames = 0
        if review is not None and not any(d is review["det"]
                                          for d in detector.confirmed_darts.values()):
            review = None
            if pending_frame is None:
                typing = None      # the correction had nothing left to correct
        texts = {"removed": "removed {}", "restored": "restored {}",
                 "added": "added in History: {}", "changed": "now {}"}
        for kind, det in changes:
            last_score_label = texts[kind].format(det["segment"])
            print(f"    {last_score_label}")
        if state == State.WAITING and any(kind == "removed" for kind, _ in changes):
            print("    looking again: SPACE records the dart if it is not found")
        if game:
            print(f"    {game.get_display_text()}")
        fx_dirty = True

    def register_dart(det, frame, forced=False, typed_text=None):
        """Everything that follows a dart that is now confirmed in the tracker.

        typed_text is set for a dart the owner typed: it is recorded with
        dart_typed and has no model numbers to show.
        """
        nonlocal review, typing, last_score_label, fx_dirty
        if typed_text is None and typing is not None and pending_frame is not None:
            print("    the model found a dart while you were typing; the typed dart is dropped")
        ordinal = det["ordinal"]
        score = det["score"]
        label = det["label"]
        geo_conf = det["confidence"]
        typed = typed_text is not None
        tag = " forced" if forced else (" typed" if typed else "")

        # Confidence indicator
        geo_agrees = det.get("geo_agrees", True)
        conf_marker = ""
        if not geo_agrees:
            conf_marker = " [!geo]"
        elif typed:
            conf_marker = ""
        elif geo_conf < config.GEO_CONF_MODERATE:
            conf_marker = " [?]"
        elif geo_conf < config.GEO_CONF_HIGH:
            conf_marker = " [~]"

        # OpenCV's built-in font has no arrow glyph (it draws "???")
        last_score_label = f"dart {ordinal}:{tag} {label}{conf_marker}".replace(" → ", " = ")

        if typed:
            print(f">>> DART {ordinal} typed: {label}")
        else:
            guessed = "  tip hidden, place guessed" if det.get("hidden") else ""
            print(f">>> DART {ordinal}{tag}: {label}"
                  f"  (yolo={det['yolo_confidence']:.0%}"
                  f", geo={geo_conf:.0%}){conf_marker}{guessed}")

        review = {"det": det, "status": ""}
        typing = None

        if game:
            remaining, bust = game.add_score(score)
            if bust:
                print(f"    (Bust)")
            else:
                print(f"    {game.get_display_text()}")
            if game.is_finished():
                print(f"\n*** GAME OVER! {game_mode} in "
                      f"{game.darts_thrown} darts! ***\n")

        # The id is what lets the tracker follow the record; None if not recorded.
        if typed:
            det["dart_id"] = recorder.dart_typed(typed_text, frame)
        else:
            det["dart_id"] = recorder.dart_scored(det, frame)
        if det["dart_id"] is not None:
            # A typed dart's picture was taken at SPACE, with every dart up;
            # this turn's detections may already show them being pulled.
            seen = detector.tracker.placed if typed else detector.tracker.visible(detections)
            picture.dart_recorded(frame, seen)
        fx_dirty = True
        log_detection(det, game_mode,
                     game.remaining if game else None)

    window = "Dart Scorer v2"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    print("\nScoring active. Controls:")
    print("  q = quit")
    print("  r = reset game")
    print("  d = toggle debug")
    print("  w = dismiss a picture warning")
    print("  SPACE = record a dart the scorer missed")
    print("  p = darts pulled (the round ends when the board looks empty)")
    print("  x = remove a false dart (then its number)")
    print("  y = last dart was scored right   n = wrong (then type e.g. t20, d16, sb, m + ENTER)")
    print()

    # --- The record: every scored dart is written to it ---
    # Started only now that the camera is open: open_camera() exits the
    # process on failure, which must not leave an open session behind.
    model = str(detector.weights)
    if detector.whole_weights is not None:
        model += f" + {detector.whole_weights}"
    recorder.start(model, "tip" if detector.tip_model else "segment")
    if live is not None:
        live.set_session(recorder.session_id)
    if not args.no_web:
        try:
            import webbrowser
            from dartscorer import webapp
            try:
                calibrated_at = os.path.getmtime(config.BOARD_HOMOGRAPHY_PATH)
            except Exception:
                calibrated_at = None
            server = webapp.start_in_thread(
                args.port, live=live, mapping=homography, calibrated_at=calibrated_at)
            port = args.port if server is None else server.server_address[1]
            url = webapp.page_url(port)
            if server is not None:
                print(f"Live: {url}live")
                print(f"History: {url}")
                print(f"Overlay: {url}overlay   scoreboard: {url}overlay/score")
                print(f"Neon board: {url}overlay/neon")
            else:
                print(f"History: {url} (not started here — port {port} in use?)")
                live.close()
                live = None
            if not args.no_browser:
                webbrowser.open(url + "live")
        except Exception as e:
            print(f"History page not started: {e}")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Failed to read frame.")
                break

            # Optional undistortion + crop
            if lens_params is not None:
                frame = undistort_frame(frame, *lens_params)
            frame = apply_crop(frame, crop_roi, crop_rotation)
            if live is not None:
                live.frame(frame)
            if check is not None:
                check.frame(frame)

            display = frame.copy()

            # Run YOLO detection + geometry classification
            detections = detector.process_frame(frame)
            if live is not None:
                live.board(frame, not detections and detector.round_dart_count == 0)

            if state == State.WAITING:
                scored = detector.round_dart_count
                try:
                    new_darts = detector.get_new_darts(detections)
                except Exception as e:  # noqa: BLE001 - scoring must go on
                    # Only the whole darts are new here; without them a
                    # failure of the tracker is not expected and not hidden.
                    if detector.whole_model is None:
                        raise
                    detector.tracker_failed(e, scored)
                    new_darts = []

                for det in new_darts:
                    detector.confirm_dart(det)
                    register_dart(det, frame)

                if detector.round_dart_count >= 3:
                    state = State.WAITING_FOR_REMOVAL
                    empty_frames = ignored_frames = 0
                elif board_cleared(ends_on_empty(detector.round_dart_count,
                                                 detector.tracker.has_seen_dart, pulled),
                                   detections):
                    end_round("  (Darts removed — new round)\n")

            elif state == State.WAITING_FOR_REMOVAL:
                # A removed dart the model found counts as seen here: its full
                # round may have been typed again in History. After `p`, a round
                # whose darts were all removed still has to end.
                seen = detector.tracker.has_seen_dart or detector.tracker.removed_seen_dart
                if board_cleared(ends_on_empty(detector.round_dart_count, seen, pulled)
                                 or (pulled and detector.round_dart_count == 0), detections):
                    end_round("  (Darts removed — ready for next round)\n")

            if typing is None:
                pending_frame = None   # the round ended while typing: nothing to record

            # --- The record's current round: the tracker follows it (History
            # edits), and the board effects are lit from it ---
            now = time.monotonic()
            if fx_dirty or now - fx_refreshed >= config.FX_REFRESH_SECONDS:
                round_darts = recorder.current_round_darts()
                fx_refreshed = now
                fx_dirty = False
                if following and round_darts is not None:
                    count_before = detector.round_dart_count
                    try:
                        changes = detector.tracker.follow(round_darts)
                    except Exception as e:  # noqa: BLE001 - scoring must go on
                        print(f"record: could not follow the round ({e}), scoring continues")
                        following = False
                        after_edit([], count_before, failed=True)
                    else:
                        after_edit(changes, count_before)
                if fx is not None:
                    fx.set_round(round_darts)
                if live is not None:
                    live.set_round(round_darts, {
                        d["dart_id"]: {"tail": d.get("tail"), "hidden": bool(d.get("hidden"))}
                        for d in detector.confirmed_darts.values()
                        if d.get("dart_id") is not None})
                    if check is not None:
                        live.set_warnings(check.problems())
            if detector.round_dart_count == 0:
                removing = False

            # The clean frame: kept for a dart the model missed (History).
            picture.frame(frame, detector.tracker.visible(detections), detector.tracker.placed)

            # --- Draw HUD ---
            # Effects first: the debug frame is a copy drawn on top, so tip dots,
            # ordinal rings and HUD text are never washed out by a lit cell or flash.
            if fx is not None:
                fx.draw(display)
            if args.debug:
                display = detector.get_debug_frame(display, detections)

            if last_score_label:
                cv2.putText(display, last_score_label, (10, 40),
                           cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 255), 2)
            if removing or typing is not None or review is not None:
                if removing:
                    hint, colour = removal_prompt(detector.confirmed_darts), (255, 0, 255)
                elif typing is not None and pending_frame is not None:
                    hint, colour = f"missed dart: {typing}_   ENTER=record ESC=cancel", (255, 0, 255)
                elif typing is not None:
                    hint, colour = f"really: {typing}_   ENTER=apply ESC=cancel", (255, 0, 255)
                elif review["status"]:
                    hint, colour = review["status"], (0, 255, 0)
                else:
                    hint, colour = "y = right   n = wrong", (200, 200, 200)
                y_hint = 100 if game else 68
                cv2.putText(display, hint, (10, y_hint),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, 2)

            if game:
                cv2.putText(display, game.get_display_text(), (10, 75),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                if game.is_finished():
                    cv2.putText(display, "GAME OVER!", (10, 110),
                               cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)

            # State + dart count
            state_text = f"{state.name} | Darts: {detector.round_dart_count}/3"
            if (detector.round_dart_count > 0 and not detector.tracker.has_seen_dart
                    and not pulled):
                state_text += " | p = darts pulled"
            h_disp = display.shape[0]
            cv2.putText(display, state_text, (10, h_disp - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            # Draw confirmed dart markers (when not in debug mode)
            if not args.debug:
                for ordinal, dart in detector.confirmed_darts.items():
                    if dart["tip"] is None:
                        continue   # a typed dart has no tip to mark
                    tx, ty = dart["tip"]
                    color = config.DART_ORDINAL_COLORS.get(ordinal, (255, 255, 255))
                    cv2.circle(display, (tx, ty), 8, color, 2)
                    cv2.circle(display, (tx, ty), 2, color, -1)

            if check is not None:
                check.draw(display)
            cv2.imshow(window, display)

            key = cv2.waitKey(1) & 0xFF
            if typing is not None:
                # Typing a correction: every key is text until ENTER or ESC.
                if key == 32:
                    last_space = time.monotonic()   # a held SPACE stays ignored after the prompt closes
                if key == 13 and pending_frame is not None:
                    # A dart the scorer missed, typed by the owner.
                    det = typed_det(typing)
                    if det is None:
                        print(f"    '{typing}' is not a segment (try t20, d16, s5, sb, db, m)")
                        typing = ""
                    elif detector.tracker.force(det) is None:
                        print("    the round already holds three darts; nothing recorded")
                        typing = None
                    else:
                        register_dart(det, pending_frame, typed_text=typing)
                        typing = None
                elif key == 13:
                    det = review["det"]
                    was = det["segment"]
                    if apply_correction(det, typing):
                        det["scored_as_before_correction"] = was
                        recorder.correct_last(typing)
                        fx_dirty = True
                        ordinal = det.get("ordinal", "?")
                        last_score_label = f"dart {ordinal}: {det['label']} [fixed]".replace(" → ", " = ")
                        review["status"] = f"corrected {was} to {det['segment']}"
                        print(f"    corrected dart {ordinal}: {was} -> {det['segment']}")
                        if game:
                            game.replace_round(detector.round_dart_count, round_points())
                            print(f"    {game.get_display_text()}")
                        typing = None
                    else:
                        print(f"    '{typing}' is not a segment (try t20, d16, s5, sb, db, m)")
                        typing = ""
                elif key == 27:
                    typing = None
                elif key == 8:
                    typing = typing[:-1]
                elif 32 < key < 127:
                    typing += chr(key)
                continue
            if removing:
                # Only a dart's number or ESC does anything.
                if key == 32:
                    last_space = time.monotonic()   # as while typing
                elif key == 27:
                    removing = False
                elif key - ord('0') in detector.confirmed_darts:   # four after a race with History
                    number = key - ord('0')
                    det = detector.confirmed_darts[number]
                    count_before = detector.round_dart_count
                    recorder.delete_dart(det.get("dart_id"))
                    detector.tracker.remove(number)
                    removing = False
                    after_edit([("removed", det)], count_before)
                continue
            if key == 32:
                now = time.monotonic()
                allowed = space_allowed(now, last_space)
                last_space = now        # every press, so a held key never fires again
                why = force_refusal(state == State.WAITING, detector.round_dart_count,
                                    typing is not None)
                if not allowed:
                    pass
                elif why is not None:
                    print(f"    SPACE: {why}")
                else:
                    try:
                        det = detector.force_dart(frame)
                    except Exception as e:
                        print(f"    SPACE: could not look for a dart ({e})")
                        det = None
                    if det is not None:
                        register_dart(det, frame, forced=True)
                    else:
                        print("    no dart found: type the segment (t20, d16, s5, sb, db, m) + ENTER")
                        pending_frame = frame.copy()
                        typing = ""
            elif key == ord('y') and review is not None and not review["status"]:
                det = review["det"]
                recorder.confirm_last()
                fx_dirty = True
                review["status"] = "confirmed"
                last_score_label = f"dart {det.get('ordinal', '?')}: {det['label']} [ok]".replace(" → ", " = ")
                print(f"    confirmed dart {det.get('ordinal', '?')}: {det['segment']}")
            elif key == ord('n') and review is not None and not review["status"]:
                typing = ""
            elif key == ord('p'):
                if detector.round_dart_count > 0:
                    pulled = True
                    state = State.WAITING_FOR_REMOVAL
                    empty_frames = ignored_frames = 0
                    print("    darts pulled: the round ends when the board is empty")
            elif key == ord('x'):
                if detector.round_dart_count > 0:
                    removing = True
                else:
                    print("    x: no dart to remove")
            elif key == ord('w') and check is not None:
                check.dismiss()
            elif key == ord('q'):
                print("Quitting.")
                break
            elif key == ord('r'):
                if game:
                    game.reset()
                    print(f"\n=== Game Reset — {game_mode} ===")
                    print(f"Remaining: {game.remaining}\n")
                detector.reset()
                if fx is not None:
                    fx.round_ended(flash=False)  # a reset clears the lights, no flash
                if live is not None:
                    live.round_ended(flash=False)
                recorder.round_over()
                picture.round_ended()
                state = State.WAITING
                last_score_label = None
                review = typing = None
                pending_frame = None
                pulled = False
                print("Round reset.\n")
            elif key == ord('d'):
                args.debug = not args.debug
                print(f"Debug: {'ON' if args.debug else 'OFF'}")

    except KeyboardInterrupt:
        print("\nInterrupted — exiting.")
    finally:
        if check is not None:
            check.close()
        if live is not None:
            live.close()
        recorder.end()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
