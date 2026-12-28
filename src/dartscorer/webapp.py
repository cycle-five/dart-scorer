"""Local web server exposing the dart record as a JSON API.

Standard library only. Binds 127.0.0.1. Each request opens its own
``Record`` (sqlite connections are per-thread) and closes it.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import socket
import sys
import threading
import time
import traceback
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import autolabels, config, dartlabels, playlabels, stats
from .board import load_board_mapping
from .labelkit import KIT_PAGE
from .labelpage import LABEL_PAGE
from .livepage import LIVE_PAGE
from .neonpage import NEON_PAGE
from .overlaypage import BOARD_PAGE, SCORE_PAGE
from .record import NotFound, Record, RecordError, round_picture_path, segment_name
from .webpage import PAGE

_SESSION = re.compile(r"/api/sessions/(\d+)")
_FRAME = re.compile(r"/api/darts/(\d+)/frame")
_DART_ACTION = re.compile(r"/api/darts/(\d+)/(confirm|correct|delete|restore)")
_ROUND_DARTS = re.compile(r"/api/rounds/(\d+)/darts")
_ROUND_PICTURE = re.compile(r"/api/rounds/(\d+)/picture")
_ROUND_LABELS = re.compile(r"/api/rounds/(\d+)/labels")
_PICTURE_LABELS = re.compile(r"/api/pictures/(\d+)/labels")
_DIGITS = re.compile(r"\d+")
MAX_BODY = 65536
# A 1x1 transparent GIF: the overlay pages fetch it to learn whether the scorer is up.
_PING_GIF = bytes.fromhex("47494638396101000100800000000000ffffff21f90401000000002c00000000010001000002024401003b")


_NOT_LAST = "a picture is saved only with a dart added last"
_NO_PICTURE = "this round has no picture"
_PICTURE_CHANGED = "the picture changed: look at the new one and add again"


def _stamp(st: os.stat_result) -> str:
    """What tells one round picture from the next: the scorer replaces the file whole."""
    return f"{st.st_mtime_ns}.{st.st_size}"


class _TooLarge(Exception):
    pass


class _BadRequest(RecordError):
    """A malformed request body (HTTP 400)."""


class _UnsupportedType(Exception):
    pass


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr, handler, db_path, frames_dir, live=None,
                 mapping=None, calibrated_at=None, labels_path=None,
                 dart_labels_path=None, calibration_path=None):
        self.live = live
        self.db_path = Path(config.RECORD_DB_PATH if db_path is None else db_path)
        self.frames_dir = Path(config.RECORD_FRAMES_DIR if frames_dir is None else frames_dir)
        self.mapping = mapping
        self.calibrated_at = calibrated_at
        self.calibration_path = None if calibration_path is None else Path(calibration_path)
        self._calibration_lock = threading.Lock()
        self.labels_path = Path(playlabels.labels_path_for(self.db_path)
                                if labels_path is None else labels_path)
        self.dart_labels_path = Path(dartlabels.labels_path_for(self.db_path)
                                     if dart_labels_path is None else dart_labels_path)
        self.label_store = dartlabels.LabelStore(self.dart_labels_path, self.labels_path)
        self.auto_store = autolabels.AutoStore(autolabels.labels_path_for(self.db_path))
        super().__init__(addr, handler)

    def calibration(self) -> tuple:
        """(mapping, calibrated_at) to read clicks through.

        With a ``calibration_path`` the pair follows that file, so a server left open across
        a calibration does not read new darts through the old one. A file that is missing or
        cannot be read keeps the old pair. Without one the pair never changes.
        """
        with self._calibration_lock:
            if self.calibration_path is not None:
                try:
                    mtime = self.calibration_path.stat().st_mtime    # before the read
                    if mtime != self.calibrated_at:
                        mapping = load_board_mapping(self.calibration_path)
                        if mapping is not None:
                            self.mapping, self.calibrated_at = mapping, mtime
                except Exception:
                    pass
            return self.mapping, self.calibrated_at


class _Handler(BaseHTTPRequestHandler):
    server: _Server

    def log_message(self, format, *args):  # noqa: A002 - the scorer's terminal is not ours
        pass

    # -- plumbing -------------------------------------------------------

    def _send(self, status: int, body: bytes, ctype: str, no_store: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if no_store:
            self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self._send(status, body, "application/json; charset=utf-8", no_store=True)

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    def _read_object(self, allow_empty: bool) -> dict:
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            raise _BadRequest("bad Content-Length") from None
        if length < 0:
            raise _BadRequest("bad Content-Length")
        if length > MAX_BODY:
            raise _TooLarge
        ctype = self.headers.get("Content-Type", "").split(";")[0].strip().lower()
        if ctype != "application/json":
            raise _UnsupportedType
        raw = self.rfile.read(length) if length > 0 else b""
        if not raw.strip():
            if allow_empty:
                return {}
            raise _BadRequest("request body must be a JSON object")
        try:
            body = json.loads(raw)
        except ValueError:
            raise _BadRequest("request body is not valid JSON") from None
        if not isinstance(body, dict):
            raise _BadRequest("request body must be a JSON object")
        return body

    def _host_allowed(self) -> bool:
        """Only our own loopback names: a page on another origin that rebinds
        its DNS to 127.0.0.1 still sends its own name in Host."""
        port = self.server.server_address[1]
        allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if port == 80:
            allowed |= {"127.0.0.1", "localhost"}
        return self.headers.get("Host", "") in allowed

    def _dispatch(self, fn) -> None:
        try:
            if not self._host_allowed():
                self.close_connection = True
                self._error(403, "forbidden host")
                return
            fn()
        except _TooLarge:
            self.close_connection = True
            self._error(413, "request too large")
        except _UnsupportedType:
            self._error(415, "Content-Type must be application/json")
        except NotFound as e:
            self._error(404, str(e))
        except RecordError as e:
            self._error(400, str(e))
        except Exception:
            traceback.print_exc(file=sys.stderr)
            try:
                self._error(500, "internal error")
            except Exception:
                pass

    # -- GET ------------------------------------------------------------

    def do_GET(self) -> None:
        self._dispatch(self._get)

    def _get(self) -> None:
        parts = urllib.parse.urlsplit(self.path)
        path = parts.path
        if path == "/api/stats":
            self._stats(parts.query)
            return
        if path == "/api/label/rounds":
            self._label_rounds(parts.query)
            return
        if path == "/label":
            self._send(200, LABEL_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/labelkit":
            self._send(200, KIT_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        m = _ROUND_LABELS.fullmatch(path)
        if m:
            self._round_labels(int(m[1]))
            return
        if path == "/":
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/live":
            self._send(200, LIVE_PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/version":
            with self._record() as rec:
                version = rec.version()
                newest = rec.round_place()
            self._json(200, {"version": self._version_text(version, newest)})
            return
        if path == "/api/sessions":
            with self._record() as rec:
                self._json(200, {
                    "sessions": rec.list_sessions(),
                    "default": rec.default_session_id(),
                })
            return
        if path in _OVERLAY_ROUTES:
            _OVERLAY_ROUTES[path](self)
            return
        m = _SESSION.fullmatch(path)
        if m:
            with self._record() as rec:
                session = rec.get_session(int(m[1]))
            if session is None:
                self._error(404, "unknown session")
            else:
                self._add_label_status(session)
                self._add_pictures(session)
                self._json(200, session)
            return
        m = _FRAME.fullmatch(path)
        if m:
            self._frame(int(m[1]))
            return
        m = _ROUND_PICTURE.fullmatch(path)
        if m:
            self._round_picture(int(m[1]))
            return
        self._error(404, "not found")

    # -- stream overlay -------------------------------------------------

    def _overlay_board(self) -> None:
        self._send(200, BOARD_PAGE.encode("utf-8"), "text/html; charset=utf-8")

    def _overlay_neon(self) -> None:
        self._send(200, NEON_PAGE.encode("utf-8"), "text/html; charset=utf-8")

    def _overlay_score(self) -> None:
        self._send(200, SCORE_PAGE.encode("utf-8"), "text/html; charset=utf-8")

    def _overlay_ping(self) -> None:
        self._send(200, _PING_GIF, "image/gif", no_store=True)

    def _overlay_empty(self) -> None:
        self._overlay_picture(lambda live: live.empty_jpeg(), "image/jpeg")

    def _overlay_darts(self) -> None:
        self._overlay_picture(lambda live: live.darts_png(), "image/png")

    def _overlay_picture(self, read, ctype: str) -> None:
        live = self.server.live
        if live is None:
            self._error(503, "overlay not running")
            return
        picture = read(live)
        if picture is None:
            self._error(404, "no picture yet")
            return
        self._send(200, picture, ctype, no_store=True)

    def _overlay_geometry(self) -> None:
        live = self.server.live
        if live is None:
            self._error(503, "overlay not running")
            return
        geometry = live.geometry()
        if geometry is None:
            self._error(503, "no picture yet")
            return
        self._json(200, geometry)

    def _overlay_events(self) -> None:
        live = self.server.live
        if live is None:
            self._error(503, "overlay not running")
            return
        self.close_connection = True
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(b"retry: 1000\n\n")
            self.wfile.flush()
            seq = 0
            while not live.closed:
                new_seq, state = live.wait_state(seq, config.OVERLAY_HEARTBEAT_SECONDS)
                if new_seq != seq:
                    seq = new_seq
                    self.wfile.write(b"event: state\ndata: " + state + b"\n\n")
                elif live.closed:
                    break
                else:
                    self.wfile.write(b": keep\n\n")
                self.wfile.flush()
        except OSError:  # the client left
            return

    def _overlay_stream(self) -> None:
        live = self.server.live
        if live is None:
            self._error(503, "overlay not running")
            return
        self.close_connection = True
        try:
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            with live.viewer():
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(b"--frame\r\n")
                self.wfile.flush()
                seq = 0
                while not live.closed:
                    new_seq, jpeg = live.wait_frame(seq, 1.0)
                    if new_seq == seq or jpeg is None:
                        continue
                    seq = new_seq
                    self.wfile.write(
                        b"Content-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg)
                        + jpeg + b"\r\n--frame\r\n")
                    self.wfile.flush()
        except OSError:  # the client left
            return

    def _stats(self, query: str) -> None:
        values = urllib.parse.parse_qs(query, keep_blank_values=True).get("scope", [])
        if len(values) != 1:
            self._error(400, "give exactly one scope parameter")
            return
        try:
            with self._record() as rec:
                result = stats.compute(rec, values[0])
        except stats.ScopeError as e:
            self._error(400, str(e))
            return
        self._json(200, result)

    def _label_rounds(self, query: str) -> None:
        params = urllib.parse.parse_qs(query, keep_blank_values=True)
        values = {}
        for name in ("filter", "session"):
            got = params.get(name, [])
            if len(got) != 1:
                self._error(400, f"give exactly one {name} parameter")
                return
            values[name] = got[0]
        session = values["session"]
        if session != "all" and not _DIGITS.fullmatch(session):
            self._error(400, "session must be 'all' or a session id")
            return
        if values["filter"] not in dartlabels.FILTERS:
            self._error(400, f"Unknown filter '{values['filter']}'")
            return
        with self._record() as rec:
            if session != "all" and not rec.session_exists(int(session)):
                self._error(404, "unknown session")
                return
            sid = None if session == "all" else int(session)
            rounds = rec.label_rounds(sid)
        # every answer counts the rounds worth a look and those with covered tips:
        # their chips show it under any filter
        worth = autolabels.needs_you(rounds, self.server.label_store, self.server.auto_store.lines())
        result = (worth if values["filter"] == "needs_you" else
                  dartlabels.queue(rounds, self.server.label_store, values["filter"]))
        result["counts"]["needs_you"] = len(worth["rounds"])
        result["counts"]["covered"] = dartlabels.count_covered(rounds, self.server.label_store)
        self._json(200, result)

    def _round_labels(self, round_id: int) -> None:
        with self._record() as rec:
            round_ = rec.label_round(round_id)
        if round_ is None:
            self._error(404, "unknown round")
            return
        self._json(200, self._round_view(round_))

    def _round_view(self, round_: dict, calibration: tuple | None = None) -> dict:
        store = self.server.label_store
        mapping, calibrated_at = calibration or self.server.calibration()
        return dartlabels.round_view(
            round_, store.labels_for(round_), mapping, calibrated_at, store.old_labels())

    def _picture_save(self, dart_id: int) -> None:
        body = self._read_object(allow_empty=False)
        with self._record() as rec:
            dart = rec.get_dart(dart_id)
            if dart is None or not dart["frame_path"]:
                self._error(404, "no such picture")
                return
            round_ = rec.label_round(dart["round_id"])
        if round_ is None:
            self._error(404, "unknown round")
            return
        dartlabels.save(self.server.dart_labels_path, round_, dart_id, body, time.time)
        calibration = self.server.calibration()
        round_ = self._confirm_clicked(round_, dart_id, body, calibration)
        self._json(200, {"round": self._round_view(round_, calibration)})

    def _confirm_clicked(self, round_: dict, picture_id: int, body: dict,
                         calibration: tuple) -> dict:
        """Confirm the darts this save clicked in their recorded segment; the round after it.

        Only a dart labelled by this save, on its own first picture. The label is already
        saved, so a failure here never fails the request.
        """
        try:
            labels = self.server.label_store.labels_for(round_)
            clicks = dartlabels.click_segments(round_, labels, *calibration)
            mine = [e["dart_id"] for e in body["darts"] if e["state"] == "labelled"
                    and dartlabels.home_picture(round_, labels, e["dart_id"]) == picture_id]
            if not any(i in clicks for i in mine):
                return round_
            with self._record() as rec:
                for i in mine:
                    try:
                        dart = rec.get_dart(i)    # again: it may have changed meanwhile
                        if (dart is not None and dart["status"] == "unreviewed"
                                and clicks.get(i) == dart["segment"]):
                            rec.confirm(i)
                    except RecordError:           # deleted or corrected just now
                        pass
                    except Exception:             # the other darts are still confirmed
                        traceback.print_exc(file=sys.stderr)
                return rec.label_round(round_["id"]) or round_
        except Exception:
            traceback.print_exc(file=sys.stderr)
            return round_

    def _version_text(self, version: int, newest: dict | None) -> str:
        """The record's version, the label files' size and time (so a save or a run of
        `autolabel` moves it) and the newest round's picture (so the add form shows the one the
        scorer just replaced)."""
        parts = [str(version)]
        for path in (self.server.dart_labels_path, self.server.labels_path,
                     self.server.auto_store.path):
            stamp = dartlabels.file_stamp(path)
            parts.append("-" if stamp is None else f"{stamp[0]}.{stamp[1]}")
        picture = None if newest is None else self._picture_stamp(newest["session_id"], newest["id"])
        parts.append(picture or "-")
        return "-".join(parts)

    def _add_label_status(self, session: dict) -> None:
        """Label status on each round and dart of a session payload, and on a dart clicked
        outside its recorded segment the segment clicked; never fails the page."""
        try:
            with self._record() as rec:
                rounds = {r["id"]: r for r in rec.label_rounds(session["id"])}
            store = self.server.label_store
            calibration = self.server.calibration()
            for r in session["rounds"]:
                full = rounds.get(r["id"])
                if full is None:
                    continue
                labels = store.labels_for(full)
                st = dartlabels.status(full, labels)
                clicks = dartlabels.click_segments(full, labels, *calibration)
                r["label"] = {"round": st["round"], "labelled": st["labelled"], "of": st["of"]}
                for d in r["darts"]:
                    d["label"] = st["darts"].get(d["id"])
                    seg = clicks.get(d["id"])
                    if seg is not None and seg != d["segment"]:
                        d["click"] = {"segment": seg, "name": segment_name(seg)}
        except Exception:
            for r in session.get("rounds", []):
                r.pop("label", None)
                for d in r.get("darts", []):
                    d.pop("label", None)
                    d.pop("click", None)

    # -- the round's picture (roundpicture.py writes it) ----------------

    def _picture_path(self, session_id: int, round_id: int) -> Path:
        return round_picture_path(self.server.frames_dir, session_id, round_id)

    def _picture_stamp(self, session_id: int, round_id: int) -> str | None:
        try:
            return _stamp(self._picture_path(session_id, round_id).stat())
        except Exception:  # none yet, or it cannot be looked at: the page shows none
            return None

    def _add_pictures(self, session: dict) -> None:
        for r in session["rounds"]:
            r["picture"] = self._picture_stamp(session["id"], r["id"])

    def _round_picture(self, round_id: int) -> None:
        with self._record() as rec:
            place = rec.round_place(round_id)
        if place is None:
            self._error(404, "unknown round")
            return
        try:
            data = self._picture_path(place["session_id"], round_id).read_bytes()
        except OSError:
            self._error(404, "no picture")
            return
        self._send(200, data, "image/jpeg", no_store=True)

    def _add_before(self, round_id: int, segment: str, body: dict) -> None:
        """The label kit's "Another dart here": a missed dart that the picture of the dart
        ``before`` shows, so it goes just before that one and is labelled on its picture.
        The answer carries the round as the kit shows it."""
        before = body["before"]
        if type(before) is not int:
            raise _BadRequest("before must be a dart id")
        if "position" in body or "picture" in body:
            raise _BadRequest("give before, or position and picture, not both")
        with self._record() as rec:
            dart = rec.add_missed_dart(round_id, segment, before=before)
            round_ = rec.label_round(round_id)
        self._json(200, {"dart": dart, "round": self._round_view(round_)})

    def _add_with_picture(self, rec: Record, round_id: int, segment: str,
                          position: int | None, seen: str) -> dict:
        """Add a missed dart shown by the round's picture, the one stamped ``seen``.

        A picture holds the darts at or before its own dart's place, so it must ask
        for every dart it shows. When a dart's own picture is this one, the missed
        dart was already up as that dart was scored: it goes before it and needs no
        picture of its own. Otherwise it goes last, with a copy.
        """
        place = rec.round_place(round_id)
        if place is None:
            raise NotFound(f"No round {round_id}")
        if position is not None and position != place["live"] + 1:
            raise _BadRequest(_NOT_LAST)
        try:
            source = self._picture_path(place["session_id"], round_id).open("rb")
        except FileNotFoundError:
            raise _BadRequest(_NO_PICTURE) from None
        with source:  # stamp and bytes from one open file: a replacement cannot slip between
            if _stamp(os.fstat(source.fileno())) != seen:
                raise _BadRequest(_PICTURE_CHANGED)
            data = source.read()
        for dart in rec.round_darts(round_id):        # in place order: the first one counts
            if self._same_picture(dart["frame_path"], data):
                return rec.add_missed_dart(round_id, segment, dart["position"])
        copy = self._write_copy(place, data)
        try:
            # no position: last, whatever was added since the check above
            return rec.add_missed_dart(
                round_id, segment,
                frame_path=copy.relative_to(self.server.frames_dir.parent).as_posix())
        except BaseException:
            copy.unlink(missing_ok=True)
            raise

    def _same_picture(self, frame_path: str | None, data: bytes) -> bool:
        if not frame_path:
            return False
        try:
            return (self.server.frames_dir.parent / frame_path).read_bytes() == data
        except OSError:  # missing or unreadable: no match
            return False

    def _write_copy(self, place: dict, data: bytes) -> Path:
        """The dart's own file, named like the scorer's frames; never over an existing one."""
        folder = self.server.frames_dir / str(place["session_id"])
        folder.mkdir(parents=True, exist_ok=True)
        ms = int(time.time() * 1000)
        while True:
            path = folder / f"r{place['number']}_{ms}.jpg"
            try:
                target = path.open("xb")
            except FileExistsError:
                ms += 1
                continue
            try:
                with target:
                    target.write(data)
            except BaseException:
                path.unlink(missing_ok=True)
                raise
            return path

    def _frame(self, dart_id: int) -> None:
        with self._record() as rec:
            dart = rec.get_dart(dart_id)
        if dart is None or not dart["frame_path"]:
            self._error(404, "no frame")
            return
        frames_dir = self.server.frames_dir.resolve()
        target = (self.server.frames_dir.parent / dart["frame_path"]).resolve()
        if not target.is_relative_to(frames_dir) or not target.is_file():
            self._error(404, "no frame")
            return
        try:
            data = target.read_bytes()
        except OSError:
            self._error(404, "no frame")
            return
        self._send(200, data, "image/jpeg", no_store=True)

    # -- POST -----------------------------------------------------------

    def do_POST(self) -> None:
        self._dispatch(self._post)

    def _post(self) -> None:
        path = self.path.split("?", 1)[0]
        if path == "/api/live/dismiss-warning":
            self._dismiss_warning()
            return
        m = _DART_ACTION.fullmatch(path)
        if m:
            dart_id, action = int(m[1]), m[2]
            body = self._read_object(allow_empty=action != "correct")
            segment = self._segment(body) if action == "correct" else None
            with self._record() as rec:
                if action == "correct":
                    dart = rec.correct(dart_id, segment)
                else:
                    dart = getattr(rec, action)(dart_id)
            self._json(200, {"dart": dart})
            return
        m = _PICTURE_LABELS.fullmatch(path)
        if m:
            self._picture_save(int(m[1]))
            return
        m = _ROUND_DARTS.fullmatch(path)
        if m:
            body = self._read_object(allow_empty=False)
            segment = self._segment(body)
            position = body.get("position")
            if position is not None and (type(position) is not int):
                raise _BadRequest("position must be an integer")
            seen = body.get("picture")
            if seen is not None and not isinstance(seen, str):
                raise _BadRequest("picture must be a string")
            if "before" in body:
                self._add_before(int(m[1]), segment, body)
                return
            with self._record() as rec:
                if seen is None:
                    dart = rec.add_missed_dart(int(m[1]), segment, position)
                else:
                    dart = self._add_with_picture(rec, int(m[1]), segment, position, seen)
            self._json(200, {"dart": dart})
            return
        self._error(404, "not found")

    def _dismiss_warning(self) -> None:
        """The one thing a page can tell the running scorer: drop the picture warning."""
        self._read_object(allow_empty=True)
        live = self.server.live
        if live is None:
            self._error(503, "overlay not running")
        elif not live.dismiss_warnings():
            self._error(503, "no picture check running")
        else:
            self._json(200, {"dismissed": True})

    @staticmethod
    def _segment(body: dict) -> str:
        segment = body.get("segment")
        if not isinstance(segment, str):
            raise _BadRequest("segment must be a string")
        return segment

    def _record(self):
        return _OpenRecord(self.server.db_path)


_OVERLAY_ROUTES = {
    "/overlay": _Handler._overlay_board,
    "/overlay/neon": _Handler._overlay_neon,
    "/overlay/score": _Handler._overlay_score,
    "/overlay/ping.gif": _Handler._overlay_ping,
    "/overlay/empty.jpg": _Handler._overlay_empty,
    "/overlay/darts.png": _Handler._overlay_darts,
    "/api/overlay/geometry": _Handler._overlay_geometry,
    "/api/overlay/events": _Handler._overlay_events,
    "/overlay/stream.mjpg": _Handler._overlay_stream,
}


class _OpenRecord:
    """Context manager: a Record opened in this thread and closed on exit."""

    def __init__(self, path):
        self._path = path

    def __enter__(self) -> Record:
        self._rec = Record(self._path)
        return self._rec

    def __exit__(self, *exc) -> None:
        self._rec.close()


def make_server(port: int = config.WEB_PORT, db_path=None, frames_dir=None,
                live=None, mapping=None, calibrated_at=None,
                labels_path=None, dart_labels_path=None,
                calibration_path=None) -> ThreadingHTTPServer:
    """Bind 127.0.0.1:port (0 = ephemeral). Raises OSError if the port is taken.

    ``live`` is the scorer's LiveHub (None: the overlay routes answer 503).
    ``mapping`` and ``calibrated_at`` (the calibration file's mtime) let the
    label page check clicks against the board; ``labels_path`` defaults to the
    label file beside the database. With ``calibration_path`` the calibration is read
    again when that file changes; the scorer passes none and keeps its session's."""
    return _Server(("127.0.0.1", port), _Handler, db_path, frames_dir, live,
                   mapping, calibrated_at, labels_path, dart_labels_path, calibration_path)


def start_in_thread(port: int = config.WEB_PORT, db_path=None, frames_dir=None, live=None,
                    mapping=None, calibrated_at=None):
    """Serve in a daemon thread; None (silently) if the server cannot be created."""
    try:
        httpd = make_server(port, db_path, frames_dir, live, mapping, calibrated_at)
    except Exception:  # a bad port must never raise into the scorer
        return None
    threading.Thread(target=httpd.serve_forever, name="dartboard-web", daemon=True).start()
    return httpd


def page_url(port: int) -> str:
    return f"http://127.0.0.1:{port}/"


def parse_args(argv=None):
    """Command line -> (port, db_path, frames_dir, open_browser).

    db_path and frames_dir are None (the configured record) unless --db is
    given; then frames live in ``<db dir>/frames``.
    """
    parser = argparse.ArgumentParser(description="Browse and edit the dart record")
    parser.add_argument("--port", type=int, default=config.WEB_PORT)
    parser.add_argument("--db", type=Path, default=None, help="serve this database instead")
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args(argv)
    frames = None if args.db is None else args.db.parent / "frames"
    return args.port, args.db, frames, not args.no_browser


def main() -> None:
    port, db_path, frames_dir, open_browser = parse_args()
    mapping, calibrated_at = playlabels.load_calibration()
    try:
        httpd = make_server(port, db_path, frames_dir, mapping=mapping,
                            calibrated_at=calibrated_at,
                            calibration_path=config.BOARD_HOMOGRAPHY_PATH)
    except OSError as e:
        sys.exit(f"cannot listen on port {port}: {e}")
    url = page_url(httpd.server_address[1])
    print(url, flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()


if __name__ == "__main__":
    main()
