"""Local web server exposing the dart record as a JSON API.

Standard library only. Binds 127.0.0.1. Each request opens its own
``Record`` (sqlite connections are per-thread) and closes it.
"""

from __future__ import annotations

import argparse
import json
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

from . import config, dartlabels, playlabels, stats
from .labelkit import KIT_PAGE
from .labelpage import LABEL_PAGE
from .overlaypage import BOARD_PAGE, SCORE_PAGE
from .record import NotFound, Record, RecordError
from .webpage import PAGE

_SESSION = re.compile(r"/api/sessions/(\d+)")
_FRAME = re.compile(r"/api/darts/(\d+)/frame")
_DART_ACTION = re.compile(r"/api/darts/(\d+)/(confirm|correct|delete|restore)")
_ROUND_DARTS = re.compile(r"/api/rounds/(\d+)/darts")
_ROUND_LABELS = re.compile(r"/api/rounds/(\d+)/labels")
_PICTURE_LABELS = re.compile(r"/api/pictures/(\d+)/labels")
_LABEL_ROUND = re.compile(r"/api/label/rounds/(\d+)")
_LABEL_FRAME = re.compile(r"/api/label/frames/(\d+)")
_DIGITS = re.compile(r"\d+")
MAX_BODY = 65536
# A 1x1 transparent GIF: the overlay pages fetch it to learn whether the scorer is up.
_PING_GIF = bytes.fromhex("47494638396101000100800000000000ffffff21f90401000000002c00000000010001000002024401003b")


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
                 dart_labels_path=None):
        self.live = live
        self.db_path = Path(config.RECORD_DB_PATH if db_path is None else db_path)
        self.frames_dir = Path(config.RECORD_FRAMES_DIR if frames_dir is None else frames_dir)
        self.mapping = mapping
        self.calibrated_at = calibrated_at
        self.labels_path = Path(playlabels.labels_path_for(self.db_path)
                                if labels_path is None else labels_path)
        self.dart_labels_path = Path(dartlabels.labels_path_for(self.db_path)
                                     if dart_labels_path is None else dart_labels_path)
        self.label_store = dartlabels.LabelStore(self.dart_labels_path, self.labels_path)
        super().__init__(addr, handler)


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
        m = _LABEL_ROUND.fullmatch(path)
        if m:
            self._label_round(int(m[1]))
            return
        m = _ROUND_LABELS.fullmatch(path)
        if m:
            self._round_labels(int(m[1]))
            return
        if path == "/":
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/version":
            with self._record() as rec:
                version = rec.version()
            self._json(200, {"version": self._version_text(version)})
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
                self._json(200, session)
            return
        m = _FRAME.fullmatch(path)
        if m:
            self._frame(int(m[1]))
            return
        self._error(404, "not found")

    # -- stream overlay -------------------------------------------------

    def _overlay_board(self) -> None:
        self._send(200, BOARD_PAGE.encode("utf-8"), "text/html; charset=utf-8")

    def _overlay_score(self) -> None:
        self._send(200, SCORE_PAGE.encode("utf-8"), "text/html; charset=utf-8")

    def _overlay_ping(self) -> None:
        self._send(200, _PING_GIF, "image/gif", no_store=True)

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
            rows = rec.label_rows(sid)
        result = dartlabels.queue(rounds, self.server.label_store, values["filter"])
        # Legacy keys for the old Label page (frames, done, counts.frames/excluded),
        # computed as before; Task 5 drops them with the old page.
        legacy = playlabels.queue(
            rows, self.server.label_store.old_labels(),
            values["filter"] if values["filter"] in playlabels.FILTERS else "all")
        by_id = {r["id"]: r for r in legacy["rounds"]}
        for r in result["rounds"]:
            old = by_id.get(r["id"])
            r["frames"] = old["frames"] if old else r["pictures"]
            r["done"] = old["done"] if old else 0
        result["counts"]["frames"] = legacy["counts"]["frames"]
        result["counts"]["excluded"] = legacy["counts"]["excluded"]
        self._json(200, result)

    def _round_labels(self, round_id: int) -> None:
        with self._record() as rec:
            round_ = rec.label_round(round_id)
        if round_ is None:
            self._error(404, "unknown round")
            return
        self._json(200, self._round_view(round_))

    def _round_view(self, round_: dict) -> dict:
        store = self.server.label_store
        return dartlabels.round_view(
            round_, store.labels_for(round_), self.server.mapping,
            self.server.calibrated_at, store.old_labels())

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
        store = self.server.label_store
        dartlabels.save(self.server.dart_labels_path, round_, dart_id, body,
                        store.labels_for(round_), time.time)
        self._json(200, {"round": self._round_view(round_)})

    def _version_text(self, version: int) -> str:
        """The record's version plus both label files' size and time, so a save moves it."""
        parts = [str(version)]
        for path in (self.server.dart_labels_path, self.server.labels_path):
            stamp = dartlabels._stamp(path)
            parts.append("-" if stamp is None else f"{stamp[0]}.{stamp[1]}")
        return "-".join(parts)

    def _add_label_status(self, session: dict) -> None:
        """Label status on each round and dart of a session payload; never fails the page."""
        try:
            with self._record() as rec:
                rounds = {r["id"]: r for r in rec.label_rounds(session["id"])}
            store = self.server.label_store
            for r in session["rounds"]:
                full = rounds.get(r["id"])
                if full is None:
                    continue
                st = store.status_for(full)
                r["label"] = {"round": st["round"], "labelled": st["labelled"], "of": st["of"]}
                for d in r["darts"]:
                    d["label"] = st["darts"].get(d["id"])
        except Exception:
            for r in session.get("rounds", []):
                r.pop("label", None)
                for d in r.get("darts", []):
                    d.pop("label", None)

    def _label_round(self, round_id: int) -> None:
        with self._record() as rec:
            round_ = rec.label_round(round_id)
        if round_ is None:
            self._error(404, "unknown round")
            return
        labels = playlabels.read_labels(self.server.labels_path)
        self._json(200, playlabels.round_view(
            round_, labels, self.server.mapping, self.server.calibrated_at))

    def _label_save(self, dart_id: int) -> None:
        body = self._read_object(allow_empty=False)
        with self._record() as rec:
            dart = rec.get_dart(dart_id)
            round_ = None if dart is None else rec.label_round(dart["round_id"])
        if round_ is None:
            self._error(404, "unknown dart")
            return
        frame = playlabels.save(self.server.labels_path, round_, dart_id, body,
                                self.server.mapping, self.server.calibrated_at)
        self._json(200, {"frame": frame})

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
        m = _LABEL_FRAME.fullmatch(path)
        if m:
            self._label_save(int(m[1]))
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
            with self._record() as rec:
                dart = rec.add_missed_dart(int(m[1]), segment, position)
            self._json(200, {"dart": dart})
            return
        self._error(404, "not found")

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
    "/overlay/score": _Handler._overlay_score,
    "/overlay/ping.gif": _Handler._overlay_ping,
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
                labels_path=None, dart_labels_path=None) -> ThreadingHTTPServer:
    """Bind 127.0.0.1:port (0 = ephemeral). Raises OSError if the port is taken.

    ``live`` is the scorer's LiveHub (None: the overlay routes answer 503).
    ``mapping`` and ``calibrated_at`` (the calibration file's mtime) let the
    label page check clicks against the board; ``labels_path`` defaults to the
    label file beside the database."""
    return _Server(("127.0.0.1", port), _Handler, db_path, frames_dir, live,
                   mapping, calibrated_at, labels_path, dart_labels_path)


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
                            calibrated_at=calibrated_at)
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
