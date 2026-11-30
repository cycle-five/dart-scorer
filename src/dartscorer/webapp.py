"""Local web server exposing the dart record as a JSON API.

Standard library only. Binds 127.0.0.1. Each request opens its own
``Record`` (sqlite connections are per-thread) and closes it.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import traceback
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import config, stats
from .record import NotFound, Record, RecordError
from .webpage import PAGE

_SESSION = re.compile(r"/api/sessions/(\d+)")
_FRAME = re.compile(r"/api/darts/(\d+)/frame")
_DART_ACTION = re.compile(r"/api/darts/(\d+)/(confirm|correct|delete|restore)")
_ROUND_DARTS = re.compile(r"/api/rounds/(\d+)/darts")
MAX_BODY = 65536


class _TooLarge(Exception):
    pass


class _BadRequest(RecordError):
    """A malformed request body (HTTP 400)."""


class _UnsupportedType(Exception):
    pass


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, addr, handler, db_path, frames_dir):
        self.db_path = Path(config.RECORD_DB_PATH if db_path is None else db_path)
        self.frames_dir = Path(config.RECORD_FRAMES_DIR if frames_dir is None else frames_dir)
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
        if path == "/":
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            return
        if path == "/api/version":
            with self._record() as rec:
                self._json(200, {"version": rec.version()})
            return
        if path == "/api/sessions":
            with self._record() as rec:
                self._json(200, {
                    "sessions": rec.list_sessions(),
                    "default": rec.default_session_id(),
                })
            return
        m = _SESSION.fullmatch(path)
        if m:
            with self._record() as rec:
                session = rec.get_session(int(m[1]))
            if session is None:
                self._error(404, "unknown session")
            else:
                self._json(200, session)
            return
        m = _FRAME.fullmatch(path)
        if m:
            self._frame(int(m[1]))
            return
        self._error(404, "not found")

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


class _OpenRecord:
    """Context manager: a Record opened in this thread and closed on exit."""

    def __init__(self, path):
        self._path = path

    def __enter__(self) -> Record:
        self._rec = Record(self._path)
        return self._rec

    def __exit__(self, *exc) -> None:
        self._rec.close()


def make_server(port: int = config.WEB_PORT, db_path=None, frames_dir=None) -> ThreadingHTTPServer:
    """Bind 127.0.0.1:port (0 = ephemeral). Raises OSError if the port is taken."""
    return _Server(("127.0.0.1", port), _Handler, db_path, frames_dir)


def start_in_thread(port: int = config.WEB_PORT, db_path=None, frames_dir=None):
    """Serve in a daemon thread; None (silently) if the server cannot be created."""
    try:
        httpd = make_server(port, db_path, frames_dir)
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
    try:
        httpd = make_server(port, db_path, frames_dir)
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
