"""Tests for the local web server over the dart record."""

import http.client
import json
import os
import re
import shutil
import sqlite3
import subprocess
import threading
import time
import urllib.error
import urllib.request
from contextlib import closing
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from dartscorer import autolabels, config, dartlabels  # noqa: E402
from dartscorer.labelkit import KIT_CSS, KIT_SCRIPT  # noqa: E402
from dartscorer.live import LiveHub  # noqa: E402
from dartscorer.livepage import LIVE_PAGE  # noqa: E402
from dartscorer.record import Record, RecordError, round_picture_path  # noqa: E402
from dartscorer.webapp import make_server, start_in_thread  # noqa: E402


class Served:
    def __init__(self, base, httpd, db, frames):
        self.base, self.httpd, self.db, self.frames = base, httpd, db, frames


@pytest.fixture
def server(tmp_path):
    db = tmp_path / "r.db"
    frames = tmp_path / "frames"
    (frames / "1").mkdir(parents=True)
    cv2.imwrite(str(frames / "1" / "a.jpg"), np.zeros((8, 8, 3), np.uint8))
    rec = Record(db)
    sid = rec.start_session("w.pt", "tip")
    rid = rec.start_round(sid)
    for seg, geo, agrees, fp in (
        ("S9", 1.0, True, "frames/1/a.jpg"),
        ("S9", 0.08, False, None),
        ("S5", 1.0, True, None),
    ):
        rec.add_scored_dart(
            rid, segment=seg, tip=(10, 20), yolo_confidence=0.9,
            geo_confidence=geo, geo_agrees=agrees, frame_path=fp,
        )
    rec.close()
    httpd = make_server(0, db, frames)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        yield Served(f"http://127.0.0.1:{httpd.server_address[1]}", httpd, db, frames)
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join()


def _do(req):
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        try:
            return e.code, e.headers, e.read()
        finally:
            e.close()


def _parse(headers, body):
    if headers.get("Content-Type", "").startswith("application/json"):
        return json.loads(body)
    return body


def get(url):
    status, headers, body = _do(urllib.request.Request(url))
    return status, _parse(headers, body)


def post(url, body=None, ctype="application/json"):
    if body is None:
        data = b""
    elif isinstance(body, bytes):
        data = body
    else:
        data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST", headers={"Content-Type": ctype})
    status, headers, resp = _do(req)
    return status, _parse(headers, resp)


def test_page_is_served(server):
    status, headers, body = _do(urllib.request.Request(server.base + "/"))
    assert status == 200
    assert headers["Content-Type"].startswith("text/html")
    assert body.startswith(b"<!doctype html>")


def test_version_and_sessions(server):
    version = get(server.base + "/api/version")[1]["version"]
    assert version.split("-")[0].isdigit() and int(version.split("-")[0]) >= 1
    status, data = get(server.base + "/api/sessions")
    assert status == 200
    assert data["default"] == 1
    assert data["sessions"][0]["needs_review"] == 1


def test_session_detail_and_404(server):
    status, data = get(server.base + "/api/sessions/1")
    assert status == 200
    assert data["rounds"][0]["total"] == 23
    assert get(server.base + "/api/sessions/99")[0] == 404
    assert get(server.base + "/api/sessions/abc")[0] == 404


def test_confirm_correct_delete_restore_roundtrip(server):
    b = server.base + "/api/darts/2"
    s, d = post(b + "/correct", {"segment": "s12"})
    assert s == 200 and d["dart"]["status"] == "corrected"
    assert d["dart"]["name"] == "Single 12"
    s, d = post(b + "/confirm")
    assert s == 400 and "already corrected" in d["error"]
    s, d = post(server.base + "/api/darts/1/confirm")
    assert s == 200 and d["dart"]["status"] == "confirmed"
    s, d = post(b + "/delete")
    assert s == 200 and d["dart"]["status"] == "deleted"
    s, d = post(b + "/restore")
    assert s == 200 and d["dart"]["status"] != "deleted"


def test_add_missed_dart_and_full_round_is_400(server):
    assert post(server.base + "/api/darts/3/delete")[0] == 200
    s, d = post(server.base + "/api/rounds/1/darts", {"segment": "t20", "position": 1})
    assert s == 200 and d["dart"]["segment"] == "T20"
    s, d = post(server.base + "/api/rounds/1/darts", {"segment": "t20"})
    assert s == 400 and "full" in d["error"]


def test_bad_segment_is_400_with_message(server):
    s, d = post(server.base + "/api/darts/1/correct", {"segment": "s25"})
    assert s == 400 and d["error"]


def test_malformed_bodies_are_400(server):
    url = server.base + "/api/darts/1/correct"
    for body in (b"not json", b"[1]", b"{}", {"segment": 5}):
        assert post(url, body)[0] == 400, body
    add = server.base + "/api/rounds/1/darts"
    post(server.base + "/api/darts/3/delete")
    for pos in ("x", 1.5, True, [1]):
        assert post(add, {"segment": "t20", "position": pos})[0] == 400, pos


def test_post_without_json_content_type_is_415(server):
    s, _ = post(server.base + "/api/darts/2/correct", {"segment": "s12"}, ctype="text/plain")
    assert s == 415
    assert get(server.base + "/api/sessions/1")[1]["rounds"][0]["darts"][1]["status"] == "unreviewed"


def test_unknown_dart_and_unknown_route_are_404(server):
    assert post(server.base + "/api/darts/99/confirm")[0] == 404
    assert post(server.base + "/api/darts/x/confirm")[0] == 404
    assert post(server.base + "/api/rounds/99/darts", {"segment": "t20"})[0] == 404
    assert get(server.base + "/api/nothing")[0] == 404
    assert post(server.base + "/api/darts/1/explode")[0] == 404


def test_frame_served(server):
    status, headers, body = _do(urllib.request.Request(server.base + "/api/darts/1/frame"))
    assert status == 200
    assert headers["Content-Type"] == "image/jpeg"
    assert body.startswith(b"\xff\xd8")


def test_frame_missing_file_or_no_path_is_404(server):
    (server.frames / "1" / "a.jpg").unlink()
    assert get(server.base + "/api/darts/1/frame")[0] == 404
    assert get(server.base + "/api/darts/2/frame")[0] == 404
    assert get(server.base + "/api/darts/99/frame")[0] == 404
    assert get(server.base + "/api/sessions/1")[0] == 200


def test_frame_path_cannot_escape_frames_dir(server, tmp_path):
    (tmp_path / "secret.txt").write_text("secret")
    for path in ("../secret.txt", "frames/../secret.txt"):
        con = sqlite3.connect(server.db)
        con.execute("UPDATE darts SET frame_path = ? WHERE id = 1", (path,))
        con.commit()
        con.close()
        assert get(server.base + "/api/darts/1/frame")[0] == 404, path


def test_port_in_use(server):
    port = server.httpd.server_address[1]
    with pytest.raises(OSError):
        make_server(port, server.db, server.frames)
    assert start_in_thread(port, server.db, server.frames) is None


def test_binds_loopback_only(server):
    assert server.httpd.server_address[0] == "127.0.0.1"


def test_page_is_self_contained(server):
    status, body = get(server.base + "/")
    assert status == 200
    page = body.decode() if isinstance(body, bytes) else body
    assert "/api/version" in page
    for banned in ('src="http', 'href="http', "//cdn", "@import", "innerHTML"):
        assert banned not in page, banned


def test_parse_args_db_sets_frames_beside_it(tmp_path):
    from dartscorer.webapp import parse_args

    db = tmp_path / "demo.db"
    assert parse_args(["--db", str(db), "--port", "8799", "--no-browser"]) == (
        8799, db, tmp_path / "frames", False)
    port, db_path, frames, browser = parse_args([])
    assert (db_path, frames, browser) == (None, None, True)


def _raw(server, method, path, headers, body=b""):
    import http.client
    port = server.httpd.server_address[1]
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.putrequest(method, path, skip_host=True)
    for k, v in headers.items():
        conn.putheader(k, v)
    conn.endheaders(body)
    resp = conn.getresponse()
    data = resp.read()
    conn.close()
    return resp.status, data


def _dart_id(server):
    rec = Record(server.db)
    try:
        return rec.get_session(rec.default_session_id())["rounds"][0]["darts"][0]["id"]
    finally:
        rec.close()


def test_foreign_host_is_forbidden(server):
    did = _dart_id(server)
    status, data = _raw(server, "GET", "/api/version", {"Host": "evil.example"})
    assert status == 403 and json.loads(data) == {"error": "forbidden host"}
    body = b'{"segment": "t20"}'
    status, data = _raw(server, "POST", f"/api/darts/{did}/correct", {
        "Host": "evil.example", "Content-Type": "application/json",
        "Content-Length": str(len(body))}, body)
    assert status == 403 and json.loads(data) == {"error": "forbidden host"}
    rec = Record(server.db)
    assert rec.get_dart(did)["status"] == "unreviewed"
    rec.close()


def test_local_host_names_are_accepted(server):
    port = server.httpd.server_address[1]
    for host in (f"localhost:{port}", f"127.0.0.1:{port}"):
        status, _ = _raw(server, "GET", "/api/version", {"Host": host})
        assert status == 200, host
    status, _ = _raw(server, "GET", "/api/version", {"Host": f"localhost:{port + 1}"})
    assert status == 403


def test_oversized_body_is_refused_unread(server):
    did = _dart_id(server)
    status, data = _raw(server, "POST", f"/api/darts/{did}/correct", {
        "Host": f"127.0.0.1:{server.httpd.server_address[1]}",
        "Content-Type": "application/json", "Content-Length": "65537"})
    assert status == 413 and json.loads(data) == {"error": "request too large"}


def test_bad_content_length_is_400(server):
    did = _dart_id(server)
    host = f"127.0.0.1:{server.httpd.server_address[1]}"
    for bad in ("abc", "-5"):
        status, _ = _raw(server, "POST", f"/api/darts/{did}/confirm", {
            "Host": host, "Content-Type": "application/json", "Content-Length": bad})
        assert status == 400, bad


def test_start_in_thread_never_raises():
    assert start_in_thread(70000) is None


# -- /api/stats ---------------------------------------------------------------

def test_stats_all_and_session(server):
    for scope in ("all", "session:1"):
        status, data = get(server.base + f"/api/stats?scope={scope}")
        assert status == 200
        assert data["volume"]["darts"] == 3
        assert data["scoring"]["points"] == 23


def test_stats_day_scope(server):
    import time
    today = time.strftime("%Y-%m-%d")
    assert get(server.base + f"/api/stats?scope=day:{today}")[1]["volume"]["darts"] == 3
    status, data = get(server.base + "/api/stats?scope=day:2000-01-01")
    assert status == 200
    assert data["volume"]["darts"] == 0
    assert data["scoring"]["three_dart_average"] is None


@pytest.mark.parametrize("query", [
    "?scope=nope", "?scope=session:abc", "?scope=day:2026-13-40", "",
    "?scope=all&scope=all", "?scope=", "?other=all", "?scope=session:99999999999999999999",
])
def test_stats_bad_scope_is_400(server, query):
    status, data = get(server.base + "/api/stats" + query)
    assert status == 400
    assert data["error"]


def test_stats_unknown_session_is_404(server):
    assert get(server.base + "/api/stats?scope=session:99")[0] == 404


def test_stats_follows_a_correction(server):
    assert post(server.base + "/api/darts/2/correct", {"segment": "t20"})[0] == 200
    assert get(server.base + "/api/stats?scope=all")[1]["scoring"]["points"] == 74


def test_existing_routes_ignore_query_strings(server):
    assert get(server.base + "/api/version?x=1")[0] == 200
    assert get(server.base + "/api/sessions/1?x=1")[0] == 200


def test_stats_rejects_foreign_host(server):
    status, _ = _raw(server, "GET", "/api/stats?scope=all", {"Host": "evil.example"})
    assert status == 403


def test_page_has_stats_view_and_stays_self_contained(server):
    status, body = get(server.base + "/")
    assert status == 200
    page = body.decode() if isinstance(body, bytes) else body
    for needed in ("/api/stats", "createElementNS", "All time"):
        assert needed in page, needed
    for banned in ('src="http', 'href="http', "//cdn", "@import", "innerHTML"):
        assert banned not in page, banned


# -- stream overlay routes ---------------------------------------------------


@pytest.fixture
def live_server(tmp_path):
    hub = LiveHub(out=lambda *_: None, build="t")
    httpd = make_server(0, tmp_path / "r.db", tmp_path / "frames", live=hub)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    served = Served(f"http://127.0.0.1:{httpd.server_address[1]}", httpd, None, None)
    served.hub = hub
    try:
        yield served
    finally:
        hub.close()
        httpd.shutdown()
        httpd.server_close()
        t.join()


def _open(base, path, host=None):
    """GET over a raw connection; the caller reads the stream from response.fp."""
    port = int(base.rsplit(":", 1)[1])
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    conn.putrequest("GET", path, skip_host=True)
    conn.putheader("Host", host or f"127.0.0.1:{port}")
    conn.endheaders()
    return conn, conn.getresponse()


def _read_until(fp, wanted, deadline_s=5.0):
    """Read lines until one starts with `wanted`; returns it. Bounded by a deadline."""
    end = time.monotonic() + deadline_s
    while time.monotonic() < end:
        line = fp.readline()
        if line == b"":
            raise AssertionError(f"stream ended before {wanted!r}")
        if line.startswith(wanted):
            return line
    raise AssertionError(f"no {wanted!r} within {deadline_s}s")


@pytest.mark.parametrize("path, name, ctype", [
    ("/overlay/empty.jpg", "empty_jpeg", "image/jpeg"),
    ("/overlay/darts.png", "darts_png", "image/png"),
])
def test_the_overlay_pictures(live_server, monkeypatch, path, name, ctype):
    assert get(live_server.base + path) == (404, {"error": "no picture yet"})
    monkeypatch.setattr(live_server.hub, name, lambda: b"a picture")
    status, headers, body = _do(urllib.request.Request(live_server.base + path + "?n=3"))
    assert (status, body) == (200, b"a picture")
    assert headers["Content-Type"] == ctype and headers["Cache-Control"] == "no-store"
    status, _ = _raw(live_server, "GET", path, {"Host": "evil.example"})
    assert status == 403


def test_overlay_pages_served_without_a_hub(server):
    for path, word in (("/overlay", "board"), ("/overlay/score", "scoreboard")):
        status, headers, body = _do(urllib.request.Request(server.base + path))
        assert status == 200 and headers["Content-Type"] == "text/html; charset=utf-8"
        assert word in body.decode()


def test_ping_gif(server):
    status, headers, body = _do(urllib.request.Request(server.base + "/overlay/ping.gif"))
    assert status == 200 and headers["Content-Type"] == "image/gif"
    assert body.startswith(b"GIF89a") and headers["Cache-Control"] == "no-store"


def test_overlay_api_is_503_without_a_hub(server):
    for path in ("/api/overlay/events", "/api/overlay/geometry", "/overlay/stream.mjpg",
                 "/overlay/empty.jpg", "/overlay/darts.png"):
        assert get(server.base + path) == (503, {"error": "overlay not running"})


def test_geometry_waits_for_a_picture(live_server):
    assert get(live_server.base + "/api/overlay/geometry") == (503, {"error": "no picture yet"})
    live_server.hub.frame(np.zeros((40, 60, 3), np.uint8))
    status, g = get(live_server.base + "/api/overlay/geometry")
    assert status == 200 and (g["width"], g["height"]) == (60, 40)


def test_events_send_the_state_then_changes(live_server):
    conn, resp = _open(live_server.base, "/api/overlay/events")
    try:
        assert resp.status == 200
        assert resp.getheader("Content-Type") == "text/event-stream; charset=utf-8"
        assert resp.getheader("Cache-Control") == "no-store"
        assert resp.fp.readline() == b"retry: 1000\n"
        _read_until(resp.fp, b"event: state")
        first = json.loads(resp.fp.readline()[len(b"data: "):])
        assert first["seq"] == 1 and first["build"] == "t"
        live_server.hub.set_session(5)
        _read_until(resp.fp, b"event: state")
        second = json.loads(_read_until(resp.fp, b"data: ")[len(b"data: "):])
        assert second["session_id"] == 5 and second["seq"] == 2
    finally:
        conn.close()


def test_events_heartbeat(live_server, monkeypatch):
    monkeypatch.setattr(config, "OVERLAY_HEARTBEAT_SECONDS", 0.05)
    conn, resp = _open(live_server.base, "/api/overlay/events")
    try:
        _read_until(resp.fp, b"event: state")
        assert _read_until(resp.fp, b": keep", deadline_s=2.0) == b": keep\n"
    finally:
        conn.close()


def test_events_end_when_the_hub_closes(live_server):
    conn, resp = _open(live_server.base, "/api/overlay/events")
    try:
        _read_until(resp.fp, b"event: state")
        live_server.hub.close()
        end = time.monotonic() + 2.0
        while resp.fp.readline() != b"":
            assert time.monotonic() < end, "stream did not end"
    finally:
        conn.close()


def test_events_check_the_host(live_server):
    status, data = _raw(live_server, "GET", "/api/overlay/events", {"Host": "evil.example"})
    assert status == 403


def _feed(hub, stop):
    frame = np.zeros((40, 60, 3), np.uint8)
    while not stop.is_set():
        hub.frame(frame)
        time.sleep(0.02)


def test_stream_sends_jpeg_parts(live_server):
    stop = threading.Event()
    feeder = threading.Thread(target=_feed, args=(live_server.hub, stop), daemon=True)
    feeder.start()
    conn, resp = _open(live_server.base, "/overlay/stream.mjpg")
    try:
        assert resp.getheader("Content-Type") == "multipart/x-mixed-replace; boundary=frame"
        assert resp.getheader("Cache-Control") == "no-store"
        data = b""
        end = time.monotonic() + 5.0
        while (b"\xff\xd8" not in data or b"Content-Type: image/jpeg\r\n" not in data) \
                and time.monotonic() < end:
            chunk = resp.fp.read1(4096)
            assert chunk, "stream ended early"
            data += chunk
        assert b"--frame\r\n" in data
        assert b"Content-Type: image/jpeg\r\n" in data
        assert b"\xff\xd8" in data
    finally:
        stop.set()
        conn.close()
        feeder.join()


def test_stream_viewer_leaves(live_server):
    hub = live_server.hub
    stop = threading.Event()
    feeder = threading.Thread(target=_feed, args=(hub, stop), daemon=True)
    feeder.start()
    conn, resp = _open(live_server.base, "/overlay/stream.mjpg")
    try:
        end = time.monotonic() + 5.0
        while hub.viewers != 1:
            assert time.monotonic() < end, "viewer never registered"
            time.sleep(0.01)
        resp.close()  # an HTTP/1.0 response owns the socket; conn.close() alone leaves it open
        conn.close()
        end = time.monotonic() + 3.0
        while hub.viewers != 0:
            assert time.monotonic() < end, "viewer did not leave"
            time.sleep(0.02)
    finally:
        stop.set()
        conn.close()
        feeder.join()


# -- the label routes ------------------------------------------------------

def _rounds_url(server, query):
    return f"{server.base}/api/label/rounds?{query}"


def test_label_page_is_served(server):
    status, headers, body = _do(urllib.request.Request(server.base + "/label"))
    assert status == 200
    assert headers["Content-Type"].startswith("text/html")
    assert body


def test_label_rounds_lists_the_round(server):
    one = {"id": 1, "session_id": 1, "number": 1, "pictures": 1, "labelled": 0, "of": 1, "status": "unlabelled"}
    status, body = get(_rounds_url(server, "filter=all&session=all"))
    assert status == 200 and len(body["rounds"]) == 1
    assert body["rounds"][0] == one
    assert body["counts"] == {"rounds": 1, "darts": 1, "labelled": 0, "needs_you": 0, "covered": 0}
    status, body = get(_rounds_url(server, "filter=unsure&session=all"))
    assert status == 200 and len(body["rounds"]) == 1
    status, body = get(_rounds_url(server, "filter=wrong&session=1"))
    assert status == 200 and body["rounds"] == []


@pytest.mark.parametrize("query", [
    "", "filter=all", "session=all", "filter=nope&session=all",
    "filter=all&session=x", "filter=all&filter=all&session=all"])
def test_label_rounds_bad_query_is_400(server, query):
    status, body = get(_rounds_url(server, query))
    assert status == 400 and "error" in body


def _auto_line(server, reasons, tips=()):
    with closing(Record(server.db)) as rec:
        line = autolabels.make_line(rec.label_round(1), 1, (600, 570), "open", list(tips),
                                    reasons, [], 1.0)
    autolabels.append(autolabels.labels_path_for(server.db), [line], {})


def test_queue_route_needs_you(server):
    before = get(server.base + "/api/version")[1]["version"]
    _auto_line(server, ["hidden"])
    assert get(server.base + "/api/version")[1]["version"] != before
    status, body = get(_rounds_url(server, "filter=needs_you&session=all"))
    assert status == 200 and body["filter"] == "needs_you" and body["more"] == 0
    assert [(r["id"], r["reason"]) for r in body["rounds"]] == [(1, "hidden")]
    assert body["counts"] == {"rounds": 1, "darts": 1, "labelled": 0, "needs_you": 1, "covered": 0}
    for query in ("filter=all&session=all", "filter=wrong&session=1"):
        assert get(_rounds_url(server, query))[1]["counts"]["needs_you"] == 1
    with closing(Record(server.db)) as rec:
        other = rec.start_session("w.pt", "tip")
    body = get(_rounds_url(server, f"filter=needs_you&session={other}"))[1]
    assert body["rounds"] == [] and body["counts"]["needs_you"] == 0


def test_add_a_dart_from_a_picture(server):
    add = server.base + "/api/rounds/1/darts"
    assert post(add, {"segment": "m", "before": 1})[0] == 400                  # full
    assert post(server.base + "/api/darts/3/delete")[0] == 200
    status, body = post(add, {"segment": "m", "before": 1})
    assert status == 200 and (body["dart"]["segment"], body["dart"]["position"]) == ("MISS", 1)
    new = body["dart"]["id"]
    # the round as the kit shows it comes with it: picture 1 now asks for the missed dart too
    assert body["round"] == get(server.base + "/api/rounds/1/labels")[1]
    assert [d["dart_id"] for d in body["round"]["pictures"][0]["darts"]] == [new, 1]
    assert body["round"]["status"]["of"] == 2


@pytest.mark.parametrize("extra", [
    {"before": "1"}, {"before": True}, {"before": 1, "position": 1}, {"before": 1, "picture": "x"}, {"before": 99}])
def test_add_a_dart_from_a_picture_refuses(server, extra):
    assert post(server.base + "/api/darts/3/delete")[0] == 200
    before = get(server.base + "/api/sessions/1")[1]
    status, body = post(server.base + "/api/rounds/1/darts", {"segment": "m", **extra})
    assert status == 400 and body["error"]
    assert get(server.base + "/api/sessions/1")[1]["rounds"] == before["rounds"]


def test_queue_route_covered(server):
    with closing(sqlite3.connect(server.db)) as db, db:
        db.execute("UPDATE darts SET geo_confidence = 0 WHERE id = 1")
    status, body = get(_rounds_url(server, "filter=covered&session=all"))
    assert status == 200 and body["filter"] == "covered"
    assert [r["covered"] for r in body["rounds"]] == [[{"id": 1, "position": 1, "label": True, "check": True}]]
    for query in ("filter=all&session=all", "filter=needs_you&session=all"):
        assert get(_rounds_url(server, query))[1]["counts"]["covered"] == 1


@pytest.mark.parametrize("there", [False, True], ids=["no file", "a file that cannot be read"])
def test_queue_route_without_the_file(server, there):
    if there:
        autolabels.labels_path_for(server.db).mkdir()
    status, data = get(_rounds_url(server, "filter=all&session=all"))
    assert status == 200 and len(data["rounds"]) == 1 and data["counts"]["needs_you"] == 0
    status, data = get(_rounds_url(server, "filter=needs_you&session=all"))
    assert status == 200 and data["rounds"] == [] and data["more"] == 0
    assert get(server.base + "/api/version")[0] == 200


def test_label_rounds_unknown_session_is_404(server):
    status, _ = get(_rounds_url(server, "filter=all&session=99"))
    assert status == 404


def test_the_old_label_routes_are_gone(server):
    assert get(server.base + "/api/label/rounds/1")[0] == 404
    assert post(server.base + "/api/label/frames/1", {"state": "excluded"})[0] == 404
    assert not (server.db.parent / "play_labels.jsonl").exists()


def test_label_routes_check_the_host(server):
    status, data = _raw(server, "GET", "/api/label/rounds?filter=all&session=all", {"Host": "evil.example"})
    assert status == 403
    body = json.dumps(_save_body(1)).encode()
    status, data = _raw(server, "POST", "/api/pictures/1/labels", {
        "Host": "evil.example", "Content-Type": "application/json",
        "Content-Length": str(len(body))}, body)
    assert status == 403
    assert not (server.db.parent / "dart_labels.jsonl").exists()


def _record_snapshot(db):
    con = sqlite3.connect(db)
    try:
        return (con.execute("PRAGMA user_version").fetchone(),
                con.execute("SELECT * FROM darts ORDER BY id").fetchall())
    finally:
        con.close()


def test_label_without_a_calibration_does_not_touch_the_record(server):
    before = _record_snapshot(server.db)
    for body in (_save_body(1), _save_body(1, picture="excluded"), _save_body(1, picture="cleared")):
        assert post(server.base + "/api/pictures/1/labels", body)[0] == 200
        _, session = get(server.base + "/api/sessions/1")
        assert not any("click" in d for d in session["rounds"][0]["darts"])
    assert _record_snapshot(server.db) == before


def test_make_server_carries_the_label_settings(tmp_path):
    httpd = make_server(0, tmp_path / "r.db", tmp_path / "frames", mapping="m", calibrated_at=5.0)
    try:
        assert (httpd.mapping, httpd.calibrated_at) == ("m", 5.0)
        assert httpd.labels_path == tmp_path / "play_labels.jsonl"
    finally:
        httpd.server_close()
    other = tmp_path / "x.jsonl"
    httpd = make_server(0, tmp_path / "r.db", tmp_path / "frames", labels_path=other)
    try:
        assert httpd.labels_path == other
    finally:
        httpd.server_close()


def test_label_page_is_the_real_page(server):
    status, _headers, body = _do(urllib.request.Request(server.base + "/label"))
    assert status == 200 and b"<title>Label</title>" in body and b"not built yet" not in body


def test_live_page_is_served(server):
    status, headers, body = _do(urllib.request.Request(server.base + "/live"))
    assert status == 200 and headers["Content-Type"].startswith("text/html")
    assert body == LIVE_PAGE.encode("utf-8")


def test_history_and_label_pages_link_to_live(server):
    _status, _headers, history = _do(urllib.request.Request(server.base + "/"))
    assert b'location.href = "/live"' in history
    _status, _headers, label = _do(urllib.request.Request(server.base + "/label"))
    assert b'["Live", "/live"], ["History", "/"]' in label


def test_history_page_links_to_label(server):
    status, _headers, body = _do(urllib.request.Request(server.base + "/"))
    assert status == 200 and b"/label" in body and b"l label" in body


def test_history_page_carries_the_label_kit_once(server):
    _status, _headers, body = _do(urllib.request.Request(server.base + "/"))
    page = body.decode("utf-8")
    assert page.count(KIT_SCRIPT) == 1 and page.count(KIT_CSS) == 1
    assert "http://" not in page.replace("http://www.w3.org/2000/svg", "")
    assert "https://" not in page and "setInterval(poll, 1000)" in page


def test_history_page_label_parts():
    from dartscorer.webpage import PAGE

    assert 'class="lchip' not in PAGE and 'el("button", "lchip ' in PAGE      # a real button
    assert 'if (!r.label || r.label.round === "none") return null' in PAGE      # no chip without pictures
    assert "statusWord(r.label.round)" in PAGE                                  # words, not colour alone
    assert "LabelKit.mount(box, { roundId, editable: true, onClose: closeLayer })" in PAGE
    assert 'q.has("label")' in PAGE
    # the page behind the layer neither draws nor takes keys while it is open
    assert "if (state.layer) return;       // the layer is open" in PAGE
    assert "stale" not in PAGE.split("// ---- the label layer")[1]
    # inert behind the layer, focus in and back to the chip
    assert "root.inert = true" in PAGE and "root.inert = false" in PAGE
    assert "host.focus()" in PAGE and "data-lchip" in PAGE
    assert 'document.addEventListener("keydown", ev => {\n  if (state.layer) return;' in PAGE
    # the layer lives outside #root, so a redraw cannot destroy it
    assert "document.body.appendChild(host)" in PAGE and "root.replaceChildren" in PAGE
    assert "hasUnsaved()" in PAGE


def test_label_page_carries_the_label_kit_once(server):
    _status, _headers, body = _do(urllib.request.Request(server.base + "/label"))
    page = body.decode("utf-8")
    assert page.count(KIT_SCRIPT) == 1 and page.count(KIT_CSS) == 1


# -- dart labels ------------------------------------------------------------

def _two_pictures(server):
    """Give dart 2 a frame too, so the round has two pictures (the record is edited directly)."""
    cv2.imwrite(str(server.frames / "1" / "b.jpg"), np.zeros((8, 8, 3), np.uint8))
    con = sqlite3.connect(server.db)
    con.execute("UPDATE darts SET frame_path = 'frames/1/b.jpg' WHERE id = 2")
    con.commit()
    con.close()


def _save_body(dart_id, tip=(2, 2, True), tail=None, picture=None):
    return {"width": 8, "height": 8, "picture": picture,
            "darts": [{"dart_id": dart_id, "state": "labelled", "tip": list(tip),
                       "tail": tail if tail in (None, "none") else list(tail)}]}


def _dart_labels(server):
    return server.db.parent / "dart_labels.jsonl"


def test_round_labels_view_and_404(server):
    status, body = get(server.base + "/api/rounds/1/labels")
    assert status == 200 and body["id"] == 1 and body["status"]["round"] == "unlabelled"
    assert [p["picture"] for p in body["pictures"]] == [1]
    assert body["pictures"][0]["darts"][0]["model"] is None
    assert get(server.base + "/api/rounds/99/labels")[0] == 404


def test_picture_save_then_view_and_session_status(server):
    _two_pictures(server)
    status, body = post(server.base + "/api/pictures/1/labels", _save_body(1, tail=(4, 4, True)))
    assert status == 200
    view = body["round"]
    assert view["status"]["round"] == "partial"
    assert view["pictures"][0]["darts"][0]["tip"] == {"x": 2, "y": 2, "seen": True}
    assert view["pictures"][0]["darts"][0]["model"] == [10, 20]
    _, session = get(server.base + "/api/sessions/1")
    rnd = session["rounds"][0]
    assert rnd["label"] == {"round": "partial", "labelled": 1, "of": 2}
    assert {d["id"]: d["label"] for d in rnd["darts"]} == {1: "labelled", 2: "unlabelled", 3: "no_picture"}
    assert get(server.base + "/api/rounds/1/labels")[1] == view


def test_model_tip_absent_before_save_present_after(server):
    status, text = _do(urllib.request.Request(server.base + "/api/rounds/1/labels"))[::2]
    assert b'"model": [' not in text
    post(server.base + "/api/pictures/1/labels", _save_body(1))
    status, text = _do(urllib.request.Request(server.base + "/api/rounds/1/labels"))[::2]
    assert b'"model": [10' in text or b'"model": [10.0' in text


def test_picture_save_outside_picture_is_400_and_file_unchanged(server):
    assert post(server.base + "/api/pictures/1/labels", _save_body(1))[0] == 200
    before = _dart_labels(server).read_bytes()
    status, body = post(server.base + "/api/pictures/1/labels", _save_body(1, tip=(9, 9, True)))
    assert status == 400 and body["error"]
    assert _dart_labels(server).read_bytes() == before


def test_picture_save_unknown_or_frameless_dart_is_404(server):
    for dart_id in (99, 2):
        assert post(f"{server.base}/api/pictures/{dart_id}/labels", _save_body(dart_id))[0] == 404
    assert not _dart_labels(server).exists()


def test_picture_save_needs_json_and_host(server):
    body = json.dumps(_save_body(1)).encode()
    assert post(server.base + "/api/pictures/1/labels", body, ctype="text/plain")[0] == 415
    status, _ = _raw(server, "POST", "/api/pictures/1/labels", {
        "Host": "evil.example", "Content-Type": "application/json",
        "Content-Length": str(len(body))}, body)
    assert status == 403
    assert not _dart_labels(server).exists()


def test_queue_unlabelled_filter(server):
    url = _rounds_url(server, "filter=unlabelled&session=all")
    status, body = get(url)
    assert status == 200 and [r["id"] for r in body["rounds"]] == [1]
    row = body["rounds"][0]
    assert (row["pictures"], row["labelled"], row["of"], row["status"]) == (1, 0, 1, "unlabelled")
    assert body["counts"]["rounds"] == 1 and body["counts"]["darts"] == 1
    post(server.base + "/api/pictures/1/labels", _save_body(1, tail="none"))
    status, body = get(url)
    assert status == 200 and body["rounds"] == []
    _, body = get(_rounds_url(server, "filter=all&session=all"))
    assert body["rounds"][0]["status"] == "labelled" and body["counts"]["labelled"] == 1


def test_version_changes_after_a_save(server):
    before = get(server.base + "/api/version")[1]["version"]
    post(server.base + "/api/pictures/1/labels", _save_body(1))
    assert get(server.base + "/api/version")[1]["version"] != before


def test_session_survives_garbage_label_lines(server):
    _dart_labels(server).write_text('not json\n{"kind": 3}\n[1]\n', encoding="utf-8")
    status, session = get(server.base + "/api/sessions/1")
    assert status == 200 and session["rounds"][0]["label"]["round"] == "unlabelled"


def test_session_survives_a_label_file_that_is_a_directory(server):
    _dart_labels(server).mkdir()
    status, session = get(server.base + "/api/sessions/1")
    assert status == 200 and session["rounds"][0]["label"]["round"] == "unlabelled"


def test_session_has_no_label_fields_when_the_status_fails(server):
    def boom(self, round_):
        raise OSError("cannot read")
    server.httpd.label_store.labels_for = boom.__get__(server.httpd.label_store)
    status, session = get(server.base + "/api/sessions/1")
    assert status == 200
    assert "label" not in session["rounds"][0]
    assert all("label" not in d for d in session["rounds"][0]["darts"])


def test_make_server_dart_labels_path(tmp_path):
    httpd = make_server(0, tmp_path / "r.db", tmp_path / "frames")
    try:
        assert httpd.dart_labels_path == tmp_path / "dart_labels.jsonl"
    finally:
        httpd.server_close()
    other = tmp_path / "x" / "d.jsonl"
    httpd = make_server(0, tmp_path / "r.db", tmp_path / "frames", dart_labels_path=other)
    try:
        assert httpd.dart_labels_path == other
    finally:
        httpd.server_close()


def test_label_kit_page_is_served(server):
    status, headers, body = _do(urllib.request.Request(server.base + "/labelkit?round=1&still=1"))
    assert status == 200
    assert headers["Content-Type"].startswith("text/html")
    assert b"LabelKit.mount" in body and b"<title>Label kit</title>" in body


def test_history_script_names_do_not_collide_with_the_kit():
    # the kit runs in its own <script> before History's: a top-level name both declare
    # (a const or let against anything) is a SyntaxError that stops the whole History script
    import re

    from dartscorer.webpage import PAGE

    def names(src):
        return set(re.findall(r"^(?:function|const|let|var|class)\s+(\w+)", src, re.M))

    own = PAGE.split("</script>\n<script>\n", 1)[1]
    assert KIT_SCRIPT not in own
    assert names(own) & names(KIT_SCRIPT) == set()


# -- a missed dart keeps the round's picture --------------------------------

NOT_LAST = "a picture is saved only with a dart added last"
CHANGED = "the picture changed: look at the new one and add again"
NO_PICTURE = "this round has no picture"


def _write_picture(path, level):
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".part.jpg")
    cv2.imwrite(str(partial), np.full((8, 8, 3), level, np.uint8))
    os.replace(partial, path)
    return path.read_bytes()


def _round_file(server, round_id=1, session_id=1):
    return round_picture_path(server.frames, session_id, round_id)


@pytest.fixture
def pictured(server):
    """Round 1 with two live darts (room for one) and a picture of the round."""
    assert post(server.base + "/api/darts/3/delete")[0] == 200
    _write_picture(_round_file(server), 60)
    return server


def _stamp(server, round_id=1):
    _, session = get(server.base + "/api/sessions/1")
    return next(r for r in session["rounds"] if r["id"] == round_id)["picture"]


def _state(server):
    """(every dart of the session, every file under the frames folder)."""
    _, session = get(server.base + "/api/sessions/1")
    darts = [d for r in session["rounds"] for d in r["darts"]]
    return darts, sorted(p.relative_to(server.frames).as_posix()
                         for p in server.frames.rglob("*") if p.is_file())


def _add(server, body, round_id=1):
    return post(f"{server.base}/api/rounds/{round_id}/darts", body)


def _frame_bytes(server, dart_id):
    status, _headers, body = _do(urllib.request.Request(f"{server.base}/api/darts/{dart_id}/frame"))
    assert status == 200
    return body


def test_session_rounds_carry_the_picture_stamp(server):
    assert _stamp(server) is None
    _write_picture(_round_file(server), 60)
    st = _round_file(server).stat()
    assert _stamp(server) == f"{st.st_mtime_ns}.{st.st_size}"


def test_session_survives_a_picture_that_cannot_be_looked_at(server, monkeypatch):
    from dartscorer import webapp

    def boom(*_):
        raise OSError("cannot look")
    monkeypatch.setattr(webapp, "round_picture_path", boom)
    status, session = get(server.base + "/api/sessions/1")
    assert status == 200 and session["rounds"][0]["picture"] is None
    assert get(server.base + "/api/version")[0] == 200


def test_round_picture_is_served(pictured):
    status, headers, body = _do(urllib.request.Request(
        pictured.base + "/api/rounds/1/picture?v=" + _stamp(pictured)))
    assert status == 200
    assert headers["Content-Type"] == "image/jpeg" and headers["Cache-Control"] == "no-store"
    assert body == _round_file(pictured).read_bytes()


def test_round_picture_404_and_never_another_rounds(server):
    assert get(server.base + "/api/rounds/99/picture")[0] == 404
    assert get(server.base + "/api/rounds/1/picture")[0] == 404
    rec = Record(server.db)
    other = rec.start_round(1)
    rec.close()
    _write_picture(_round_file(server, other), 90)
    assert get(server.base + "/api/rounds/1/picture")[0] == 404
    assert _stamp(server, 1) is None and _stamp(server, other) is not None


@pytest.mark.parametrize("position", [{}, {"position": None}, {"position": 3}])
def test_add_with_the_picture_saves_a_copy(pictured, position):
    original = _round_file(pictured).read_bytes()
    status, body = _add(pictured, {"segment": "t5", "picture": _stamp(pictured), **position})
    assert status == 200
    dart = body["dart"]
    assert re.fullmatch(r"frames/1/r1_\d+\.jpg", dart["frame_path"])
    assert (dart["segment"], dart["position"], dart["status"]) == ("T5", 3, "added")
    assert _frame_bytes(pictured, dart["id"]) == original
    # the round's picture moving on never moves the dart's
    _write_picture(_round_file(pictured), 200)
    assert _frame_bytes(pictured, dart["id"]) == original
    _, view = get(pictured.base + "/api/rounds/1/labels")
    picture = next(p for p in view["pictures"] if p["picture"] == dart["id"])
    assert {d["dart_id"] for d in picture["darts"]} == {1, 2, dart["id"]}


def test_add_with_the_picture_never_writes_over_a_file(pictured, monkeypatch):
    from dartscorer import webapp

    monkeypatch.setattr(webapp.time, "time", lambda: 5.0)
    taken = pictured.frames / "1" / "r1_5000.jpg"
    taken.write_bytes(b"someone else's")
    status, body = _add(pictured, {"segment": "t5", "picture": _stamp(pictured)})
    assert status == 200 and body["dart"]["frame_path"] == "frames/1/r1_5001.jpg"
    assert taken.read_bytes() == b"someone else's"


def test_add_without_the_picture_is_as_before(pictured):
    _, files = _state(pictured)
    for extra in ({}, {"picture": None}):
        status, body = _add(pictured, {"segment": "t5", **extra})
        assert status == 200 and body["dart"]["frame_path"] is None
        assert _state(pictured)[1] == files
        assert post(f"{pictured.base}/api/darts/{body['dart']['id']}/delete")[0] == 200


@pytest.mark.parametrize("body, message", [
    ({"position": 1}, NOT_LAST),
    ({"position": 2}, NOT_LAST),
    ({"position": 4}, NOT_LAST),
    ({"picture": "1.1"}, CHANGED),
    ({"picture": 5}, "picture must be a string"),
    ({"segment": "t99"}, None),
])
def test_refused_add_with_a_picture_leaves_nothing(pictured, body, message):
    before = _state(pictured)
    status, data = _add(pictured, {"segment": "t5", "picture": _stamp(pictured), **body})
    assert status == 400 and data["error"]
    if message:
        assert data["error"] == message
    assert _state(pictured) == before


def test_add_after_the_picture_changed_is_refused(pictured):
    seen = _stamp(pictured)
    _write_picture(_round_file(pictured), 200)
    os.utime(_round_file(pictured), ns=(1, 1))   # whatever the clock's grain
    before = _state(pictured)
    status, data = _add(pictured, {"segment": "t5", "picture": seen})
    assert status == 400 and data["error"] == CHANGED
    assert _state(pictured) == before


def test_add_with_a_picture_to_a_round_without_one_is_refused(server):
    assert post(server.base + "/api/darts/3/delete")[0] == 200
    before = _state(server)
    status, data = _add(server, {"segment": "t5", "picture": "1.1"})
    assert status == 400 and data["error"] == NO_PICTURE
    assert _state(server) == before


def test_add_with_a_picture_to_a_full_round_leaves_nothing(server):
    _write_picture(_round_file(server), 60)
    before = _state(server)
    status, data = _add(server, {"segment": "t5", "picture": _stamp(server)})
    assert status == 400 and data["error"]
    assert _state(server) == before


def test_add_with_a_picture_to_an_unknown_round_is_404(pictured):
    before = _state(pictured)
    assert _add(pictured, {"segment": "t5", "picture": "1.1"}, round_id=99)[0] == 404
    assert _state(pictured) == before


def test_copy_is_removed_when_adding_the_dart_fails(pictured, monkeypatch):
    def boom(*_args, **_kwargs):
        raise sqlite3.OperationalError("database is locked")
    before = _state(pictured)
    monkeypatch.setattr(Record, "add_missed_dart", boom)
    assert _add(pictured, {"segment": "t5", "picture": _stamp(pictured)})[0] == 500
    assert _state(pictured) == before


def test_version_moves_with_the_newest_rounds_picture(server):
    def version():
        return get(server.base + "/api/version")[1]["version"]
    rec = Record(server.db)
    newest = rec.start_round(1)
    rec.close()
    without = version()
    _write_picture(_round_file(server, newest), 60)
    first = version()
    assert first != without
    _write_picture(_round_file(server, newest), 200)
    os.utime(_round_file(server, newest), ns=(1, 1))
    assert version() != first


def test_history_page_offers_the_round_picture(server):
    _status, _headers, body = _do(urllib.request.Request(server.base + "/"))
    page = body.decode("utf-8")
    assert "this picture shows the dart" in page and "save this picture" not in page
    assert "thrown before a dart that was scored? choose its place instead" in page
    assert "it will be labelled on the picture of the dart after it" in page
    assert NOT_LAST not in page                       # only the server says it now
    # after a place is chosen the typing goes to the segment, not to the page's letter keys
    assert "pos.blur(); host.focus(addKey(round)); host.render();" in page
    assert "http://" not in page.replace("http://www.w3.org/2000/svg", "")
    assert "https://" not in page


# -- a picture asks for every dart it shows ---------------------------------

def _round_with(server, *levels):
    """A new round of scored darts, each with its own picture of the given grey level."""
    rec = Record(server.db)
    rid = rec.start_round(1)
    ids = []
    for n, level in enumerate(levels):
        _write_picture(server.frames / "1" / f"own{n}.jpg", level)
        ids.append(rec.add_scored_dart(
            rid, segment="S20", tip=(1, 1), yolo_confidence=0.9, geo_confidence=1.0,
            geo_agrees=True, frame_path=f"frames/1/own{n}.jpg")["id"])
    rec.close()
    return rid, ids


def _asked(server, round_id, picture_id):
    _, view = get(f"{server.base}/api/rounds/{round_id}/labels")
    picture = next(p for p in view["pictures"] if p["picture"] == picture_id)
    return [d["dart_id"] for d in picture["darts"]]


def test_two_missed_darts_share_one_picture(server):
    rid, (first,) = _round_with(server, 10)
    _write_picture(_round_file(server, rid), 200)        # all three darts are up
    seen = _stamp(server, rid)
    second = _add(server, {"segment": "s5", "picture": seen}, rid)[1]["dart"]
    _, files = _state(server)
    status, body = _add(server, {"segment": "s1", "picture": seen}, rid)
    assert status == 200
    third = body["dart"]
    assert third["frame_path"] is None and _state(server)[1] == files
    assert (third["position"], _add_positions(server, rid)[second["id"]]) == (2, 3)
    assert _asked(server, rid, second["id"]) == [first, third["id"], second["id"]]
    assert _asked(server, rid, first) == [first]
    status, _ = post(f"{server.base}/api/pictures/{second['id']}/labels", {
        "width": 8, "height": 8, "picture": None,
        "darts": [{"dart_id": d, "state": "labelled", "tip": [n + 1, 2, True], "tail": "none"}
                  for n, d in enumerate((first, third["id"], second["id"]))]})
    assert status == 200
    rec = Record(server.db)
    round_ = rec.label_round(rid)
    rec.close()
    usable, _ = dartlabels.usable_pictures(round_, server.httpd.label_store.labels_for(round_))
    three = next(p for p in usable if p["picture"] == second["id"])
    assert len(three["tips"]) == 3
    assert [p["picture"] for p in usable if p["picture"] != first] == [second["id"]]


def _add_positions(server, round_id):
    rec = Record(server.db)
    try:
        return {d["id"]: d["position"] for d in rec.round_darts(round_id)}
    finally:
        rec.close()


@pytest.mark.parametrize("position", [{}, {"position": 3}])
def test_a_dart_already_up_when_a_later_one_was_scored_goes_before_it(server, position):
    rid, (second, third) = _round_with(server, 10, 200)
    shutil.copyfile(server.frames / "1" / "own1.jpg", _round_file(server, rid))
    _, files = _state(server)
    status, body = _add(server, {"segment": "s5", "picture": _stamp(server, rid), **position}, rid)
    assert status == 200
    added = body["dart"]
    assert added["frame_path"] is None and added["position"] == 2
    assert _state(server)[1] == files
    assert _add_positions(server, rid) == {second: 1, added["id"]: 2, third: 3}
    assert _asked(server, rid, third) == [second, added["id"], third]


def test_the_first_of_several_darts_with_that_picture_counts(server):
    rid, (first, second) = _round_with(server, 200, 200)
    shutil.copyfile(server.frames / "1" / "own0.jpg", _round_file(server, rid))
    added = _add(server, {"segment": "s5", "picture": _stamp(server, rid)}, rid)[1]["dart"]
    assert _add_positions(server, rid) == {added["id"]: 1, first: 2, second: 3}


def test_a_dart_picture_that_cannot_be_read_does_not_match(server):
    rid, (first,) = _round_with(server, 200)
    (server.frames / "1" / "own0.jpg").unlink()
    _write_picture(_round_file(server, rid), 200)
    status, body = _add(server, {"segment": "s5", "picture": _stamp(server, rid)}, rid)
    assert status == 200
    assert body["dart"]["position"] == 2 and body["dart"]["frame_path"]


# -- a label confirms the dart ---------------------------------------------------

# With an identity mapping a picture point is a board point. Darts 1 and 2 are recorded as S9.
_S9 = (129.5, 140.6, True)
_S20 = (170, 120, True)


@pytest.fixture
def calibrated(server):
    from dartscorer.board import BoardMapping

    server.httpd.mapping = BoardMapping(np.eye(3))
    server.httpd.calibrated_at = 0.0
    return server


def _click(server, tip=_S9, dart_id=1, picture=None, tail=None):
    body = _save_body(dart_id, tip=tip, tail=tail, picture=picture)
    body.update(width=340, height=340)
    return post(f"{server.base}/api/pictures/{dart_id}/labels", body)


def _dart_row(server, dart_id=1):
    rec = Record(server.db)
    try:
        return rec.get_dart(dart_id)
    finally:
        rec.close()


def _session_dart(server, dart_id=1):
    _, session = get(server.base + "/api/sessions/1")
    return next(d for r in session["rounds"] for d in r["darts"] if d["id"] == dart_id)


def test_a_click_in_the_recorded_segment_confirms_the_dart(calibrated):
    version = get(calibrated.base + "/api/version")[1]["version"]
    status, body = _click(calibrated)
    assert status == 200
    # the answer is the round as it is after confirming
    assert body["round"]["darts"][0]["record_status"] == "confirmed"
    dart = _dart_row(calibrated)
    assert dart["status"] == "confirmed" and dart["reviewed_at"] is not None
    assert (dart["segment"], dart["score"]) == ("S9", 9)
    assert get(calibrated.base + "/api/version")[1]["version"] != version
    assert "click" not in _session_dart(calibrated)
    assert _dart_row(calibrated, 2)["status"] == "unreviewed"      # not in this save
    # the line was written before the confirm; training still gets the segment
    rec = Record(calibrated.db)
    try:
        round_ = rec.label_round(1)
    finally:
        rec.close()
    pics, _ = dartlabels.usable_pictures(round_, calibrated.httpd.label_store.labels_for(round_))
    assert [t["segment"] for t in pics[0]["tips"]] == ["S9"]


def test_saving_twice_and_clearing_afterwards_keep_it_confirmed(calibrated):
    assert _click(calibrated)[0] == 200
    first = _dart_row(calibrated)
    assert _click(calibrated)[0] == 200
    assert _dart_row(calibrated) == first
    body = {"width": 340, "height": 340, "picture": "cleared",
            "darts": [{"dart_id": 1, "state": "cleared"}]}
    assert post(calibrated.base + "/api/pictures/1/labels", body)[0] == 200
    assert _dart_row(calibrated) == first


@pytest.mark.parametrize("tip, segment, name", [
    (_S20, "S20", "Single 20"),
    ((170, 170, True), "D_BULL", "Double Bull"),
    ((170, 160, True), "S_BULL", "Single Bull"),
    ((2, 2, True), "MISS", "Miss"),
])
def test_a_click_elsewhere_is_offered_and_correct_takes_it(calibrated, tip, segment, name):
    before = _record_snapshot(calibrated.db)
    assert _click(calibrated, tip=tip)[0] == 200
    assert _record_snapshot(calibrated.db) == before
    assert _session_dart(calibrated)["click"] == {"segment": segment, "name": name}
    assert post(calibrated.base + "/api/darts/1/correct", {"segment": segment})[0] == 200
    assert _dart_row(calibrated)["status"] == "corrected"
    assert "click" not in _session_dart(calibrated)


def test_right_takes_the_note_away(calibrated):
    assert _click(calibrated, tip=_S20)[0] == 200
    assert "click" in _session_dart(calibrated)
    assert post(calibrated.base + "/api/darts/1/confirm", {})[0] == 200
    assert "click" not in _session_dart(calibrated)
    assert _dart_row(calibrated)["segment"] == "S9"


def test_a_guessed_tip_confirms_nothing_and_offers_nothing(calibrated):
    before = _record_snapshot(calibrated.db)
    for tip in ((*_S9[:2], False), (*_S20[:2], False)):
        assert _click(calibrated, tip=tip)[0] == 200
        assert "click" not in _session_dart(calibrated)
    assert _record_snapshot(calibrated.db) == before


@pytest.mark.parametrize("review", ["correct", "added", "confirm"])
def test_a_reviewed_dart_is_left_alone(calibrated, review):
    if review == "correct":
        post(calibrated.base + "/api/darts/1/correct", {"segment": "s20"})
        tip = _S20
    elif review == "confirm":
        post(calibrated.base + "/api/darts/1/confirm", {})
        tip = _S9
    else:
        con = sqlite3.connect(calibrated.db)
        con.execute("UPDATE darts SET status = 'added' WHERE id = 1")
        con.commit()
        con.close()
        tip = _S9
    before = _record_snapshot(calibrated.db)
    assert _click(calibrated, tip=tip)[0] == 200
    assert _record_snapshot(calibrated.db) == before
    assert _click(calibrated, tip=_S20)[0] == 200
    assert "click" not in _session_dart(calibrated)


def test_a_save_on_a_later_picture_confirms_no_earlier_dart(calibrated):
    _two_pictures(calibrated)
    # dart 1's own picture was labelled before the calibration was there to read it
    calibrated.httpd.calibrated_at = 1e12
    assert _click(calibrated)[0] == 200
    calibrated.httpd.calibrated_at = 0.0
    body = _save_body(1, tip=_S9)
    body.update(width=340, height=340)
    assert post(calibrated.base + "/api/pictures/2/labels", body)[0] == 200
    assert _dart_row(calibrated)["status"] == "unreviewed"


@pytest.mark.parametrize("method", ["confirm", "get_dart", "label_round"])
def test_a_failing_record_never_fails_a_saved_label(calibrated, monkeypatch, method):
    real = getattr(Record, method)
    saved = {"done": False}
    real_save = dartlabels.save

    def save(*args, **kwargs):
        n = real_save(*args, **kwargs)
        saved["done"] = True
        return n

    def locked(self, *args, **kwargs):
        if saved["done"]:
            raise sqlite3.OperationalError("database is locked")
        return real(self, *args, **kwargs)

    monkeypatch.setattr(dartlabels, "save", save)
    monkeypatch.setattr(Record, method, locked)
    status, body = _click(calibrated)
    assert status == 200 and body["round"]["status"]["labelled"] == 0
    assert body["round"]["pictures"][0]["darts"][0]["tip"] is not None
    assert len(_dart_labels(calibrated).read_text().splitlines()) == 1


def test_history_page_offers_the_clicked_segment(server):
    _, _, body = _do(urllib.request.Request(server.base + "/"))
    assert b"label says " in body and b'"use it"' in body
    assert b'src="http' not in body and b'href="http' not in body and b"innerHTML" not in body


# -- the segment a clicked dart takes to training, through real saves ---------------

def _training_segments(server, round_id=1):
    rec = Record(server.db)
    try:
        round_ = rec.label_round(round_id)
    finally:
        rec.close()
    pics, _ = dartlabels.usable_pictures(round_, server.httpd.label_store.labels_for(round_))
    return {p["picture"]: {t["dart_id"]: t["segment"] for t in p["tips"]} for p in pics}


def _save(server, picture, *tips, tail=None):
    """One save of `picture`: (dart_id, tip) pairs."""
    darts = [_save_body(i, tip=t, tail=tail)["darts"][0] for i, t in tips]
    status, body = post(f"{server.base}/api/pictures/{picture}/labels",
                        {"width": 340, "height": 340, "picture": None, "darts": darts})
    assert status == 200, body


def test_a_moved_darts_click_does_not_carry_the_segment_it_scored(calibrated):
    _two_pictures(calibrated)
    _save(calibrated, 1, (1, _S9))
    assert _dart_row(calibrated)["status"] == "confirmed"
    _save(calibrated, 2, (1, _S20), (2, _S9))             # "Moved": dart 2 knocked it into the 20
    got = _training_segments(calibrated)
    assert got[1] == {1: "S9"}
    assert got[2] == {1: None, 2: "S9"}


def test_a_later_correction_beats_what_a_second_save_stored(calibrated):
    _save(calibrated, 1, (1, _S9))
    _save(calibrated, 1, (1, _S9), tail=(4, 4, True))     # confirmed by now, so S9 is stored
    assert '"segment":"S9"' in _dart_labels(calibrated).read_text().splitlines()[-1]
    assert post(calibrated.base + "/api/darts/1/correct", {"segment": "s14"})[0] == 200
    assert _training_segments(calibrated)[1] == {1: "S14"}


def _shared_picture(server):
    """Darts 1 and 2 are both first shown by dart 2's picture."""
    _two_pictures(server)
    con = sqlite3.connect(server.db)
    con.execute("UPDATE darts SET frame_path = NULL WHERE id = 1")
    con.commit()
    con.close()


@pytest.mark.parametrize("error, printed", [(RuntimeError("boom"), True),
                                            (RecordError("changed meanwhile"), False)])
def test_one_dart_that_cannot_be_confirmed_does_not_stop_the_others(
        calibrated, monkeypatch, capsys, error, printed):
    _shared_picture(calibrated)
    real = Record.confirm

    def confirm(self, dart_id):
        if dart_id == 1:
            raise error
        return real(self, dart_id)

    monkeypatch.setattr(Record, "confirm", confirm)
    _save(calibrated, 2, (1, _S9), (2, _S9))
    assert [_dart_row(calibrated, i)["status"] for i in (1, 2)] == ["unreviewed", "confirmed"]
    assert ("Traceback" in capsys.readouterr().err) is printed


# -- which calibration the standalone server reads clicks through ---------------

def _write_calibration(path, matrix, mtime):
    with open(path, "wb") as f:
        np.savez(f, homography=matrix)
    os.utime(path, (mtime, mtime))


def test_the_standalone_server_follows_the_calibration_file(server, tmp_path):
    first, second = tmp_path / "first.npz", tmp_path / "second.npz"
    _write_calibration(first, np.eye(3), 1000)
    # a half turn about the board's centre: S9's picture point is no longer in S9
    _write_calibration(second, np.array([[-1.0, 0, 340], [0, -1, 340], [0, 0, 1]]), 2000)
    live = tmp_path / "board.npz"
    server.httpd.calibration_path = live               # as `dartboard` sets it up

    def note():
        return _session_dart(server).get("click", {}).get("segment")

    _save(server, 1, (1, _S9))                          # no file yet: nothing is confirmed
    assert _dart_row(server)["status"] == "unreviewed" and note() is None
    shutil.copy2(second, live)
    assert note() == "S15" != _dart_row(server)["segment"]
    live.write_bytes(b"half a file")                    # cannot be read: the old pair stays
    assert note() == "S15"
    live.unlink()
    assert note() == "S15"
    shutil.copy2(first, live)
    assert note() is None
    _save(server, 1, (1, _S9))
    assert _dart_row(server)["status"] == "confirmed"
    # a calibration written after the session started says nothing about its darts
    _write_calibration(live, np.eye(3), time.time() + 1000)
    assert server.httpd.calibration()[1] > time.time()


def test_a_server_given_a_mapping_keeps_it(server, tmp_path, monkeypatch):
    path = tmp_path / "board.npz"
    _write_calibration(path, np.eye(3), 1000)
    monkeypatch.setattr(config, "BOARD_HOMOGRAPHY_PATH", path)
    server.httpd.mapping, server.httpd.calibrated_at = "kept", 5.0
    assert server.httpd.calibration_path is None
    assert server.httpd.calibration() == ("kept", 5.0)


def test_dartboard_watches_the_calibration_file(monkeypatch, tmp_path):
    from dartscorer import webapp

    path = tmp_path / "board.npz"
    _write_calibration(path, np.eye(3), 1000)
    monkeypatch.setattr(config, "BOARD_HOMOGRAPHY_PATH", path)
    monkeypatch.setattr("sys.argv", ["dartboard", "--db", str(tmp_path / "r.db")])
    seen = {}

    def fake(*args, **kwargs):
        seen.update(kwargs)
        raise OSError("enough")

    monkeypatch.setattr(webapp, "make_server", fake)
    with pytest.raises(SystemExit):
        webapp.main()
    assert seen["calibration_path"] == path and seen["calibrated_at"] == 1000


# -- darts with a note need review ----------------------------------------------

def test_history_page_counts_and_filters_by_review():
    from dartscorer.webpage import PAGE

    assert '"needs review: " + (s ? reviewCount(s.rounds) : 0)' in PAGE
    assert "r.darts.filter(d => toReview(d) ||" in PAGE


# -- dismissing a picture warning -------------------------------------------

_DISMISS = "/api/live/dismiss-warning"


def _warned(hub):
    calls = []
    hub.on_dismiss = lambda: calls.append(1)
    hub.set_warnings([SimpleNamespace(text="moved", fix="recalibrate")])
    return calls


@pytest.mark.parametrize("body", [{}, None])
def test_dismiss_warning_calls_the_check_once(live_server, body):
    calls = _warned(live_server.hub)
    assert post(live_server.base + _DISMISS, body) == (200, {"dismissed": True})
    assert calls == [1]
    assert json.loads(live_server.hub.wait_state(0, 0)[1])["warnings"] == []


def test_dismiss_warning_without_a_hub_is_503(server):
    assert post(server.base + _DISMISS, {}) == (503, {"error": "overlay not running"})


def test_dismiss_warning_without_a_check_or_with_a_closed_hub_is_503(live_server):
    assert post(live_server.base + _DISMISS, {})[0] == 503
    calls = _warned(live_server.hub)
    live_server.hub.close()
    assert post(live_server.base + _DISMISS, {})[0] == 503 and calls == []


def test_dismiss_warning_keeps_the_host_and_type_rules(live_server):
    calls = _warned(live_server.hub)
    status, _ = _raw(live_server, "POST", _DISMISS, {
        "Host": "evil.example", "Content-Type": "application/json", "Content-Length": "2"}, b"{}")
    assert status == 403
    assert post(live_server.base + _DISMISS, {}, ctype="text/plain")[0] == 415
    assert calls == []
