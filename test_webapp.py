"""Tests for the local web server over the dart record."""

import http.client
import json
import os
import sqlite3
import threading
import time
import urllib.error
import urllib.request

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from dartscorer import config  # noqa: E402
from dartscorer.live import LiveHub  # noqa: E402
from dartscorer.record import Record  # noqa: E402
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
    for path in ("/api/overlay/events", "/api/overlay/geometry", "/overlay/stream.mjpg"):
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


def _labelled(tips=((2, 2),), width=8, height=8):
    return {"state": "labelled", "tips": [list(t) for t in tips], "width": width, "height": height}


def test_label_page_is_served(server):
    status, headers, body = _do(urllib.request.Request(server.base + "/label"))
    assert status == 200
    assert headers["Content-Type"].startswith("text/html")
    assert body


def test_label_rounds_lists_the_round(server):
    one = {"id": 1, "session_id": 1, "number": 1, "frames": 1, "done": 0}
    status, body = get(_rounds_url(server, "filter=all&session=all"))
    assert status == 200 and len(body["rounds"]) == 1
    assert {k: body["rounds"][0][k] for k in one} == one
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


def test_label_rounds_unknown_session_is_404(server):
    status, _ = get(_rounds_url(server, "filter=all&session=99"))
    assert status == 404


def test_label_round_detail_and_404(server):
    status, body = get(server.base + "/api/label/rounds/1")
    assert status == 200
    assert [f["dart_id"] for f in body["frames"]] == [1]
    assert [f["dart_id"] for f in body["frameless"]] == [2, 3]
    status, _ = get(server.base + "/api/label/rounds/99")
    assert status == 404


def test_round_never_carries_the_model_tip_outside_check(server):
    status, text = _do(urllib.request.Request(server.base + "/api/label/rounds/1"))[::2]
    assert status == 200
    assert b"tip_x" not in text and b"tip_y" not in text
    assert json.loads(text)["frames"][0]["label"] is None
    status, body = post(server.base + "/api/label/frames/1", _labelled())
    assert status == 200
    assert body["frame"]["label"]["check"]["darts"][0]["model"] == [10.0, 20.0]
    status, text = _do(urllib.request.Request(server.base + "/api/label/rounds/1"))[::2]
    assert b"tip_x" not in text and b"tip_y" not in text
    frame = json.loads(text)["frames"][0]
    assert frame["label"]["check"]["darts"][0]["model"] == [10, 20]
    assert frame["label"]["tips"] == [[2, 2]]


def test_label_save_roundtrip_and_file(server):
    url = server.base + "/api/label/frames/1"
    status, body = post(url, _labelled())
    assert status == 200 and body["frame"]["label"]["state"] == "labelled"
    lines = (server.db.parent / "play_labels.jsonl").read_text().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["source"] == "click"
    _, rounds = get(_rounds_url(server, "filter=all&session=all"))
    assert rounds["rounds"][0]["done"] == 1
    status, body = post(url, {"state": "cleared"})
    assert status == 200 and body["frame"]["label"] is None
    _, rounds = get(_rounds_url(server, "filter=all&session=all"))
    assert rounds["rounds"][0]["done"] == 0
    status, body = post(url, {"state": "excluded"})
    assert status == 200 and body["frame"]["label"]["state"] == "excluded"


@pytest.mark.parametrize("body", [
    {"state": "nope"},
    {"state": "labelled", "tips": [[9, 9]], "width": 8, "height": 8},
    {"state": "labelled", "tips": [], "width": 8},
])
def test_label_save_bad_body_is_400(server, body):
    status, resp = post(server.base + "/api/label/frames/1", body)
    assert status == 400 and "error" in resp
    assert not (server.db.parent / "play_labels.jsonl").exists()


def test_label_save_unknown_or_frameless_dart_is_404(server):
    for dart_id in (99, 2):
        status, _ = post(f"{server.base}/api/label/frames/{dart_id}", _labelled())
        assert status == 404


def test_label_save_needs_json(server):
    status, _ = post(server.base + "/api/label/frames/1", b'{"state": "excluded"}', ctype="text/plain")
    assert status == 415


def test_label_routes_check_the_host(server):
    status, data = _raw(server, "GET", "/api/label/rounds?filter=all&session=all", {"Host": "evil.example"})
    assert status == 403
    body = json.dumps({"state": "excluded"}).encode()
    status, data = _raw(server, "POST", "/api/label/frames/1", {
        "Host": "evil.example", "Content-Type": "application/json",
        "Content-Length": str(len(body))}, body)
    assert status == 403
    assert not (server.db.parent / "play_labels.jsonl").exists()


def _record_snapshot(db):
    con = sqlite3.connect(db)
    try:
        return (con.execute("PRAGMA user_version").fetchone(),
                con.execute("SELECT * FROM darts ORDER BY id").fetchall())
    finally:
        con.close()


def test_label_does_not_touch_the_record(server):
    before = _record_snapshot(server.db)
    for body in (_labelled(), {"state": "excluded"}, {"state": "cleared"}):
        assert post(server.base + "/api/label/frames/1", body)[0] == 200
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


def test_history_page_links_to_label(server):
    status, _headers, body = _do(urllib.request.Request(server.base + "/"))
    assert status == 200 and b"/label" in body and b"l label" in body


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
    server.httpd.label_store.status_for = boom.__get__(server.httpd.label_store)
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
