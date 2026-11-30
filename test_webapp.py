"""Tests for the local web server over the dart record."""

import json
import os
import sqlite3
import threading
import urllib.error
import urllib.request

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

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
    assert get(server.base + "/api/version")[1]["version"] >= 1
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
