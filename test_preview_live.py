"""Tests for scripts/preview_live.py: the live page played with no camera."""

import importlib.util
import json
import os
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

from dartscorer import config  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "preview_live", Path(__file__).parent / "scripts" / "preview_live.py")
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


@pytest.fixture
def stage(tmp_path):
    s = mod.Stage(tmp_path / "stage", 0)
    yield s
    s.stop()


def get(stage, path):
    return json.load(urllib.request.urlopen(stage.url + path))


def post(stage, path, body=None):
    req = urllib.request.Request(stage.url + path, data=json.dumps(body or {}).encode(),
                                 headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))


def state(stage):
    return json.loads(stage.hub.wait_state(0, 0)[1])


def rounds(stage):
    """The default session's rounds, oldest first."""
    sid = get(stage, "api/sessions")["default"]
    return get(stage, f"api/sessions/{sid}")["rounds"][::-1]


def live(round_):
    return [d["segment"] for d in round_["darts"] if d["status"] != "deleted"]


def wait_for(what, timeout=3.0):
    end = time.monotonic() + timeout
    while not what():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.02)


def test_refuses_the_real_data_folder():
    data = config.RECORD_DB_PATH.parent
    for folder in (data, data / "demo"):
        with pytest.raises(ValueError):
            mod.Stage(folder, 0)


def test_the_live_page_is_served(stage):
    body = urllib.request.urlopen(stage.url + "live").read()
    assert b"<iframe" in body
    assert urllib.request.urlopen(stage.url + "overlay").status == 200


def test_throws_reach_the_record_and_the_state(stage):
    stage.throw("t20")
    stage.throw("s5", unsure=True)
    r = rounds(stage)[0]
    assert live(r) == ["T20", "S5"]
    assert [d["needs_review"] for d in r["darts"]] == [False, True]
    assert r["picture"]
    assert [d["label"] for d in state(stage)["round"]["darts"]] == ["T20", "5"]
    assert state(stage)["session_id"] == get(stage, "api/sessions")["default"]


def test_pull_ends_the_round_and_the_next_throw_starts_one(stage):
    stage.throw("s20")
    stage.pull()
    assert state(stage)["round"]["darts"] == [] and state(stage)["ended"]["how"] == "pulled"
    stage.throw("s1")
    assert [live(r) for r in rounds(stage)] == [["S20"], ["S1"]]


def test_a_missed_dart_is_on_the_picture_only(stage):
    stage.throw("s20")
    before = rounds(stage)[0]["picture"]
    stage.throw_missed("s5")
    r = rounds(stage)[0]
    assert live(r) == ["S20"] and r["picture"] != before


def test_a_deleted_ghost_frees_its_place_for_the_waiting_dart(stage):
    stage.throw("s20")
    stage.throw("s5")
    stage.throw_ghost("s1")
    stage.throw("t19")                     # no room: it stays on the board, unscored
    assert live(rounds(stage)[0]) == ["S20", "S5", "S1"]
    ghost = rounds(stage)[0]["darts"][2]["id"]
    post(stage, f"api/darts/{ghost}/delete")
    wait_for(lambda: live(rounds(stage)[0]) == ["S20", "S5", "T19"])
    wait_for(lambda: [d["label"] for d in state(stage)["round"]["darts"]] == ["20", "5", "T19"])


def test_warning_and_dismissal(stage):
    stage.warn("moved", "recalibrate")
    assert state(stage)["warnings"] == [{"text": "moved", "fix": "recalibrate"}]
    assert post(stage, "api/live/dismiss-warning") == {"dismissed": True}
    time.sleep(0.5)
    assert state(stage)["warnings"] == []


def test_restart_starts_a_new_session_on_the_same_port(stage):
    stage.throw("s20")
    first, url = get(stage, "api/sessions")["default"], stage.url
    stage.restart()
    assert stage.url == url
    assert get(stage, "api/sessions")["default"] != first
    assert rounds(stage) == []


def test_stop_stops_serving(tmp_path):
    s = mod.Stage(tmp_path, 0)
    s.stop()
    s.stop()
    with pytest.raises(OSError):
        urllib.request.urlopen(s.url + "api/version", timeout=2)


def test_the_board_of_the_new_look_is_there(stage):
    assert state(stage)["pictures"]["empty"] is not None      # before the first dart
    stage.throw("t20")
    stage.throw("s5")
    ids = [d["id"] for d in state(stage)["round"]["darts"]]
    wait_for(lambda: state(stage)["pictures"]["of"] == ids, timeout=10)
    assert all(d["colours"] for d in state(stage)["round"]["darts"])
    assert urllib.request.urlopen(stage.url + "overlay/darts.png").status == 200
    stage.pull()
    assert state(stage)["pictures"]["of"] == [] and state(stage)["pictures"]["empty"] is not None
    stage.restart()
    assert state(stage)["pictures"]["empty"] is not None
