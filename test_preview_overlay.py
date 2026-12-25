"""Tests for the stream-overlay preview script."""

import importlib.util
import json
import os
import time
import urllib.request
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402

from dartscorer import config  # noqa: E402
from dartscorer.live import LiveHub  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "preview_overlay", Path(__file__).parent / "scripts" / "preview_overlay.py")
mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mod)


def test_scenes_are_the_planned_set():
    assert set(mod.SCENES) == {"empty", "one", "three", "ton", "high", "max", "spread", "miss", "short",
                               "inline", "dark", "typed"}
    assert mod.SCENES["short"] == {"darts": ["s19", "t19"], "end": "pulled"}


def test_draw_board_matches_its_mapping():
    frame, mapping = mod.draw_board(632, 557)
    assert frame.shape == (557, 632, 3)
    cx, cy = mapping.to_image(config.CANONICAL_CENTER)
    assert abs(cx - 316) < 2 and abs(cy - 278.5) < 2
    assert frame[int(cy), int(cx)].tolist() != frame[5, 5].tolist()   # bull is not the surround


def test_serves_pages_state_and_geometry(tmp_path):
    frame, mapping = mod.draw_board()
    httpd, hub = mod.start(frame, mapping, 0, tmp_path)
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        assert httpd.db_path == tmp_path / "preview.db" and httpd.db_path != config.RECORD_DB_PATH
        assert urllib.request.urlopen(base + "/overlay").status == 200
        mod.apply_scene(hub, "three", mapping)
        state = json.loads(hub.wait_state(0, 0)[1])
        assert [d["label"] for d in state["round"]["darts"]] == ["T20", "20", "5"]
        assert state["round"]["total"] == 85 and state["session_id"] is not None
        deadline = time.monotonic() + 3                      # geometry needs the first fed frame
        while hub.geometry() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(hub.geometry()["cells"]) == 82
        stats = json.load(urllib.request.urlopen(f"{base}/api/stats?scope=session:{state['session_id']}"))
        assert stats["scoring"]["three_dart_average"] is not None
    finally:
        hub.close(); httpd.shutdown(); httpd.server_close()


def test_short_scene_is_pulled(tmp_path):
    frame, mapping = mod.draw_board()
    hub = LiveHub(mapping, out=lambda *_: None)
    mod.apply_scene(hub, "short", mapping)
    s = json.loads(hub.wait_state(0, 0)[1])
    assert s["round"]["darts"] == [] and s["ended"]["how"] == "pulled" and s["ended"]["darts"] == 2


def test_scenes_do_not_bleed(tmp_path):
    frame, mapping = mod.draw_board()
    hub = LiveHub(mapping, out=lambda *_: None)
    mod.apply_scene(hub, "max", mapping); mod.apply_scene(hub, "one", mapping)
    assert json.loads(hub.wait_state(0, 0)[1])["round"]["total"] == 60


def test_custom_segments(tmp_path):
    frame, mapping = mod.draw_board()
    hub = LiveHub(mapping, out=lambda *_: None)
    mod.apply_scene(hub, "custom", mapping, segments=["d3", "s16"])
    assert [d["label"] for d in json.loads(hub.wait_state(0, 0)[1])["round"]["darts"]] == ["D3", "16"]


def test_shot_plan():
    plan = mod.shot_plan()
    stems = [p[0] for p in plan]
    assert len(stems) == len(set(stems)) and all(p[1] in mod.SCENES for p in plan)
    assert ("board-three-0900", "three", "/overlay?still=900", None) in plan
    assert ("score-max-0300", "max", "/overlay/score?still=300", (1200, 360)) in plan


def test_frame_and_calibration_go_together():
    with pytest.raises(SystemExit):
        mod.main(["--frame", "x.jpg"])


def test_shot_plan_starts_with_the_untouched_scoreboard():
    assert mod.shot_plan()[0] == ("score-empty-0000", "empty", "/overlay/score?still=0", (1200, 360))


def test_empty_scene_on_a_fresh_hub_is_pristine():
    frame, mapping = mod.draw_board()
    hub = LiveHub(mapping, out=lambda *_: None)
    mod.apply_scene(hub, "empty", mapping)
    s = json.loads(hub.wait_state(0, 0)[1])
    assert s["round"]["darts"] == [] and s["ended"] is None and s["last_total"] is None


def test_custom_scene_needs_segments():
    mod.SCENES.pop("custom", None)
    with pytest.raises(SystemExit) as e:
        mod.main(["--scene", "custom"])
    assert "--segments" in str(e.value)


def test_missing_shots_names_what_was_not_written(tmp_path):
    plan = mod.shot_plan()
    written = [tmp_path / f"{stem}.png" for stem, *_ in plan[2:]]
    assert mod.missing_shots(written) == [f"{stem}.png" for stem, *_ in plan[:2]]
    assert mod.missing_shots([tmp_path / f"{stem}.png" for stem, *_ in plan]) == []


def test_port_in_use_is_a_plain_exit():
    import socket
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    try:
        with pytest.raises(SystemExit) as e:
            mod.main(["--port", str(s.getsockname()[1])])
        assert e.value.code == 1
    finally:
        s.close()


def _state(hub):
    return json.loads(hub.wait_state(0, 0)[1])


def _colourless(colour):
    r, g, b = (int(colour[i:i + 2], 16) for i in (1, 3, 5))
    return max(r, g, b) - min(r, g, b) < 0x50


def test_neon_shots():
    plan = mod.shot_plan()
    for t in (60, 180, 600, 2000):
        assert (f"neon-one-{t:04d}", "one", f"/overlay/neon?still={t}", (640, 640)) in plan
    for scene in ("three", "max", "short", "miss", "inline", "dark"):
        for t in (350, 900, 2400):
            assert (f"neon-{scene}-{t:04d}", scene, f"/overlay/neon?still={t}", (640, 640)) in plan


def test_drawn_darts_go_through_the_real_cut(tmp_path):
    frame, mapping = mod.draw_board()
    httpd, hub = mod.start(frame, mapping, 0, tmp_path, paint=True)
    try:
        mod.apply_scene(hub, "three", mapping)
        s = _state(hub)
        assert s["pictures"]["empty"] is not None and s["pictures"]["of"] == [1, 2, 3]
        darts = s["round"]["darts"]
        assert all(d["tail"] and d["colours"] for d in darts)
        assert len({d["colours"][0] for d in darts}) == 3 and not any(_colourless(d["colours"][0]) for d in darts)
        for d in darts:                                   # the tail lies down to the right of the tip
            assert d["tail"][0] > d["tip"][0] + 60 and d["tail"][1] > d["tip"][1] + 30

        mod.apply_scene(hub, "dark", mapping)
        assert all(_colourless(c) for d in _state(hub)["round"]["darts"] for c in d["colours"])

        mod.apply_scene(hub, "typed", mapping)
        s = _state(hub)
        assert [d["tip"] is None for d in s["round"]["darts"]] == [False, True, False]
        assert s["pictures"]["of"] == [1, 3] and s["round"]["darts"][2]["hidden"]

        mod.apply_scene(hub, "short", mapping)
        assert _state(hub)["ended"]["darts"] == 2
    finally:
        hub.close(); httpd.shutdown(); httpd.server_close()


def test_darts_in_line_lie_along_one_line():
    darts = mod.scene_darts(mod.SCENES["inline"], mod.draw_board()[1])
    (ax, ay), (bx, by), (cx, cy) = [(d["board_x_mm"], d["board_y_mm"]) for d in darts]
    lx, ly = config.CUT_USUAL_LEAN_MM
    for x, y in ((bx - ax, by - ay), (cx - ax, cy - ay)):
        assert abs(x * ly - y * lx) / (lx * lx + ly * ly) ** 0.5 < 1


def test_camera_shots_cover_the_darts_on_the_board():
    plan = mod.shot_plan()
    for scene in ("one", "three", "inline", "spread"):
        for t in (60, 350, 900, 2400):
            assert (f"board-{scene}-{t:04d}", scene, f"/overlay?still={t}", None) in plan
