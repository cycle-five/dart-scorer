"""Tests for play labels in the tip dataset (build_tip_dataset.py, eval_tip.py)."""

import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from dartscorer import tipdata  # noqa: E402


def _load(name):
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).parent / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


build = _load("build_tip_dataset")
evaltip = _load("eval_tip")


def write_play(tmp_path, lines, picture=True, size=(8, 6)):
    """An 8x6 JPEG under frames/1/ and the given label lines."""
    frames = tmp_path / "frames" / "1"
    frames.mkdir(parents=True, exist_ok=True)
    if picture:
        cv2.imwrite(str(frames / "r1_1.jpg"), np.full((size[1], size[0], 3), 90, np.uint8))
    path = tmp_path / "play_labels.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))
    return path


def line(dart_id=1, state="labelled", round_id=9, taken_at=1796082569.069,
         width=8, height=6, tips=None, ts=1.0):
    if tips is None:
        tips = [{"x": 2, "y": 3, "segment": "S20"}, {"x": 5, "y": 1, "segment": None}]
    return {"dart_id": dart_id, "round_id": round_id, "session_id": 1,
            "frame": "frames/1/r1_1.jpg", "taken_at": taken_at, "width": width,
            "height": height, "state": state, "tips": tips, "source": "click",
            "timestamp": ts}


def test_play_frames_are_collected(tmp_path):
    path = write_play(tmp_path, [line()])
    frames, skipped = build.collect_play_frames(path)
    assert not skipped
    (stem, rec), = frames.items()
    assert stem == tipdata.play_stem(1796082569.069, 8, 6)
    assert (rec["w"], rec["h"]) == (8, 6)
    assert rec["darts"] == [{"tip_x": 2, "tip_y": 3, "segment": "S20"},
                            {"tip_x": 5, "tip_y": 1, "segment": None}]
    assert rec["boxes"] == [] and rec["round"] == 9
    assert rec["image"].suffix == ".jpg"


def test_newest_line_wins_and_excluded_is_counted(tmp_path):
    path = write_play(tmp_path, [line(ts=1.0), line(state="excluded", tips=[], ts=2.0)])
    frames, skipped = build.collect_play_frames(path)
    assert frames == {}
    assert skipped["excluded by hand"] == 1


def test_play_frame_with_changed_size_is_skipped(tmp_path):
    path = write_play(tmp_path, [line(width=16, height=12)])
    frames, skipped = build.collect_play_frames(path)
    assert frames == {} and skipped["size changed"] == 1


def test_play_frame_missing_picture_or_tip_outside(tmp_path):
    path = write_play(tmp_path, [line()], picture=False)
    assert build.collect_play_frames(path)[1]["image missing"] == 1
    path = write_play(tmp_path, [line(tips=[{"x": 8, "y": 3, "segment": "S20"}])])
    frames, skipped = build.collect_play_frames(path)
    assert frames == {} and skipped["tip outside image"] == 1


def test_duplicate_stem_is_skipped(tmp_path):
    path = write_play(tmp_path, [line(dart_id=1), line(dart_id=2)])
    frames, skipped = build.collect_play_frames(path)
    assert len(frames) == 1 and skipped["duplicate stem"] == 1


def test_round_groups_keep_play_rounds_apart_from_collected(tmp_path):
    def rec(darts, **extra):
        return {"w": 100, "h": 100, "boxes": [],
                "darts": [{"tip_x": x, "tip_y": y, "segment": "S20"} for x, y in darts],
                **extra}
    a = "20260101_120000_000_raw_100x100"
    b = "20260101_120001_000_raw_100x100"
    frames = {
        a: rec([(10, 10)]),
        b: rec([(10, 10), (50, 50)]),
        "20260102_120000_000_play_100x100": rec([(1, 1)], round=9),
        "20260102_120005_000_play_100x100": rec([(1, 1), (2, 2)], round=9),
        "20260102_120500_000_play_100x100": rec([(1, 1)], round=10),
    }
    g = build.round_groups(frames)
    assert g[a] == g[b]
    play = [g[s] for s in sorted(frames) if "play" in s]
    assert play[0] == play[1] != play[2]
    assert len({g[a], play[0], play[2]}) == 3


def test_write_dataset_links_a_play_picture_under_its_suffix(tmp_path):
    frames, _ = build.collect_play_frames(write_play(tmp_path, [line()]))
    (stem,) = frames
    out = tmp_path / "out"
    build.write_dataset(out, frames, {"train": [stem], "val": [], "test": []}, "tipbox")
    assert (out / "train" / "images" / f"{stem}.jpg").exists()
    lines = (out / "train" / "labels" / f"{stem}.txt").read_text().splitlines()
    assert len(lines) == 2
    meta = json.loads((out / "tips.json").read_text())
    assert meta["frames"][stem]["darts"][1]["segment"] is None


def test_pose_format_works_without_boxes(tmp_path):
    frames, _ = build.collect_play_frames(write_play(tmp_path, [line()]))
    (rec,) = frames.values()
    assert len(build.label_lines(rec, "pose")) == 2


def test_eval_image_paths_reads_both_suffixes(tmp_path):
    (tmp_path / "a.png").write_bytes(b"x")
    (tmp_path / "b.jpg").write_bytes(b"x")
    (tmp_path / "c.txt").write_bytes(b"x")
    assert evaltip.image_paths(tmp_path) == {"a": tmp_path / "a.png", "b": tmp_path / "b.jpg"}
