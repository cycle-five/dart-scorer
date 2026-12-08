"""Tests for play labels in the tip dataset (build_tip_dataset.py, eval_tip.py)."""

import importlib.util
import json
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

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


def _play_rounds(tmp_path, n_rounds, frames_per_round=2):
    """A label file with n_rounds rounds, spaced far apart, each with a few frames."""
    d = tmp_path / "frames" / "1"
    d.mkdir(parents=True)
    lines, dart_id = [], 0
    for r in range(n_rounds):
        for f in range(frames_per_round):
            dart_id += 1
            name = f"r{r}_{f}.jpg"
            cv2.imwrite(str(d / name), np.full((6, 8, 3), 90, np.uint8))
            tips = [{"x": 2 + k, "y": 3, "segment": "S20"} for k in range(f + 1)]
            lines.append({**line(dart_id=dart_id, round_id=r + 1, tips=tips,
                                 taken_at=1796082569.0 + r * 1000 + f),
                          "frame": f"frames/1/{name}"})
    path = tmp_path / "play_labels.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    return path


def _run_main(monkeypatch, tmp_path, labels, *extra):
    ds, tip = tmp_path / "v3", tmp_path / "tip"
    ds.mkdir(exist_ok=True)
    for p in (ds, tip, labels):
        assert tmp_path in Path(p).parents
    monkeypatch.setattr(build.config, "DATASET_DIR", ds)
    monkeypatch.setattr(build.config, "TIP_DATASET_DIR", tip)
    monkeypatch.setattr("sys.argv", ["build_tip_dataset", "--labels", str(labels), *extra])
    build.main()
    return tip


def test_main_builds_from_play_labels_only(tmp_path, monkeypatch, capsys):
    labels = _play_rounds(tmp_path, n_rounds=8)
    tip = _run_main(monkeypatch, tmp_path, labels)
    assert (tip / "dataset.yaml").exists()
    assert "Play frames used: 16" in capsys.readouterr().out
    meta = json.loads((tip / "tips.json").read_text())["frames"]
    assert len(meta) == 16
    where = {}
    for split in ("train", "val", "test"):
        for p in (tip / split / "images").glob("*.jpg"):
            assert p.stem in meta
            where[p.stem] = split
    assert set(where) == set(meta)
    rounds = {}
    for stem, split in where.items():
        t = tipdata.parse_stem(stem)[0]
        rounds.setdefault(round((t - 1796082569.0) / 1000), set()).add(split)
    assert all(len(v) == 1 for v in rounds.values())


def test_main_with_no_source_writes_nothing(tmp_path, monkeypatch, capsys):
    tip = _run_main(monkeypatch, tmp_path, tmp_path / "missing.jsonl")
    assert "No frames" in capsys.readouterr().out
    assert not tip.exists()


def test_a_frame_path_outside_the_record_directory_is_skipped(tmp_path):
    inside = tmp_path / "rec"
    path = write_play(inside, [line(), line(dart_id=2, taken_at=1796082570.0)])
    outside = tmp_path / "outside.jpg"
    cv2.imwrite(str(outside), np.full((6, 8, 3), 90, np.uint8))
    lines = [line(), line(dart_id=2, taken_at=1796082570.0) | {"frame": "../outside.jpg"},
             line(dart_id=3, taken_at=1796082571.0) | {"frame": str(outside)}]
    path.write_text("".join(json.dumps(x) + "\n" for x in lines))
    frames, skipped = build.collect_play_frames(path)
    assert len(frames) == 1 and skipped["frame outside the record directory"] == 2


def test_what_the_label_store_writes_is_what_the_builder_reads(tmp_path):
    from dartscorer import playlabels
    from dartscorer.record import Record

    write_play(tmp_path, [])
    cv2.imwrite(str(tmp_path / "frames" / "1" / "b.jpg"), np.full((6, 8, 3), 90, np.uint8))
    rec = Record(tmp_path / "r.db")
    rid = rec.start_round(rec.start_session("w.pt", "tip"))
    d1 = rec.add_scored_dart(rid, segment="S20", tip=(2, 3), yolo_confidence=0.9, geo_confidence=1.0,
                             geo_agrees=True, frame_path="frames/1/r1_1.jpg")
    d2 = rec.add_scored_dart(rid, segment="S5", tip=(5, 1), yolo_confidence=0.9, geo_confidence=1.0,
                             geo_agrees=True, frame_path="frames/1/b.jpg")
    rec.confirm(d1["id"])
    rec._db.execute("UPDATE darts SET created_at = created_at + id * 5")   # real darts are seconds apart
    rec._db.commit()
    path = tmp_path / "play_labels.jsonl"
    r = rec.label_round(rid)
    first, second = (d["id"] for d in r["darts"])
    playlabels.save(path, r, first, {"state": "labelled", "tips": [[2, 3]], "width": 8, "height": 6})
    playlabels.save(path, r, second, {"state": "labelled", "tips": [[2, 3], [5, 1]], "width": 8, "height": 6})
    frames, skipped = build.collect_play_frames(path)
    assert not skipped and len(frames) == 2
    by_tips = sorted(frames.values(), key=lambda f: len(f["darts"]))
    assert by_tips[0]["darts"] == [{"tip_x": 2, "tip_y": 3, "segment": "S20"}]
    assert by_tips[1]["darts"] == [{"tip_x": 2, "tip_y": 3, "segment": "S20"},
                                   {"tip_x": 5, "tip_y": 1, "segment": None}]
    assert {f["round"] for f in frames.values()} == {rid}
    assert len(set(build.round_groups(frames).values())) == 1


def _collector_frames(tmp_path, n=2):
    """n clicked collector frames (8x6 PNGs) in tmp_path/v3, as collect_frames reads them."""
    ds = tmp_path / "v3"
    (ds / "images").mkdir(parents=True, exist_ok=True)
    (ds / "labels").mkdir(parents=True, exist_ok=True)
    recs = []
    for i in range(n):
        stem = f"20260101_12000{i}_000_raw_8x6"
        cv2.imwrite(str(ds / "images" / f"{stem}.png"), np.full((6, 8, 3), 90, np.uint8))
        (ds / "labels" / f"{stem}.txt").write_text("0 0.25 0.5 0.1 0.1\n")
        recs.append({"filename": f"{stem}.png", "source": "click",
                     "darts": [{"tip_x": 2, "tip_y": 3, "segment": "S20"}]})
    (ds / "annotations.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    return ds / "annotations.jsonl"


def _sha(path):
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def test_tips_json_records_label_hashes_and_counts(tmp_path, monkeypatch):
    ann = _collector_frames(tmp_path, n=2)
    labels = _play_rounds(tmp_path, n_rounds=8)
    tip = _run_main(monkeypatch, tmp_path, labels)
    sources = json.loads((tip / "tips.json").read_text())["sources"]
    assert [e["sha256"] for e in sources["labels"]] == [_sha(ann), _sha(labels)]
    assert [e["path"] for e in sources["labels"]] == [str(ann), str(labels)]
    # counted in the train split only: the rest is in tips.json "frames"
    train = {p.stem for p in (tip / "train" / "images").iterdir()}
    n_play = sum(tipdata.parse_stem(s) is not None and s.endswith("_8x6")
                 and not s.startswith("20260101") for s in train)
    assert sources["frames"] == {"click": len(train) - n_play, "play": n_play}
    assert sources["include_unverified"] is False


def test_sources_count_only_train_frames_and_say_include_unverified(tmp_path, monkeypatch):
    _collector_frames(tmp_path, n=3)
    labels = _play_rounds(tmp_path, n_rounds=8)
    tip = _run_main(monkeypatch, tmp_path, labels, "--include-unverified")
    data = json.loads((tip / "tips.json").read_text())
    train = {p.stem for p in (tip / "train" / "images").iterdir()}
    total = len(data["frames"])
    assert len(train) < total
    f = data["sources"]["frames"]
    assert f["click"] + f["play"] == len(train)
    assert data["sources"]["include_unverified"] is True


def test_a_label_file_that_changes_while_building_aborts(tmp_path, monkeypatch):
    _collector_frames(tmp_path, n=2)
    labels = _play_rounds(tmp_path, n_rounds=4)
    real = build.collect_play_frames

    def racing(path):
        out = real(path)
        with open(path, "a") as f:
            f.write("\n")
        return out

    monkeypatch.setattr(build, "collect_play_frames", racing)
    with pytest.raises(SystemExit) as e:
        _run_main(monkeypatch, tmp_path, labels)
    assert "changed while" in str(e.value)
    assert not (tmp_path / "tip").exists()


def test_tips_json_omits_play_labels_when_not_used(tmp_path, monkeypatch):
    ann = _collector_frames(tmp_path, n=2)
    labels = _play_rounds(tmp_path, n_rounds=2)
    tip = _run_main(monkeypatch, tmp_path, labels, "--no-play")
    sources = json.loads((tip / "tips.json").read_text())["sources"]
    assert [e["sha256"] for e in sources["labels"]] == [_sha(ann)]
    assert sources["frames"]["play"] == 0
    tip = _run_main(monkeypatch, tmp_path, tmp_path / "missing.jsonl")
    sources = json.loads((tip / "tips.json").read_text())["sources"]
    assert len(sources["labels"]) == 1 and sources["frames"]["play"] == 0


def test_label_path_inside_the_project_is_relative(tmp_path, monkeypatch):
    _collector_frames(tmp_path, n=2)
    labels = _play_rounds(tmp_path, n_rounds=2)
    monkeypatch.setattr(build.config, "PROJECT_ROOT", tmp_path)
    tip = _run_main(monkeypatch, tmp_path, labels)
    sources = json.loads((tip / "tips.json").read_text())["sources"]
    assert [e["path"] for e in sources["labels"]] == ["v3/annotations.jsonl", "play_labels.jsonl"]


def test_frames_key_is_unchanged(tmp_path, monkeypatch):
    _collector_frames(tmp_path, n=2)
    labels = _play_rounds(tmp_path, n_rounds=2)
    tip = _run_main(monkeypatch, tmp_path, labels)
    data = json.loads((tip / "tips.json").read_text())
    assert data["format"] == "tipbox"
    assert len(data["frames"]) == 2 + 4
    assert data["frames"]["20260101_120000_000_raw_8x6"] == {
        "w": 8, "h": 6, "darts": [{"tip_x": 2, "tip_y": 3, "segment": "S20"}]}


def test_stats_writes_nothing(tmp_path, monkeypatch):
    _collector_frames(tmp_path, n=2)
    labels = _play_rounds(tmp_path, n_rounds=2)
    tip = _run_main(monkeypatch, tmp_path, labels, "--stats")
    assert not tip.exists()


def test_label_path_through_a_symlinked_data_dir_stays_project_relative(tmp_path, monkeypatch):
    proj, disk = tmp_path / "proj", tmp_path / "bigdisk"
    proj.mkdir()
    (disk / "v3").mkdir(parents=True)
    (disk / "v3" / "annotations.jsonl").write_text("{}\n")
    (proj / "data").symlink_to(disk)
    monkeypatch.setattr(build.config, "PROJECT_ROOT", proj)
    got = build.label_source(proj / "data" / "v3" / "annotations.jsonl")
    assert got["path"] == "data/v3/annotations.jsonl"


def test_label_path_with_dotdot_and_relative_forms(tmp_path, monkeypatch):
    proj = tmp_path / "proj"
    (proj / "data").mkdir(parents=True)
    f = proj / "data" / "labels.jsonl"
    f.write_text("{}\n")
    monkeypatch.setattr(build.config, "PROJECT_ROOT", proj)
    assert build.label_source(proj / "data" / ".." / "data" / "labels.jsonl")["path"] == "data/labels.jsonl"
    monkeypatch.chdir(proj)
    assert build.label_source(Path("data/labels.jsonl"))["path"] == "data/labels.jsonl"
    outside = tmp_path / "out.jsonl"
    outside.write_text("{}\n")
    assert build.label_source(outside)["path"] == str(outside)


def test_label_path_inside_the_project_by_resolution_only(tmp_path, monkeypatch):
    real = tmp_path / "real"
    (real / "data").mkdir(parents=True)
    (real / "data" / "x.jsonl").write_text("{}\n")
    link = tmp_path / "link"
    link.symlink_to(real)
    monkeypatch.setattr(build.config, "PROJECT_ROOT", link)
    assert build.label_source(real / "data" / "x.jsonl")["path"] == "data/x.jsonl"
