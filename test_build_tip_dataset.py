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


@pytest.fixture(autouse=True)
def _never_the_real_record(tmp_path_factory, monkeypatch):
    """No test may fall back to the real record or label files."""
    nowhere = tmp_path_factory.mktemp("nowhere")
    monkeypatch.setattr(build.config, "RECORD_DB_PATH", nowhere / "record.db")
    monkeypatch.setattr(build.config, "RECORD_LABELS_PATH", nowhere / "play_labels.jsonl")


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
    argv = ["build_tip_dataset", "--labels", str(labels)]
    if "--db" not in extra:
        argv += ["--db", str(tmp_path / "no-record.db")]
    monkeypatch.setattr("sys.argv", [*argv, *extra])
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

    def racing(path, *a, **kw):
        out = real(path, *a, **kw)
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


# -- dart labels -------------------------------------------------------------------

def _record_round(tmp_path, n=3):
    """A record with one round of n darts, each with an 8x6 picture. Returns (db, round_id)."""
    from dartscorer.record import Record

    d = tmp_path / "frames" / "1"
    d.mkdir(parents=True, exist_ok=True)
    rec = Record(tmp_path / "dartscorer.db")
    rid = rec.start_round(rec.start_session("w.pt", "tip"))
    for i in range(n):
        cv2.imwrite(str(d / f"d{i}.jpg"), np.full((6, 8, 3), 90, np.uint8))
        rec.add_scored_dart(rid, segment="S20", tip=(2 + i, 3), yolo_confidence=0.9,
                            geo_confidence=1.0, geo_agrees=True, frame_path=f"frames/1/d{i}.jpg")
    rec._db.execute("UPDATE darts SET created_at = 1796082569 + id * 5")
    rec._db.commit()
    rec._db.close()
    return tmp_path / "dartscorer.db", rid


def _label(db, picture, tips, seen=True, picture_state=None, after=60):
    """Save one picture's own dart label, as the label page does, `after` seconds after the throw."""
    from dartscorer import dartlabels, record

    round_ = record.read_label_rounds(db)[0]
    body = {"width": 8, "height": 6, "picture": picture_state,
            "darts": [{"dart_id": picture, "state": "labelled",
                       "tip": [tips[0], tips[1], seen], "tail": None}]}
    path = db.parent / "dart_labels.jsonl"
    dartlabels.save(path, round_, picture, body)
    lines = [json.loads(s) for s in path.read_text().splitlines()]
    lines[-1]["timestamp"] = lines[-1]["taken_at"] + after
    path.write_text("".join(json.dumps(s) + "\n" for s in lines))


def _dart_ids(db):
    from dartscorer import record
    return [d["id"] for d in record.read_label_rounds(db)[0]["darts"]]


def _collect(db, **kw):
    return build.collect_play_frames(db.parent / "play_labels.jsonl",
                                     db.parent / "dart_labels.jsonl", db, **kw)


def test_dart_labels_give_one_picture_per_dart_with_inherited_tips(tmp_path):
    db, _ = _record_round(tmp_path)
    ids = _dart_ids(db)
    for k, i in enumerate(ids):
        _label(db, i, (1 + k, 2))
    frames, skipped = _collect(db)
    assert sorted(len(f["darts"]) for f in frames.values()) == [1, 2, 3]
    assert {f["origin"] for f in frames.values()} == {"dart labels"}
    assert {build.tipdata.play_stem(1796082569 + i * 5, 8, 6) for i in ids} == set(frames)
    three = next(f for f in frames.values() if len(f["darts"]) == 3)
    assert three["darts"][0] == {"tip_x": 1, "tip_y": 2, "segment": None, "guessed": False}
    assert len({f["round"] for f in frames.values()}) == 1
    assert len(set(build.round_groups(frames).values())) == 1


def test_an_unlabelled_middle_dart_drops_pictures_two_and_three(tmp_path):
    db, _ = _record_round(tmp_path)
    ids = _dart_ids(db)
    _label(db, ids[0], (1, 2))
    _label(db, ids[2], (4, 2))
    frames, skipped = _collect(db)
    assert sorted(len(f["darts"]) for f in frames.values()) == [1]
    assert skipped["dart not labelled"] == 2


def test_no_guessed_drops_only_the_picture_with_the_guessed_tip(tmp_path):
    db, _ = _record_round(tmp_path)
    ids = _dart_ids(db)
    _label(db, ids[0], (1, 2))
    _label(db, ids[1], (2, 2))
    _label(db, ids[2], (4, 2), seen=False)
    frames, _ = _collect(db)
    assert len(frames) == 3 and sum(d["guessed"] for f in frames.values() for d in f["darts"]) == 1
    frames, skipped = _collect(db, guessed=False)
    assert sorted(len(f["darts"]) for f in frames.values()) == [1, 2]
    assert skipped["guessed tip"] == 1


def test_a_guess_made_long_after_the_throw_is_left_out(tmp_path):
    db, _ = _record_round(tmp_path)
    ids = _dart_ids(db)
    _label(db, ids[0], (1, 2), after=90000)              # seen: when does not matter
    _label(db, ids[1], (2, 2))
    _label(db, ids[2], (4, 2), seen=False, after=301)
    frames, skipped = _collect(db)
    assert sorted(len(f["darts"]) for f in frames.values()) == [1, 2]
    assert skipped["hidden tip guessed after the throw"] == 1


def test_an_old_picture_the_new_file_does_not_cover_is_still_used(tmp_path):
    db, rid = _record_round(tmp_path)
    ids = _dart_ids(db)
    _label(db, ids[0], (1, 2))
    # the old file labelled the second dart's picture (two tips)
    old = line(dart_id=ids[1], round_id=rid, taken_at=1796082569 + ids[1] * 5, tips=[
        {"x": 1, "y": 2, "segment": "S20"}, {"x": 3, "y": 3, "segment": "S20"}]) | {
        "frame": "frames/1/d1.jpg"}
    (tmp_path / "play_labels.jsonl").write_text(json.dumps(old) + "\n")
    frames, _ = _collect(db)
    assert sorted(len(f["darts"]) for f in frames.values()) == [1, 2]
    assert {f["origin"] for f in frames.values() if len(f["darts"]) == 2} == {"old labels"}


def test_a_picture_in_both_files_is_made_once_from_the_dart_labels(tmp_path):
    db, rid = _record_round(tmp_path)
    ids = _dart_ids(db)
    _label(db, ids[0], (1, 2))
    old = line(dart_id=ids[0], round_id=rid, taken_at=1796082569 + ids[0] * 5,
               tips=[{"x": 6, "y": 4, "segment": "S1"}]) | {"frame": "frames/1/d0.jpg"}
    (tmp_path / "play_labels.jsonl").write_text(json.dumps(old) + "\n")
    frames, skipped = _collect(db)
    (rec,) = frames.values()
    assert rec["origin"] == "dart labels" and rec["darts"][0]["tip_x"] == 1
    assert "duplicate stem" not in skipped


def test_clearing_a_picture_in_the_new_file_removes_the_old_label(tmp_path):
    db, rid = _record_round(tmp_path)
    ids = _dart_ids(db)
    old = line(dart_id=ids[0], round_id=rid, taken_at=1796082569 + ids[0] * 5,
               tips=[{"x": 6, "y": 4, "segment": "S1"}]) | {"frame": "frames/1/d0.jpg"}
    (tmp_path / "play_labels.jsonl").write_text(json.dumps(old) + "\n")
    assert len(_collect(db)[0]) == 1
    from dartscorer import dartlabels, record
    round_ = record.read_label_rounds(db)[0]
    dartlabels.save(tmp_path / "dart_labels.jsonl", round_, ids[0],
                    {"width": 8, "height": 6, "picture": "excluded", "darts": []})
    frames, skipped = _collect(db)
    assert not frames and skipped["excluded by hand"] == 1


def test_a_dart_added_in_history_drops_pictures_until_it_is_labelled(tmp_path):
    from dartscorer import dartlabels, record
    from dartscorer.record import Record

    db, rid = _record_round(tmp_path, n=2)
    ids = _dart_ids(db)
    for k, i in enumerate(ids):
        _label(db, i, (1 + k, 2))
    assert len(_collect(db)[0]) == 2
    rec = Record(db)
    new_id = rec.add_missed_dart(rid, "S5", position=1)["id"]
    rec._db.close()
    frames, skipped = _collect(db)
    assert not frames and skipped["dart not labelled"] == 2
    # label the new dart on the first picture; the second inherits it
    round_ = record.read_label_rounds(db)[0]
    body = {"width": 8, "height": 6, "picture": None, "darts": [
        {"dart_id": new_id, "state": "labelled", "tip": [6, 4, True], "tail": None},
        {"dart_id": ids[0], "state": "labelled", "tip": [1, 2, True], "tail": None}]}
    dartlabels.save(tmp_path / "dart_labels.jsonl", round_, ids[0], body)
    frames, _ = _collect(db)
    assert sorted(len(f["darts"]) for f in frames.values()) == [2, 3]


def test_without_a_record_the_old_file_is_used_as_before(tmp_path):
    path = write_play(tmp_path, [line()])
    frames, _ = build.collect_play_frames(path, tmp_path / "dart_labels.jsonl", tmp_path / "none.db")
    assert len(frames) == 1 and next(iter(frames.values()))["origin"] == "old labels"


def test_building_never_changes_the_record(tmp_path, monkeypatch, capsys):
    db, rid = _record_round(tmp_path)
    for k, i in enumerate(_dart_ids(db)):
        _label(db, i, (1 + k, 2))
    before = db.read_bytes()
    tip = _run_main(monkeypatch, tmp_path, tmp_path / "play_labels.jsonl", "--db", str(db),
                    "--dart-labels", str(tmp_path / "dart_labels.jsonl"))
    assert db.read_bytes() == before
    assert not list(tmp_path.glob("dartscorer.db-*"))
    out = capsys.readouterr().out
    assert "Play frames used: 3  (3 from dart labels, 0 from old labels)" in out
    data = json.loads((tip / "tips.json").read_text())
    assert data["sources"]["guessed_tips"] == 0
    assert [e["path"] for e in data["sources"]["labels"]] == [str(tmp_path / "dart_labels.jsonl")]


def test_tips_json_has_the_segment_of_darts_reviewed_after_labelling(tmp_path, monkeypatch):
    from dartscorer.record import Record

    db, _ = _record_round(tmp_path)
    ids = _dart_ids(db)
    for k, i in enumerate(ids):
        _label(db, i, (1 + k, 2))                    # labelled first: no segment in the line
    rec = Record(db)
    rec.confirm(ids[0])
    rec.correct(ids[1], "t5")
    rec._db.close()
    tip = _run_main(monkeypatch, tmp_path, tmp_path / "play_labels.jsonl", "--db", str(db),
                    "--dart-labels", str(tmp_path / "dart_labels.jsonl"))
    frames = json.loads((tip / "tips.json").read_text())["frames"].values()
    got = sorted(([d["segment"] for d in f["darts"]] for f in frames), key=len)
    assert got == [["S20"], ["S20", "T5"], ["S20", "T5", None]]


def test_no_play_never_opens_the_record(tmp_path, monkeypatch):
    _collector_frames(tmp_path, n=2)
    db, _ = _record_round(tmp_path)

    def boom(*a, **k):
        raise AssertionError("the record was opened")

    monkeypatch.setattr(build.record, "read_label_rounds", boom)
    _run_main(monkeypatch, tmp_path, tmp_path / "play_labels.jsonl", "--no-play", "--db", str(db))


def test_an_unreadable_record_exits_with_a_message(tmp_path, monkeypatch):
    import sqlite3
    db, _ = _record_round(tmp_path)

    def boom(*a, **k):
        raise sqlite3.OperationalError("database is locked")

    monkeypatch.setattr(build.record, "read_label_rounds", boom)
    with pytest.raises(SystemExit) as e:
        _run_main(monkeypatch, tmp_path, tmp_path / "play_labels.jsonl", "--db", str(db))
    assert "Stop the scorer" in str(e.value)


def test_what_the_label_store_writes_is_what_the_builder_reads(tmp_path):
    db, rid = _record_round(tmp_path, n=2)
    first, second = _dart_ids(db)
    _label(db, first, (2, 3))
    _label(db, second, (5, 1))
    frames, skipped = _collect(db)
    assert not skipped and len(frames) == 2
    by_tips = sorted(frames.values(), key=lambda f: len(f["darts"]))
    assert [(d["tip_x"], d["tip_y"]) for d in by_tips[0]["darts"]] == [(2, 3)]
    assert [(d["tip_x"], d["tip_y"]) for d in by_tips[1]["darts"]] == [(2, 3), (5, 1)]
    assert {f["round"] for f in frames.values()} == {rid}
    assert len(set(build.round_groups(frames).values())) == 1


def _old_line(db, rid, dart_id, frame, tips):
    path = db.parent / "play_labels.jsonl"
    old = line(dart_id=dart_id, round_id=rid, taken_at=1796082569 + dart_id * 5,
               tips=tips) | {"frame": frame}
    with open(path, "a") as f:
        f.write(json.dumps(old) + "\n")


def test_a_cleared_key_in_the_new_file_hides_an_old_label(tmp_path):
    from dartscorer import dartlabels, record

    db, rid = _record_round(tmp_path, n=1)
    (first,) = _dart_ids(db)
    _old_line(db, rid, first, "frames/1/d0.jpg", [{"x": 1, "y": 2, "segment": "S20"}])
    assert len(_collect(db)[0]) == 1
    round_ = record.read_label_rounds(db)[0]
    dartlabels.save(tmp_path / "dart_labels.jsonl", round_, first,
                    {"width": 8, "height": 6, "picture": "cleared", "darts": []})
    frames, _ = _collect(db)
    assert frames == {}


def test_an_old_label_on_a_deleted_dart_is_still_decided_by_the_record(tmp_path):
    from dartscorer.record import Record

    db, rid = _record_round(tmp_path, n=2)
    first, second = _dart_ids(db)
    _old_line(db, rid, first, "frames/1/d0.jpg", [{"x": 1, "y": 2, "segment": "S20"}])
    _old_line(db, rid, second, "frames/1/d1.jpg", [{"x": 1, "y": 2, "segment": "S20"}])
    rec = Record(db)
    rec.delete(second)
    rec._db.close()
    frames, _ = _collect(db)
    assert sorted(len(f["darts"]) for f in frames.values()) == [1, 1]
    assert {f["origin"] for f in frames.values()} == {"old labels"}


def test_an_old_picture_the_adapter_cannot_pair_is_added_once_by_the_old_path(tmp_path):
    db, rid = _record_round(tmp_path, n=2)
    first, second = _dart_ids(db)
    # two clicks far from the recorded tips: pairing fails, old path takes it as before
    _old_line(db, rid, second, "frames/1/d1.jpg", [{"x": 7, "y": 5, "segment": None}])
    frames, _ = _collect(db)
    assert len(frames) == 1
    (rec,) = frames.values()
    assert rec["origin"] == "old labels" and rec["darts"][0]["tip_x"] == 7


def test_a_stale_new_line_does_not_hide_the_old_label(tmp_path):
    from dartscorer.record import Record

    db, rid = _record_round(tmp_path, n=1)
    (first,) = _dart_ids(db)
    _label(db, first, (1, 2))
    _old_line(db, rid, first, "frames/1/d0.jpg", [{"x": 6, "y": 4, "segment": None}])
    assert next(iter(_collect(db)[0].values()))["darts"][0]["tip_x"] == 1
    # the dart's picture changes: the new line belongs to the old picture and is ignored
    rec = Record(db)
    rec._db.execute("UPDATE darts SET frame_path = 'frames/1/d0b.jpg' WHERE id = ?", (first,))
    rec._db.commit()
    rec._db.close()
    cv2.imwrite(str(tmp_path / "frames" / "1" / "d0b.jpg"), np.full((6, 8, 3), 90, np.uint8))
    _old_line(db, rid, first, "frames/1/d0b.jpg", [{"x": 6, "y": 4, "segment": None}])
    frames, _ = _collect(db)
    (rec2,) = frames.values()
    assert rec2["origin"] == "old labels" and rec2["darts"][0]["tip_x"] == 6


def test_a_missing_record_says_the_dart_labels_were_not_used(tmp_path, monkeypatch, capsys):
    db, _ = _record_round(tmp_path, n=1)
    (first,) = _dart_ids(db)
    _label(db, first, (1, 2))
    _collector_frames(tmp_path, n=2)
    _run_main(monkeypatch, tmp_path, tmp_path / "play_labels.jsonl", "--db",
              str(tmp_path / "typo.db"), "--dart-labels", str(tmp_path / "dart_labels.jsonl"))
    out = capsys.readouterr().out
    assert "Dart labels not used: the dart record was not found at" in out


def test_the_dart_label_file_defaults_to_the_one_beside_the_db(tmp_path, monkeypatch, capsys):
    db, _ = _record_round(tmp_path, n=1)
    (first,) = _dart_ids(db)
    _label(db, first, (1, 2))
    _run_main(monkeypatch, tmp_path, tmp_path / "play_labels.jsonl", "--db", str(db))
    assert "1 from dart labels" in capsys.readouterr().out


# -- the builder and the server resolve labels alike (final review I2) -----------------

def _two_dart_rounds(tmp_path, n_rounds):
    """n_rounds rounds of two darts each (tips (1,1) and (5,4)), 8x6 pictures.
    Returns (db, [(first_id, second_id, round_id)])."""
    from dartscorer.record import Record

    d = tmp_path / "frames" / "1"
    d.mkdir(parents=True, exist_ok=True)
    rec = Record(tmp_path / "dartscorer.db")
    sid = rec.start_session("w.pt", "tip")
    out = []
    for r in range(n_rounds):
        rid = rec.start_round(sid)
        ids = []
        for i, tip in enumerate(((1, 1), (5, 4))):
            name = f"r{r}d{i}.jpg"
            cv2.imwrite(str(d / name), np.full((6, 8, 3), 90, np.uint8))
            ids.append(rec.add_scored_dart(rid, segment="S20", tip=tip, yolo_confidence=0.9,
                                           geo_confidence=1.0, geo_agrees=True,
                                           frame_path=f"frames/1/{name}")["id"])
        out.append((ids[0], ids[1], rid))
    rec._db.execute("UPDATE darts SET created_at = 1796082569 + id * 5")
    rec._db.commit()
    rec._db.close()
    return tmp_path / "dartscorer.db", out


def _save_new(db, round_id, picture, darts, picture_state=None):
    from dartscorer import dartlabels, record

    round_ = next(r for r in record.read_label_rounds(db) if r["id"] == round_id)
    dartlabels.save(db.parent / "dart_labels.jsonl", round_, picture,
                    {"width": 8, "height": 6, "picture": picture_state, "darts": darts})


def _lab(dart_id, tip, tail=None, state="labelled"):
    if state != "labelled":
        return {"dart_id": dart_id, "state": state}
    return {"dart_id": dart_id, "state": "labelled", "tip": [tip[0], tip[1], True],
            "tail": None if tail is None else [tail[0], tail[1], True]}


def _frame_name(db, dart_id):
    from dartscorer import record
    for r in record.read_label_rounds(db):
        for d in r["darts"]:
            if d["id"] == dart_id:
                return d["frame_path"]


def _old_pair(db, rid, a, b, a_on_b=(1.4, 1)):
    _old_line(db, rid, a, _frame_name(db, a), [{"x": 1.2, "y": 1, "segment": "S20"}])
    _old_line(db, rid, b, _frame_name(db, b),
              [{"x": a_on_b[0], "y": a_on_b[1], "segment": "S20"}, {"x": 5, "y": 4, "segment": "S20"}])


def test_a_new_line_on_a_mixed_picture_leaves_the_other_darts_old_tips(tmp_path):
    from dartscorer import dartlabels, record

    db, ((a, b, rid),) = _two_dart_rounds(tmp_path, 1)
    _old_pair(db, rid, a, b)
    _save_new(db, rid, b, [_lab(b, (5, 4), tail=(6, 5))])
    frames, _ = _collect(db)
    stem = build.tipdata.play_stem(1796082569 + b * 5, 8, 6)
    assert sorted((t["tip_x"], t["tip_y"]) for t in frames[stem]["darts"]) == [(1.4, 1), (5, 4)]
    store = dartlabels.LabelStore(db.parent / "dart_labels.jsonl", db.parent / "play_labels.jsonl")
    round_ = record.read_label_rounds(db)[0]
    pics, _ = dartlabels.usable_pictures(round_, store.labels_for(round_))
    assert sorted((t["x"], t["y"]) for p in pics if p["picture"] == b for t in p["tips"]) == \
        [(1.4, 1), (5, 4)]


def test_builder_and_label_store_give_the_same_tips_on_every_kind_of_round(tmp_path):
    from dartscorer import dartlabels, record

    db, rounds = _two_dart_rounds(tmp_path, 7)
    (r_old, r_new, r_mixed, r_cleared, r_gone, r_moved, r_empty) = rounds
    a, b, rid = r_old
    _old_pair(db, rid, a, b)
    a, b, rid = r_new
    _save_new(db, rid, a, [_lab(a, (1.1, 1.1), tail=(2, 2))])
    _save_new(db, rid, b, [_lab(b, (5.1, 4.1), tail=None)])
    a, b, rid = r_mixed
    _old_pair(db, rid, a, b)
    _save_new(db, rid, b, [_lab(b, (5.2, 4.2), tail=(6, 5))])
    a, b, rid = r_cleared
    _old_pair(db, rid, a, b)
    _save_new(db, rid, a, [_lab(a, None, state="cleared")], picture_state="cleared")
    a, b, rid = r_gone
    _save_new(db, rid, a, [_lab(a, (1.1, 1.1))])
    _save_new(db, rid, b, [_lab(a, None, state="gone"), _lab(b, (5.1, 4.1))])
    a, b, rid = r_moved
    _old_pair(db, rid, a, b)
    _save_new(db, rid, b, [_lab(a, (1.6, 1.6))])
    store = dartlabels.LabelStore(db.parent / "dart_labels.jsonl", db.parent / "play_labels.jsonl")
    want = {}
    for round_ in record.read_label_rounds(db):
        pics, _ = dartlabels.usable_pictures(round_, store.labels_for(round_))
        for p in pics:
            stem = build.tipdata.play_stem(p["taken_at"], p["width"], p["height"])
            want[stem] = sorted((t["x"], t["y"]) for t in p["tips"])
    assert len(want) >= 8
    frames, _ = _collect(db)
    got = {s: sorted((t["tip_x"], t["tip_y"]) for t in f["darts"]) for s, f in frames.items()}
    assert got == want


# -- automatic labels ----------------------------------------------------------------

def _auto(db, picture, tips=None, state="labelled", size=(8, 6), covered=False, frame=None):
    """Append one automatic line for a dart's picture, as `autolabel` writes it.
    By default the tips are those the record holds for that picture."""
    from dartscorer import autolabels, record

    def find():
        return next(r for r in record.read_label_rounds(db)
                    if any(d["id"] == picture for d in r["darts"]))

    round_ = find()
    # automatic labels count only in a round of three: record the darts no picture shows
    rec = record.Record(db)
    for _ in range(sum(d["status"] != "deleted" for d in round_["darts"]), 3):
        rec.add_scored_dart(round_["id"], segment="S20", tip=(7, 0), yolo_confidence=0.9,
                            geo_confidence=1.0, geo_agrees=True, frame_path=None)
    rec._db.close()
    round_ = find()
    if tips is None:
        tips = [(1, 1), (5, 4)][:1 + [d["id"] for d in round_["darts"]].index(picture)]
    tips = [{"x": x, "y": y, "covered": covered, "by": "haiku"} for x, y in tips]
    if state != "labelled":
        tips = []
    made = autolabels.make_line(round_, picture, size, state, tips,
                                ["unsure"] if state == "open" else [], ["w"], 1.0)
    if frame is not None:
        made["frame"] = frame
    path = autolabels.labels_path_for(db)
    autolabels.append(path, [made], autolabels.read(path))
    return path


def _auto_stem(dart_id):
    return tipdata.play_stem(1796082569 + dart_id * 5, 8, 6)


def _mixed(tmp_path, n_owned=10, n_auto_only=3):
    """Rounds of two darts. The owner labelled the first picture of the first
    `n_owned` rounds; `autolabel` labelled every round's second picture.
    Returns (db, rounds)."""
    db, rounds = _two_dart_rounds(tmp_path, n_owned + n_auto_only)
    for a, _, rid in rounds[:n_owned]:
        _save_new(db, rid, a, [_lab(a, (1, 1))])
    for _, b, _ in rounds:
        _auto(db, b)
    return db, rounds


def _build(monkeypatch, tmp_path, db, *extra):
    """Run main on the record; returns ({split: stems}, tips.json)."""
    tip = _run_main(monkeypatch, tmp_path, tmp_path / "play_labels.jsonl",
                    "--db", str(db), *extra)
    splits = {s: {p.stem for p in (tip / s / "images").iterdir()}
              for s in ("train", "val", "test")}
    return splits, json.loads((tip / "tips.json").read_text())


def _rounds_of(rounds, stems):
    """The record round ids that the pictures with these stems belong to."""
    return {rid for a, b, rid in rounds if {_auto_stem(a), _auto_stem(b)} & stems}


def test_automatic_pictures_go_to_train_only(tmp_path, monkeypatch, capsys):
    db, rounds = _mixed(tmp_path)
    splits, data = _build(monkeypatch, tmp_path, db)
    seconds = {_auto_stem(b) for _, b, _ in rounds}
    used = splits["train"] & seconds
    assert used and not (splits["val"] | splits["test"]) & seconds
    assert splits["val"] and splits["test"]
    # the rounds the owner never looked at are all in
    assert {_auto_stem(b) for _, b, _ in rounds[10:]} <= used
    stem = _auto_stem(rounds[-1][1])
    assert data["frames"][stem]["darts"] == [
        {"tip_x": 1, "tip_y": 1, "segment": None, "auto": True},
        {"tip_x": 5, "tip_y": 4, "segment": None, "auto": True}]
    tip = tmp_path / "tip"
    assert len((tip / "train" / "labels" / f"{stem}.txt").read_text().splitlines()) == 2
    out = capsys.readouterr().out
    assert f"Automatic pictures used: {len(used)} in {len(used)} rounds (0 with a covered tip)" in out
    assert f"train {len(splits['train']):5d} frames" in out
    assert "rounds shared between splits: 0" in out


def test_the_split_of_the_owners_pictures_does_not_move(tmp_path, monkeypatch):
    db, _ = _mixed(tmp_path)
    with_auto, _ = _build(monkeypatch, tmp_path, db)
    without, _ = _build(monkeypatch, tmp_path, db, "--no-auto")
    assert with_auto["val"] == without["val"] and with_auto["test"] == without["test"]
    assert without["train"] < with_auto["train"]


def test_no_automatic_picture_from_a_val_or_test_round(tmp_path, monkeypatch, capsys):
    db, rounds = _mixed(tmp_path)
    splits, _ = _build(monkeypatch, tmp_path, db)
    tested = _rounds_of(rounds, splits["val"] | splits["test"])
    assert tested and not tested & _rounds_of(rounds, splits["train"])
    out = capsys.readouterr().out
    assert f"skipped {len(tested):5d}  round is in val or test  (auto)" in out


def test_holdout_day_keeps_automatic_pictures_out(tmp_path, monkeypatch, capsys):
    from dartscorer.record import Record

    db, rounds = _mixed(tmp_path, n_owned=8, n_auto_only=2)
    a, b, _ = rounds[-1]                      # a round only autolabel knows, days later
    rec = Record(db)
    rec._db.execute("UPDATE darts SET created_at = created_at + 864000 WHERE id IN (?, ?)", (a, b))
    rec._db.commit()
    rec._db.close()
    _auto(db, b)                              # the newest line carries the new time
    from dartscorer import autolabels
    path = autolabels.labels_path_for(db)
    later = tipdata.play_stem(1796082569 + b * 5 + 864000, 8, 6)
    assert autolabels.read(path)[b]["taken_at"] == 1796082569 + b * 5 + 864000
    day = tipdata.stem_day(later)
    splits, data = _build(monkeypatch, tmp_path, db, "--holdout-from", day)
    assert later not in data["frames"]
    assert _auto_stem(rounds[-2][1]) in splits["train"]
    assert "skipped     1  on or after the holdout day  (auto)" in capsys.readouterr().out


def test_a_picture_the_owner_labelled_skipped_or_cleared_never_uses_its_automatic_label(tmp_path):
    db, rounds = _two_dart_rounds(tmp_path, 5)
    (a1, b1, r1), (a2, b2, r2), (a3, b3, r3), (a4, b4, r4), (a5, b5, _) = rounds
    for _, b, _ in rounds:
        _auto(db, b)
    _save_new(db, r1, b1, [_lab(b1, (5, 4))])                               # labelled
    _save_new(db, r2, b2, [], picture_state="excluded")                     # skipped
    _save_new(db, r3, b3, [_lab(b3, (5, 4))])
    _save_new(db, r3, b3, [_lab(b3, None, state="cleared")], "cleared")     # cleared
    _old_line(db, r4, b4, _frame_name(db, b4), [{"x": 7, "y": 5, "segment": None}])
    frames, skipped = _collect_auto(db)
    assert set(frames) == {_auto_stem(b5)} and not skipped
    assert frames[_auto_stem(b5)]["origin"] == "auto"


def _collect_auto(db, **kw):
    return build.collect_auto_frames(db.parent / "auto_labels.jsonl",
                                     db.parent / "dart_labels.jsonl",
                                     db.parent / "play_labels.jsonl", db, **kw)


def test_no_auto_and_no_covered(tmp_path, monkeypatch, capsys):
    db, rounds = _mixed(tmp_path, n_owned=8, n_auto_only=3)
    open_, plain, under = (r[1] for r in rounds[8:])
    _auto(db, open_, state="open")
    _auto(db, under, covered=True)
    splits, data = _build(monkeypatch, tmp_path, db)
    assert _auto_stem(open_) not in data["frames"]
    assert data["frames"][_auto_stem(under)]["darts"][0]["covered"] is True
    assert data["sources"]["covered_tips"] == 2
    assert "(1 with a covered tip)" in capsys.readouterr().out

    splits, data = _build(monkeypatch, tmp_path, db, "--no-covered")
    assert _auto_stem(under) not in data["frames"] and _auto_stem(plain) in splits["train"]
    assert data["sources"]["covered_tips"] == 0
    assert "covered tip  (auto)" in capsys.readouterr().out

    splits, data = _build(monkeypatch, tmp_path, db, "--no-auto")
    assert _auto_stem(plain) not in data["frames"]
    assert "Automatic" not in capsys.readouterr().out


def test_a_line_for_another_frame_or_size_is_skipped(tmp_path):
    db, rounds = _two_dart_rounds(tmp_path, 3)
    _auto(db, rounds[0][1], frame="frames/1/gone.jpg")
    _auto(db, rounds[1][1], size=(16, 12))
    _auto(db, rounds[2][1])
    frames, skipped = _collect_auto(db)
    assert set(frames) == {_auto_stem(rounds[2][1])}
    assert skipped == {"size changed": 1}


def test_an_automatic_picture_with_an_owners_stem_is_skipped(tmp_path, monkeypatch, capsys):
    db, ((_, b, _),) = _two_dart_rounds(tmp_path, 1)
    _auto(db, b)
    # an old label for a dart the record does not hold, taken at the same moment
    other = line(dart_id=999, taken_at=1796082569 + b * 5,
                 tips=[{"x": 2, "y": 2, "segment": "S1"}]) | {"frame": "frames/1/r0d0.jpg"}
    (tmp_path / "play_labels.jsonl").write_text(json.dumps(other) + "\n")
    _, data = _build(monkeypatch, tmp_path, db)
    assert data["frames"][_auto_stem(b)]["darts"][0]["tip_x"] == 2
    assert "skipped     1  duplicate stem  (auto)" in capsys.readouterr().out


def test_sources_name_the_file_its_hash_and_the_counts(tmp_path, monkeypatch, capsys):
    db, rounds = _two_dart_rounds(tmp_path, 3)
    for _, b, _ in rounds:
        _auto(db, b)
    path = tmp_path / "auto_labels.jsonl"
    # two old pictures of rounds the record does not hold: the owner's part
    # (one dart and two darts: each alone in its stratum, so both stay in train)
    old = [line(dart_id=900 + i, round_id=900 + i, taken_at=1796000000.0 + i * 1000,
                tips=[{"x": 2 + k, "y": 2, "segment": "S1"} for k in range(i + 1)])
           | {"frame": "frames/1/r0d0.jpg"}
           for i in range(2)]
    (tmp_path / "play_labels.jsonl").write_text("".join(json.dumps(x) + "\n" for x in old))
    _, data = _build(monkeypatch, tmp_path, db)
    sources = data["sources"]
    assert sources["frames"] == {"click": 0, "play": 2, "auto": 3}
    assert sources["covered_tips"] == 0 and sources["guessed_tips"] == 0
    assert sources["labels"][-1] == {"path": str(path), "sha256": _sha(path)}
    assert "Next: uv run train --tip --epochs 40" in capsys.readouterr().out


def test_fewer_automatic_pictures_than_the_owners_suggest_the_usual_training(
        tmp_path, monkeypatch, capsys):
    db, _ = _mixed(tmp_path, n_owned=10, n_auto_only=0)
    _build(monkeypatch, tmp_path, db)
    assert capsys.readouterr().out.rstrip().endswith("Next: uv run train --tip")


def test_without_the_file_the_output_is_as_before(tmp_path, monkeypatch, capsys):
    db, _ = _mixed(tmp_path)
    tips = tmp_path / "tip" / "tips.json"
    _build(monkeypatch, tmp_path, db, "--no-auto")
    left_out = tips.read_bytes()
    capsys.readouterr()
    (tmp_path / "auto_labels.jsonl").unlink()
    _, data = _build(monkeypatch, tmp_path, db)
    assert tips.read_bytes() == left_out
    assert "auto" not in data["sources"]["frames"] and "covered_tips" not in data["sources"]
    assert "Automatic" not in capsys.readouterr().out


def test_a_named_automatic_label_file_that_is_not_there_stops(tmp_path, monkeypatch):
    db, _ = _mixed(tmp_path)
    with pytest.raises(SystemExit) as stopped:
        _build(monkeypatch, tmp_path, db, "--auto-labels", str(tmp_path / "none.jsonl"))
    message = str(stopped.value.code)
    assert "none.jsonl" in message and "\n" not in message
    assert not (tmp_path / "tip").exists()


def test_collected_frames_in_val_and_test_beside_automatic_pictures(
        tmp_path, monkeypatch, capsys):
    path = _collector_frames(tmp_path, n=10)
    recs = [json.loads(x) for x in path.read_text().splitlines()]
    for i, rec in enumerate(recs):     # the dart moves each time: ten rounds, not one
        rec["darts"][0].update(tip_x=1 + 5 * (i % 2), tip_y=1 + 3 * (i % 2))
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    db, rounds = _mixed(tmp_path)
    splits, _ = _build(monkeypatch, tmp_path, db)
    collected = {s for s in splits["val"] | splits["test"] if s.startswith("20260101")}
    assert collected
    assert splits["train"] & {_auto_stem(b) for _, b, _ in rounds}
    assert "rounds shared between splits: 0" in capsys.readouterr().out


def test_no_play_and_a_missing_record_use_no_automatic_labels(tmp_path, monkeypatch, capsys):
    _collector_frames(tmp_path, n=2)
    db, _ = _mixed(tmp_path)
    for extra in (["--db", str(db), "--no-play"],
                  ["--db", str(tmp_path / "typo.db"),
                   "--auto-labels", str(tmp_path / "auto_labels.jsonl")]):
        tip = _run_main(monkeypatch, tmp_path, tmp_path / "play_labels.jsonl", *extra)
        sources = json.loads((tip / "tips.json").read_text())["sources"]
        assert "auto" not in sources["frames"] and len(sources["labels"]) == 1
    assert "Automatic" not in capsys.readouterr().out


def test_an_automatic_label_file_that_changes_while_building_aborts(tmp_path, monkeypatch):
    db, _ = _mixed(tmp_path)
    real = build.collect_auto_frames

    def racing(path, *a, **kw):
        out = real(path, *a, **kw)
        with open(path, "a") as f:
            f.write("\n")
        return out

    monkeypatch.setattr(build, "collect_auto_frames", racing)
    with pytest.raises(SystemExit) as e:
        _build(monkeypatch, tmp_path, db)
    assert "changed while" in str(e.value)
    assert not (tmp_path / "tip").exists()


def test_stats_with_automatic_pictures_writes_nothing(tmp_path, monkeypatch, capsys):
    db, _ = _mixed(tmp_path)
    tip = _run_main(monkeypatch, tmp_path, tmp_path / "play_labels.jsonl",
                    "--db", str(db), "--stats")
    assert not tip.exists()
    assert "Automatic pictures used:" in capsys.readouterr().out
