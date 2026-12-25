#!/usr/bin/env python3
"""
build_tip_dataset.py — Build the 1-class dart-tip dataset from tip clicks.

Reads the tip clicks stored in data/v3/annotations.jsonl and writes
data/tip/{train,val,test}/ with image symlinks and fresh label files. Nothing
in data/v3/ is modified.

Only frames recorded with source="click" are used. Older records have no
source: some of their "tips" are the centre of an auto-accepted model box
(partway up the barrel), and a model trained on that mix predicts two spots
per dart. --include-unverified brings them back for experiments.

Why a separate dataset: the 62-class labels ask YOLO to learn "this spot on
the board is D16", which breaks when the camera moves and starves rare
segments. Here every dart is the same class, and the board homography turns
the predicted tip into a segment.

Dart labels (dart_labels.jsonl, beside the dart record, resolved against the
record read-only) and older play labels (play_labels.jsonl) join as a second
source unless --no-play is given. Their pictures are JPEGs, they carry no dart
boxes, and a dart may have no known segment. --no-guessed leaves out pictures
holding a tip that was guessed rather than seen.

Automatic labels (auto_labels.jsonl, written by `autolabel`) join the train
split only, after the split of the owner's frames above has been made: never a
picture a person has said anything about, never one of a round that is in val or
test, never one from the --holdout-from day onward. --no-auto leaves them out,
--no-covered leaves out those holding a covered tip.

Frames are used only when their annotation agrees with the label file
(same number of on-board darts). Misses are kept: they are still darts.

Formats:
    tipbox  small square box centred on the tip (plain detect model) [default]
    pose    dart box + one tip keypoint (pose model)

Usage:
    uv run python scripts/build_tip_dataset.py
    uv run python scripts/build_tip_dataset.py --format pose
    uv run python scripts/build_tip_dataset.py --holdout-from 20261201   # test = that day onward
    uv run python scripts/build_tip_dataset.py --include-unverified
    uv run python scripts/build_tip_dataset.py --stats     # report only
"""

import argparse
import hashlib
import json
import os
import shutil
import sqlite3
import sys
from collections import Counter
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import cv2  # noqa: E402

from dartscorer import autolabels  # noqa: E402
from dartscorer import config  # noqa: E402
from dartscorer import dartlabels  # noqa: E402
from dartscorer import playlabels  # noqa: E402
from dartscorer import record  # noqa: E402
from dartscorer import tipdata  # noqa: E402


def load_annotations(path, trusted_only=True):
    """Return {stem: [dart dicts]} for the newest usable record per frame."""
    with open(path) as f:
        records = [json.loads(line) for line in f if line.strip()]
    return tipdata.latest_annotations(records, trusted_only=trusted_only)


def load_label_boxes(label_path):
    """Return [(cx, cy, w, h)] from a YOLO label file."""
    boxes = []
    with open(label_path) as f:
        for line in f:
            p = line.split()
            if len(p) >= 5:
                boxes.append(tuple(float(v) for v in p[1:5]))
    return boxes


def collect_frames(src_dir, trusted_only=True):
    """Select usable frames. Returns ({stem: record}, Counter of skip reasons)."""
    frames, skipped = {}, Counter()
    if not (src_dir / "annotations.jsonl").exists():
        return frames, skipped
    ann = load_annotations(src_dir / "annotations.jsonl", trusted_only=trusted_only)
    for stem, darts in sorted(ann.items()):
        parsed = tipdata.parse_stem(stem)
        if parsed is None:
            skipped["legacy filename"] += 1
            continue
        _, w, h = parsed
        img = src_dir / "images" / f"{stem}.png"
        lbl = src_dir / "labels" / f"{stem}.txt"
        if not img.exists():
            skipped["image missing"] += 1
            continue
        if not lbl.exists():
            skipped["no label file (never confirmed)"] += 1
            continue
        boxes = load_label_boxes(lbl)
        on_board = [d for d in darts if d["segment"] != "MISS"]
        if len(on_board) != len(boxes):
            skipped["annotation and label disagree"] += 1
            continue
        if any(not (0 <= d["tip_x"] < w and 0 <= d["tip_y"] < h) for d in darts):
            skipped["tip outside image"] += 1
            continue
        frames[stem] = {"w": w, "h": h, "darts": darts, "boxes": boxes, "image": img}
    return frames, skipped


def _check_picture(base_dir, frame, width, height, tips, skipped):
    """The file checks every play picture passes. Returns (path, w, h) or None."""
    img = base_dir / frame
    try:
        img.resolve().relative_to(base_dir.resolve())
    except ValueError:
        skipped["frame outside the record directory"] += 1
        return None
    if not img.is_file():
        skipped["image missing"] += 1
        return None
    pic = cv2.imread(str(img))
    if pic is None:
        skipped["image missing"] += 1
        return None
    h, w = pic.shape[:2]
    if (w, h) != (width, height):
        skipped["size changed"] += 1
        return None
    if any(not (0 <= x < w and 0 <= y < h) for x, y in tips):
        skipped["tip outside image"] += 1
        return None
    return img, w, h


def _covered(new):
    """Pictures the new label file has any line for, cleared ones included.
    Pass labels already cut to one round by `dartlabels.for_round`: a line
    written for another file than the dart's current picture is ignored
    everywhere else, so it does not count here either."""
    covered = {k[1] for k in new["darts"]} | set(new["pictures"])
    return covered | {k[1] for k in new["cleared"]["darts"]} | set(new["cleared"]["pictures"])


def collect_play_frames(labels_path, dart_labels_path=None, db_path=None, guessed=True):
    """Select usable play-labelled frames. Returns ({stem: record}, Counter).

    With a record at `db_path`, dart labels (plus the old file, adapted) decide
    every picture of every round; an old picture the new system knows nothing
    about is then added as before. Without a record: the old file only.
    `guessed=False` skips a picture holding a tip marked as guessed. Each record
    carries "origin": "dart labels", or "old labels" when every tip came from an
    old-file line. Raises sqlite3.Error when the record cannot be read.
    """
    labels_path = Path(labels_path)
    frames, skipped = {}, Counter()
    old = playlabels.read_labels(labels_path)
    if db_path is not None and Path(db_path).is_file():
        db_path = Path(db_path)
        if dart_labels_path is None:
            dart_labels_path = dartlabels.labels_path_for(db_path)
        rounds = record.read_label_rounds(db_path)
        new = dartlabels.read(Path(dart_labels_path))
        handled = set()   # pictures the new system decides, by lines or by adapting old ones
        for round_ in rounds:
            adapted = dartlabels.adapt_old(round_, old)
            # `covered` only keeps the old-file fallback off a picture the new file speaks about;
            # the labels are resolved by the one function the server uses.
            handled |= _covered(dartlabels.for_round(round_, new))
            handled |= {k[1] for k in adapted["darts"]} | set(adapted["pictures"])
            labels = dartlabels.labels_for_round(round_, new, old)
            pics, why = dartlabels.usable_pictures(round_, labels)
            skipped.update(why)
            resolved = dartlabels.resolve(round_, labels)
            for pic in pics:
                tips = pic["tips"]
                got = _check_picture(db_path.parent, pic["frame"], pic["width"],
                                     pic["height"], [(t["x"], t["y"]) for t in tips], skipped)
                if got is None:
                    continue
                img, w, h = got
                if not guessed and any(not t["seen"] for t in tips):
                    skipped["guessed tip"] += 1
                    continue
                stem = tipdata.play_stem(pic["taken_at"], w, h)
                if stem in frames:
                    skipped["duplicate stem"] += 1
                    continue
                entries = resolved.get(pic["picture"], [])
                pline = labels["pictures"].get(pic["picture"])
                from_old = (all(e["legacy"] for e in entries) if entries
                            else bool(pline and pline.get("legacy")))
                frames[stem] = {
                    "w": w, "h": h, "boxes": [], "image": img, "round": pic["round_id"],
                    "origin": "old labels" if from_old else "dart labels",
                    "darts": [{"tip_x": t["x"], "tip_y": t["y"], "segment": t.get("segment"),
                               "guessed": not t["seen"]} for t in tips]}
        old = {d: line for d, line in old.items() if d not in handled}
    for _, line in sorted(old.items()):
        if line["state"] == "excluded":
            skipped["excluded by hand"] += 1
            continue
        darts = [{"tip_x": t["x"], "tip_y": t["y"], "segment": t.get("segment")}
                 for t in line["tips"]]
        got = _check_picture(labels_path.parent, line["frame"], line["width"],
                             line["height"], [(d["tip_x"], d["tip_y"]) for d in darts], skipped)
        if got is None:
            continue
        img, w, h = got
        stem = tipdata.play_stem(line["taken_at"], w, h)
        if stem in frames:
            skipped["duplicate stem"] += 1
            continue
        frames[stem] = {"w": w, "h": h, "darts": darts, "boxes": [], "image": img,
                        "round": line["round_id"], "origin": "old labels"}
    return frames, skipped


def collect_auto_frames(auto_path, dart_labels_path, labels_path, db_path, covered=True):
    """Select usable automatically labelled frames. Returns ({stem: record}, Counter).

    `autolabels.usable` decides which lines may be trained on; the two label
    files only say which pictures a person has spoken about. `covered=False`
    skips a picture holding a covered tip. Records are as `collect_play_frames`
    makes them, with "origin": "auto" and no segment: nobody has confirmed one.
    Raises sqlite3.Error when the record cannot be read.
    """
    db_path = Path(db_path)
    auto = autolabels.read(auto_path)
    said = dartlabels.LabelStore(dart_labels_path, labels_path)
    frames, skipped = {}, Counter()
    for round_ in record.read_label_rounds(db_path):
        if not autolabels.current(round_, auto):
            continue
        words = said.said_for(round_)
        spoken = autolabels.spoken_for(round_, *words)
        for line in autolabels.usable(round_, auto, spoken,
                                      autolabels.person_says(round_, *words)):
            tips = line["tips"]
            got = _check_picture(db_path.parent, line["frame"], line["width"],
                                 line["height"], [(t["x"], t["y"]) for t in tips], skipped)
            if got is None:
                continue
            img, w, h = got
            if not covered and any(t["covered"] for t in tips):
                skipped["covered tip"] += 1
                continue
            stem = tipdata.play_stem(line["taken_at"], w, h)
            if stem in frames:
                skipped["duplicate stem"] += 1
                continue
            frames[stem] = {
                "w": w, "h": h, "boxes": [], "image": img, "round": round_["id"],
                "origin": "auto",
                "darts": [{"tip_x": t["x"], "tip_y": t["y"], "segment": None, "auto": True}
                          | ({"covered": True} if t["covered"] else {}) for t in tips]}
    return frames, skipped


def for_training_only(auto, frames, tested, holdout_from=None):
    """The automatic frames that may join train. Returns (frames, Counter).

    `frames` are the owner's, `tested` the stems of its val and test splits.
    """
    rounds = {frames[s]["round"] for s in tested if "round" in frames[s]}
    kept, skipped = {}, Counter()
    for stem, rec in auto.items():
        if stem in frames:
            skipped["duplicate stem"] += 1
        elif rec["round"] in rounds:
            skipped["round is in val or test"] += 1
        elif holdout_from and tipdata.stem_day(stem) >= holdout_from:
            skipped["on or after the holdout day"] += 1
        else:
            kept[stem] = rec
    return kept, skipped


def round_groups(frames):
    """stem -> group id. Collected frames by tipdata.group_rounds, play frames
    by their round, in ids no collected group uses."""
    collected = {s: [(d["tip_x"] / r["w"], d["tip_y"] / r["h"]) for d in r["darts"]]
                 for s, r in frames.items() if "round" not in r}
    groups = tipdata.group_rounds(collected.items())
    next_id = max(groups.values(), default=-1) + 1
    by_round = {}
    for stem, r in sorted(frames.items()):
        if "round" in r:
            if r["round"] not in by_round:
                by_round[r["round"]] = next_id
                next_id += 1
            groups[stem] = by_round[r["round"]]
    return groups


def label_lines(rec, fmt):
    w, h = rec["w"], rec["h"]
    if fmt == "tipbox":
        return [tipdata.tipbox_line(d["tip_x"], d["tip_y"], w, h, config.TIP_BOX_FRAC)
                for d in rec["darts"]]
    tips = [(d["tip_x"] / w, d["tip_y"] / h) for d in rec["darts"]]
    matched = tipdata.match_boxes(tips, rec["boxes"])
    lines = []
    for d, box in zip(rec["darts"], matched):
        if box is None:
            box = tipdata.radial_box(
                d["tip_x"], d["tip_y"], w, h,
                config.BBOX_EXPAND_AWAY_FRAC, config.BBOX_EXPAND_TOWARD_FRAC,
                config.BBOX_EXPAND_LATERAL_FRAC)
        lines.append(tipdata.pose_line(d["tip_x"], d["tip_y"], w, h, box))
    return lines


def label_source(path):
    """{"path", "sha256"} for a label file: the path relative to the project
    (forward slashes) when it is inside it, else absolute."""
    path = Path(path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    shown = None
    # Unresolved first: a symlinked data/ must still read as data/...
    for p, root in ((os.path.abspath(path), os.path.abspath(config.PROJECT_ROOT)),
                    (path.resolve(), Path(config.PROJECT_ROOT).resolve())):
        try:
            shown = Path(p).relative_to(root).as_posix()
            break
        except ValueError:
            continue
    if shown is None:
        shown = str(path.resolve())
    return {"path": shown, "sha256": h.hexdigest()}


def write_dataset(out_dir, frames, splits, fmt, sources=None):
    if out_dir.exists():
        shutil.rmtree(out_dir)
    for name, stems in splits.items():
        img_dir = out_dir / name / "images"
        lbl_dir = out_dir / name / "labels"
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        for stem in stems:
            rec = frames[stem]
            os.symlink(rec["image"].resolve(), img_dir / f"{stem}{rec['image'].suffix}")
            (lbl_dir / f"{stem}.txt").write_text(
                "".join(line + "\n" for line in label_lines(rec, fmt)))

    yaml = [
        f"# Dart tip dataset ({fmt}) — auto-generated by build_tip_dataset.py",
        f"path: {out_dir.resolve()}",
        "train: train/images",
        "val: val/images",
        "test: test/images",
        "",
    ]
    if fmt == "pose":
        yaml += ["kpt_shape: [1, 3]", "flip_idx: [0]", ""]
    yaml += ["names:", "  0: dart"]
    (out_dir / "dataset.yaml").write_text("\n".join(yaml) + "\n")
    # Ground truth for scripts/eval_tip.py: exact clicks + labelled segments.
    meta = {stem: {"w": frames[stem]["w"], "h": frames[stem]["h"],
                   "darts": frames[stem]["darts"]}
            for stems in splits.values() for stem in stems}
    tips = {"format": fmt, "frames": meta}
    if sources is not None:
        tips["sources"] = sources
    (out_dir / "tips.json").write_text(json.dumps(tips))


def main():
    parser = argparse.ArgumentParser(description="Build the 1-class dart-tip dataset")
    parser.add_argument("--format", choices=tipdata.TIP_FORMATS, default="tipbox")
    parser.add_argument("--val", type=float, default=0.15,
                        help="Validation fraction, by round (default: 0.15)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test", type=float, default=0.15,
                        help="Test fraction, by round (default: 0.15). Ignored "
                             "with --holdout-from")
    parser.add_argument("--holdout-from", type=str, default=None, metavar="YYYYMMDD",
                        help="Use every frame from this day onward as the test set "
                             "instead of a random share of rounds")
    parser.add_argument("--include-unverified", action="store_true",
                        help="Also use frames whose tips are not known to be clicks")
    parser.add_argument("--no-play", action="store_true",
                        help="Leave out frames clicked on the labelling page")
    parser.add_argument("--labels", type=Path, default=config.RECORD_LABELS_PATH,
                        help="Play label file (default: beside the dart record)")
    parser.add_argument("--dart-labels", type=Path, default=None,
                        help="Dart label file (default: beside the --db record)")
    parser.add_argument("--db", type=Path, default=config.RECORD_DB_PATH,
                        help="The dart record, read only, to resolve dart labels "
                             "(default: the real record)")
    parser.add_argument("--no-guessed", action="store_true",
                        help="Leave out pictures holding a tip that was guessed, "
                             "not seen (for automatic labels: --no-covered)")
    parser.add_argument("--auto-labels", type=Path, default=None,
                        help="Automatic label file (default: beside the --db record)")
    parser.add_argument("--no-auto", action="store_true",
                        help="Leave out automatically labelled pictures")
    parser.add_argument("--no-covered", action="store_true",
                        help="Leave out automatically labelled pictures with a covered tip")
    parser.add_argument("--stats", action="store_true", help="Report only, write nothing")
    args = parser.parse_args()
    if args.auto_labels is not None and not args.auto_labels.exists():
        sys.exit(f"No automatic label file at {args.auto_labels}.")

    # Hash each label file before reading it, so the hash is of what was read.
    label_files, label_paths = [], []
    annotations = config.DATASET_DIR / "annotations.jsonl"
    if annotations.exists():
        label_files.append(label_source(annotations))
        label_paths.append(annotations)
    frames, skipped = collect_frames(config.DATASET_DIR,
                                     trusted_only=not args.include_unverified)
    play, play_skipped = {}, Counter()
    use_record = Path(args.db).is_file()
    if args.dart_labels is None:
        args.dart_labels = dartlabels.labels_path_for(args.db)
    if args.auto_labels is None:
        args.auto_labels = autolabels.labels_path_for(args.db)
    auto_source = None   # set when automatic labels are to be read
    if not args.no_play:
        if not use_record and Path(args.dart_labels).exists():
            print(f"Dart labels not used: the dart record was not found at {args.db}.")
        for path in (args.labels, args.dart_labels if use_record else None):
            if path is not None and Path(path).exists():
                label_files.append(label_source(path))
                label_paths.append(Path(path))
        if use_record and not args.no_auto and args.auto_labels.exists():
            auto_source = label_source(args.auto_labels)
        if Path(args.labels).exists() or use_record:
            try:
                play, play_skipped = collect_play_frames(
                    args.labels, args.dart_labels, args.db if use_record else None,
                    guessed=not args.no_guessed)
            except sqlite3.Error as e:
                sys.exit(f"Cannot read the dart record ({e}). Stop the scorer, or "
                         "try again in a moment.")
    frames.update(play)
    if not frames:
        print("No frames with clicked tips yet. Throw some rounds:")
        print("  uv run collect collect --trigger video --no-undistort")
        return
    print(f"Usable frames: {len(frames)}  "
          f"({sum(len(r['darts']) for r in frames.values())} darts, "
          f"{sum(d['segment'] == 'MISS' for r in frames.values() for d in r['darts'])} misses)")
    for reason, n in skipped.most_common():
        print(f"  skipped {n:5d}  {reason}")
    if play or play_skipped:
        from_old = sum(r["origin"] == "old labels" for r in play.values())
        print(f"Play frames used: {len(play)}  "
              f"({len(play) - from_old} from dart labels, {from_old} from old labels)")
        for reason, n in play_skipped.most_common():
            print(f"  skipped {n:5d}  {reason}  (play)")

    groups = round_groups(frames)
    # Stratify by resolution (a proxy for camera position) and dart count.
    strata = {s: {(r["w"], r["h"], len(r["darts"]))} for s, r in frames.items()}
    if args.holdout_from:
        train, val, test = tipdata.split_by_group(
            groups, strata, val_fraction=args.val, seed=args.seed,
            holdout_from=args.holdout_from)
    else:
        # Carve the test rounds out first, then split the rest into train/val.
        rest, test, _ = tipdata.split_by_group(
            groups, strata, val_fraction=args.test, seed=args.seed + 1)
        rest_groups = {s: groups[s] for s in rest}
        train, val, _ = tipdata.split_by_group(
            rest_groups, strata, val_fraction=args.val / (1 - args.test), seed=args.seed)

    # Only now, with the owner's split made: automatic frames add to train.
    auto = {}
    if auto_source is not None:
        try:
            found, auto_skipped = collect_auto_frames(
                args.auto_labels, args.dart_labels, args.labels, args.db,
                covered=not args.no_covered)
        except sqlite3.Error as e:
            sys.exit(f"Cannot read the dart record ({e}). Stop the scorer, or "
                     "try again in a moment.")
        auto, held_back = for_training_only(found, frames, val + test, args.holdout_from)
        print(f"Automatic pictures used: {len(auto)} in "
              f"{len({r['round'] for r in auto.values()})} rounds "
              f"({sum(any('covered' in d for d in r['darts']) for r in auto.values())} "
              f"with a covered tip)")
        for reason, n in (auto_skipped + held_back).most_common():
            print(f"  skipped {n:5d}  {reason}  (auto)")
    owner_train = train
    train = sorted(owner_train + list(auto))
    frames.update(auto)
    groups = round_groups(frames)

    for name, (n_frames, n_rounds) in tipdata.summarize_split(train, val, test, groups).items():
        sizes = Counter(f"{frames[s]['w']}x{frames[s]['h']}"
                        for s in {"train": train, "val": val, "test": test}[name])
        print(f"  {name:5s} {n_frames:5d} frames in {n_rounds:4d} rounds  {dict(sizes)}")
    leaks = tipdata.count_leaks(train, val, groups) + tipdata.count_leaks(train + val, test, groups)
    print(f"  rounds shared between splits: {leaks}")

    # A file that grew while it was read (the collector, a label-page save) is
    # not the file whose hash would be recorded: stop rather than record it.
    hashed = list(zip(label_paths, label_files))
    if auto_source is not None:
        hashed.append((args.auto_labels, auto_source))
    for path, before in hashed:
        if label_source(path)["sha256"] != before["sha256"]:
            sys.exit(f"{path} changed while the dataset was being built: run this again")

    if args.stats:
        return
    sources = {"labels": label_files,
               "frames": {"click": sum(s not in play for s in owner_train),
                          "play": sum(s in play for s in owner_train)},
               "include_unverified": bool(args.include_unverified),
               "guessed_tips": sum(d.get("guessed", False)
                                   for s in train for d in frames[s]["darts"])}
    if auto:   # without automatic frames tips.json is as it was before them
        sources["labels"] = label_files + [auto_source]
        sources["frames"]["auto"] = len(auto)
        sources["covered_tips"] = sum(d.get("covered", False)
                                      for r in auto.values() for d in r["darts"])
    write_dataset(config.TIP_DATASET_DIR, frames,
                  {"train": train, "val": val, "test": test}, args.format, sources=sources)
    print(f"\nWrote {config.TIP_DATASET_DIR} ({args.format}).")
    # far more pictures than the owner's own: fewer passes over them are enough
    epochs = " --epochs 40" if len(auto) > len(owner_train) else ""
    print(f"Next: uv run train --tip{epochs}")


if __name__ == "__main__":
    main()
