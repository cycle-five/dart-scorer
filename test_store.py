import hashlib
import os
from datetime import datetime, timezone

import pytest

from dartscorer import config, store
from dartscorer.store import Entry, HashIndex, Manifest, StoreError, select


def touch(root, rel, data=b"x"):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


def test_select_walks_directories_and_globs(tmp_path):
    touch(tmp_path, "d/a.txt")
    touch(tmp_path, "d/sub/b.txt")
    touch(tmp_path, "g/one.npz")
    touch(tmp_path, "g/two.npz")
    touch(tmp_path, "g/other.txt")
    assert select(tmp_path, ["d", "g/*.npz"], []) == [
        "d/a.txt", "d/sub/b.txt", "g/one.npz", "g/two.npz"]


def test_select_missing_include_is_not_an_error(tmp_path):
    touch(tmp_path, "a.txt")
    assert select(tmp_path, ["nope", "nope/*.x", "a.txt"], []) == ["a.txt"]


def test_select_excludes_by_glob_and_by_directory(tmp_path):
    touch(tmp_path, "d/keep.txt")
    touch(tmp_path, "d/x.cache")
    touch(tmp_path, "d/skip/y.txt")
    touch(tmp_path, "d/db")
    touch(tmp_path, "d/db-wal")
    got = select(tmp_path, ["d"], ["*.cache", "d/skip", "d/db*"])
    assert got == ["d/keep.txt"]


def test_select_skips_symlinks(tmp_path):
    touch(tmp_path, "d/real.txt")
    outside = tmp_path / "outside"
    touch(outside, "o.txt")
    (tmp_path / "d" / "link.txt").symlink_to(tmp_path / "d" / "real.txt")
    (tmp_path / "d" / "dirlink").symlink_to(outside, target_is_directory=True)
    (tmp_path / "top").symlink_to(outside, target_is_directory=True)
    assert select(tmp_path, ["d", "top"], []) == ["d/real.txt"]


def test_select_is_sorted_and_posix(tmp_path):
    for rel in ["d/z.txt", "d/a/b.txt", "d/B.txt", "d/a.txt"]:
        touch(tmp_path, rel)
    got = select(tmp_path, ["d"], [])
    assert got == sorted(got)
    assert all("\\" not in p for p in got)


def test_default_rules_on_a_project_shaped_tree(tmp_path):
    for rel in [
        "data/v3/images/a.png", "data/v3/train/x.png", "data/v3/labels.cache",
        "data/tip/t.txt", "data/frames/1/f.png", "data/dartscorer.db",
        "data/dartscorer.db-wal", "data/board_homography.20261204_194159.npz",
        "data/crop_roi.npz", "data/demo/demo.db", "data/play_labels.jsonl",
    ]:
        touch(tmp_path, rel)
    got = select(tmp_path, config.STORE_INCLUDE, config.STORE_EXCLUDE)
    assert got == [
        "data/board_homography.20261204_194159.npz",
        "data/crop_roi.npz",
        "data/frames/1/f.png",
        "data/play_labels.jsonl",
        "data/v3/images/a.png",
    ]


def test_manifest_round_trip_and_stable_bytes():
    files = (
        Entry("data/z.txt", "b" * 64, 2),
        Entry("data/frames/été – 1.png", "a" * 64, 1),
    )
    m = Manifest("20261205-000000", 1796460000.5, "a note", files)
    back = Manifest.from_bytes(m.to_bytes())
    assert [e.path for e in back.files] == ["data/frames/été – 1.png", "data/z.txt"]
    assert back.name == m.name and back.created == m.created and back.note == m.note
    assert m.to_bytes() == m.to_bytes() == back.to_bytes()
    assert m.digest() == hashlib.sha256(m.to_bytes()).hexdigest()
    assert m.total_size == 3


@pytest.mark.parametrize("data", [
    b"not json",
    b'{"format":2,"name":"n","created":1,"note":"","files":[]}',
    b'{"format":1,"name":"n","created":1,"note":""}',
])
def test_manifest_rejects(data):
    with pytest.raises(StoreError):
        Manifest.from_bytes(data)


def test_snapshot_name():
    expect = datetime.fromtimestamp(1796460000.0, timezone.utc).strftime("%Y%m%d-%H%M%S")
    assert store.snapshot_name(1796460000.0) == expect
    assert store.snapshot_name(1796460000.0, label="tip-v2") == expect + "-tip-v2"
    for bad in ("a b", "../x"):
        with pytest.raises(StoreError):
            store.snapshot_name(1796460000.0, label=bad)


def test_keys():
    assert store.object_key("ab" + "0" * 62) == "objects/ab/ab" + "0" * 62
    assert store.snapshot_key("n") == "snapshots/n.json"


def test_hash_index_caches_and_invalidates(tmp_path, monkeypatch):
    calls = []
    real = store.file_sha256
    monkeypatch.setattr(store, "file_sha256", lambda p: (calls.append(p), real(p))[1])
    f = touch(tmp_path, "a.bin", b"hello")
    idx_path = tmp_path / "index.json"
    idx = HashIndex(idx_path)
    h = idx.sha256(tmp_path, "a.bin")
    assert h == hashlib.sha256(b"hello").hexdigest()
    assert idx.sha256(tmp_path, "a.bin") == h
    assert len(calls) == 1

    st = f.stat()
    os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    idx.sha256(tmp_path, "a.bin")
    assert len(calls) == 2

    f.write_bytes(b"hello world")
    assert idx.sha256(tmp_path, "a.bin") == hashlib.sha256(b"hello world").hexdigest()
    assert len(calls) == 3

    idx.save()
    HashIndex(idx_path).sha256(tmp_path, "a.bin")
    assert len(calls) == 3

    idx_path.write_text("{{ garbage")
    HashIndex(idx_path).sha256(tmp_path, "a.bin")
    assert len(calls) == 4
