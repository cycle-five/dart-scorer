import hashlib
import os
from contextlib import closing
import sqlite3
from datetime import datetime, timezone

import pytest

from dartscorer import config, store
from dartscorer.storebackends import BackendError, FolderBackend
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
    everything = select(tmp_path, ["data"], config.STORE_EXCLUDE)
    for rel in ["data/v3/train/x.png", "data/v3/labels.cache", "data/tip/t.txt",
                "data/demo/demo.db", "data/dartscorer.db", "data/dartscorer.db-wal"]:
        assert rel not in everything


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


# --- push, status, list ---------------------------------------------------

INCLUDE = ["data"]
EXCLUDE = ["data/dartscorer.db*"]
OLD = 1_000_000_000.0
NOW = 1_800_000_000.0


def age(path, when=OLD):
    os.utime(path, (when, when))


def make_tree(tmp_path):
    root = tmp_path / "proj"
    for rel, data in [
        ("data/frames/1.png", b"png-one"),
        ("data/frames/2.png", b"png-two"),
        ("data/play_labels.jsonl", b'{"a":1}\n'),
        ("data/notes.txt", b"hello"),
    ]:
        age(touch(root, rel, data))
    return root


def remote(tmp_path, name="a"):
    return FolderBackend(name, tmp_path / f"remote-{name}")


def do_push(root, backends, **kw):
    kw.setdefault("include", INCLUDE)
    kw.setdefault("exclude", EXCLUDE)
    kw.setdefault("now", lambda: NOW)
    return store.push(root, backends, **kw)


class Wrapped:
    """Delegates to a backend; `after_put` runs once put_many has finished."""

    def __init__(self, inner, after_put=None, fail_after=None, fail_list=False):
        self.inner, self.after_put = inner, after_put
        self.fail_after, self.fail_list = fail_after, fail_list
        self.name = inner.name

    def list(self, prefix):
        if self.fail_list:
            raise BackendError(f"remote {self.name}: down")
        return self.inner.list(prefix)

    def put_many(self, pairs):
        pairs = list(pairs)
        if self.fail_after is not None:
            self.inner.put_many(pairs[: self.fail_after])
            raise BackendError(f"remote {self.name}: dropped")
        self.inner.put_many(pairs)
        if self.after_put:
            self.after_put()

    def get_many(self, pairs):
        self.inner.get_many(pairs)

    def read(self, key):
        return self.inner.read(key)

    def write(self, key, data, overwrite=False):
        self.inner.write(key, data, overwrite)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def test_push_stores_objects_and_a_manifest(tmp_path):
    root, a = make_tree(tmp_path), remote(tmp_path)
    result = do_push(root, [a])
    assert result.ok
    manifest = Manifest.from_bytes(a.read(store.snapshot_key(result.name)))
    assert manifest.files == tuple(
        Entry(rel, sha((root / rel).read_bytes()), (root / rel).stat().st_size)
        for rel in sorted(["data/frames/1.png", "data/frames/2.png", "data/notes.txt", "data/play_labels.jsonl"])
    )
    for e in manifest.files:
        assert a.read(store.object_key(e.sha256)) == (root / e.path).read_bytes()
    assert result.sent_files == {"a": 4}


def test_second_push_sends_nothing(tmp_path):
    root, a = make_tree(tmp_path), remote(tmp_path)
    do_push(root, [a])
    second = do_push(root, [a], now=lambda: NOW + 5)
    assert second.sent_files == {"a": 0}
    assert second.sent_bytes == {"a": 0}
    assert len(store.list_snapshots(a)) == 2


def test_identical_content_is_sent_once_and_zero_byte_files_work(tmp_path):
    root, a = tmp_path / "proj", remote(tmp_path)
    for rel, data in [("data/x.txt", b"same"), ("data/y.txt", b"same"), ("data/empty.txt", b"")]:
        age(touch(root, rel, data))
    result = do_push(root, [a])
    assert result.ok
    assert len(result.manifest.files) == 3
    assert len([k for k in a.list("objects/")]) == 2
    assert a.read(store.object_key(sha(b""))) == b""


def test_unsettled_picture_waits(tmp_path):
    root, a = make_tree(tmp_path), remote(tmp_path)
    age(touch(root, "data/frames/new.png", b"fresh"), NOW - 2)
    age(touch(root, "data/new.jsonl", b"fresh"), NOW - 2)
    result = do_push(root, [a])
    paths = [e.path for e in result.manifest.files]
    assert result.unsettled == ["data/frames/new.png"]
    assert "data/frames/new.png" not in paths
    assert "data/new.jsonl" in paths
    assert result.ok


def test_picture_changed_during_push_is_left_out(tmp_path):
    root, a = make_tree(tmp_path), remote(tmp_path)
    target = root / "data/frames/1.png"
    wrapped = Wrapped(a, after_put=lambda: target.write_bytes(b"rewritten, longer"))
    result = do_push(root, [wrapped])
    assert result.changed == ["data/frames/1.png"]
    assert "data/frames/1.png" not in [e.path for e in result.manifest.files]
    assert not result.ok


def test_label_file_appended_during_push_is_stored_as_copied(tmp_path):
    root, a = make_tree(tmp_path), remote(tmp_path)
    labels = root / "data/play_labels.jsonl"
    before = labels.read_bytes()

    def append():
        with open(labels, "ab") as fh:
            fh.write(b'{"b":2}\n')

    result = do_push(root, [Wrapped(a, after_put=append)])
    entry = next(e for e in result.manifest.files if e.path == "data/play_labels.jsonl")
    assert a.read(store.object_key(entry.sha256)) == before
    assert entry.sha256 == sha(before)
    assert result.ok


def test_record_is_stored_as_a_consistent_copy(tmp_path):
    root, a = make_tree(tmp_path), remote(tmp_path)
    db = root / "data/dartscorer.db"
    conn = sqlite3.connect(db)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE d (n INTEGER)")
    conn.executemany("INSERT INTO d VALUES (?)", [(1,), (2,), (3,)])
    conn.commit()
    conn.execute("INSERT INTO d VALUES (99)")   # uncommitted, connection stays open
    age(db)
    before = (db.read_bytes(), db.stat().st_mtime_ns)
    try:
        result = do_push(root, [a], record_path=db)
        unchanged = (db.read_bytes(), db.stat().st_mtime_ns) == before   # before the writer closes
    finally:
        conn.rollback()
        conn.close()
    assert unchanged
    assert result.ok
    entry = next(e for e in result.manifest.files if e.path == "data/dartscorer.db")
    copy = tmp_path / "fetched.db"
    copy.write_bytes(a.read(store.object_key(entry.sha256)))
    with closing(sqlite3.connect(copy)) as c:
        assert [r[0] for r in c.execute("SELECT n FROM d ORDER BY n")] == [1, 2, 3]
    assert not [p for p in result.manifest.files if p.path.endswith("-wal")]


def test_unreadable_record_is_reported_and_the_rest_is_pushed(tmp_path):
    root, a = make_tree(tmp_path), remote(tmp_path)
    db = touch(root, "data/dartscorer.db", b"this is not a database" * 50)
    result = do_push(root, [a], record_path=db)
    assert result.record_error
    assert not result.ok
    paths = [e.path for e in result.manifest.files]
    assert "data/dartscorer.db" not in paths
    assert "data/notes.txt" in paths


def test_one_remote_failing_does_not_stop_the_other(tmp_path):
    root = make_tree(tmp_path)
    good, bad = remote(tmp_path, "good"), Wrapped(remote(tmp_path, "bad"), fail_list=True)
    result = do_push(root, [bad, good])
    assert set(result.errors) == {"bad"}
    assert not result.ok
    assert store.list_snapshots(good)[0].name == result.name
    assert store.list_snapshots(bad.inner) == []


def test_interrupted_push_lists_no_snapshot_and_the_next_one_completes(tmp_path):
    root, a = make_tree(tmp_path), remote(tmp_path)
    result = do_push(root, [Wrapped(a, fail_after=2)])
    assert "a" in result.errors
    assert store.list_snapshots(a) == []
    assert len(a.list("objects/")) == 2
    retry = do_push(root, [a], now=lambda: NOW + 5)
    assert retry.ok
    assert retry.sent_files == {"a": 2}
    assert len(store.list_snapshots(a)) == 1


def test_same_name_twice_is_refused(tmp_path):
    root, a = make_tree(tmp_path), remote(tmp_path)
    first = do_push(root, [a])
    key = store.snapshot_key(first.name)
    original = a.read(key)
    touch(root, "data/extra.txt", b"more")
    second = do_push(root, [a])
    assert "a" in second.errors
    assert a.read(key) == original


def test_status_reports_what_a_push_would_send_and_writes_nothing(tmp_path):
    root, a = make_tree(tmp_path), remote(tmp_path)
    kw = dict(include=INCLUDE, exclude=EXCLUDE, now=lambda: NOW)
    assert [e.path for e in store.status(root, a, **kw)] == [
        "data/frames/1.png", "data/frames/2.png", "data/notes.txt", "data/play_labels.jsonl",
    ]
    assert not (tmp_path / "remote-a").exists() or not any((tmp_path / "remote-a").rglob("*"))
    do_push(root, [a])
    assert store.status(root, a, **kw) == []


def test_list_snapshots_newest_first_and_skips_garbage(tmp_path):
    root, a = make_tree(tmp_path), remote(tmp_path)
    do_push(root, [a], now=lambda: NOW)
    do_push(root, [a], now=lambda: NOW + 60, label="later")
    a.write("snapshots/garbage.json", b"not json")
    a.write("snapshots/notes.txt", b"ignore me")
    names = [m.name for m in store.list_snapshots(a)]
    assert names == [store.snapshot_name(NOW + 60, "later"), store.snapshot_name(NOW)]
