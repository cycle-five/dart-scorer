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
        "data/dart_labels.jsonl",
    ]:
        touch(tmp_path, rel)
    got = select(tmp_path, config.STORE_INCLUDE, config.STORE_EXCLUDE)
    assert got == [
        "data/board_homography.20261204_194159.npz",
        "data/crop_roi.npz",
        "data/dart_labels.jsonl",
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

    def __init__(self, inner, after_put=None, fail_after=None, fail_list=False,
                 after_list=None, fail_get=False):
        self.inner, self.after_put = inner, after_put
        self.fail_after, self.fail_list = fail_after, fail_list
        self.after_list, self.fail_get = after_list, fail_get
        self.put_calls = []
        self.name = inner.name

    def list(self, prefix):
        if self.fail_list:
            raise BackendError(f"remote {self.name}: down")
        found = self.inner.list(prefix)
        if self.after_list:
            self.after_list()
        return found

    def put_many(self, pairs):
        pairs = list(pairs)
        self.put_calls.append(len(pairs))
        if self.fail_after is not None:
            self.inner.put_many(pairs[: self.fail_after])
            raise BackendError(f"remote {self.name}: dropped")
        self.inner.put_many(pairs)
        if self.after_put:
            self.after_put()

    def get_many(self, pairs):
        if self.fail_get:
            raise BackendError(f"remote {self.name}: down")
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


def objects_match_their_keys(backend):
    bad = []
    for key in backend.list("objects/"):
        if sha(backend.read(key)) != key.rsplit("/", 1)[-1]:
            bad.append(key)
    return bad


def test_picture_changed_before_it_is_sent_is_left_out_and_never_stored_under_the_old_hash(tmp_path):
    root, a = make_tree(tmp_path), remote(tmp_path)
    target = root / "data/frames/1.png"
    wrapped = Wrapped(a, after_list=lambda: target.write_bytes(b"rewritten, longer"))
    result = do_push(root, [wrapped])
    assert result.changed == ["data/frames/1.png"]
    assert "data/frames/1.png" not in [e.path for e in result.manifest.files]
    assert not result.ok
    assert objects_match_their_keys(a) == []
    assert store.object_key(sha(b"png-one")) not in a.list("objects/")


def test_duplicate_of_a_changed_picture_still_points_at_a_true_object(tmp_path):
    root, a = make_tree(tmp_path), remote(tmp_path)
    age(touch(root, "data/verified/1.png", b"png-one"))
    target = root / "data/frames/1.png"
    wrapped = Wrapped(a, after_list=lambda: target.write_bytes(b"rewritten, longer"))
    result = do_push(root, [wrapped])
    assert result.changed == ["data/frames/1.png"]
    assert objects_match_their_keys(a) == []
    entry = next(e for e in result.manifest.files if e.path == "data/verified/1.png")
    assert a.read(store.object_key(entry.sha256)) == b"png-one"
    again = do_push(root, [a], now=lambda: NOW + 5, settle_seconds=0.0)
    assert objects_match_their_keys(a) == []
    assert [e.path for e in again.manifest.files if e.path.endswith("1.png")] == [
        "data/frames/1.png", "data/verified/1.png"]


def test_picture_changed_after_it_is_sent_is_left_out(tmp_path):
    root, a = make_tree(tmp_path), remote(tmp_path)
    target = root / "data/frames/1.png"
    wrapped = Wrapped(a, after_put=lambda: target.write_bytes(b"rewritten, longer"))
    result = do_push(root, [wrapped])
    assert result.changed == ["data/frames/1.png"]
    assert "data/frames/1.png" not in [e.path for e in result.manifest.files]
    assert objects_match_their_keys(a) == []


def test_pictures_are_sent_in_batches_bounded_by_size(tmp_path):
    root, a = make_tree(tmp_path), remote(tmp_path)
    wrapped = Wrapped(a)
    result = do_push(root, [wrapped], batch_bytes=10)
    assert result.ok
    # the two 7-byte pictures cannot share a 10-byte batch; the text files go first, together
    assert wrapped.put_calls == [2, 1, 1]
    assert result.sent_files == {"a": 4}
    assert objects_match_their_keys(a) == []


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


# ---- pull, verify, copy ----

def tree_with_extras(tmp_path):
    root = make_tree(tmp_path)
    age(touch(root, "data/dup1.txt", b"same"))
    age(touch(root, "data/dup2.txt", b"same"))
    age(touch(root, "data/empty.txt", b""))
    return root


def tree_files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in (root / "data").rglob("*") if p.is_file()}


def pushed(tmp_path, **kw):
    root, a = tree_with_extras(tmp_path), remote(tmp_path)
    result = do_push(root, [a], **kw)
    assert result.ok
    return root, a, result


def put_manifest(backend, name, entries):
    backend.write(store.snapshot_key(name), Manifest(name, NOW, "", tuple(entries)).to_bytes())


def make_db(path, rows=(1, 2, 3)):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as c:
        c.execute("CREATE TABLE d (n INTEGER)")
        c.executemany("INSERT INTO d VALUES (?)", [(r,) for r in rows])
        c.commit()


def test_pull_into_an_empty_directory_gives_identical_files(tmp_path):
    root, a, result = pushed(tmp_path)
    dest = tmp_path / "out"
    pulled = store.pull(a, result.name, dest)
    assert pulled.ok
    assert tree_files(dest) == tree_files(root)
    assert sorted(pulled.written) == sorted(e.path for e in result.manifest.files)
    assert not list(dest.rglob("*.part"))


def test_pull_leaves_matching_files_alone(tmp_path):
    root, a, result = pushed(tmp_path)
    dest = tmp_path / "out"
    store.pull(a, result.name, dest)
    target = dest / "data/notes.txt"
    age(target)
    before = target.stat().st_mtime_ns
    again = store.pull(a, result.name, dest)
    assert "data/notes.txt" in again.same
    assert again.written == [] and again.differing == []
    assert target.stat().st_mtime_ns == before


def test_pull_does_not_touch_a_differing_file(tmp_path):
    root, a, result = pushed(tmp_path)
    dest = tmp_path / "out"
    touch(dest, "data/notes.txt", b"local edit")
    pulled = store.pull(a, result.name, dest)
    assert pulled.differing == ["data/notes.txt"]
    assert not pulled.ok
    assert (dest / "data/notes.txt").read_bytes() == b"local edit"
    assert "data/notes.txt" not in pulled.written
    assert (dest / "data/frames/1.png").read_bytes() == b"png-one"


def test_pull_force_keeps_a_copy(tmp_path):
    root, a, result = pushed(tmp_path)
    dest = tmp_path / "out"
    touch(dest, "data/notes.txt", b"local edit")
    when = datetime(2026, 12, 5, 13, 14, 15).timestamp()
    pulled = store.pull(a, result.name, dest, force=True, now=lambda: when)
    assert pulled.ok
    assert (dest / "data/notes.txt").read_bytes() == b"hello"
    kept = dest / pulled.replaced["data/notes.txt"]
    assert kept.name == "notes.txt.20261205_131415"
    assert kept.read_bytes() == b"local edit"
    assert "data/notes.txt" in pulled.written


def test_pull_never_deletes_extra_local_files(tmp_path):
    root, a, result = pushed(tmp_path)
    dest = tmp_path / "out"
    touch(dest, "data/mine.txt", b"keep me")
    touch(dest, "other/thing.bin", b"keep too")
    store.pull(a, result.name, dest, force=True)
    assert (dest / "data/mine.txt").read_bytes() == b"keep me"
    assert (dest / "other/thing.bin").read_bytes() == b"keep too"


def test_pull_only_patterns(tmp_path):
    root, a, result = pushed(tmp_path)
    dest = tmp_path / "out"
    pulled = store.pull(a, result.name, dest, only=["data/frames/*.png", "data/notes.txt"])
    assert sorted(pulled.written) == ["data/frames/1.png", "data/frames/2.png", "data/notes.txt"]
    assert not (dest / "data/dup1.txt").exists()


def test_pull_latest(tmp_path):
    root, a, first = pushed(tmp_path)
    touch(root, "data/later.txt", b"later")
    age(root / "data/later.txt")
    second = do_push(root, [a], now=lambda: NOW + 60)
    dest = tmp_path / "out"
    store.pull(a, "latest", dest)
    assert (dest / "data/later.txt").read_bytes() == b"later"
    assert store.load_manifest(a, "latest").name == second.name


def test_pull_unknown_snapshot(tmp_path):
    root, a, result = pushed(tmp_path)
    with pytest.raises(StoreError):
        store.pull(a, "20000101-000000", tmp_path / "out")
    with pytest.raises(StoreError):
        store.load_manifest(remote(tmp_path, "empty"), "latest")
    assert not (tmp_path / "out").exists()


def test_pull_refuses_a_manifest_with_an_escaping_path(tmp_path):
    a = remote(tmp_path)
    good = Entry("data/ok.txt", sha(b"ok"), 2)
    dest = tmp_path / "out"
    outside = tmp_path / "outside"
    outside.mkdir()
    dest.mkdir()
    (dest / "link").symlink_to(outside)
    for i, bad in enumerate(["../evil", "/abs/evil", "data/../../evil", "link/evil"]):
        name = f"2026120{i + 1}-000000"
        put_manifest(a, name, [good, Entry(bad, sha(b"evil"), 4)])
        with pytest.raises(StoreError):
            store.pull(a, name, dest)
    assert list(outside.iterdir()) == []
    assert not (tmp_path / "evil").exists()
    assert [p.name for p in dest.iterdir()] == ["link"]


def test_pull_checks_paths_the_only_patterns_leave_out(tmp_path):
    a = remote(tmp_path)
    put_manifest(a, "20261201-000000", [Entry("data/ok.txt", sha(b"ok"), 2), Entry("../evil", sha(b"e"), 1)])
    with pytest.raises(StoreError):
        store.pull(a, "20261201-000000", tmp_path / "out", only=["data/ok.txt"])
    assert not (tmp_path / "out").exists()


def test_pull_refuses_two_entries_for_one_path(tmp_path):
    a = remote(tmp_path)
    put_manifest(a, "20261201-000000", [Entry("data/x.txt", sha(b"1"), 1), Entry("data/x.txt", sha(b"2"), 1)])
    with pytest.raises(StoreError):
        store.pull(a, "20261201-000000", tmp_path / "out")


def record_snapshot(tmp_path):
    root, a = make_tree(tmp_path), remote(tmp_path)
    db = root / "data/dartscorer.db"
    make_db(db)
    age(db)
    result = do_push(root, [a], record_path=db, exclude=["data/dartscorer.db-*"])
    assert result.ok
    return a, result


def test_pull_skips_the_record_unless_named(tmp_path):
    a, result = record_snapshot(tmp_path)
    dest = tmp_path / "out"
    pulled = store.pull(a, result.name, dest, record_rel="data/dartscorer.db")
    assert pulled.record_skipped
    assert not (dest / "data/dartscorer.db").exists()
    assert (dest / "data/notes.txt").exists()
    globbed = store.pull(a, result.name, tmp_path / "out2", only=["data/*"], record_rel="data/dartscorer.db")
    assert globbed.record_skipped
    assert not (tmp_path / "out2/data/dartscorer.db").exists()


def test_pull_of_the_record_refuses_beside_a_wal_file(tmp_path):
    a, result = record_snapshot(tmp_path)
    dest = tmp_path / "out"
    touch(dest, "data/dartscorer.db-wal", b"live")
    with pytest.raises(StoreError):
        store.pull(a, result.name, dest, only=["data/dartscorer.db"], record_rel="data/dartscorer.db")
    shm = tmp_path / "out2"
    touch(shm, "data/dartscorer.db-shm", b"live")
    with pytest.raises(StoreError):
        store.pull(a, result.name, shm, only=["data/dartscorer.db"], record_rel="data/dartscorer.db")
    assert not (dest / "data/dartscorer.db").exists()
    assert not (dest / "data/notes.txt").exists()


def test_pull_of_the_record_when_named_restores_it(tmp_path):
    a, result = record_snapshot(tmp_path)
    dest = tmp_path / "out"
    pulled = store.pull(a, result.name, dest, only=["data/dartscorer.db"], record_rel="data/dartscorer.db")
    assert not pulled.record_skipped
    assert pulled.written == ["data/dartscorer.db"]
    with closing(sqlite3.connect(dest / "data/dartscorer.db")) as c:
        assert [r[0] for r in c.execute("SELECT n FROM d ORDER BY n")] == [1, 2, 3]


def test_pull_refuses_beside_a_wal_file_even_without_a_record_rel(tmp_path):
    a, result = record_snapshot(tmp_path)
    dest = tmp_path / "out"
    touch(dest, "data/dartscorer.db-wal", b"live")
    with pytest.raises(StoreError, match="in use"):
        store.pull(a, result.name, dest)
    assert not (dest / "data/dartscorer.db").exists()
    assert not (dest / "data/notes.txt").exists()


def test_pull_with_no_record_rel_still_treats_the_record_as_a_file(tmp_path):
    a, result = record_snapshot(tmp_path)
    dest = tmp_path / "out"
    pulled = store.pull(a, result.name, dest)
    assert not pulled.record_skipped
    assert "data/dartscorer.db" in pulled.written


def test_pull_of_the_record_allows_the_empty_wal_a_push_leaves_behind(tmp_path):
    a, result = record_snapshot(tmp_path)
    dest = tmp_path / "out"
    touch(dest, "data/dartscorer.db-wal", b"")
    touch(dest, "data/dartscorer.db-shm", b"\0" * 32768)
    touch(dest, "data/dartscorer.db", b"old")
    pulled = store.pull(a, result.name, dest, only=["data/dartscorer.db"],
                        record_rel="data/dartscorer.db", force=True)
    assert pulled.written == ["data/dartscorer.db"]


def test_pull_of_the_record_refuses_an_empty_wal_whose_shm_is_locked(tmp_path):
    import fcntl
    import subprocess
    import sys
    a, result = record_snapshot(tmp_path)
    dest = tmp_path / "out"
    touch(dest, "data/dartscorer.db-wal", b"")
    shm = touch(dest, "data/dartscorer.db-shm", b"\0" * 32768)
    holder = subprocess.Popen(
        [sys.executable, "-c",
         "import fcntl,sys,time\n"
         "f=open(sys.argv[1],'r+b'); fcntl.lockf(f, fcntl.LOCK_SH)\n"
         "print('locked', flush=True); sys.stdin.readline()", str(shm)],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    try:
        assert holder.stdout.readline().strip() == "locked"
        with pytest.raises(StoreError, match="in use"):
            store.pull(a, result.name, dest, only=["data/dartscorer.db"],
                       record_rel="data/dartscorer.db")
    finally:
        holder.stdin.write("\n")
        holder.stdin.flush()
        holder.wait(timeout=10)


def test_verify_intact_is_empty(tmp_path):
    root, a, result = pushed(tmp_path)
    assert store.verify(a) == []
    assert store.verify(a, result.name, deep=True) == []


def test_verify_reports_a_missing_object(tmp_path):
    root, a, result = pushed(tmp_path)
    victim = next(e for e in result.manifest.files if e.path == "data/notes.txt")
    (tmp_path / "remote-a" / store.object_key(victim.sha256)).unlink()
    for deep in (False, True):
        problems = store.verify(a, result.name, deep=deep)
        assert len(problems) == 1
        assert result.name in problems[0] and "data/notes.txt" in problems[0]


def test_verify_reports_a_wrong_size(tmp_path):
    root, a, result = pushed(tmp_path)
    victim = next(e for e in result.manifest.files if e.path == "data/notes.txt")
    (tmp_path / "remote-a" / store.object_key(victim.sha256)).write_bytes(b"much longer than before")
    problems = store.verify(a, result.name)
    assert len(problems) == 1 and "data/notes.txt" in problems[0]


def test_verify_deep_reports_corrupt_content_that_shallow_misses(tmp_path):
    root, a, result = pushed(tmp_path)
    victim = next(e for e in result.manifest.files if e.path == "data/notes.txt")
    (tmp_path / "remote-a" / store.object_key(victim.sha256)).write_bytes(b"x" * victim.size)
    assert store.verify(a, result.name) == []
    problems = store.verify(a, result.name, deep=True)
    assert len(problems) == 1 and "data/notes.txt" in problems[0] and result.name in problems[0]


def test_copy_snapshot_between_remotes(tmp_path):
    root, a, result = pushed(tmp_path)
    b = remote(tmp_path, "b")
    copied = store.copy_snapshot(a, b, result.name)
    assert copied == len({e.sha256 for e in result.manifest.files})
    assert store.load_manifest(b, result.name).digest() == result.manifest.digest()
    assert b.read(store.snapshot_key(result.name)) == a.read(store.snapshot_key(result.name))
    dest = tmp_path / "out"
    assert store.pull(b, result.name, dest).ok
    assert tree_files(dest) == tree_files(root)
    assert store.copy_snapshot(a, b, result.name) == 0
    other = remote(tmp_path, "c")
    put_manifest(other, result.name, [Entry("data/x.txt", sha(b"1"), 1)])
    with pytest.raises(StoreError):
        store.copy_snapshot(a, other, result.name)
    with pytest.raises(StoreError):
        store.copy_snapshot(a, b, "20000101-000000")


def corrupt(tmp_path, entry, name="a"):
    path = tmp_path / f"remote-{name}" / store.object_key(entry.sha256)
    path.write_bytes(b"x" * entry.size)


def test_copy_snapshot_refuses_a_corrupt_source_object(tmp_path):
    root, a, result = pushed(tmp_path)
    victim = next(e for e in result.manifest.files if e.path == "data/notes.txt")
    corrupt(tmp_path, victim)
    b = remote(tmp_path, "b")
    with pytest.raises(StoreError, match=victim.sha256[:12]):
        store.copy_snapshot(a, b, result.name)
    assert store.object_key(victim.sha256) not in b.list("objects/")
    assert b.list("snapshots/") == {}


def test_copy_snapshot_reports_a_failing_remote_as_a_store_error(tmp_path):
    root, a, result = pushed(tmp_path)
    with pytest.raises(StoreError):
        store.copy_snapshot(a, Wrapped(remote(tmp_path, "b"), fail_list=True), result.name)
    with pytest.raises(StoreError):
        store.copy_snapshot(Wrapped(a, fail_get=True), remote(tmp_path, "c"), result.name)


def test_pull_keeps_a_file_whose_name_ends_in_part(tmp_path):
    a = remote(tmp_path)
    src = tmp_path / "src"
    age(touch(src, "data/notes.part", b"same bytes"))
    age(touch(src, "data/notes2.txt", b"same bytes"))
    result = do_push(src, [a])
    assert result.ok
    dest = tmp_path / "out"
    store.pull(a, result.name, dest)
    assert (dest / "data/notes.part").read_bytes() == b"same bytes"
    assert (dest / "data/notes2.txt").read_bytes() == b"same bytes"


def test_pull_compares_normalised_paths(tmp_path):
    a = remote(tmp_path)
    put_manifest(a, "20261201-000000", [Entry("data/x.txt", sha(b"1"), 1), Entry("./data//x.txt", sha(b"2"), 1)])
    with pytest.raises(StoreError):
        store.pull(a, "20261201-000000", tmp_path / "out")


def test_pull_refuses_a_path_that_is_a_parent_of_another(tmp_path):
    a = remote(tmp_path)
    put_manifest(a, "20261201-000000", [Entry("data/a", sha(b"1"), 1), Entry("data/a/b", sha(b"2"), 1)])
    with pytest.raises(StoreError):
        store.pull(a, "20261201-000000", tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_pull_refuses_a_corrupt_object_and_writes_nothing(tmp_path):
    root, a, result = pushed(tmp_path)
    victim = next(e for e in result.manifest.files if e.path == "data/notes.txt")
    corrupt(tmp_path, victim)
    dest = tmp_path / "out"
    with pytest.raises(StoreError):
        store.pull(a, result.name, dest)
    assert not dest.exists() or not [p for p in dest.rglob("*") if p.is_file()]


# ---- final review fixes ----

def test_pull_does_not_use_or_remove_a_local_file_named_like_a_temporary(tmp_path):
    a = remote(tmp_path)
    src = tmp_path / "src"
    age(touch(src, "data/a.txt", b"payload"))
    result = do_push(src, [a])
    dest = tmp_path / "out"
    touch(dest, "data/a.txt.part", b"mine")
    touch(dest, "data/.a.txt.store-part", b"mine too")
    pulled = store.pull(a, result.name, dest)
    assert pulled.written == ["data/a.txt"]
    assert (dest / "data/a.txt.part").read_bytes() == b"mine"
    assert (dest / "data/.a.txt.store-part").read_bytes() == b"mine too"
    assert sorted(p.name for p in (dest / "data").iterdir()) == [".a.txt.store-part", "a.txt", "a.txt.part"]


def test_pull_does_not_write_through_a_symlink_at_the_old_temporary_name(tmp_path):
    a = remote(tmp_path)
    src = tmp_path / "src"
    age(touch(src, "data/a.txt", b"payload"))
    result = do_push(src, [a])
    dest = tmp_path / "out"
    victim = tmp_path / "outside.txt"
    victim.write_bytes(b"precious")
    (dest / "data").mkdir(parents=True)
    os.symlink(victim, dest / "data/a.txt.part")
    store.pull(a, result.name, dest)
    assert victim.read_bytes() == b"precious"
    assert os.path.islink(dest / "data/a.txt.part")


def test_pull_failure_leaves_a_local_part_file_alone(tmp_path):
    root, a, result = pushed(tmp_path)
    victim = next(e for e in result.manifest.files if e.path == "data/notes.txt")
    corrupt(tmp_path, victim)
    dest = tmp_path / "out"
    touch(dest, "data/notes.txt.part", b"mine")
    with pytest.raises(StoreError):
        store.pull(a, result.name, dest)
    assert (dest / "data/notes.txt.part").read_bytes() == b"mine"
    assert sorted(p.name for p in (dest / "data").iterdir() if p.name.startswith(".")) == []


def test_pull_keeps_the_usual_file_mode(tmp_path):
    a = remote(tmp_path)
    src = tmp_path / "src"
    age(touch(src, "data/a.txt", b"payload"))
    result = do_push(src, [a])
    store.pull(a, result.name, tmp_path / "out")
    mode = ((tmp_path / "out/data/a.txt").stat().st_mode) & 0o777
    umask = os.umask(0)
    os.umask(umask)
    assert mode == 0o666 & ~umask


def test_record_reached_through_a_symlinked_data_directory_is_stored(tmp_path):
    root, a = tmp_path / "proj", remote(tmp_path)
    root.mkdir()
    big = tmp_path / "bigdisk" / "data"
    make_db(big / "dartscorer.db")
    os.symlink(big, root / "data")
    result = do_push(root, [a], record_path=root / "data/dartscorer.db")
    assert result.record_error is None
    assert [e.path for e in result.manifest.files] == ["data/dartscorer.db"]


def test_record_outside_the_root_is_stored_under_the_fixed_path(tmp_path):
    root, a = make_tree(tmp_path), remote(tmp_path)
    db = tmp_path / "elsewhere" / "whatever.db"
    make_db(db)
    result = do_push(root, [a], record_path=db)
    assert result.record_error is None
    assert "data/dartscorer.db" in [e.path for e in result.manifest.files]
    assert "data/notes.txt" in [e.path for e in result.manifest.files]


def test_record_that_cannot_be_copied_for_any_reason_never_raises(tmp_path, monkeypatch):
    root, a = make_tree(tmp_path), remote(tmp_path)
    db = root / "data/dartscorer.db"
    make_db(db)

    def boom(*args, **kwargs):
        raise ValueError("odd")

    monkeypatch.setattr(store, "backup_record", boom)
    result = do_push(root, [a], record_path=db)
    assert result.record_error and "odd" in result.record_error
    assert "data/notes.txt" in [e.path for e in result.manifest.files]


def test_unreadable_files_are_listed_and_fail_the_push(tmp_path, monkeypatch):
    root, a = make_tree(tmp_path), remote(tmp_path)
    secret_pic = root / "data/frames/1.png"
    secret_txt = root / "data/notes.txt"
    secret_pic.chmod(0)
    secret_txt.chmod(0)
    try:
        result = do_push(root, [a])
    finally:
        secret_pic.chmod(0o644)
        secret_txt.chmod(0o644)
    assert sorted(result.unreadable) == ["data/frames/1.png", "data/notes.txt"]
    assert not result.ok
    paths = [e.path for e in result.manifest.files]
    assert "data/frames/1.png" not in paths and "data/notes.txt" not in paths
    assert "data/frames/2.png" in paths


def test_vanished_files_are_listed_and_fail_the_push(tmp_path, monkeypatch):
    root, a = make_tree(tmp_path), remote(tmp_path)
    real = store.select
    monkeypatch.setattr(store, "select", lambda *args, **kw: real(*args, **kw) + ["data/gone.txt", "data/gone.png"])
    result = do_push(root, [a])
    assert sorted(result.unreadable) == ["data/gone.png", "data/gone.txt"]
    assert not result.ok


def test_unreadable_directory_is_listed(tmp_path):
    root, a = make_tree(tmp_path), remote(tmp_path)
    locked = root / "data/locked"
    age(touch(root, "data/locked/x.txt", b"x"))
    locked.chmod(0)
    try:
        result = do_push(root, [a])
    finally:
        locked.chmod(0o755)
    assert any("locked" in p for p in result.unreadable)
    assert not result.ok


def test_manifest_name_must_be_a_snapshot_name():
    good = Manifest("20261201-000000-x_y", NOW, "", ()).to_bytes()
    assert Manifest.from_bytes(good).name == "20261201-000000-x_y"
    for bad in ("../x", "x", "20261201-000000/..", ""):
        with pytest.raises(StoreError):
            Manifest.from_bytes(Manifest(bad, NOW, "", ()).to_bytes())


def test_copy_refuses_a_manifest_filed_under_another_name(tmp_path):
    root, a, result = pushed(tmp_path)
    data = a.read(store.snapshot_key(result.name))
    a.write(store.snapshot_key("20990101-000000"), data)
    with pytest.raises(StoreError, match="20990101-000000"):
        store.copy_snapshot(a, remote(tmp_path, "b"), "20990101-000000")
    with pytest.raises(StoreError):
        store.load_manifest(a, "20990101-000000")


def test_list_snapshots_reports_what_it_skips(tmp_path):
    root, a, result = pushed(tmp_path)
    a.write(store.snapshot_key("20990101-000000"), b"not json")
    skipped = []
    found = store.list_snapshots(a, skipped=skipped)
    assert [m.name for m in found] == [result.name]
    assert skipped == ["20990101-000000"]


def test_pull_latest_names_the_snapshot_and_the_manifests_it_skipped(tmp_path):
    root, a, result = pushed(tmp_path)
    a.write(store.snapshot_key("20990101-000000"), b"not json")
    pulled = store.pull(a, "latest", tmp_path / "out")
    assert pulled.snapshot == result.name
    assert pulled.skipped_snapshots == ["20990101-000000"]


def test_a_half_written_round_picture_is_not_stored(tmp_path):
    touch(tmp_path, "data/frames/1/round_3.jpg")
    touch(tmp_path, "data/frames/1/round_3.jpg.tmp")
    assert select(tmp_path, ["data/frames"], config.STORE_EXCLUDE) == ["data/frames/1/round_3.jpg"]
