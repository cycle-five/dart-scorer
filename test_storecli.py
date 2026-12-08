import os
import sqlite3
from contextlib import closing

import pytest

from dartscorer import store
from dartscorer.storecli import fmt_size, main

OLD = 1_600_000_000


def write(root, rel, data):
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    os.utime(p, (OLD, OLD))
    return p


def make_tree(root):
    write(root, "data/detections.csv", b"a,b\n1,2\n")
    write(root, "data/frames/one.png", b"pic one")
    write(root, "data/frames/two.png", b"pic two")
    with closing(sqlite3.connect(root / "data" / "dartscorer.db")) as db:
        db.execute("create table t (x)")
        db.execute("insert into t values (1)")
        db.commit()


def tree_files(root):
    return {p.relative_to(root).as_posix(): p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}


class Env:
    def __init__(self, tmp_path):
        self.root = tmp_path / "project"
        self.root.mkdir()
        make_tree(self.root)
        self.a = tmp_path / "remote_a"
        self.b = tmp_path / "remote_b"
        self.remotes = tmp_path / "store.toml"
        self.remotes.write_text(
            'default = ["a"]\n'
            f'[remote.a]\nkind = "folder"\npath = "{self.a}"\n'
            f'[remote.b]\nkind = "folder"\npath = "{self.b}"\n'
        )
        self.index = tmp_path / "index.json"
        self.lines = []

    def run(self, *argv):
        self.lines = []
        return main(list(argv), root=self.root, remotes_path=self.remotes,
                    index_path=self.index, out=self.lines.append)

    @property
    def text(self):
        return "\n".join(self.lines)


@pytest.fixture
def env(tmp_path):
    return Env(tmp_path)


def test_push_then_list_then_pull_into_another_directory(env, tmp_path):
    assert env.run("push", "--label", "first", "--note", "hello") == 0
    assert "a: sent 4 files" in env.text
    assert "-first (4 files" in env.text
    assert env.run("list") == 0
    assert "4 files" in env.text and "hello" in env.text
    dest = tmp_path / "restored"
    assert env.run("pull", "latest", "--into", str(dest)) == 0
    got, want = tree_files(dest), tree_files(env.root)
    assert got.pop("data/dartscorer.db") and want.pop("data/dartscorer.db")
    assert got == want
    with closing(sqlite3.connect(dest / "data" / "dartscorer.db")) as db:
        assert db.execute("select x from t").fetchall() == [(1,)]


def test_push_to_default_and_to_named_remotes(env):
    assert env.run("push") == 0
    assert (env.a / "snapshots").is_dir() and not env.b.exists()
    assert env.run("push", "--to", "a", "b", "--label", "x") == 0
    assert (env.b / "snapshots").is_dir()
    assert "b: sent 4 files" in env.text


def test_status_before_and_after(env):
    assert env.run("status") == 0
    assert "3 files," in env.text and "to send to a" in env.text
    assert "data/frames/one.png" in env.text
    env.run("push")
    assert env.run("status") == 0
    assert env.lines[0].startswith("0 files, 0 B to send to a")


def test_pull_differing_file_exits_1_and_force_exits_0(env, tmp_path):
    env.run("push")
    dest = tmp_path / "other"
    write(dest, "data/frames/one.png", b"different")
    assert env.run("pull", "latest", "--into", str(dest)) == 1
    assert "data/frames/one.png" in env.text
    assert "differs, left alone (use --force to replace it; the old file is kept)" in env.text
    assert (dest / "data/frames/one.png").read_bytes() == b"different"
    assert env.run("pull", "latest", "--into", str(dest), "--force") == 0
    assert (dest / "data/frames/one.png").read_bytes() == b"pic one"


def test_pull_into_the_project_skips_the_record_and_says_how(env):
    env.run("push")
    (env.root / "data" / "dartscorer.db").unlink()
    assert env.run("pull", "latest") == 0
    assert "The dart record was not restored. Ask for it by name: --only data/dartscorer.db" in env.text
    assert not (env.root / "data" / "dartscorer.db").exists()


def test_pull_into_elsewhere_restores_it(env, tmp_path):
    env.run("push")
    dest = tmp_path / "elsewhere"
    assert env.run("pull", "latest", "--into", str(dest)) == 0
    assert "not restored" not in env.text
    with closing(sqlite3.connect(dest / "data" / "dartscorer.db")) as db:
        assert db.execute("select x from t").fetchall() == [(1,)]


def test_verify_exit_codes(env):
    env.run("push")
    assert env.run("verify") == 0
    assert "a: 1 snapshots intact" in env.text
    victim = next(p for p in (env.a / "objects").rglob("*") if p.is_file())
    victim.unlink()
    assert env.run("verify") == 1
    assert "missing" in env.text


def test_copy_between_remotes(env):
    env.run("push")
    name = next((env.a / "snapshots").iterdir()).stem
    assert env.run("copy", name, "--from", "a", "--to", "b") == 0
    assert env.run("verify", "--on", "b", name) == 0
    assert env.run("list", "--on", "b") == 0
    assert name in env.text


def test_check_reports_a_remote_that_cannot_be_written(env, tmp_path):
    bad = tmp_path / "afile"
    bad.write_text("not a directory")
    env.remotes.write_text(
        f'[remote.good]\nkind = "folder"\npath = "{env.a}"\n'
        f'[remote.bad]\nkind = "folder"\npath = "{bad}"\n'
    )
    assert env.run("check", "good") == 0
    assert "good: ok" in env.text
    assert env.run("check", "bad") == 1
    assert env.text.startswith("bad:")


def test_unknown_remote_is_exit_2_and_lists_the_real_ones(env):
    assert env.run("push", "--to", "nope") == 2
    assert "nope" in env.text and "a" in env.text and "b" in env.text
    assert env.run("list", "--on", "nope") == 2


def test_no_default_is_exit_2(env):
    env.remotes.write_text(f'[remote.a]\nkind = "folder"\npath = "{env.a}"\n')
    assert env.run("list") == 2
    assert "a" in env.text


def test_missing_remotes_file_is_one_line_exit_1(env):
    env.remotes.unlink()
    assert env.run("list") == 1
    assert len(env.lines) == 1 and "no remotes file" in env.lines[0]


def test_errors_print_one_line_not_a_traceback(env):
    env.run("push")
    assert env.run("pull", "no-such-snapshot") == 1
    assert len(env.lines) == 1 and "no-such-snapshot" in env.lines[0]
    assert "Traceback" not in env.text
    assert env.run("push", "--label", "bad label!") == 1
    assert len(env.lines) == 1


def test_size_formatting():
    assert fmt_size(512) == "512 B"
    assert fmt_size(2048) == "2.0 kB"
    assert fmt_size(7_300_000_000) == "7.3 GB"
    assert fmt_size(5_000_000) == "5.0 MB"


def test_check_remote_returns_problems(tmp_path):
    from dartscorer.storebackends import FolderBackend
    assert store.check_remote(FolderBackend("ok", tmp_path / "r")) == []
    f = tmp_path / "f"
    f.write_text("x")
    assert store.check_remote(FolderBackend("bad", f))


# ---- final review fixes ----

def test_pull_into_the_project_directory_by_path_gets_the_record_rules(env):
    env.run("push")
    db = env.root / "data" / "dartscorer.db"
    wal = env.root / "data" / "dartscorer.db-wal"
    wal.write_bytes(b"live")
    before = db.read_bytes()
    assert env.run("pull", "latest", "--into", str(env.root), "--force") == 0
    assert "The dart record was not restored" in env.text
    assert db.read_bytes() == before
    assert env.run("pull", "latest", "--into", str(env.root / "data" / ".."), "--force",
                   "--only", "data/dartscorer.db") == 1
    assert "in use" in env.text
    assert db.read_bytes() == before and wal.read_bytes() == b"live"


def test_pull_says_which_snapshot_it_restored(env, tmp_path):
    env.run("push", "--label", "one")
    (env.a / "snapshots" / "29990101-000000.json").write_bytes(b"garbage")
    assert env.run("pull", "latest", "--into", str(tmp_path / "out")) == 0
    assert "-one from a" in env.lines[0]
    assert "29990101-000000" in env.text and "unreadable" in env.text


def test_list_says_which_manifests_it_skipped(env):
    env.run("push")
    (env.a / "snapshots" / "29990101-000000.json").write_bytes(b"garbage")
    assert env.run("list") == 0
    assert "29990101-000000" in env.text and "unreadable" in env.text


def test_push_reports_unreadable_files_and_exits_1(env):
    secret = env.root / "data" / "frames" / "one.png"
    secret.chmod(0)
    try:
        assert env.run("push") == 1
    finally:
        secret.chmod(0o644)
    assert "unreadable, left out of the snapshot: data/frames/one.png" in env.text


def test_push_to_the_same_remote_twice_writes_one_snapshot(env):
    assert env.run("push", "--to", "a", "a") == 0
    assert len(list((env.a / "snapshots").iterdir())) == 1


def test_verify_on_an_empty_remote_says_so(env):
    assert env.run("verify") == 0
    assert env.text == "No snapshots on a."


def test_check_validates_every_name_before_trying_any(env):
    assert env.run("check", "a", "nope") == 2
    assert env.lines == ["no remote named 'nope'; remotes that exist: a, b"]


def test_a_disk_error_prints_one_line_and_exits_1(env, monkeypatch):
    def boom(self):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(store.HashIndex, "save", boom)
    assert env.run("push") == 1
    assert "No space left on device" in env.text
    assert "Traceback" not in env.text
