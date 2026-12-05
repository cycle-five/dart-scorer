import shutil
from pathlib import Path

import pytest

from dartscorer import storebackends
from dartscorer.storebackends import BackendError, FolderBackend, load_remotes


def _file(tmp_path: Path, name: str, data: bytes) -> Path:
    p = tmp_path / "src" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    return p


@pytest.fixture
def backend(tmp_path):
    return FolderBackend("r", tmp_path / "remote")


def test_folder_put_list_get_round_trip(tmp_path, backend):
    a = _file(tmp_path, "a", b"alpha")
    b = _file(tmp_path, "b", b"bravo!!")
    backend.put_many([(a, "objects/ab/aaa"), (b, "objects/cd/bbb")])
    assert backend.list("objects/") == {"objects/ab/aaa": 5, "objects/cd/bbb": 7}
    out1 = tmp_path / "out" / "x" / "y" / "a"
    out2 = tmp_path / "out" / "z" / "b"
    backend.get_many([("objects/ab/aaa", out1), ("objects/cd/bbb", out2)])
    assert out1.read_bytes() == b"alpha"
    assert out2.read_bytes() == b"bravo!!"


def test_folder_put_leaves_an_existing_key_alone(tmp_path, backend):
    backend.put_many([(_file(tmp_path, "a", b"first"), "objects/ab/k")])
    backend.put_many([(_file(tmp_path, "b", b"second"), "objects/ab/k")])
    assert backend.read("objects/ab/k") == b"first"


def test_folder_put_leaves_no_partial_file(tmp_path, backend, monkeypatch):
    src = _file(tmp_path, "a", b"abcdefgh")

    def broken(s, d, *args, **kwargs):
        Path(d).write_bytes(Path(s).read_bytes()[:4])
        raise OSError("disk full")

    monkeypatch.setattr(shutil, "copyfile", broken)
    with pytest.raises(BackendError):
        backend.put_many([(src, "objects/ab/k")])
    assert backend.list("") == {}


def test_folder_write_refuses_an_existing_key(backend):
    backend.write("snapshots/s.json", b"one")
    with pytest.raises(FileExistsError):
        backend.write("snapshots/s.json", b"two")
    assert backend.read("snapshots/s.json") == b"one"


def test_folder_write_overwrites_when_told(backend):
    backend.write("probe/check", b"one")
    backend.write("probe/check", b"two", overwrite=True)
    assert backend.read("probe/check") == b"two"


def test_folder_read_missing_key(backend):
    with pytest.raises(KeyError):
        backend.read("objects/ab/none")


def test_folder_get_missing_key(tmp_path, backend):
    with pytest.raises(BackendError, match="objects/ab/none"):
        backend.get_many([("objects/ab/none", tmp_path / "out")])


def test_folder_list_of_missing_prefix_is_empty(backend):
    assert backend.list("objects/") == {}


def test_folder_rejects_bad_keys(tmp_path, backend):
    for key in ("/etc/passwd", "objects/../x"):
        with pytest.raises(BackendError):
            backend.write(key, b"x")


def test_folder_os_error_names_the_remote(tmp_path):
    f = tmp_path / "plain"
    f.write_text("x")
    b = FolderBackend("broken", f)
    with pytest.raises(BackendError, match="broken"):
        b.write("probe/check", b"x")


def _toml(tmp_path, text):
    p = tmp_path / "store.toml"
    p.write_text(text)
    return p


def test_load_remotes_reads_kinds_and_defaults(tmp_path):
    p = _toml(tmp_path, f'default = ["a"]\n[remote.a]\nkind = "folder"\npath = "{tmp_path}/x"\n')
    remotes, default = load_remotes(p)
    assert isinstance(remotes["a"], FolderBackend)
    assert remotes["a"].name == "a"
    assert default == ["a"]


def test_load_remotes_missing_file(tmp_path):
    p = tmp_path / "store.toml"
    with pytest.raises(BackendError) as e:
        load_remotes(p)
    assert str(p) in str(e.value)
    assert "store.example.toml" in str(e.value)


@pytest.mark.parametrize(
    "body, message",
    [
        ('[remote.a]\nkind = "ftp"\n', "unknown kind"),
        ('default = ["b"]\n[remote.a]\nkind = "folder"\npath = "/x"\n', "not a remote"),
        ('[remote."bad name"]\nkind = "folder"\npath = "/x"\n', "must match"),
        ('[remote.a]\nkind = "ssh"\nhost = "-oProxyCommand=x"\npath = "/x"\n', "not a plain host"),
        ('[remote.a]\nkind = "ssh"\nhost = "a b"\npath = "/x"\n', "not a plain host"),
        ('[remote.a]\nkind = "ssh"\nhost = "h"\npath = "rel/x"\n', "path must be absolute"),
        ('[remote.a]\nkind = "ssh"\npath = "/x"\n', "host is missing"),
        ('[remote.a]\nkind = "folder"\n', "path is missing"),
        ('[remote.a]\nkind = "s3"\nprefix = "p"\n', "bucket is missing"),
    ],
)
def test_load_remotes_rejects(tmp_path, body, message):
    with pytest.raises(BackendError, match=message) as e:
        load_remotes(_toml(tmp_path, body))
    assert "not built yet" not in str(e.value)


def test_folder_write_never_replaces_a_key_that_appears_after_the_check(backend, monkeypatch):
    backend.write("snapshots/s.json", b"one")
    monkeypatch.setattr(Path, "exists", lambda self: False)
    with pytest.raises(FileExistsError):
        backend.write("snapshots/s.json", b"two")
    monkeypatch.undo()
    assert backend.read("snapshots/s.json") == b"one"
    assert list(backend.path.rglob("*.tmp-*")) == []
