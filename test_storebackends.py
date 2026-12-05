import shlex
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


# --- SSH backend ---------------------------------------------------------

from types import SimpleNamespace  # noqa: E402

from dartscorer.storebackends import SSHBackend  # noqa: E402

needs_rsync = pytest.mark.skipif(shutil.which("rsync") is None, reason="rsync not installed")


class Recorder:
    def __init__(self, returncode=0, stdout=b"", stderr=b"", raises=None):
        self.calls = []
        self.kwargs = []
        self.result = SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)
        self.raises = raises

    def __call__(self, argv, **kwargs):
        self.calls.append(argv)
        self.kwargs.append(kwargs)
        if self.raises:
            raise self.raises
        return self.result


def test_ssh_commands_never_use_a_shell_string(tmp_path):
    rec = Recorder()
    b = SSHBackend("s", "box", "/srv/store", run=rec)
    b.list("objects/")
    b.put_many([(_file(tmp_path, "a", b"x"), "objects/ab/k")])
    with pytest.raises(BackendError):  # the fake delivers nothing
        b.get_many([("objects/ab/k", tmp_path / "o")])
    b.read("snapshots/x.json")
    assert len(rec.calls) >= 4
    for argv, kw in zip(rec.calls, rec.kwargs):
        assert isinstance(argv, list) and all(isinstance(a, str) for a in argv)
        assert "shell" not in kw
    assert rec.calls[0][:5] == ["ssh", "-o", "BatchMode=yes", "box", "--"]


def test_ssh_rsync_uses_from0_ignore_existing_and_double_dash(tmp_path):
    rec = Recorder()
    b = SSHBackend("s", "box", "/srv/store", run=rec)
    b.put_many([(_file(tmp_path, "a", b"x"), "objects/ab/k")])
    argv = rec.calls[0]
    assert argv[0] == "rsync"
    assert "--from0" in argv and "--ignore-existing" in argv and "--copy-links" in argv
    assert any(a.startswith("--files-from=") for a in argv)
    i = argv.index("--")
    assert argv[i + 2] == "box:/srv/store/"
    assert argv[i + 1].endswith("/")


def test_ssh_nonzero_exit_is_a_backend_error_with_stderr():
    rec = Recorder(returncode=255, stderr=b"warning\nssh: connect to host box: refused\n")
    b = SSHBackend("s", "box", "/srv/store", run=rec)
    with pytest.raises(BackendError, match=r"s.*refused"):
        b.list("objects/")


@pytest.mark.parametrize("call", ["list", "read"])
def test_ssh_missing_program_is_reported(call):
    rec = Recorder(raises=FileNotFoundError("ssh"))
    b = SSHBackend("s", "box", "/srv/store", run=rec)
    with pytest.raises(BackendError, match="ssh is not installed"):
        getattr(b, call)("objects/ab/k" if call == "read" else "objects/")


def test_ssh_missing_rsync_is_reported(tmp_path):
    b = SSHBackend("s", "box", "/srv/store", run=Recorder(raises=FileNotFoundError("rsync")))
    with pytest.raises(BackendError, match="rsync is not installed"):
        b.put_many([(_file(tmp_path, "a", b"x"), "objects/ab/k")])


@pytest.mark.parametrize("host", ["", "-oProxyCommand=x", "a b", "a\tb"])
def test_ssh_backend_rejects_a_bad_host_when_built_directly(host):
    with pytest.raises(BackendError, match="not a plain host name"):
        SSHBackend("s", host, "/srv/store")


def test_ssh_quotes_an_awkward_path_for_the_remote_shell(tmp_path):
    path = "/srv/a b; $(x)"
    rec = Recorder()
    b = SSHBackend("s", "box", path, run=rec)
    b.read("snapshots/x.json")
    b.put_many([(_file(tmp_path, "a", b"x"), "objects/ab/k")])
    ssh_argv, rsync_argv = rec.calls
    assert ssh_argv[ssh_argv.index("--") + 1 :] == [
        "sh", "-c", shlex.quote('[ -f "$1" ] || exit 44; cat "$1"'), "sh",
        shlex.quote(f"{path}/snapshots/x.json"),
    ]
    assert f"box:{path}/" in rsync_argv
    assert "'" not in rsync_argv[rsync_argv.index("--") + 2]


def test_ssh_and_rsync_never_wait_at_a_prompt(tmp_path):
    rec = Recorder()
    b = SSHBackend("s", "box", "/srv/store", run=rec)
    b.list("objects/")
    b.put_many([(_file(tmp_path, "a", b"x"), "objects/ab/k")])
    with pytest.raises(BackendError):
        b.get_many([("objects/ab/k", tmp_path / "o")])
    ssh_argv, put_argv, get_argv = rec.calls
    assert ssh_argv[:3] == ["ssh", "-o", "BatchMode=yes"]
    for argv in (put_argv, get_argv):
        assert argv[argv.index("-e") + 1] == "ssh -o BatchMode=yes"


def test_make_backend_builds_ssh():
    b = storebackends.make_backend("s", {"kind": "ssh", "host": "box", "path": "/srv/store"})
    assert isinstance(b, SSHBackend)
    assert (b.name, b.host, b.path) == ("s", "box", "/srv/store")


@pytest.fixture(params=["folder", "ssh"])
def both(request, tmp_path):
    if request.param == "folder":
        return FolderBackend("r", tmp_path / "remote")
    if shutil.which("rsync") is None:
        pytest.skip("rsync not installed")
    return SSHBackend("r", "unused", str(tmp_path / "remote"), local=True)


def test_both_round_trip(tmp_path, both):
    a = _file(tmp_path, "a", b"alpha")
    b = _file(tmp_path, "b", b"bravo!!")
    both.put_many([(a, "objects/ab/aaa"), (b, "objects/cd/bbb")])
    assert both.list("objects/") == {"objects/ab/aaa": 5, "objects/cd/bbb": 7}
    assert both.list("objects/ab/") == {"objects/ab/aaa": 5}
    out1 = tmp_path / "out" / "x" / "a"
    out2 = tmp_path / "out" / "b"
    both.get_many([("objects/ab/aaa", out1), ("objects/cd/bbb", out2)])
    assert out1.read_bytes() == b"alpha"
    assert out2.read_bytes() == b"bravo!!"


def test_both_put_leaves_an_existing_key_alone(tmp_path, both):
    both.put_many([(_file(tmp_path, "a", b"first"), "objects/ab/k")])
    both.put_many([(_file(tmp_path, "b", b"second"), "objects/ab/k")])
    assert both.read("objects/ab/k") == b"first"


def test_both_write_read_and_overwrite(both):
    both.write("snapshots/s.json", b"one")
    with pytest.raises(FileExistsError):
        both.write("snapshots/s.json", b"two")
    assert both.read("snapshots/s.json") == b"one"
    both.write("probe/check", b"a")
    both.write("probe/check", b"b", overwrite=True)
    assert both.read("probe/check") == b"b"


def test_both_missing_key_and_empty_prefix(tmp_path, both):
    assert both.list("objects/") == {}
    with pytest.raises(KeyError):
        both.read("objects/ab/none")
    with pytest.raises(BackendError, match="objects/ab/none"):
        both.get_many([("objects/ab/none", tmp_path / "out")])


@needs_rsync
def test_ssh_list_ignores_temporaries(tmp_path):
    b = SSHBackend("r", "x", str(tmp_path / "remote"), local=True)
    b.write("objects/ab/k", b"1")
    (tmp_path / "remote" / "objects" / "ab" / "k.tmp-9").write_bytes(b"zz")
    (tmp_path / "remote" / "objects" / "ab" / ".k.AbC123").write_bytes(b"zz")
    assert b.list("objects/") == {"objects/ab/k": 1}


@needs_rsync
def test_ssh_awkward_names(tmp_path):
    b = SSHBackend("r", "x", str(tmp_path / "remote dir"), local=True)
    names = ["a b.png", "-dash.png", "été.png"]
    pairs = [(_file(tmp_path, n, n.encode()), f"objects/ab/{n}") for n in names]
    b.put_many(pairs)
    assert sorted(b.list("objects/")) == sorted(f"objects/ab/{n}" for n in names)
    outs = [(f"objects/ab/{n}", tmp_path / "back" / n) for n in names]
    b.get_many(outs)
    for n in names:
        assert (tmp_path / "back" / n).read_bytes() == n.encode()
