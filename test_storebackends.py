import errno
import os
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


@pytest.mark.parametrize("code", [errno.EPERM, errno.ENOTSUP, errno.EXDEV, errno.EOPNOTSUPP])
def test_folder_put_works_where_hard_links_are_not_supported(tmp_path, backend, monkeypatch, code):
    def no_link(src, dst, **kw):
        raise OSError(code, "no hard links here")

    monkeypatch.setattr(os, "link", no_link)
    backend.put_many([(_file(tmp_path, "a", b"first"), "objects/ab/k")])
    backend.write("snapshots/s.json", b"manifest")
    assert backend.read("objects/ab/k") == b"first"
    assert backend.read("snapshots/s.json") == b"manifest"
    assert list(backend.path.rglob("*.tmp-*")) == []


def test_folder_fallback_still_never_replaces_an_existing_key(tmp_path, backend, monkeypatch):
    backend.put_many([(_file(tmp_path, "a", b"first"), "objects/ab/k")])
    monkeypatch.setattr(os, "link", lambda *a, **k: (_ for _ in ()).throw(OSError(errno.EPERM, "no")))
    backend.put_many([(_file(tmp_path, "b", b"second"), "objects/ab/k")])
    assert backend.read("objects/ab/k") == b"first"
    with pytest.raises(FileExistsError):
        backend.write("snapshots/s.json", b"x")
        backend.write("snapshots/s.json", b"y")
    assert backend.read("snapshots/s.json") == b"x"


def test_folder_other_link_errors_are_still_errors(tmp_path, backend, monkeypatch):
    monkeypatch.setattr(os, "link", lambda *a, **k: (_ for _ in ()).throw(OSError(errno.ENOSPC, "full")))
    with pytest.raises(BackendError):
        backend.put_many([(_file(tmp_path, "a", b"first"), "objects/ab/k")])


def test_folder_put_syncs_the_file_before_it_gets_its_name(tmp_path, backend, monkeypatch):
    seen = []
    real_fsync, real_link = os.fsync, os.link
    monkeypatch.setattr(os, "fsync", lambda fd: (seen.append("fsync"), real_fsync(fd))[1])
    monkeypatch.setattr(os, "link", lambda s, d, **k: (seen.append("link"), real_link(s, d, **k))[1])
    backend.put_many([(_file(tmp_path, "a", b"first"), "objects/ab/k")])
    assert seen == ["fsync", "link"]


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
        ('[remote.a]\nkind = "s3"\nbucket = "b"\nprefx = "p"\n', "unknown key 'prefx'.*bucket"),
        ('[remote.a]\nkind = "folder"\npath = "/x"\nhost = "h"\n', "unknown key 'host'.*path"),
        ('[remote.a]\nkind = "ssh"\nhost = "h"\npath = "/x"\nport = 22\n', "unknown key 'port'"),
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


def test_ssh_error_keeps_the_cause_and_the_summary():
    rec = Recorder(returncode=255, stderr=(
        b"ssh: Could not resolve hostname nas.example: Name or service not known\n"
        b"rsync: connection unexpectedly closed (0 bytes received so far) [Receiver]\n"
        b"rsync error: unexplained error (code 255) at io.c(231) [Receiver=3.3.0]\n"))
    b = SSHBackend("s", "nas.example", "/srv/store", run=rec)
    with pytest.raises(BackendError) as e:
        b.put_many([(Path(__file__), "objects/ab/k")])
    assert "Could not resolve hostname nas.example" in str(e.value)
    assert "unexplained error (code 255)" in str(e.value)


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


# --- S3 backend ----------------------------------------------------------

import inspect  # noqa: E402
import io  # noqa: E402

from botocore.exceptions import ClientError  # noqa: E402

from dartscorer.storebackends import S3Backend  # noqa: E402


def _client_error(code, op="Op"):
    return ClientError({"Error": {"Code": code, "Message": code}}, op)


class FakeS3:
    """An in-memory stand-in for the boto3 S3 client calls the backend makes."""

    def __init__(self, page_size=1000, fail=None):
        self.objects: dict[str, bytes] = {}
        self.page_size = page_size
        self.fail = fail  # error raised by every call when set
        self.calls: list[str] = []

    def _go(self, name):
        self.calls.append(name)
        if self.fail:
            raise self.fail

    def get_paginator(self, op):
        assert op == "list_objects_v2"
        outer = self

        class Paginator:
            def paginate(self, Bucket, Prefix):
                outer._go("list")
                keys = sorted(k for k in outer.objects if k.startswith(Prefix))
                for i in range(0, len(keys), outer.page_size):
                    yield {"Contents": [{"Key": k, "Size": len(outer.objects[k])} for k in keys[i : i + outer.page_size]]}
                if not keys:
                    yield {"KeyCount": 0}

        return Paginator()

    def upload_file(self, Filename, Bucket, Key):
        self._go("upload_file")
        self.objects[Key] = Path(Filename).read_bytes()

    def download_file(self, Bucket, Key, Filename):
        self._go("download_file")
        if Key not in self.objects:
            raise _client_error("404", "HeadObject")
        Path(Filename).write_bytes(self.objects[Key])

    def get_object(self, Bucket, Key):
        self._go("get_object")
        if Key not in self.objects:
            raise _client_error("NoSuchKey", "GetObject")
        return {"Body": io.BytesIO(self.objects[Key])}

    def head_object(self, Bucket, Key):
        self._go("head_object")
        if Key not in self.objects:
            raise _client_error("404", "HeadObject")
        return {"ContentLength": len(self.objects[Key])}

    def put_object(self, Bucket, Key, Body):
        self._go("put_object")
        self.objects[Key] = Body


@pytest.fixture(params=["folder", "ssh", "s3"])
def every(request, tmp_path):
    if request.param == "folder":
        return FolderBackend("r", tmp_path / "remote")
    if request.param == "s3":
        return S3Backend("r", "bkt", "pre/fix", client=FakeS3())
    if shutil.which("rsync") is None:
        pytest.skip("rsync not installed")
    return SSHBackend("r", "unused", str(tmp_path / "remote"), local=True)


def test_every_backend_round_trip(tmp_path, every):
    a = _file(tmp_path, "a", b"alpha")
    b = _file(tmp_path, "b", b"bravo!!")
    every.put_many([(a, "objects/ab/aaa"), (b, "objects/cd/bbb")])
    assert every.list("objects/") == {"objects/ab/aaa": 5, "objects/cd/bbb": 7}
    assert every.list("objects/ab/") == {"objects/ab/aaa": 5}
    out1 = tmp_path / "out" / "x" / "a"
    out2 = tmp_path / "out" / "b"
    every.get_many([("objects/ab/aaa", out1), ("objects/cd/bbb", out2)])
    assert out1.read_bytes() == b"alpha"
    assert out2.read_bytes() == b"bravo!!"


def test_every_backend_put_leaves_an_existing_key_alone(tmp_path, every):
    every.put_many([(_file(tmp_path, "a", b"first"), "objects/ab/k")])
    every.put_many([(_file(tmp_path, "b", b"second"), "objects/ab/k")])
    assert every.read("objects/ab/k") == b"first"


def test_every_backend_write_read_and_overwrite(every):
    every.write("snapshots/s.json", b"one")
    with pytest.raises(FileExistsError):
        every.write("snapshots/s.json", b"two")
    assert every.read("snapshots/s.json") == b"one"
    every.write("probe/check", b"a")
    every.write("probe/check", b"b", overwrite=True)
    assert every.read("probe/check") == b"b"


def test_every_backend_missing_key_and_empty_prefix(tmp_path, every):
    assert every.list("objects/") == {}
    with pytest.raises(KeyError):
        every.read("objects/ab/none")
    with pytest.raises(BackendError, match="objects/ab/none"):
        every.get_many([("objects/ab/none", tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_s3_prefix_is_applied_and_stripped(tmp_path):
    fake = FakeS3()
    b = S3Backend("r", "bkt", "/pre/fix/", client=fake)
    b.put_many([(_file(tmp_path, "a", b"x"), "objects/ab/k")])
    b.write("snapshots/s.json", b"{}")
    assert sorted(fake.objects) == ["pre/fix/objects/ab/k", "pre/fix/snapshots/s.json"]
    assert b.list("objects/") == {"objects/ab/k": 1}
    assert b.list("") == {"objects/ab/k": 1, "snapshots/s.json": 2}


def test_s3_empty_prefix_adds_nothing(tmp_path):
    fake = FakeS3()
    b = S3Backend("r", "bkt", client=fake)
    b.put_many([(_file(tmp_path, "a", b"x"), "objects/ab/k")])
    assert list(fake.objects) == ["objects/ab/k"]
    assert b.list("objects/") == {"objects/ab/k": 1}


def test_s3_lists_more_than_one_page(tmp_path):
    fake = FakeS3(page_size=2)
    b = S3Backend("r", "bkt", "p", client=fake)
    keys = [f"objects/ab/k{i}" for i in range(5)]
    b.put_many([(_file(tmp_path, f"f{i}", b"x"), k) for i, k in enumerate(keys)])
    assert sorted(b.list("objects/")) == keys


def test_s3_put_skips_keys_already_there(tmp_path):
    fake = FakeS3()
    b = S3Backend("r", "bkt", "p", client=fake)
    b.put_many([(_file(tmp_path, "a", b"x"), "objects/ab/k1")])
    fake.calls.clear()
    b.put_many([(_file(tmp_path, "a", b"x"), "objects/ab/k1"), (_file(tmp_path, "b", b"y"), "objects/ab/k2")])
    assert fake.calls.count("upload_file") == 1
    assert fake.calls.count("list") == 1


def test_s3_get_leaves_no_part_file(tmp_path):
    b = S3Backend("r", "bkt", "p", client=FakeS3())
    b.write("objects/ab/k", b"data")
    b.get_many([("objects/ab/k", tmp_path / "o" / "k")])
    assert sorted(p.name for p in (tmp_path / "o").iterdir()) == ["k"]


def test_s3_get_never_touches_a_file_called_dest_dot_part(tmp_path):
    b = S3Backend("r", "bkt", "p", client=FakeS3())
    b.write("objects/ab/k", b"data")
    (tmp_path / "o").mkdir()
    (tmp_path / "o" / "k.part").write_bytes(b"mine")
    b.get_many([("objects/ab/k", tmp_path / "o" / "k")])
    assert (tmp_path / "o" / "k.part").read_bytes() == b"mine"
    assert (tmp_path / "o" / "k").read_bytes() == b"data"


@pytest.mark.parametrize("call", ["list", "read", "write", "put", "get"])
def test_s3_other_client_error_is_a_backend_error(tmp_path, call):
    b = S3Backend("rem", "bkt", "p", client=FakeS3(fail=_client_error("AccessDenied")))
    src = _file(tmp_path, "a", b"x")
    calls = {
        "list": lambda: b.list("objects/"),
        "read": lambda: b.read("objects/ab/k"),
        "write": lambda: b.write("snapshots/s.json", b"x", overwrite=True),
        "put": lambda: b.put_many([(src, "objects/ab/k")]),
        "get": lambda: b.get_many([("objects/ab/k", tmp_path / "o")]),
    }
    with pytest.raises(BackendError, match="rem") as e:
        calls[call]()
    if call != "list":
        assert "k" in str(e.value) or "s.json" in str(e.value)


def test_s3_head_error_other_than_missing_is_a_backend_error():
    fake = FakeS3()
    b = S3Backend("rem", "bkt", client=fake)
    fake.head_object = lambda **kw: (_ for _ in ()).throw(_client_error("403"))
    with pytest.raises(BackendError, match="rem"):
        b.write("snapshots/s.json", b"x")


def test_s3_rejects_bad_keys():
    b = S3Backend("r", "bkt", "p", client=FakeS3())
    for key in ("", "/abs", "a/../b"):
        with pytest.raises(BackendError):
            b.read(key)


def test_s3_class_has_no_delete_calls():
    assert "delete" not in inspect.getsource(S3Backend).lower()


def test_make_backend_builds_s3_without_touching_the_network(monkeypatch):
    import boto3

    seen = {}

    class Session:
        def __init__(self, profile_name=None):
            seen["profile"] = profile_name

        def client(self, service, endpoint_url=None):
            seen["service"], seen["endpoint"] = service, endpoint_url
            return FakeS3()

    monkeypatch.setattr(boto3, "Session", Session)
    b = storebackends.make_backend(
        "s", {"kind": "s3", "bucket": "bkt", "prefix": "p", "profile": "prof", "endpoint_url": "https://example.invalid"}
    )
    assert isinstance(b, S3Backend)
    assert (b.name, b.bucket, b.prefix) == ("s", "bkt", "p")
    assert seen == {"profile": "prof", "service": "s3", "endpoint": "https://example.invalid"}
