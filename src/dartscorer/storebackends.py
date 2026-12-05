"""Remotes for the snapshot store: where objects and manifests are kept.

A remote is a flat key space (`objects/ab/<sha256>`, `snapshots/<name>.json`).
Every backend implements the same five calls; this module holds the interface,
the folder backend and the reader of `store.toml`.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import subprocess
import tempfile
import tomllib
from collections.abc import Callable, Iterable
from pathlib import Path, PurePosixPath
from typing import Protocol

NAME_RE = re.compile(r"[A-Za-z0-9_-]+")
TMP_MARK = ".tmp-"
# an unattended push must fail at once, not wait at a password or host-key prompt
SSH_OPTIONS = ["-o", "BatchMode=yes"]
RSYNC_SSH = "ssh -o BatchMode=yes"


class BackendError(Exception):
    """A remote could not do what was asked; the message names the remote."""


class Backend(Protocol):
    name: str

    def list(self, prefix: str) -> dict[str, int]:
        """Key -> size in bytes for every key under prefix; {} when none."""

    def put_many(self, pairs: Iterable[tuple[Path, str]]) -> None:
        """Upload (local file, key); a key that exists is left as it is."""

    def get_many(self, pairs: Iterable[tuple[str, Path]]) -> None:
        """Download (key, local file); parent directories are created."""

    def read(self, key: str) -> bytes:
        """The key's bytes; KeyError when it is missing."""

    def write(self, key: str, data: bytes, overwrite: bool = False) -> None:
        """Store bytes; FileExistsError when the key exists and not overwrite."""


class FolderBackend:
    """A remote that is a directory (a mounted share, a second disk)."""

    def __init__(self, name: str, path: Path) -> None:
        self.name = name
        self.path = Path(path)

    def _target(self, key: str) -> Path:
        parts = PurePosixPath(key).parts
        if not key or key.startswith("/") or ".." in parts:
            raise BackendError(f"remote {self.name}: bad key {key!r}")
        return self.path.joinpath(*parts)

    def _fail(self, what: str, err: OSError) -> BackendError:
        return BackendError(f"remote {self.name}: {what}: {err}")

    def _store(self, final: Path, fill, overwrite: bool) -> None:
        """Fill a temporary file beside `final`, then put it in place.

        Without overwrite the move is os.link, which fails with FileExistsError
        if the key appeared meanwhile, so two writers cannot replace each other.
        """
        final.parent.mkdir(parents=True, exist_ok=True)
        tmp = final.with_name(f"{final.name}{TMP_MARK}{os.getpid()}")
        try:
            fill(tmp)
            if overwrite:
                os.replace(tmp, final)
            else:
                os.link(tmp, final)
        finally:
            tmp.unlink(missing_ok=True)

    def list(self, prefix: str) -> dict[str, int]:
        found: dict[str, int] = {}
        try:
            if not self.path.is_dir():
                return found
            for p in self.path.rglob("*"):
                if not p.is_file() or TMP_MARK in p.name:
                    continue
                key = p.relative_to(self.path).as_posix()
                if key.startswith(prefix):
                    found[key] = p.stat().st_size
        except OSError as err:
            raise self._fail(f"cannot list {prefix!r}", err) from err
        return found

    def put_many(self, pairs: Iterable[tuple[Path, str]]) -> None:
        for src, key in pairs:
            final = self._target(key)
            try:
                self._store(final, lambda tmp, src=src: shutil.copyfile(src, tmp), False)
            except FileExistsError:
                continue
            except OSError as err:
                raise self._fail(f"cannot put {src} as {key}", err) from err

    def get_many(self, pairs: Iterable[tuple[str, Path]]) -> None:
        for key, dest in pairs:
            source = self._target(key)
            if not source.is_file():
                raise BackendError(f"remote {self.name}: no such key {key} (wanted for {dest})")
            try:
                dest = Path(dest)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, dest)
            except OSError as err:
                raise self._fail(f"cannot get {key} into {dest}", err) from err

    def read(self, key: str) -> bytes:
        source = self._target(key)
        try:
            return source.read_bytes()
        except (FileNotFoundError, NotADirectoryError):
            raise KeyError(key) from None
        except OSError as err:
            raise self._fail(f"cannot read {key}", err) from err

    def write(self, key: str, data: bytes, overwrite: bool = False) -> None:
        final = self._target(key)
        try:
            if not overwrite and final.exists():
                raise FileExistsError(key)
            self._store(final, lambda tmp: tmp.write_bytes(data), overwrite)
        except FileExistsError:
            raise
        except OSError as err:
            raise self._fail(f"cannot write {key}", err) from err


class SSHBackend:
    """A remote reached over ssh and rsync (a Proxmox box, a NAS).

    Every command is an argv list; nothing is run through a local shell. ssh
    joins its arguments into one string for the remote shell, so each remote
    argument is quoted. `local=True` (tests only) runs the same commands
    against a local directory, with no ssh.
    """

    def __init__(
        self,
        name: str,
        host: str,
        path: str,
        *,
        run: Callable = subprocess.run,
        local: bool = False,
    ) -> None:
        if not host or host.startswith("-") or re.search(r"\s", host):
            raise BackendError(f"remote {name}: host {host!r} is not a plain host name")
        self.name = name
        self.host = host
        self.path = path.rstrip("/") or "/"
        self._run = run
        self.local = local

    def _check_key(self, key: str) -> None:
        parts = PurePosixPath(key).parts
        if not key or key.startswith("/") or ".." in parts or "\0" in key or "\n" in key:
            raise BackendError(f"remote {self.name}: bad key {key!r}")

    def _exec(self, argv: list[str], ok: tuple[int, ...] = (0,)):
        try:
            done = self._run(argv, capture_output=True, stdin=subprocess.DEVNULL)
        except FileNotFoundError:
            raise BackendError(
                f"remote {self.name}: {argv[0]} is not installed on this computer"
            ) from None
        if done.returncode not in ok:
            err = done.stderr or b""
            if isinstance(err, bytes):
                err = err.decode("utf-8", "replace")
            lines = err.strip().splitlines()
            last = lines[-1] if lines else "no error text"
            raise BackendError(f"remote {self.name}: {argv[0]} exited {done.returncode}: {last}")
        return done

    def _sh(self, script: str, arg: str, ok: tuple[int, ...] = (0,)):
        """Run `sh -c script sh arg` on the remote (or here when local)."""
        if self.local:
            return self._exec(["sh", "-c", script, "sh", arg], ok)
        remote = ["sh", "-c", script, "sh", arg]
        return self._exec(["ssh", *SSH_OPTIONS, self.host, "--", *(shlex.quote(a) for a in remote)], ok)

    def _rsync(self, flags: list[str], listfile: Path, source: str, dest: str) -> None:
        argv = ["rsync", "-a", *flags, "--from0", f"--files-from={listfile}"]
        if not self.local:
            argv += ["-s", "-e", RSYNC_SSH]
        self._exec([*argv, "--", source, dest])

    def _remote(self) -> str:
        return f"{self.path}/" if self.local else f"{self.host}:{self.path}/"

    def list(self, prefix: str) -> dict[str, int]:
        dirpart = prefix.rsplit("/", 1)[0] + "/" if "/" in prefix else ""
        script = 'cd "$1" 2>/dev/null || exit 0; find . -type f -printf "%P\\t%s\\n"'
        done = self._sh(script, f"{self.path}/{dirpart}")
        found: dict[str, int] = {}
        for line in done.stdout.decode("utf-8", "surrogateescape").splitlines():
            rel, _, size = line.rpartition("\t")
            base = rel.rsplit("/", 1)[-1]
            if not rel or base.startswith(".") or TMP_MARK in base:
                continue
            key = dirpart + rel
            if key.startswith(prefix):
                found[key] = int(size)
        return found

    def _put(self, pairs: Iterable[tuple[Path, str]], ignore_existing: bool) -> None:
        pairs = list(pairs)
        if not pairs:
            return
        with tempfile.TemporaryDirectory(prefix="store-put-") as tmp:
            root = Path(tmp) / "src"
            keys = []
            for src, key in pairs:
                self._check_key(key)
                link = root / key
                link.parent.mkdir(parents=True, exist_ok=True)
                if link.is_symlink():
                    link.unlink()
                link.symlink_to(Path(src).resolve())
                keys.append(key)
            listfile = Path(tmp) / "keys"
            listfile.write_bytes(b"".join(k.encode() + b"\0" for k in keys))
            if self.local:
                Path(self.path).mkdir(parents=True, exist_ok=True)
            # --ignore-times: rsync's size+mtime shortcut must not skip a rewrite
            flags = ["--copy-links"] + (["--ignore-existing"] if ignore_existing else ["--ignore-times"])
            self._rsync(flags, listfile, f"{root}/", self._remote())

    def put_many(self, pairs: Iterable[tuple[Path, str]]) -> None:
        self._put(pairs, ignore_existing=True)

    def get_many(self, pairs: Iterable[tuple[str, Path]]) -> None:
        pairs = list(pairs)
        if not pairs:
            return
        for key, _ in pairs:
            self._check_key(key)
        with tempfile.TemporaryDirectory(prefix="store-get-") as tmp:
            root = Path(tmp) / "dst"
            root.mkdir()
            listfile = Path(tmp) / "keys"
            listfile.write_bytes(b"".join(k.encode() + b"\0" for k, _ in pairs))
            argv = ["rsync", "-a", "--from0", f"--files-from={listfile}"]
            if not self.local:
                argv += ["-s", "-e", RSYNC_SSH]
            try:
                self._exec([*argv, "--", self._remote(), f"{root}/"])
                failure = None
            except BackendError as err:
                failure = err
            # a missing key (or a missing remote directory) makes rsync fail;
            # name the key that did not arrive, else report rsync's own error
            for key, dest in pairs:
                if not (root / key).is_file():
                    raise BackendError(f"remote {self.name}: no such key {key} (wanted for {dest})")
            if failure:
                raise failure
            for key, dest in pairs:
                dest = Path(dest)
                try:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(root / key, dest)
                except OSError as err:
                    raise BackendError(f"remote {self.name}: cannot get {key} into {dest}: {err}") from err

    def read(self, key: str) -> bytes:
        self._check_key(key)
        done = self._sh('[ -f "$1" ] || exit 44; cat "$1"', f"{self.path}/{key}", ok=(0, 44))
        if done.returncode == 44:
            raise KeyError(key)
        return done.stdout

    def write(self, key: str, data: bytes, overwrite: bool = False) -> None:
        self._check_key(key)
        if not overwrite and key in self.list(key):
            raise FileExistsError(key)
        with tempfile.TemporaryDirectory(prefix="store-write-") as tmp:
            src = Path(tmp) / "data"
            src.write_bytes(data)
            self._put([(src, key)], ignore_existing=not overwrite)


def _need(name: str, table: dict, field: str, kind: type = str):
    value = table.get(field)
    if not isinstance(value, kind) or (kind is str and not value):
        raise BackendError(f"remote {name}: {field} is missing or not a {kind.__name__}")
    return value


def make_backend(name: str, table: dict) -> Backend:
    if not NAME_RE.fullmatch(name):
        raise BackendError(f"remote name {name!r} must match [A-Za-z0-9_-]+")
    kind = table.get("kind")
    if kind == "folder":
        return FolderBackend(name, Path(_need(name, table, "path")))
    if kind == "ssh":
        host = _need(name, table, "host")
        path = _need(name, table, "path")
        if not path.startswith("/"):
            raise BackendError(f"remote {name}: path must be absolute")
        return SSHBackend(name, host, path)
    elif kind == "s3":
        _need(name, table, "bucket")
        _need(name, table, "prefix")
    else:
        raise BackendError(f"remote {name}: unknown kind {kind!r}")
    raise BackendError(f"remote {name}: kind {kind!r} is not built yet")


def load_remotes(path: Path) -> tuple[dict[str, Backend], list[str]]:
    """Read store.toml: (remotes by name, default remote names)."""
    try:
        with open(path, "rb") as fh:
            data = tomllib.load(fh)
    except FileNotFoundError:
        raise BackendError(
            f"no remotes file at {path}; copy store.example.toml to store.toml and edit it"
        ) from None
    except (OSError, tomllib.TOMLDecodeError) as err:
        raise BackendError(f"cannot read {path}: {err}") from err
    tables = data.get("remote", {})
    if not isinstance(tables, dict):
        raise BackendError(f"{path}: [remote] must hold one table per remote")
    remotes: dict[str, Backend] = {}
    for name, table in tables.items():
        if not isinstance(table, dict):
            raise BackendError(f"{path}: remote {name} is not a table")
        remotes[name] = make_backend(name, table)
    default = data.get("default", [])
    if not isinstance(default, list) or not all(isinstance(d, str) for d in default):
        raise BackendError(f"{path}: default must be a list of remote names")
    for d in default:
        if d not in remotes:
            raise BackendError(f"{path}: default names {d!r}, which is not a remote")
    return remotes, default
