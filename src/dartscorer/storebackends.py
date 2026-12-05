"""Remotes for the snapshot store: where objects and manifests are kept.

A remote is a flat key space (`objects/ab/<sha256>`, `snapshots/<name>.json`).
Every backend implements the same five calls; this module holds the interface,
the folder backend and the reader of `store.toml`.
"""

from __future__ import annotations

import errno
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import tomllib
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Protocol

from botocore.exceptions import BotoCoreError, ClientError

NAME_RE = re.compile(r"[A-Za-z0-9_-]+")
TMP_MARK = ".tmp-"
# a filesystem that cannot hard-link (SMB, exFAT, some FUSE mounts) says one of these
_NO_LINK = (errno.EPERM, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EXDEV)
# an unattended push must fail at once, not wait at a password or host-key prompt
SSH_OPTIONS = ["-o", "BatchMode=yes"]
RSYNC_SSH = "ssh -o BatchMode=yes"


class BackendError(Exception):
    """A remote could not do what was asked; the message names the remote."""


def _check_key(name: str, key: str) -> None:
    parts = PurePosixPath(key).parts
    if not key or key.startswith("/") or ".." in parts or "\0" in key or "\n" in key:
        raise BackendError(f"remote {name}: bad key {key!r}")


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
        Where hard links are not supported the file is created exclusively
        instead (open "xb"), which refuses an existing key the same way.
        """
        final.parent.mkdir(parents=True, exist_ok=True)
        tmp = final.with_name(f"{final.name}{TMP_MARK}{os.getpid()}")
        try:
            fill(tmp)
            fd = os.open(tmp, os.O_RDONLY)
            try:
                os.fsync(fd)
            finally:
                os.close(fd)
            if overwrite:
                os.replace(tmp, final)
            else:
                try:
                    os.link(tmp, final)
                except OSError as err:
                    if err.errno not in _NO_LINK:
                        raise
                    with open(tmp, "rb") as src, open(final, "xb") as dst:
                        try:
                            shutil.copyfileobj(src, dst)
                            dst.flush()
                            os.fsync(dst.fileno())
                        except BaseException:
                            final.unlink(missing_ok=True)   # the file this call just created
                            raise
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
        _check_key(self.name, key)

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
            lines = [ln.strip() for ln in err.splitlines() if ln.strip()]
            # the cause is usually the first line and rsync's summary the last
            text = " / ".join(dict.fromkeys([lines[0], lines[-1]])) if lines else "no error text"
            raise BackendError(f"remote {self.name}: {argv[0]} exited {done.returncode}: {text}")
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


_MISSING_CODES = {"404", "NoSuchKey", "NotFound"}


def _is_missing(err: ClientError) -> bool:
    return str(err.response.get("Error", {}).get("Code", "")) in _MISSING_CODES


def _s3_errors() -> tuple[type[BaseException], ...]:
    from boto3.exceptions import Boto3Error

    return (BotoCoreError, ClientError, Boto3Error, OSError)


class S3Backend:
    """A remote in an S3 bucket (or an S3-compatible service via endpoint_url).

    Keys live under `<prefix>/`. The class only reads and adds, and
    `put_many` never uploads a key that is already there.
    """

    def __init__(
        self,
        name: str,
        bucket: str,
        prefix: str = "",
        *,
        profile: str | None = None,
        endpoint_url: str | None = None,
        client=None,
        workers: int = 8,
    ) -> None:
        self.name = name
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.workers = max(1, workers)
        if client is None:
            import boto3

            client = boto3.Session(profile_name=profile).client("s3", endpoint_url=endpoint_url)
        self.client = client

    def _full(self, key: str) -> str:
        _check_key(self.name, key)
        return f"{self.prefix}/{key}" if self.prefix else key

    def _fail(self, what: str, key: str, err: BaseException) -> BackendError:
        return BackendError(f"remote {self.name}: cannot {what} {key}: {err}")

    def _each(self, jobs: list[Callable[[], None]]) -> None:
        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            futures = [pool.submit(job) for job in jobs]
            for future in futures:
                future.result()

    def list(self, prefix: str) -> dict[str, int]:
        full = self._full(prefix) if prefix else (f"{self.prefix}/" if self.prefix else "")
        strip = len(self.prefix) + 1 if self.prefix else 0
        found: dict[str, int] = {}
        try:
            pages = self.client.get_paginator("list_objects_v2").paginate(
                Bucket=self.bucket, Prefix=full
            )
            for page in pages:
                for item in page.get("Contents", []):
                    found[item["Key"][strip:]] = item["Size"]
        except _s3_errors() as err:
            raise self._fail("list", repr(prefix), err) from err
        return found

    def put_many(self, pairs: Iterable[tuple[Path, str]]) -> None:
        pairs = list(pairs)
        if not pairs:
            return
        for _, key in pairs:
            self._full(key)
        common = os.path.commonprefix([key for _, key in pairs])
        have = self.list(common)
        todo = {key: src for src, key in pairs if key not in have}

        def upload(src: Path, key: str) -> Callable[[], None]:
            def job() -> None:
                try:
                    self.client.upload_file(str(src), self.bucket, self._full(key))
                except _s3_errors() as err:
                    raise self._fail("put", key, err) from err

            return job

        self._each([upload(src, key) for key, src in todo.items()])

    def get_many(self, pairs: Iterable[tuple[str, Path]]) -> None:
        def download(key: str, dest: Path) -> Callable[[], None]:
            def job() -> None:
                part = None
                try:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    fd, part_name = tempfile.mkstemp(
                        dir=dest.parent, prefix=f".{dest.name}.", suffix=".store-part")
                    os.close(fd)
                    part = Path(part_name)
                    self.client.download_file(self.bucket, self._full(key), str(part))
                    os.replace(part, dest)
                except ClientError as err:
                    if _is_missing(err):
                        raise BackendError(
                            f"remote {self.name}: no such key {key} (wanted for {dest})"
                        ) from None
                    raise self._fail("get", key, err) from err
                except _s3_errors() as err:
                    raise self._fail("get", key, err) from err
                finally:
                    if part is not None:
                        part.unlink(missing_ok=True)

            return job

        jobs = [download(key, Path(dest)) for key, dest in pairs]
        self._each(jobs)

    def read(self, key: str) -> bytes:
        full = self._full(key)
        try:
            return self.client.get_object(Bucket=self.bucket, Key=full)["Body"].read()
        except ClientError as err:
            if _is_missing(err):
                raise KeyError(key) from None
            raise self._fail("read", key, err) from err
        except _s3_errors() as err:
            raise self._fail("read", key, err) from err

    def write(self, key: str, data: bytes, overwrite: bool = False) -> None:
        full = self._full(key)
        try:
            if not overwrite:
                try:
                    self.client.head_object(Bucket=self.bucket, Key=full)
                except ClientError as err:
                    if not _is_missing(err):
                        raise
                else:
                    raise FileExistsError(key)
            self.client.put_object(Bucket=self.bucket, Key=full, Body=data)
        except FileExistsError:
            raise
        except _s3_errors() as err:
            raise self._fail("write", key, err) from err


def _need(name: str, table: dict, field: str, kind: type = str):
    value = table.get(field)
    if not isinstance(value, kind) or (kind is str and not value):
        raise BackendError(f"remote {name}: {field} is missing or not a {kind.__name__}")
    return value


_ALLOWED_KEYS = {
    "folder": ("kind", "path"),
    "ssh": ("kind", "host", "path"),
    "s3": ("kind", "bucket", "profile", "endpoint_url", "prefix"),
}


def make_backend(name: str, table: dict) -> Backend:
    if not NAME_RE.fullmatch(name):
        raise BackendError(f"remote name {name!r} must match [A-Za-z0-9_-]+")
    kind = table.get("kind")
    if kind in _ALLOWED_KEYS:
        for key in table:
            if key not in _ALLOWED_KEYS[kind]:
                raise BackendError(
                    f"remote {name}: unknown key {key!r} for kind {kind!r}; "
                    f"allowed: {', '.join(_ALLOWED_KEYS[kind])}"
                )
    if kind == "folder":
        return FolderBackend(name, Path(_need(name, table, "path")))
    if kind == "ssh":
        host = _need(name, table, "host")
        path = _need(name, table, "path")
        if not path.startswith("/"):
            raise BackendError(f"remote {name}: path must be absolute")
        return SSHBackend(name, host, path)
    if kind == "s3":
        bucket = _need(name, table, "bucket")
        extra = {}
        for field in ("profile", "endpoint_url"):
            if field in table:
                extra[field] = _need(name, table, field)
        prefix = _need(name, table, "prefix") if "prefix" in table else ""
        return S3Backend(name, bucket, prefix, **extra)
    raise BackendError(f"remote {name}: unknown kind {kind!r}")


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
