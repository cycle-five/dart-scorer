"""Snapshot store: file selection, hashing and manifests.

Selection, hashing and manifests are pure and local; push, status and list
talk to the backends they are given, and only ever add keys.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import shutil
import sqlite3
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from fnmatch import fnmatch
from pathlib import Path, PurePosixPath
from typing import Callable, Sequence
from urllib.parse import quote

from dartscorer.storebackends import Backend, BackendError

MANIFEST_FORMAT = 1
RECORD_REL = "data/dartscorer.db"      # where the dart record sits in a snapshot
DEFAULT_BATCH_BYTES = 256 * 1024 * 1024
_NAME_RE = re.compile(r"\d{8}-\d{6}(-[A-Za-z0-9_-]+)?")
_LABEL_RE = re.compile(r"[A-Za-z0-9_-]+")
_GLOB_CHARS = set("*?[")


class StoreError(Exception):
    """A store operation failed in a way the user should hear about."""


@dataclass(frozen=True)
class Entry:
    path: str
    sha256: str
    size: int


@dataclass(frozen=True)
class Manifest:
    name: str
    created: float
    note: str
    files: tuple[Entry, ...]

    def to_bytes(self) -> bytes:
        files = sorted(self.files, key=lambda e: e.path)
        doc = {
            "format": MANIFEST_FORMAT,
            "name": self.name,
            "created": self.created,
            "note": self.note,
            "files": [{"path": e.path, "sha256": e.sha256, "size": e.size} for e in files],
        }
        return json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")

    @classmethod
    def from_bytes(cls, data: bytes) -> "Manifest":
        try:
            doc = json.loads(data.decode("utf-8"))
        except (ValueError, UnicodeDecodeError) as exc:
            raise StoreError(f"manifest is not JSON: {exc}") from exc
        if not isinstance(doc, dict):
            raise StoreError("manifest is not a JSON object")
        if doc.get("format") != MANIFEST_FORMAT:
            raise StoreError(f"unsupported manifest format: {doc.get('format')!r}")
        try:
            entries = tuple(
                Entry(str(f["path"]), str(f["sha256"]), int(f["size"])) for f in doc["files"]
            )
            name = str(doc["name"])
            if not _NAME_RE.fullmatch(name):
                raise ValueError(f"bad snapshot name {name!r}")
            return cls(
                name=name,
                created=float(doc["created"]),
                note=str(doc["note"]),
                files=tuple(sorted(entries, key=lambda e: e.path)),
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise StoreError(f"manifest is malformed: {exc!r}") from exc

    def digest(self) -> str:
        return hashlib.sha256(self.to_bytes()).hexdigest()

    @property
    def total_size(self) -> int:
        return sum(e.size for e in self.files)


def object_key(sha256: str) -> str:
    return f"objects/{sha256[:2]}/{sha256}"


def snapshot_key(name: str) -> str:
    return f"snapshots/{name}.json"


def snapshot_name(now: float, label: str | None = None) -> str:
    stamp = datetime.fromtimestamp(now, timezone.utc).strftime("%Y%m%d-%H%M%S")
    if label is None:
        return stamp
    if not _LABEL_RE.fullmatch(label):
        raise StoreError(f"bad label {label!r}: use letters, digits, '_' and '-'")
    return f"{stamp}-{label}"


def _excluded(rel: str, exclude: Sequence[str]) -> bool:
    for pat in exclude:
        if fnmatch(rel, pat):
            return True
        if not (_GLOB_CHARS & set(pat)):
            p = pat.rstrip("/")
            if rel == p or rel.startswith(p + "/"):
                return True
    return False


def select(
    root: Path, include: Sequence[str], exclude: Sequence[str], errors: list[str] | None = None,
) -> list[str]:
    """Root-relative posix paths of the regular files the rules pick, sorted.

    A directory that cannot be read is appended to `errors` (when given) and skipped.
    """
    root = Path(root)
    found: set[str] = set()
    for pattern in include:
        for match in root.glob(pattern):
            if match.is_symlink():
                continue
            if match.is_dir():
                def note(err: OSError) -> None:
                    if errors is not None and err.filename is not None:
                        errors.append(Path(err.filename).relative_to(root).as_posix())

                for dirpath, dirnames, filenames in os.walk(match, followlinks=False, onerror=note):
                    dirnames[:] = [d for d in dirnames if not (Path(dirpath) / d).is_symlink()]
                    for fn in filenames:
                        f = Path(dirpath) / fn
                        if f.is_symlink() or not f.is_file():
                            continue
                        found.add(f.relative_to(root).as_posix())
            elif match.is_file():
                found.add(match.relative_to(root).as_posix())
    return sorted(rel for rel in found if not _excluded(rel, exclude))


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class HashIndex:
    """sha256 cache keyed by (relative path, size, mtime_ns)."""

    def __init__(self, path: Path | None):
        self._path = Path(path) if path is not None else None
        self._entries: dict[str, list] = {}
        if self._path is not None:
            try:
                raw = json.loads(self._path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._entries = {
                        k: v for k, v in raw.items()
                        if isinstance(v, list) and len(v) == 3
                        and isinstance(v[0], int) and isinstance(v[1], int)
                        and isinstance(v[2], str)
                    }
            except (OSError, ValueError):
                self._entries = {}

    def sha256(self, root: Path, rel: str) -> str:
        path = Path(root) / rel
        st = path.stat()
        hit = self._entries.get(rel)
        if hit is not None and hit[0] == st.st_size and hit[1] == st.st_mtime_ns:
            return hit[2]
        digest = file_sha256(path)
        self._entries[rel] = [st.st_size, st.st_mtime_ns, digest]
        return digest

    def forget(self, rel: str) -> None:
        self._entries.pop(rel, None)

    def save(self) -> None:
        if self._path is None:
            return
        tmp = self._path.with_name(self._path.name + ".tmp")
        tmp.write_text(json.dumps(self._entries, sort_keys=True, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, self._path)


WRITE_ONCE_DEFAULT = (".png", ".jpg", ".jpeg", ".wav")


def backup_record(source: Path, dest: Path) -> None:
    """Copy a SQLite database consistently with the backup API; source is opened read-only."""
    src = dst = None
    try:
        uri = f"file:{quote(str(Path(source).resolve()))}?mode=ro"
        src = sqlite3.connect(uri, uri=True)
        dst = sqlite3.connect(str(dest))
        src.backup(dst)
    except (sqlite3.Error, OSError) as exc:
        raise StoreError(f"cannot copy the record {source}: {exc}") from exc
    finally:
        for conn in (dst, src):
            if conn is not None:
                conn.close()


@dataclass
class PushResult:
    name: str
    manifest: Manifest | None = None
    sent_files: dict[str, int] = field(default_factory=dict)
    sent_bytes: dict[str, int] = field(default_factory=dict)
    unsettled: list[str] = field(default_factory=list)
    changed: list[str] = field(default_factory=list)
    unreadable: list[str] = field(default_factory=list)   # vanished or unreadable, left out
    record_error: str | None = None
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors and not self.changed and not self.unreadable and self.record_error is None


def _is_write_once(rel: str, write_once: Sequence[str]) -> bool:
    return rel.lower().endswith(tuple(s.lower() for s in write_once))


def _split_settled(
    root: Path, selected: Sequence[str], write_once: Sequence[str], settle_seconds: float,
    now: Callable[[], float], unreadable: list[str] | None = None,
) -> tuple[list[str], list[str], list[str]]:
    """(write-once files that are settled, other files, write-once files still new)."""
    settled: list[str] = []
    others: list[str] = []
    unsettled: list[str] = []
    cutoff = now() - settle_seconds
    for rel in selected:
        if not _is_write_once(rel, write_once):
            others.append(rel)
            continue
        try:
            mtime = (root / rel).stat().st_mtime
        except OSError:
            if unreadable is not None:
                unreadable.append(rel)   # vanished since the selection
            continue
        (unsettled if mtime > cutoff else settled).append(rel)
    return settled, others, unsettled


def _record_entry_path(record_path: Path, root: Path) -> str:
    """The manifest path of the record: its place under root, else the fixed one."""
    try:
        return Path(record_path).relative_to(root).as_posix()
    except ValueError:
        return RECORD_REL


def push(
    root: Path,
    backends: Sequence[Backend],
    *,
    include: Sequence[str],
    exclude: Sequence[str],
    label: str | None = None,
    note: str = "",
    record_path: Path | None = None,
    index: HashIndex | None = None,
    settle_seconds: float = 10.0,
    write_once: Sequence[str] = WRITE_ONCE_DEFAULT,
    batch_bytes: int = DEFAULT_BATCH_BYTES,
    now: Callable[[], float] = time.time,
) -> PushResult:
    """Upload what the remotes lack, then write the manifest to each.

    Every byte sent was hashed from a copy in a temporary directory, and goes
    up under that copy's hash, so no object differs from its key.
    """
    root = Path(root)
    index = index if index is not None else HashIndex(None)
    name = snapshot_name(now(), label)
    result = PushResult(name=name)
    selected = select(root, include, exclude, errors=result.unreadable)
    settled, others, result.unsettled = _split_settled(
        root, selected, write_once, settle_seconds, now, unreadable=result.unreadable)

    with tempfile.TemporaryDirectory(prefix="dartscorer-store-") as tmp:
        tmp_root = Path(tmp)
        entries: dict[str, Entry] = {}
        copies: dict[str, tuple[Path, int]] = {}    # sha -> (copy to upload, size)
        stats: dict[str, tuple[int, int]] = {}      # write-once rel -> (size, mtime_ns) when hashed
        pictures: dict[str, list[str]] = {}         # sha (from the index) -> write-once rels with it

        for rel in others:
            copy = tmp_root / "files" / rel
            copy.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(root / rel, copy)
            except OSError:
                result.unreadable.append(rel)
                continue
            sha = file_sha256(copy)
            size = copy.stat().st_size
            entries[rel] = Entry(rel, sha, size)
            copies.setdefault(sha, (copy, size))

        if record_path is not None and Path(record_path).exists():
            rel = _record_entry_path(Path(record_path), root)
            copy = tmp_root / "record" / rel
            try:
                copy.parent.mkdir(parents=True, exist_ok=True)
                backup_record(Path(record_path), copy)
                sha = file_sha256(copy)
                size = copy.stat().st_size
            except StoreError as exc:
                result.record_error = str(exc)
            except (OSError, ValueError, sqlite3.Error) as exc:
                result.record_error = f"cannot copy the record {record_path}: {exc}"
            else:
                entries[rel] = Entry(rel, sha, size)
                copies.setdefault(sha, (copy, size))

        for rel in settled:
            try:
                st = (root / rel).stat()
                sha = index.sha256(root, rel)
            except OSError:
                result.unreadable.append(rel)
                continue
            stats[rel] = (st.st_size, st.st_mtime_ns)
            entries[rel] = Entry(rel, sha, st.st_size)
            pictures.setdefault(sha, []).append(rel)

        have: dict[str, dict[str, int]] = {}
        for backend in backends:
            result.sent_files[backend.name] = 0
            result.sent_bytes[backend.name] = 0
            try:
                have[backend.name] = backend.list("objects/")
            except BackendError as exc:
                result.errors[backend.name] = str(exc)

        def lacking(sha: str) -> bool:
            return any(b.name in have and b.name not in result.errors
                       and object_key(sha) not in have[b.name] for b in backends)

        def send(objects: dict[str, tuple[Path, int]]) -> None:
            for backend in backends:
                if backend.name in result.errors or backend.name not in have:
                    continue
                missing = [(sha, p, size) for sha, (p, size) in sorted(objects.items())
                           if object_key(sha) not in have[backend.name]]
                try:
                    backend.put_many((p, object_key(sha)) for sha, p, _ in missing)
                except BackendError as exc:
                    result.errors[backend.name] = str(exc)
                    continue
                result.sent_files[backend.name] += len(missing)
                result.sent_bytes[backend.name] += sum(size for _, _, size in missing)

        send(copies)

        # Pictures and sound are copied, in batches bounded by size, and the
        # copy is hashed: what goes up is exactly what its key says.
        need = sorted((sorted(rels)[0], sha) for sha, rels in pictures.items() if lacking(sha))
        left_out: dict[str, str] = {}   # rel -> "changed" or "unreadable"
        batch: dict[str, tuple[Path, int]] = {}
        batch_dir: tempfile.TemporaryDirectory | None = None
        batch_size = 0

        def flush() -> None:
            nonlocal batch, batch_dir, batch_size
            if batch:
                send(batch)
            if batch_dir is not None:
                batch_dir.cleanup()
            batch, batch_dir, batch_size = {}, None, 0

        for n, (first, sha) in enumerate(need):
            if batch and batch_size + entries[first].size > batch_bytes:
                flush()
            if batch_dir is None:
                batch_dir = tempfile.TemporaryDirectory(prefix="batch-", dir=tmp_root)
            reason = "unreadable"
            for k, rel in enumerate(sorted(pictures[sha])):
                dest = Path(batch_dir.name) / f"{n}-{k}"
                try:
                    shutil.copyfile(root / rel, dest)
                except OSError:
                    continue
                if file_sha256(dest) == sha:
                    size = dest.stat().st_size
                    batch[sha] = (dest, size)
                    batch_size += size
                    break
                reason = "changed"
                dest.unlink(missing_ok=True)
            else:
                for rel in pictures[sha]:
                    left_out[rel] = reason
                    index.forget(rel)
        flush()

        for rel, why in left_out.items():
            (result.changed if why == "changed" else result.unreadable).append(rel)
            del entries[rel]
            del stats[rel]

        for rel, (size, mtime_ns) in stats.items():
            try:
                st = (root / rel).stat()
                same = (st.st_size, st.st_mtime_ns) == (size, mtime_ns)
            except OSError:
                same = False
            if not same:
                result.changed.append(rel)
                del entries[rel]

        manifest = Manifest(name, now(), note, tuple(sorted(entries.values(), key=lambda e: e.path)))
        result.manifest = manifest
        for backend in backends:
            if backend.name in result.errors:
                continue
            try:
                backend.write(snapshot_key(name), manifest.to_bytes())
            except FileExistsError:
                result.errors[backend.name] = f"snapshot {name} already exists on {backend.name}"
            except BackendError as exc:
                result.errors[backend.name] = str(exc)

    index.save()
    return result


def status(
    root: Path,
    backend: Backend,
    *,
    include: Sequence[str],
    exclude: Sequence[str],
    index: HashIndex | None = None,
    settle_seconds: float = 10.0,
    write_once: Sequence[str] = WRITE_ONCE_DEFAULT,
    now: Callable[[], float] = time.time,
) -> list[Entry]:
    """The files a push would upload now, one entry per distinct content."""
    root = Path(root)
    index = index if index is not None else HashIndex(None)
    selected = select(root, include, exclude)
    settled, others, _ = _split_settled(root, selected, write_once, settle_seconds, now)
    have = backend.list("objects/")
    seen: set[str] = set()
    pending: list[Entry] = []
    for rel in sorted(settled + others):
        try:
            sha = index.sha256(root, rel) if rel in settled else file_sha256(root / rel)
            size = (root / rel).stat().st_size
        except OSError:
            continue
        if sha in seen or object_key(sha) in have:
            continue
        seen.add(sha)
        pending.append(Entry(rel, sha, size))
    index.save()
    return pending


def list_snapshots(backend: Backend, skipped: list[str] | None = None) -> list[Manifest]:
    """Every readable snapshot, newest first; the names of unreadable ones go to `skipped`."""
    found: list[Manifest] = []
    for key in sorted(backend.list("snapshots/")):
        if not key.endswith(".json"):
            continue
        stem = key[len("snapshots/"):-5]
        try:
            manifest = Manifest.from_bytes(backend.read(key))
            if manifest.name != stem:
                raise StoreError(f"snapshot filed as {stem} says it is {manifest.name}")
        except (StoreError, KeyError):
            if skipped is not None:
                skipped.append(stem)
            continue
        found.append(manifest)
    return sorted(found, key=lambda m: m.name, reverse=True)


def load_manifest(backend: Backend, name: str, skipped: list[str] | None = None) -> Manifest:
    """The named snapshot's manifest; "latest" is the newest one."""
    if name == "latest":
        found = list_snapshots(backend, skipped)
        if not found:
            raise StoreError(f"remote {backend.name} has no snapshots")
        return found[0]
    try:
        manifest = Manifest.from_bytes(backend.read(snapshot_key(name)))
    except KeyError:
        raise StoreError(f"remote {backend.name} has no snapshot {name!r}") from None
    except BackendError as exc:
        raise StoreError(f"cannot read snapshot {name!r}: {exc}") from exc
    if manifest.name != name:
        raise StoreError(f"snapshot filed as {name} says it is {manifest.name}")
    return manifest


@dataclass
class PullResult:
    written: list[str] = field(default_factory=list)
    same: list[str] = field(default_factory=list)
    differing: list[str] = field(default_factory=list)
    replaced: dict[str, str] = field(default_factory=dict)   # path -> where the old file was kept
    record_skipped: bool = False
    snapshot: str = ""                                        # the snapshot that was pulled
    skipped_snapshots: list[str] = field(default_factory=list)  # unreadable manifests passed over

    @property
    def ok(self) -> bool:
        return not self.differing


def _record_in_use(path: Path) -> str | None:
    """Why a database at `path` looks open, or None.

    A -wal with content, or a -shm with no -wal, means something has it open.
    The empty -wal and the -shm that a read-only copy of the record leaves
    behind do not, unless another process holds a lock on the -shm.
    """
    wal, shm = Path(f"{path}-wal"), Path(f"{path}-shm")
    try:
        wal_size = wal.stat().st_size if wal.exists() else None
        has_shm = shm.exists()
    except OSError:
        return "its -wal or -shm cannot be examined"
    if wal_size is None and not has_shm:
        return None
    if wal_size:
        return f"{wal.name} holds data"
    if wal_size is None:
        return f"{shm.name} exists"
    if not has_shm:
        return None
    try:
        fd = os.open(shm, os.O_RDWR)
    except OSError:
        return f"{shm.name} cannot be opened to see whether it is locked"
    try:
        fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return f"{shm.name} is locked by another process"
    finally:
        os.close(fd)
    return None


def _check_paths(manifest: Manifest, dest: Path) -> None:
    """Refuse the whole manifest if any path could land outside dest, or is listed twice."""
    base = dest.resolve()
    seen: set[str] = set()
    for entry in manifest.files:
        rel = entry.path
        pure = PurePosixPath(rel)
        if not rel or pure.is_absolute() or ".." in pure.parts or "\\" in rel or "\0" in rel:
            raise StoreError(f"snapshot {manifest.name}: unsafe path {rel!r}")
        norm = pure.as_posix()
        if norm == ".":
            raise StoreError(f"snapshot {manifest.name}: unsafe path {rel!r}")
        if norm in seen:
            raise StoreError(f"snapshot {manifest.name}: path {rel!r} is listed twice")
        seen.add(norm)
        target = (dest / norm).resolve()
        if target != base and base not in target.parents:
            raise StoreError(f"snapshot {manifest.name}: path {rel!r} leads outside {dest}")
    for norm in seen:
        if any(parent.as_posix() in seen for parent in PurePosixPath(norm).parents):
            raise StoreError(f"snapshot {manifest.name}: {norm!r} is both a file and a directory")


def _kept_name(path: Path, now: float) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S", time.localtime(now))
    kept = path.with_name(f"{path.name}.{stamp}")
    n = 1
    while kept.exists():
        kept = path.with_name(f"{path.name}.{stamp}-{n}")
        n += 1
    return kept


def pull(
    backend: Backend,
    name: str,
    dest: Path,
    *,
    only: Sequence[str] = (),
    force: bool = False,
    record_rel: str | None = None,
    index: HashIndex | None = None,
    now: Callable[[], float] = time.time,
) -> PullResult:
    dest = Path(dest)
    skipped_snapshots: list[str] = []
    manifest = load_manifest(backend, name, skipped_snapshots)
    _check_paths(manifest, dest)
    result = PullResult(snapshot=manifest.name, skipped_snapshots=skipped_snapshots)

    wanted: list[Entry] = []
    for entry in manifest.files:
        if only and not any(fnmatch(entry.path, pat) for pat in only):
            continue
        if record_rel is not None and entry.path == record_rel and record_rel not in only:
            result.record_skipped = True
            continue
        wanted.append(entry)

    todo: list[Entry] = []
    for entry in wanted:
        local = dest / entry.path
        if local.exists():
            try:
                local_sha = (
                    index.sha256(dest, entry.path) if index is not None and local.is_file()
                    else file_sha256(local) if local.is_file() else None
                )
            except OSError as exc:
                raise StoreError(f"cannot read {local}: {exc}") from exc
            if local_sha == entry.sha256:
                result.same.append(entry.path)
                continue
            if not force or not local.is_file():
                result.differing.append(entry.path)
                continue
        todo.append(entry)

    # a database with something open beside it is never replaced, wherever dest is
    for entry in todo:
        why = _record_in_use(dest / entry.path)
        if why:
            raise StoreError(
                f"{entry.path} in {dest} looks in use ({why}). Stop whatever has it open "
                "(the scorer, `dartboard`) and try again; if nothing has it open, move the "
                f"{entry.path}-wal and {entry.path}-shm files away first"
            )

    umask = os.umask(0)
    os.umask(umask)
    temps: set[Path] = set()      # files this pull created and has not moved into place
    parts: dict[str, Path] = {}   # sha -> a file holding that content

    def make_temp(final: Path) -> Path:
        final.parent.mkdir(parents=True, exist_ok=True)
        fd, name_ = tempfile.mkstemp(dir=final.parent, prefix=f".{final.name}.", suffix=".store-part")
        os.close(fd)
        tmp = Path(name_)
        temps.add(tmp)
        os.chmod(tmp, 0o666 & ~umask)
        return tmp

    firsts: dict[str, Entry] = {}     # sha -> the entry whose temporary file is moved into place
    try:
        first: list[tuple[str, Path]] = []
        for entry in todo:
            if entry.sha256 not in parts:
                part = make_temp(dest / entry.path)
                parts[entry.sha256] = part
                firsts[entry.sha256] = entry
                first.append((object_key(entry.sha256), part))
        try:
            backend.get_many(first)
        except BackendError as exc:
            raise StoreError(f"snapshot {manifest.name}: {exc}") from exc
        for entry in todo:
            if file_sha256(parts[entry.sha256]) != entry.sha256:
                raise StoreError(f"snapshot {manifest.name}: {entry.path} came back corrupt from {backend.name}")

        for entry in todo:
            final = dest / entry.path
            if final.exists():
                kept = _kept_name(final, now())
                shutil.copy2(final, kept)
                result.replaced[entry.path] = kept.relative_to(dest).as_posix()
            part = parts[entry.sha256]
            if part in temps and firsts[entry.sha256] is entry:
                os.replace(part, final)
                temps.discard(part)
                parts[entry.sha256] = final   # later duplicates copy from the finished file
            else:
                tmp = make_temp(final)
                shutil.copyfile(part, tmp)
                os.replace(tmp, final)
                temps.discard(tmp)
            result.written.append(entry.path)
    except OSError as exc:
        raise StoreError(f"cannot write into {dest}: {exc}") from exc
    finally:
        for leftover in temps:
            leftover.unlink(missing_ok=True)
    return result


def _snapshot_names(backend: Backend) -> list[str]:
    prefix = "snapshots/"
    return sorted(k[len(prefix):-5] for k in backend.list(prefix) if k.endswith(".json"))


def verify(backend: Backend, name: str | None = None, *, deep: bool = False) -> list[str]:
    """Problems found in one snapshot (or every snapshot); [] when intact."""
    problems: list[str] = []
    if name is None:
        manifests: list[Manifest] = []
        for snap in _snapshot_names(backend):
            try:
                manifests.append(load_manifest(backend, snap))
            except StoreError as exc:
                problems.append(f"{snap}: {exc}")
    else:
        manifests = [load_manifest(backend, name)]
    try:
        have = backend.list("objects/")
    except BackendError as exc:
        return problems + [str(exc)]

    suspects: dict[str, Entry] = {}   # sha -> an entry, for the deep check
    for m in manifests:
        for e in m.files:
            key = object_key(e.sha256)
            if key not in have:
                problems.append(f"{m.name}: {e.path}: object {e.sha256[:12]} is missing")
            elif have[key] != e.size:
                problems.append(f"{m.name}: {e.path}: object is {have[key]} bytes, manifest says {e.size}")
            elif deep:
                suspects.setdefault(e.sha256, e)
    if deep and suspects:
        bad: dict[str, str] = {}
        shas = sorted(suspects)
        for i in range(0, len(shas), 200):
            batch = shas[i:i + 200]
            with tempfile.TemporaryDirectory(prefix="dartscorer-verify-") as tmp:
                pairs = [(object_key(s), Path(tmp) / s) for s in batch]
                try:
                    backend.get_many(pairs)
                except BackendError as exc:
                    for s in batch:
                        bad[s] = f"could not be downloaded ({exc})"
                    continue
                for s, (_, p) in zip(batch, pairs):
                    if file_sha256(p) != s:
                        bad[s] = "content does not match its hash"
        for m in manifests:
            for e in m.files:
                if e.sha256 in bad and have.get(object_key(e.sha256)) == e.size:
                    problems.append(f"{m.name}: {e.path}: object {e.sha256[:12]} {bad[e.sha256]}")
    return problems


def copy_snapshot(source: Backend, target: Backend, name: str) -> int:
    """Copy one snapshot's objects and manifest to another remote; returns objects copied."""
    try:
        return _copy_snapshot(source, target, name)
    except BackendError as exc:
        raise StoreError(f"cannot copy snapshot {name}: {exc}") from exc


def _copy_snapshot(source: Backend, target: Backend, name: str) -> int:
    key = snapshot_key(name)
    try:
        data = source.read(key)
    except KeyError:
        raise StoreError(f"remote {source.name} has no snapshot {name!r}") from None
    manifest = Manifest.from_bytes(data)
    if manifest.name != name:
        raise StoreError(f"snapshot filed as {name} on {source.name} says it is {manifest.name}")
    try:
        existing = target.read(key)
    except KeyError:
        existing = None
    if existing is not None:
        if existing == data:
            return 0
        raise StoreError(f"remote {target.name} already has a different snapshot named {name}")

    have = target.list("objects/")
    missing = sorted({e.sha256 for e in manifest.files if object_key(e.sha256) not in have})
    for i in range(0, len(missing), 200):
        batch = missing[i:i + 200]
        with tempfile.TemporaryDirectory(prefix="dartscorer-copy-") as tmp:
            pairs = [(object_key(s), Path(tmp) / s) for s in batch]
            source.get_many(pairs)
            for s, (_, p) in zip(batch, pairs):
                if file_sha256(p) != s:
                    raise StoreError(f"object {s} is corrupt on {source.name}; nothing was copied for it")
            target.put_many((p, k) for k, p in pairs)
    try:
        target.write(key, data)
    except FileExistsError:
        if target.read(key) != data:
            raise StoreError(f"remote {target.name} already has a different snapshot named {name}") from None
    return len(missing)


def check_remote(backend: Backend) -> list[str]:
    """Try a remote: write probe/check, read it back, list probe/. [] when it all works."""
    payload = b"dartscorer store probe\n"
    try:
        backend.write("probe/check", payload, overwrite=True)
        if backend.read("probe/check") != payload:
            return [f"{backend.name}: the probe file read back different from what was written"]
        if "probe/check" not in backend.list("probe/"):
            return [f"{backend.name}: the probe file is not in the listing of probe/"]
    except KeyError:
        return [f"{backend.name}: the probe file was written but cannot be read back"]
    except (BackendError, OSError) as exc:
        return [str(exc)]
    return []
