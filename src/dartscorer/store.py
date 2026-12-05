"""Snapshot store: file selection, hashing and manifests.

Selection, hashing and manifests are pure and local; push, status and list
talk to the backends they are given, and only ever add keys.
"""

from __future__ import annotations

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
from pathlib import Path
from typing import Callable, Sequence
from urllib.parse import quote

from dartscorer.storebackends import Backend, BackendError

MANIFEST_FORMAT = 1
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
            return cls(
                name=str(doc["name"]),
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


def select(root: Path, include: Sequence[str], exclude: Sequence[str]) -> list[str]:
    """Root-relative posix paths of the regular files the rules pick, sorted."""
    root = Path(root)
    found: set[str] = set()
    for pattern in include:
        for match in root.glob(pattern):
            if match.is_symlink():
                continue
            if match.is_dir():
                for dirpath, dirnames, filenames in os.walk(match, followlinks=False):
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
    record_error: str | None = None
    errors: dict[str, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.errors and not self.changed and self.record_error is None


def _is_write_once(rel: str, write_once: Sequence[str]) -> bool:
    return rel.lower().endswith(tuple(s.lower() for s in write_once))


def _split_settled(
    root: Path, selected: Sequence[str], write_once: Sequence[str], settle_seconds: float,
    now: Callable[[], float],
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
            continue  # vanished since the selection
        (unsettled if mtime > cutoff else settled).append(rel)
    return settled, others, unsettled


def _missing_objects(backend: Backend, wanted: dict[str, tuple[Path, int]]) -> list[tuple[str, Path, int]]:
    have = backend.list("objects/")
    return [(sha, p, size) for sha, (p, size) in sorted(wanted.items()) if object_key(sha) not in have]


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
    now: Callable[[], float] = time.time,
) -> PushResult:
    root = Path(root)
    index = index if index is not None else HashIndex(None)
    name = snapshot_name(now(), label)
    result = PushResult(name=name)
    selected = select(root, include, exclude)
    settled, others, result.unsettled = _split_settled(root, selected, write_once, settle_seconds, now)

    with tempfile.TemporaryDirectory(prefix="dartscorer-store-") as tmp:
        tmp_root = Path(tmp)
        entries: dict[str, Entry] = {}
        objects: dict[str, tuple[Path, int]] = {}   # sha -> (file to upload, size)
        stats: dict[str, tuple[int, int]] = {}      # write-once rel -> (size, mtime_ns) when hashed

        for rel in others:
            copy = tmp_root / "files" / rel
            copy.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.copy2(root / rel, copy)
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise StoreError(f"cannot copy {rel}: {exc}") from exc
            sha = file_sha256(copy)
            size = copy.stat().st_size
            entries[rel] = Entry(rel, sha, size)
            objects.setdefault(sha, (copy, size))

        if record_path is not None and Path(record_path).exists():
            rel = Path(record_path).resolve().relative_to(root.resolve()).as_posix()
            copy = tmp_root / "record" / rel
            copy.parent.mkdir(parents=True, exist_ok=True)
            try:
                backup_record(Path(record_path), copy)
            except StoreError as exc:
                result.record_error = str(exc)
            else:
                sha = file_sha256(copy)
                size = copy.stat().st_size
                entries[rel] = Entry(rel, sha, size)
                objects.setdefault(sha, (copy, size))

        for rel in settled:
            path = root / rel
            try:
                st = path.stat()
                sha = index.sha256(root, rel)
            except OSError:
                continue
            stats[rel] = (st.st_size, st.st_mtime_ns)
            entries[rel] = Entry(rel, sha, st.st_size)
            objects.setdefault(sha, (path, st.st_size))

        for backend in backends:
            result.sent_files[backend.name] = 0
            result.sent_bytes[backend.name] = 0
            try:
                missing = _missing_objects(backend, objects)
                backend.put_many((p, object_key(sha)) for sha, p, _ in missing)
                result.sent_files[backend.name] = len(missing)
                result.sent_bytes[backend.name] = sum(size for _, _, size in missing)
            except BackendError as exc:
                result.errors[backend.name] = str(exc)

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


def list_snapshots(backend: Backend) -> list[Manifest]:
    found: list[Manifest] = []
    for key in sorted(backend.list("snapshots/")):
        if not key.endswith(".json"):
            continue
        try:
            found.append(Manifest.from_bytes(backend.read(key)))
        except (StoreError, KeyError):
            continue
    return sorted(found, key=lambda m: m.name, reverse=True)
