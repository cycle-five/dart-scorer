"""Snapshot store: file selection, hashing and manifests.

Pure and local: nothing here touches a remote.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from fnmatch import fnmatch
from pathlib import Path
from typing import Sequence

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
