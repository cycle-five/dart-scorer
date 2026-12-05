"""``uv run store``: push, list, status, pull, verify, copy and check snapshots."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Callable, Sequence

from dartscorer import config
from dartscorer.store import (
    HashIndex, RECORD_REL, StoreError, check_remote, copy_snapshot, list_snapshots, load_manifest,
    pull, push, status, verify,
)
from dartscorer.storebackends import Backend, BackendError, load_remotes

_UNITS = ("B", "kB", "MB", "GB", "TB")
_STATUS_PATHS = 20


class _Usage(Exception):
    """The command line names something that does not exist."""


def fmt_size(n: int) -> str:
    if n < 1000:
        return f"{n} B"
    value = float(n)
    unit = 0
    while value >= 1000 and unit < len(_UNITS) - 1:
        value /= 1000
        unit += 1
    return f"{value:.1f} {_UNITS[unit]}"


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="store", description="Snapshot store for the project's data.")
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("check", help="try remotes: write, read back and list a probe file")
    c.add_argument("names", nargs="*", metavar="NAME")

    s = sub.add_parser("push", help="upload what the remotes lack, then write the snapshot")
    s.add_argument("--to", nargs="+", action="extend", metavar="NAME")
    s.add_argument("--label")
    s.add_argument("--note", default="")

    s = sub.add_parser("list", help="snapshots on a remote, newest first")
    s.add_argument("--on", metavar="NAME")

    s = sub.add_parser("status", help="what a push would send now")
    s.add_argument("--on", metavar="NAME")

    s = sub.add_parser("pull", help="fetch a snapshot's files")
    s.add_argument("snapshot")
    s.add_argument("--from", dest="source", metavar="NAME")
    s.add_argument("--only", nargs="+", action="extend", default=[], metavar="GLOB")
    s.add_argument("--into", metavar="DIR")
    s.add_argument("--force", action="store_true")

    s = sub.add_parser("verify", help="check a snapshot's objects are present and right")
    s.add_argument("--on", metavar="NAME")
    s.add_argument("--deep", action="store_true")
    s.add_argument("snapshot", nargs="?")

    s = sub.add_parser("copy", help="copy a snapshot from one remote to another")
    s.add_argument("snapshot")
    s.add_argument("--from", dest="source", required=True, metavar="NAME")
    s.add_argument("--to", dest="target", required=True, metavar="NAME")
    return p


def _known(remotes: dict[str, Backend]) -> str:
    return "remotes that exist: " + (", ".join(sorted(remotes)) or "none")


def _pick(remotes: dict[str, Backend], name: str) -> Backend:
    if name not in remotes:
        raise _Usage(f"no remote named {name!r}; {_known(remotes)}")
    return remotes[name]


def _pick_one(remotes: dict[str, Backend], default: list[str], name: str | None) -> Backend:
    if name is not None:
        return _pick(remotes, name)
    if not default:
        raise _Usage(f"no remote given and no default in the remotes file; {_known(remotes)}")
    return remotes[default[0]]


def main(
    argv: Sequence[str] | None = None,
    *,
    root: Path | None = None,
    remotes_path: Path | None = None,
    index_path: Path | None = None,
    out: Callable[[str], None] = print,
) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 2
    default_root = root is None
    root = Path(config.PROJECT_ROOT if root is None else root)
    remotes_path = Path(config.STORE_REMOTES_PATH if remotes_path is None else remotes_path)
    index_path = Path(config.STORE_INDEX_PATH if index_path is None else index_path)
    try:
        remotes, default = load_remotes(remotes_path)
        return _run(args, root, default_root, index_path, remotes, default, out)
    except _Usage as exc:
        out(str(exc))
        return 2
    except (StoreError, BackendError, OSError) as exc:
        out(str(exc))
        return 1


def _run(args, root, default_root, index_path, remotes, default, out) -> int:
    cmd = args.command

    if cmd == "check":
        names = args.names or sorted(remotes)
        picked = [(name, _pick(remotes, name)) for name in names]   # every name is known before any is tried
        bad = 0
        for name, backend in picked:
            problems = check_remote(backend)
            if problems:
                bad += 1
                out("\n".join(problems) if all(p.startswith(name) for p in problems)
                    else "\n".join(f"{name}: {p}" for p in problems))
            else:
                out(f"{name}: ok")
        return 1 if bad else 0

    if cmd == "push":
        names = list(dict.fromkeys(args.to if args.to else default))
        if not names:
            raise _Usage(f"no --to given and no default in the remotes file; {_known(remotes)}")
        backends = [_pick(remotes, n) for n in names]
        record = config.RECORD_DB_PATH if default_root else root / RECORD_REL
        result = push(
            root, backends,
            include=config.STORE_INCLUDE, exclude=config.STORE_EXCLUDE,
            label=args.label, note=args.note, record_path=record,
            index=HashIndex(index_path),
            settle_seconds=config.STORE_SETTLE_SECONDS,
            write_once=config.STORE_WRITE_ONCE_SUFFIXES,
            batch_bytes=config.STORE_BATCH_BYTES,
        )
        for b in backends:
            out(f"{b.name}: sent {result.sent_files.get(b.name, 0)} files, "
                f"{fmt_size(result.sent_bytes.get(b.name, 0))}")
        if result.manifest is not None:
            m = result.manifest
            out(f"Snapshot {m.name} ({len(m.files)} files, {fmt_size(m.total_size)})")
        if result.unsettled:
            out(f"{len(result.unsettled)} new pictures left for the next snapshot")
        for rel in result.changed:
            out(f"changed while being sent, left out of the snapshot: {rel}")
        for rel in result.unreadable:
            out(f"unreadable, left out of the snapshot: {rel}")
        if result.record_error:
            out(f"record: {result.record_error}")
        for name, err in result.errors.items():
            out(f"{name}: {err}")
        return 0 if result.ok else 1

    if cmd == "list":
        backend = _pick_one(remotes, default, args.on)
        skipped: list[str] = []
        found = list_snapshots(backend, skipped)
        for snap in skipped:
            out(f"{backend.name}: snapshot {snap} is unreadable, skipped")
        if not found:
            out(f"No snapshots on {backend.name}.")
        for m in found:
            out(f"{m.name}  {len(m.files)} files  {fmt_size(m.total_size)}  {m.note}")
        return 0

    if cmd == "status":
        backend = _pick_one(remotes, default, args.on)
        pending = status(
            root, backend, include=config.STORE_INCLUDE, exclude=config.STORE_EXCLUDE,
            index=HashIndex(index_path), settle_seconds=config.STORE_SETTLE_SECONDS,
            write_once=config.STORE_WRITE_ONCE_SUFFIXES,
        )
        out(f"{len(pending)} files, {fmt_size(sum(e.size for e in pending))} to send to {backend.name}")
        for e in pending[:_STATUS_PATHS]:
            out(f"  {e.path}")
        if len(pending) > _STATUS_PATHS:
            out(f"  ... and {len(pending) - _STATUS_PATHS} more")
        return 0

    if cmd == "pull":
        backend = _pick_one(remotes, default, args.source)
        dest = Path(args.into) if args.into is not None else root
        into_project = args.into is None or dest.resolve() == root.resolve()
        record_rel = RECORD_REL if into_project else None
        result = pull(
            backend, args.snapshot, dest, only=args.only, force=args.force,
            record_rel=record_rel, index=HashIndex(index_path) if into_project else None,
        )
        out(f"Pulled snapshot {result.snapshot} from {backend.name}")
        for snap in result.skipped_snapshots:
            out(f"{backend.name}: snapshot {snap} is unreadable, skipped")
        out(f"{len(result.written)} files written, {len(result.same)} unchanged")
        for rel, kept in result.replaced.items():
            out(f"{rel}: replaced; the old file is kept as {kept}")
        for rel in result.differing:
            out(f"{rel}: differs, left alone (use --force to replace it; the old file is kept)")
        if result.record_skipped:
            out(f"The dart record was not restored. Ask for it by name: --only {record_rel}")
        return 0 if result.ok else 1

    if cmd == "verify":
        backend = _pick_one(remotes, default, args.on)
        problems = verify(backend, args.snapshot, deep=args.deep)
        if problems:
            for p in problems:
                out(p)
            return 1
        count = 1 if args.snapshot else len([k for k in backend.list("snapshots/") if k.endswith(".json")])
        if count == 0:
            out(f"No snapshots on {backend.name}.")
            return 0
        out(f"{backend.name}: {count} snapshots intact")
        return 0

    if cmd == "copy":
        source = _pick(remotes, args.source)
        target = _pick(remotes, args.target)
        name = load_manifest(source, args.snapshot).name
        n = copy_snapshot(source, target, name)
        out(f"Copied snapshot {name} from {source.name} to {target.name} ({n} objects sent)")
        return 0

    raise _Usage(f"unknown command {cmd!r}")  # unreachable: argparse requires one
