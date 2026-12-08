"""``uv run weights``: publish, list, pull and identify the published model weights."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Callable, Sequence

from dartscorer import config, weights
from dartscorer.store import StoreError, load_manifest
from dartscorer.storebackends import BackendError, load_remotes
from dartscorer.weights import WeightsError


class _Usage(Exception):
    """The command line asks for something that cannot be done as given."""


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="weights", description="Published model weights.")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("publish", help="publish the local weights as the next version")
    s.add_argument("model")
    s.add_argument("--snapshot", metavar="NAME")
    s.add_argument("--on", metavar="REMOTE")
    s.add_argument("--note", default="")
    s.add_argument("--unverified", action="store_true")
    s.add_argument("--eval", dest="eval_path", metavar="PATH")

    sub.add_parser("list", help="published versions, newest first")

    s = sub.add_parser("pull", help="fetch one version's weights")
    s.add_argument("tag")

    sub.add_parser("which", help="which published version the local weights are")

    s = sub.add_parser("scrub", help="remove this machine's paths from the local weights file")
    s.add_argument("model")
    return p


def _shown(path: Path) -> str:
    try:
        return Path(path).relative_to(config.PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def _model_path(model: str) -> Path:
    known = weights.models()
    if model not in known:
        raise _Usage(f"unknown model {model!r}; known: {', '.join(known)}")
    return known[model]


def main(
    argv: Sequence[str] | None = None,
    *,
    hub=None,
    remotes_path: Path | None = None,
    out: Callable[[str], None] = print,
) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else 2
    remotes_path = Path(config.STORE_REMOTES_PATH if remotes_path is None else remotes_path)
    try:
        if hub is None and args.command != "scrub":
            if not config.HF_REPO_ID:
                raise _Usage("no Hugging Face repo is set: put its id in HF_REPO_ID in "
                             "src/dartscorer/config.py (see docs/weights.md)")
            hub = weights.HFHub(config.HF_REPO_ID)
        return _run(args, hub, remotes_path, out)
    except _Usage as exc:
        out(str(exc))
        return 2
    except (WeightsError, StoreError, BackendError, OSError) as exc:
        out(str(exc))
        return 1


def _manifest(args, remotes_path: Path):
    remotes, default = load_remotes(remotes_path)
    name = args.on or (default[0] if default else None)
    if name is None:
        raise _Usage("no --on given and no default remote in the remotes file")
    if name not in remotes:
        raise _Usage(f"no remote named {name!r}; remotes that exist: "
                     + (", ".join(sorted(remotes)) or "none"))
    return load_manifest(remotes[name], args.snapshot)


def _run(args, hub, remotes_path: Path, out) -> int:
    cmd = args.command

    if cmd == "publish":
        weights_path = _model_path(args.model)
        if not args.unverified and not args.snapshot:
            raise _Usage("--snapshot NAME is required: name the snapshot that holds the "
                         "labels the model was trained on (or publish with --unverified)")
        if not Path(weights_path).is_file():
            raise WeightsError(f"no weights file at {_shown(weights_path)}")
        manifest = _manifest(args, remotes_path) if args.snapshot else None
        run_dir = Path(weights_path).parent.parent
        eval_path = Path(args.eval_path) if args.eval_path else run_dir / config.EVAL_JSON_NAME
        done = weights.publish(
            hub, args.model, weights_path, manifest=manifest, run_dir=run_dir,
            eval_path=eval_path, note=args.note, unverified=args.unverified,
            repo_id=config.HF_REPO_ID or "(test)", now=time.time())
        if done.repaired:
            out(f"Tagged {done.tag} (the upload was already there)")
        else:
            out(f"Published {done.tag} ({done.sha256[:12]}) to {config.HF_REPO_ID or '(test)'}")
        if done.info_error:
            out(f"weights.json: not written ({done.info_error})")
        return 0

    if cmd == "list":
        versions = weights.load_versions(hub)
        if not versions:
            out("No versions published.")
        for v in reversed(versions):
            ev = v.get("eval")
            e2e = ev.get("end_to_end") if isinstance(ev, dict) else None
            share = f"{e2e * 100:.1f}%" if isinstance(e2e, (int, float)) else "-"
            out(f"{v.get('tag')}  {v.get('date')}  {share} end to end  "
                f"{v.get('snapshot') or '-'}  {'verified' if v.get('verified') else 'unverified'}")
        return 0

    if cmd == "pull":
        model = args.tag.rsplit("-v", 1)[0]
        dest = _model_path(model)
        had = Path(dest).is_file() and weights.file_sha256(dest) in {
            v.get("sha256") for v in weights.load_versions(hub, args.tag)
            if v.get("tag") == args.tag}
        warnings: list[str] = []
        kept = weights.pull(hub, args.tag, dest, now=time.time(), shown=_shown,
                            warn=warnings.append)
        if had:
            out(f"Already have {args.tag} at {_shown(dest)}")
        else:
            out(f"Pulled {args.tag} to {_shown(dest)}")
            if kept is not None:
                out(f"Kept the old weights as {kept.name}")
        for w in warnings:
            out(f"weights.json: not written ({w})")
        return 0

    if cmd == "scrub":
        path = _model_path(args.model)
        if not Path(path).is_file():
            raise WeightsError(f"no weights file at {_shown(path)}")
        kept = weights.scrub_checkpoint(path, now=time.time())
        if kept is None:
            out(f"Nothing to scrub in {_shown(path)}")
        else:
            eval_path = Path(path).parent.parent / config.EVAL_JSON_NAME
            out(f"Scrubbed {_shown(path)}; kept the old file as {kept.name}. "
                f"Evaluate again: uv run python scripts/eval_tip.py --json {_shown(eval_path)}")
        return 0

    if cmd == "which":
        paths = weights.models()
        tags = weights.which(hub, paths)
        for model, path in paths.items():
            if not Path(path).is_file():
                state = "no weights file"
            else:
                state = tags.get(model) or "unpublished"
            out(f"{model}  {_shown(path)}  {state}")
        return 0

    raise _Usage(f"unknown command {cmd!r}")
