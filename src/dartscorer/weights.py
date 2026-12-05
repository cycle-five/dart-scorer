"""Published weights: the training record (trained_on.json).

Light imports only: the scorer and the trainer both import this module, so it
must not pull in huggingface_hub, ultralytics, cv2 or torch at module level.
"""

import hashlib
import json
import os
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from dartscorer import config

if TYPE_CHECKING:
    from dartscorer.store import Manifest

TRAINED_ON_FORMAT = 1


class WeightsError(Exception):
    """A weights record could not be written or read."""


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
    except OSError as e:
        raise WeightsError(f"cannot read {path}: {e}") from e
    return h.hexdigest()


def write_trained_on(run_dir: Path, tips_path: Path, weights_path: Path,
                     now: float, *, known: bool = True) -> Path:
    """Write run_dir/trained_on.json: the weights' hash and the label files.

    Labels and frames come from tips.json "sources"; they are null when that
    file has none, or when known is False (a resumed run: the dataset may have
    been rebuilt since the run began).
    """
    weights_sha = file_sha256(Path(weights_path))
    try:
        with open(tips_path) as f:
            meta = json.load(f)
    except (OSError, ValueError) as e:
        raise WeightsError(f"cannot read {tips_path}: {e}") from e
    sources = meta.get("sources") if isinstance(meta, dict) else None
    if not known or not isinstance(sources, dict):
        sources = {}
    record = {
        "format": TRAINED_ON_FORMAT,
        "weights_sha256": weights_sha,
        "created": now,
        "labels": sources.get("labels"),
        "frames": sources.get("frames"),
    }
    out = Path(run_dir) / config.TRAINED_ON_NAME
    tmp = out.with_name(out.name + ".tmp")
    try:
        tmp.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        os.replace(tmp, out)
    except OSError as e:
        raise WeightsError(f"cannot write {out}: {e}") from e
    return out


def read_trained_on(run_dir: Path) -> dict | None:
    path = Path(run_dir) / config.TRAINED_ON_NAME
    try:
        text = path.read_text()
    except FileNotFoundError:
        return None
    except OSError as e:
        raise WeightsError(f"cannot read {path}: {e}") from e
    try:
        rec = json.loads(text)
    except ValueError as e:
        raise WeightsError(f"{path} is not JSON: {e}") from e
    if not isinstance(rec, dict) or rec.get("format") != TRAINED_ON_FORMAT:
        raise WeightsError(f"{path} is not a format {TRAINED_ON_FORMAT} record")
    return rec


VERSIONS_PATH = "versions.json"
CARD_PATH = "README.md"
MODELS = ("tip",)  # names only; models() is the lookup for the paths
INFO_FORMAT = 1
VERSIONS_FORMAT = 1


class Hub(Protocol):
    def read(self, path: str, revision: str | None = None) -> bytes: ...
    def commit(self, files: "dict[str, bytes | Path]", message: str) -> str: ...
    def tag(self, name: str, revision: str) -> None: ...
    def tags(self) -> set[str]: ...
    def download(self, path: str, revision: str, dest: Path) -> None: ...
    def head(self) -> str: ...


def models() -> dict[str, Path]:
    return {"tip": config.TIP_WEIGHTS_PATH}


def _dump(obj) -> bytes:
    return (json.dumps(obj, indent=2, sort_keys=True) + "\n").encode("utf-8")


def load_versions(hub: Hub, revision: str | None = None) -> list[dict]:
    try:
        raw = hub.read(VERSIONS_PATH, revision)
    except KeyError:
        return []
    try:
        doc = json.loads(raw.decode("utf-8"))
    except ValueError as e:
        raise WeightsError(f"{VERSIONS_PATH} is not JSON: {e}") from e
    if not isinstance(doc, dict) or doc.get("format") != VERSIONS_FORMAT \
            or not isinstance(doc.get("versions"), list):
        raise WeightsError(
            f"{VERSIONS_PATH} on the repo is not in a format this version understands")
    return doc["versions"]


def next_tag(versions: list[dict], model: str) -> str:
    n = 0
    prefix = f"{model}-v"
    for v in versions:
        tag = str(v.get("tag", ""))
        if tag.startswith(prefix) and tag[len(prefix):].isdigit():
            n = max(n, int(tag[len(prefix):]))
    return f"{prefix}{n + 1}"


def _newest_first(versions: list[dict]) -> list[dict]:
    return list(reversed(versions))


def render_card(versions: list[dict], repo_id: str) -> str:
    rows = []
    for v in _newest_first(versions):
        fr = v.get("frames")
        frames = f"{fr.get('click')} / {fr.get('play')}" if isinstance(fr, dict) else "-"
        ev = v.get("eval")
        e2e = ev.get("end_to_end") if isinstance(ev, dict) else None
        e2e_s = f"{e2e * 100:.0f}%" if isinstance(e2e, (int, float)) else "-"
        ok = "yes" if v.get("verified") else "no, see note"
        note = str(v.get("note") or "").replace("|", "/").replace("\n", " ")
        rows.append(
            f"| {v.get('tag')} | {v.get('date')} | {frames} | {e2e_s} | "
            f"{v.get('snapshot') or '-'} | {ok} | {note} |")
    newest = versions[-1]["tag"] if versions else "<tag>"
    return "\n".join([
        "---",
        "license: agpl-3.0",
        "library_name: ultralytics",
        "tags:",
        "  - object-detection",
        "  - darts",
        "---",
        "",
        "# Dart tip detector",
        "",
        "A one-class YOLO model that finds each dart in a picture of a dartboard. "
        "The one class is the point where the steel tip enters the board. "
        "The scorer turns that point into a score with the board calibration.",
        "",
        f"Project: {config.PROJECT_URL}",
        "",
        "## Use",
        "",
        f"`uv run weights pull {newest}`, then `uv run scorer`.",
        "",
        "## Licence",
        "",
        "AGPL-3.0, the licence of the ultralytics library the model is built with.",
        "",
        "## Versions",
        "",
        "Frames are click / play. End to end is the share of darts scored right "
        "on held-out frames.",
        "",
        "| tag | date | frames | end to end | snapshot | verified | note |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        *rows,
        "",
        f"This card is generated by `uv run weights publish` ({repo_id}); edits are overwritten.",
        "",
    ])


def _bad_label(path: str, snap: str) -> WeightsError:
    return WeightsError(
        f"{path} in snapshot {snap} is not the file the model was trained on "
        "(or is missing): push a snapshot before the labels change again "
        "(push, build the dataset, train, evaluate, publish)")


def check_training(trained_on: dict | None, weights_sha: str, manifest: "Manifest") -> dict:
    if trained_on is None:
        raise WeightsError(
            "these weights have no training record; publish them once with --unverified")
    labels = trained_on.get("labels")
    if not labels and isinstance(labels, (list, type(None))):
        raise WeightsError(
            "the training record does not know its label files; "
            "publish these weights once with --unverified")
    if trained_on.get("weights_sha256") != weights_sha:
        raise WeightsError(
            "trained_on.json is for other weights: retrain or re-run the "
            "evaluation for the file being published")
    if not isinstance(labels, list) or not all(
            isinstance(x, dict) and isinstance(x.get("path"), str)
            and isinstance(x.get("sha256"), str) for x in labels):
        raise WeightsError(
            "the training record's label list is malformed; "
            "publish these weights once with --unverified")
    have = {e.path: e.sha256 for e in manifest.files}
    for lab in labels:
        path = str(lab.get("path"))
        if os.path.isabs(path) or have.get(path) != lab.get("sha256"):
            raise _bad_label(path, manifest.name)
    frames = trained_on.get("frames")
    return frames if isinstance(frames, dict) else {"click": None, "play": None}


def load_eval(path: Path, weights_path: Path, weights_sha: str) -> dict:
    fix = f"uv run python scripts/eval_tip.py --json {path}"
    try:
        doc = json.loads(Path(path).read_text())
        eval_mtime = os.path.getmtime(path)
        weights_mtime = os.path.getmtime(weights_path)
    except FileNotFoundError:
        raise WeightsError(f"no evaluation at {path}: run {fix}") from None
    except (OSError, ValueError) as e:
        raise WeightsError(f"cannot read the evaluation {path} ({e}): run {fix}") from e
    if not isinstance(doc, dict) or doc.get("format") != 1 \
            or not isinstance(doc.get("metrics"), dict):
        raise WeightsError(f"{path} is not a format 1 evaluation: run {fix}")
    if doc.get("weights_sha256") != weights_sha:
        raise WeightsError(f"{path} is for other weights: run {fix}")
    if eval_mtime < weights_mtime:
        raise WeightsError(f"{path} is older than the weights: run {fix}")
    return doc["metrics"]


@dataclass(frozen=True)
class Published:
    tag: str
    sha256: str
    repaired: bool
    info_error: str | None = None


def write_info(weights_path: Path, version: dict) -> None:
    out = Path(weights_path).with_name(config.WEIGHTS_INFO_NAME)
    info = {
        "format": INFO_FORMAT,
        "tag": version.get("tag"),
        "sha256": version.get("sha256"),
        "snapshot": version.get("snapshot"),
        "manifest_sha256": version.get("manifest_sha256"),
        "verified": bool(version.get("verified")),
    }
    tmp = out.with_name(out.name + ".tmp")
    try:
        tmp.write_bytes(_dump(info))
        os.replace(tmp, out)
    except OSError as e:
        raise WeightsError(f"cannot write {out}: {e}") from e


def publish(hub: Hub, model: str, weights_path: Path, *, manifest: "Manifest | None",
            run_dir: Path, eval_path: Path, note: str = "", unverified: bool = False,
            repo_id: str, now: float) -> Published:
    if model not in models():
        raise WeightsError(f"unknown model {model!r}; known: {', '.join(models())}")
    weights_path = Path(weights_path)
    fd, copy_name = tempfile.mkstemp(prefix="weights-", suffix=".pt")
    os.close(fd)
    copy = Path(copy_name)
    try:
        try:
            shutil.copyfile(weights_path, copy)
        except OSError as e:
            raise WeightsError(f"cannot read {weights_path}: {e}") from e
        return _publish(hub, model, weights_path, copy, manifest, run_dir,
                        eval_path, note, unverified, repo_id, now)
    finally:
        try:
            copy.unlink()
        except OSError:
            pass


def _publish(hub, model, weights_path, copy, manifest, run_dir, eval_path,
             note, unverified, repo_id, now) -> Published:
    sha = file_sha256(copy)
    metrics = load_eval(eval_path, weights_path, sha)
    trained_on = read_trained_on(run_dir)
    if unverified:
        frames = None
        if trained_on is not None and trained_on.get("weights_sha256") == sha \
                and isinstance(trained_on.get("frames"), dict):
            frames = trained_on["frames"]
    else:
        if manifest is None:
            raise WeightsError(
                "--snapshot is required: name the snapshot that holds the labels "
                "the model was trained on (or publish with --unverified)")
        frames = check_training(trained_on, sha, manifest)
    versions = load_versions(hub)
    for v in versions:
        if v.get("sha256") == sha:
            if v["tag"] in hub.tags():
                raise WeightsError(f"these weights are already published as {v['tag']}")
            hub.tag(v["tag"], hub.head())
            return Published(v["tag"], sha, True, _try_info(weights_path, v))
    tag = next_tag(versions, model)
    version = {
        "tag": tag,
        "model": model,
        "date": time.strftime("%Y-%m-%d", time.gmtime(now)),
        "sha256": sha,
        "snapshot": manifest.name if manifest is not None else None,
        "manifest_sha256": manifest.digest() if manifest is not None else None,
        "verified": not unverified,
        "frames": frames,
        "eval": metrics,
        "note": note,
    }
    versions = versions + [version]
    revision = hub.commit(
        {f"{model}/best.pt": copy,
         VERSIONS_PATH: _dump({"format": VERSIONS_FORMAT, "versions": versions}),
         CARD_PATH: render_card(versions, repo_id).encode("utf-8")},
        f"Publish {tag}")
    hub.tag(tag, revision)
    return Published(tag, sha, False, _try_info(weights_path, version))


def _try_info(weights_path: Path, version: dict) -> str | None:
    try:
        write_info(weights_path, version)
    except WeightsError as e:
        return str(e)
    return None


def pull(hub: Hub, tag: str, dest: Path, *, now: float, shown=str) -> Path | None:
    dest = Path(dest)
    try:
        versions = load_versions(hub, tag)
    except KeyError:
        versions = []
    version = next((v for v in versions if v.get("tag") == tag), None)
    if version is None:
        known = sorted(hub.tags())
        raise WeightsError(
            f"unknown tag {tag!r}; known tags: {', '.join(known) if known else '(none)'}")
    model = tag.rsplit("-v", 1)[0]
    if model not in models():
        raise WeightsError(f"{tag} is for the model {model!r}, which this project does not know")
    if dest.exists() and file_sha256(dest) == version["sha256"]:
        write_info(dest, version)
        return None
    tmp = None
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=dest.parent, prefix=".", suffix=".download")
        os.close(fd)
        tmp = Path(name)
        try:
            hub.download(f"{model}/best.pt", tag, tmp)
        except KeyError:
            raise WeightsError(f"{tag} has no {model}/best.pt") from None
        if file_sha256(tmp) != version["sha256"]:
            raise WeightsError(
                f"the download for {tag} does not match its recorded hash; nothing was changed")
        os.chmod(tmp, 0o644)
        kept = None
        if dest.exists():
            stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(now))
            kept = dest.with_name(f"{dest.stem}.{stamp}{dest.suffix}")
            n = 0
            while kept.exists():
                n += 1
                kept = dest.with_name(f"{dest.stem}.{stamp}-{n}{dest.suffix}")
            shutil.copy2(dest, kept)
        os.replace(tmp, dest)
        tmp = None
    except OSError as e:
        raise WeightsError(f"cannot pull {tag} to {shown(dest)}: {e}") from e
    finally:
        if tmp is not None:
            try:
                tmp.unlink()
            except OSError:
                pass
    write_info(dest, version)
    return kept


def which(hub: Hub, paths: dict[str, Path]) -> dict[str, str | None]:
    versions = load_versions(hub)
    out: dict[str, str | None] = {}
    for model, path in paths.items():
        try:
            sha = file_sha256(path)
        except WeightsError:
            out[model] = None
            continue
        out[model] = next((v["tag"] for v in versions
                           if v.get("model") == model and v.get("sha256") == sha), None)
    return out


_NOT_FOUND = {"EntryNotFoundError", "RemoteEntryNotFoundError", "RevisionNotFoundError"}


class HFHub:
    """The Hub interface over one Hugging Face model repo.

    huggingface_hub is imported only here, when an api is not injected and when
    an operation needs its classes; errors are recognised by class name so that
    the module imports without it.
    """

    def __init__(self, repo_id: str, *, api=None):
        self.repo_id = repo_id
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi()
        self.api = api

    def _fail(self, exc: BaseException) -> WeightsError:
        names = {c.__name__ for c in type(exc).__mro__}
        status = getattr(getattr(exc, "response", None), "status_code", None)
        what = f"Hugging Face repo {self.repo_id}"
        if "RepositoryNotFoundError" in names:
            return WeightsError(
                f"{what} was not found or is not visible to you: check the repo id "
                f"(HF_REPO_ID in config.py) and run `hf auth login` if it is private")
        if status in (401, 403):
            return WeightsError(
                f"{what} refused the request ({status}): run `hf auth login` with a "
                "token that can write to it")
        return WeightsError(f"{what}: {exc}")

    def _call(self, fn, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            raise self._fail(exc) from exc

    def _fetch(self, path: str, revision: str | None) -> str:
        try:
            return self.api.hf_hub_download(
                self.repo_id, path, revision=revision, repo_type="model")
        except Exception as exc:
            names = {c.__name__ for c in type(exc).__mro__}
            if names & _NOT_FOUND and "LocalEntryNotFoundError" not in names:
                raise KeyError(path) from exc
            raise self._fail(exc) from exc

    def read(self, path: str, revision: str | None = None) -> bytes:
        return Path(self._fetch(path, revision)).read_bytes()

    def download(self, path: str, revision: str, dest: Path) -> None:
        shutil.copyfile(self._fetch(path, revision), dest)

    def commit(self, files: "dict[str, bytes | Path]", message: str) -> str:
        from huggingface_hub import CommitOperationAdd
        ops = [CommitOperationAdd(path_in_repo=name,
                                  path_or_fileobj=data if isinstance(data, bytes) else str(data))
               for name, data in files.items()]
        info = self._call(self.api.create_commit, self.repo_id, operations=ops,
                          commit_message=message, repo_type="model")
        return info.oid

    def tag(self, name: str, revision: str) -> None:
        self._call(self.api.create_tag, self.repo_id, tag=name, revision=revision,
                   repo_type="model")

    def _refs(self):
        return self._call(self.api.list_repo_refs, self.repo_id, repo_type="model")

    def tags(self) -> set[str]:
        return {t.name for t in self._refs().tags}

    def head(self) -> str:
        for b in self._refs().branches:
            if b.name == "main" and b.target_commit:
                return b.target_commit
        raise KeyError("main")


def describe_local(weights_path: "str | Path") -> str:
    """The published tag of the weights file, or "unpublished weights". Never raises, never networks."""
    try:
        path = Path(weights_path)
        info = json.loads(path.with_name(config.WEIGHTS_INFO_NAME).read_text())
        tag = info.get("tag")
        if isinstance(info, dict) and isinstance(tag, str) and tag \
                and info.get("sha256") == file_sha256(path):
            return tag
    except Exception:
        pass
    return "unpublished weights"
