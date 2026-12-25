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
from typing import TYPE_CHECKING, Callable, Protocol, Sequence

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


def tips_record(raw: bytes) -> tuple[str, dict]:
    """(SHA-256 of tips.json, its "sources" dict or {}) from the file's bytes."""
    try:
        meta = json.loads(raw)
    except ValueError as e:
        raise WeightsError(f"tips.json is not JSON: {e}") from e
    sources = meta.get("sources") if isinstance(meta, dict) else None
    return hashlib.sha256(raw).hexdigest(), sources if isinstance(sources, dict) else {}


def write_trained_on(run_dir: Path, tips_path: Path, weights_path: Path,
                     now: float, *, known: bool = True,
                     sources: dict | None = None,
                     dataset_sha256: str | None = None) -> Path:
    """Write run_dir/trained_on.json: the weights' hash, the label files, the dataset.

    sources and dataset_sha256 are what tips.json held when training STARTED
    (tips_record). If tips.json differs now (the dataset was rebuilt while the
    model trained) labels and frames are null; the recorded hash stays the
    start one, so an evaluation of the rebuilt dataset does not match it. Without
    them (the old call form) tips.json is read now. Labels, frames and the hash
    are null when known is False (a resumed run) or tips.json has no sources.
    """
    weights_sha = file_sha256(Path(weights_path))
    try:
        raw = Path(tips_path).read_bytes()
    except OSError as e:
        raise WeightsError(f"cannot read {tips_path}: {e}") from e
    now_sha, now_sources = tips_record(raw)
    if dataset_sha256 is None:
        dataset_sha256, sources = now_sha, now_sources
    elif now_sha != dataset_sha256:
        sources = {}
    if not known or not isinstance(sources, dict):
        sources = {}
    if not known:
        dataset_sha256 = None
    frames = sources.get("frames")
    if isinstance(frames, dict) and sources.get("include_unverified") is True:
        frames = {**frames, "include_unverified": True}
    record = {
        "format": TRAINED_ON_FORMAT,
        "weights_sha256": weights_sha,
        "created": now,
        "dataset_sha256": dataset_sha256,
        "labels": sources.get("labels"),
        "frames": frames,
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
    def commit(self, files: "dict[str, bytes | Path]", message: str,
               parent: str | None) -> str: ...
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
    for i, v in enumerate(doc["versions"]):
        if not isinstance(v, dict) or not all(
                isinstance(v.get(k), str) for k in ("tag", "model", "sha256")):
            raise WeightsError(
                f"{VERSIONS_PATH} on the repo has a malformed entry (number {i + 1}): "
                "it needs a tag, a model and a sha256")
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
    starred = False
    for v in _newest_first(versions):
        fr = v.get("frames")
        frames = (f"{fr.get('click')} / {fr.get('play')} / {fr.get('auto', 0)}"
                  if isinstance(fr, dict) else "-")
        if isinstance(fr, dict) and fr.get("include_unverified") is True:
            frames += " *"
            starred = True
        ev = v.get("eval")
        e2e = ev.get("end_to_end") if isinstance(ev, dict) else None
        e2e_s = f"{e2e * 100:.0f}%" if isinstance(e2e, (int, float)) else "-"
        note = str(v.get("note") or "").replace("|", "/").replace("\n", " ")
        if v.get("verified"):
            ok, snap = "yes", v.get("snapshot") or "-"
        else:
            ok, snap = ("no, see note" if note else "no"), "unchecked"
        rows.append(
            f"| {v.get('tag')} | {v.get('date')} | {frames} | {e2e_s} | "
            f"{snap} | {ok} | {note} |")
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
        "Training frames are the frames of the training split, counted as "
        "click / play / auto. "
        "End to end is the share of darts scored right on held-out frames. "
        "Auto counts pictures labelled by the previous tip model and checked by Claude, "
        "not by a person; no test picture is one.",
        "",
        "| tag | date | training frames (click / play / auto) | end to end | snapshot | verified | note |",
        "| --- | --- | --- | --- | --- | --- | --- |",
        *rows,
        "",
        *(["\\* includes frames whose tips were not clicked by a person", ""]
          if starred else []),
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
    frames = clean_frames(trained_on.get("frames"))
    if frames is None:
        raise WeightsError(
            "the training record's frame counts are malformed; "
            "publish these weights once with --unverified")
    return frames


def clean_frames(frames) -> dict | None:
    """{"click": int, "play": int} (plus "auto": int when there is one, and
    include_unverified when true), or None."""
    def whole(x):
        return isinstance(x, int) and not isinstance(x, bool)
    if not isinstance(frames, dict) or not whole(frames.get("click")) \
            or not whole(frames.get("play")):
        return None
    out = {"click": frames["click"], "play": frames["play"]}
    if "auto" in frames:   # only a dataset that used automatic labels has it
        if not whole(frames["auto"]):
            return None
        out["auto"] = frames["auto"]
    if frames.get("include_unverified") is True:
        out["include_unverified"] = True
    return out


METRIC_KEYS = ("darts", "found", "false_detections", "frames_exact",
               "tip_error_px_median", "tip_error_px_p90", "tip_error_mm_median",
               "tip_error_mm_p90", "scored_right", "scored_known", "end_to_end")


def load_eval(path: Path, weights_path: Path, weights_sha: str) -> dict:
    """The evaluation for these weights: {"metrics": known keys only, "dataset_sha256": ...}."""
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
    if doc.get("split") != "test":
        raise WeightsError(
            f"{path} is an evaluation on the {doc.get('split')!r} split; publishing needs "
            f"the test split: run {fix} (without --split)")
    metrics = {}
    for key in METRIC_KEYS:
        if key not in doc["metrics"]:
            continue
        value = doc["metrics"][key]
        if value is not None and (isinstance(value, bool)
                                  or not isinstance(value, (int, float))):
            raise WeightsError(
                f"metric {key!r} in {path} is not a number: run {fix}")
        metrics[key] = value
    ds = doc.get("dataset_sha256")
    return {"metrics": metrics, "dataset_sha256": ds if isinstance(ds, str) else None}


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


_SCAN_CHUNK = 1 << 22


def private_strings() -> list[str]:
    """What must not be in a published file: the home directory, the project
    directory (as written and resolved) and the login name as a path component."""
    out: list[str] = []
    home = Path.home()
    # most specific first: the project usually sits under the home directory
    for text in (str(config.PROJECT_ROOT), str(Path(config.PROJECT_ROOT).resolve()),
                 str(home), f"/{home.name}/" if home.name else ""):
        if len(text.strip("/")) >= 1 and text not in out:
            out.append(text)
    return out


def _kind(needle: str) -> str:
    home = str(Path.home())
    if needle == home:
        return "home directory"
    if needle in (str(config.PROJECT_ROOT), str(Path(config.PROJECT_ROOT).resolve())):
        return "project directory"
    if needle == f"/{Path.home().name}/":
        return "user name"
    return "private string"


def find_private(path: Path, needles) -> str | None:
    """The first needle found in the file's bytes, else None. Read in chunks that overlap."""
    encoded = [(n, n.encode("utf-8")) for n in needles if n]
    if not encoded:
        return None
    keep = max(len(b) for _, b in encoded) - 1
    tail = b""
    try:
        with open(path, "rb") as f:
            while chunk := f.read(_SCAN_CHUNK):
                buf = tail + chunk
                for name, raw in encoded:
                    if raw in buf:
                        return name
                tail = buf[-keep:] if keep > 0 else b""
    except OSError as e:
        raise WeightsError(f"cannot read {path}: {e}") from e
    return None


_default_private_strings = private_strings


def _leak_error(model: str, kind: str) -> WeightsError:
    return WeightsError(
        f"the weights file contains a path from this machine ({kind}); "
        f"run: uv run weights scrub {model}, then evaluate again")


def publish(hub: Hub, model: str, weights_path: Path, *, manifest: "Manifest | None",
            run_dir: Path, eval_path: Path, note: str = "", unverified: bool = False,
            repo_id: str, now: float,
            private_strings: Sequence[str] | None = None) -> Published:
    if model not in models():
        raise WeightsError(f"unknown model {model!r}; known: {', '.join(models())}")
    weights_path = Path(weights_path)
    needles = list(private_strings) if private_strings is not None \
        else _default_private_strings()
    fd, copy_name = tempfile.mkstemp(prefix="weights-", suffix=".pt")
    os.close(fd)
    copy = Path(copy_name)
    try:
        try:
            shutil.copyfile(weights_path, copy)
        except OSError as e:
            raise WeightsError(f"cannot read {weights_path}: {e}") from e
        found = find_private(copy, needles)
        if found is not None:
            raise _leak_error(model, _kind(found))
        return _publish(hub, model, weights_path, copy, manifest, run_dir,
                        eval_path, note, unverified, repo_id, now)
    finally:
        try:
            copy.unlink()
        except OSError:
            pass


def _dataset_tie(ev_ds, trained_on, sha, unverified) -> None:
    tr_ds = trained_on.get("dataset_sha256") if trained_on is not None \
        and trained_on.get("weights_sha256") == sha else None
    if not isinstance(tr_ds, str):
        tr_ds = None
    if not unverified:
        if tr_ds is None:
            raise WeightsError(
                "the training record has no dataset hash (it is from before this check): "
                "train again (build, train, evaluate, publish), or publish with --unverified")
        if ev_ds is None:
            raise WeightsError(
                "the evaluation has no dataset hash (it is from before this check): "
                "run the evaluation again (uv run python scripts/eval_tip.py --json PATH)")
    if ev_ds is not None and tr_ds is not None and ev_ds != tr_ds:
        raise WeightsError(
            "the dataset was rebuilt between training and evaluation, so the evaluation "
            "is not of held-out frames: do it in this order: build, train, evaluate, publish")


def _publish(hub, model, weights_path, copy, manifest, run_dir, eval_path,
             note, unverified, repo_id, now) -> Published:
    sha = file_sha256(copy)
    ev = load_eval(eval_path, weights_path, sha)
    metrics = ev["metrics"]
    trained_on = read_trained_on(run_dir)
    if unverified:
        frames = None
        if trained_on is not None and trained_on.get("weights_sha256") == sha:
            frames = clean_frames(trained_on.get("frames"))
    else:
        if manifest is None:
            raise WeightsError(
                "--snapshot is required: name the snapshot that holds the labels "
                "the model was trained on (or publish with --unverified)")
        frames = check_training(trained_on, sha, manifest)
    _dataset_tie(ev["dataset_sha256"], trained_on, sha, unverified)
    try:
        revision = hub.head()
    except KeyError:
        revision = None            # a repo with no commit yet
    versions = load_versions(hub, revision) if revision is not None else []
    for v in versions:
        if v["sha256"] == sha:
            if v["tag"] in hub.tags():
                raise WeightsError(f"these weights are already published as {v['tag']}")
            _repair(hub, model, v, sha, revision)
            return Published(v["tag"], sha, True, _try_info(weights_path, v))
    tag = next_tag(versions, model)
    if tag in hub.tags():
        raise WeightsError(
            f"the tag {tag} already exists on the repo but is not in {VERSIONS_PATH}: "
            "somebody made it by hand; nothing was published (see docs/weights.md)")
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
    new_revision = hub.commit(
        {f"{model}/best.pt": copy,
         VERSIONS_PATH: _dump({"format": VERSIONS_FORMAT, "versions": versions}),
         CARD_PATH: render_card(versions, repo_id).encode("utf-8")},
        f"Publish {tag}", revision)
    hub.tag(tag, new_revision)
    return Published(tag, sha, False, _try_info(weights_path, version))


def _repair(hub, model: str, v: dict, sha: str, revision: str) -> None:
    """Tag the head, but only if the head is the commit that holds these weights.

    The hub's head versions.json lists the version (it was read there); the file
    itself is downloaded at the head and hashed, because the Hub interface has no
    cheaper way to know which commit holds which bytes.
    """
    fd, name = tempfile.mkstemp(prefix="head-", suffix=".pt")
    os.close(fd)
    tmp = Path(name)
    try:
        try:
            hub.download(f"{model}/best.pt", revision, tmp)
            at_head = file_sha256(tmp)
        except KeyError:
            at_head = None
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass
    if at_head != sha:
        raise WeightsError(
            f"the upload of {v['tag']} is on an older commit, not the newest one, so it "
            f"cannot be tagged from here: create the tag {v['tag']} by hand on the commit "
            f"titled 'Publish {v['tag']}' (see docs/weights.md)")
    hub.tag(v["tag"], revision)


def _try_info(weights_path: Path, version: dict) -> str | None:
    try:
        write_info(weights_path, version)
    except WeightsError as e:
        return str(e)
    return None


def pull(hub: Hub, tag: str, dest: Path, *, now: float, shown=str,
         warn: Callable[[str], None] | None = None) -> Path | None:
    """Fetch one version's weights; returns the kept old file, if any.

    weights.json is written after the replace. With warn given, a failure to
    write it is reported through warn and the pull still succeeds; without, it
    raises (after the weights were replaced).
    """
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
        _write_info_or_warn(dest, version, warn)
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
    _write_info_or_warn(dest, version, warn)
    return kept


def _write_info_or_warn(dest, version, warn) -> None:
    try:
        write_info(dest, version)
    except WeightsError as e:
        if warn is None:
            raise
        warn(str(e))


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

    def commit(self, files: "dict[str, bytes | Path]", message: str,
               parent: str | None) -> str:
        from huggingface_hub import CommitOperationAdd
        ops = [CommitOperationAdd(path_in_repo=name,
                                  path_or_fileobj=data if isinstance(data, bytes) else str(data))
               for name, data in files.items()]
        info = self._call(self.api.create_commit, self.repo_id, operations=ops,
                          commit_message=message, repo_type="model",
                          parent_commit=parent)
        return info.oid

    def tag(self, name: str, revision: str) -> None:
        self._call(self.api.create_tag, self.repo_id, tag=name, revision=revision,
                   repo_type="model")

    def _refs(self):
        return self._call(self.api.list_repo_refs, self.repo_id, repo_type="model")

    def tags(self) -> set[str]:
        return {t.name for t in self._refs().tags}

    def head(self) -> str:
        """The newest commit of main. KeyError when the repo has no commit yet."""
        branches = list(self._refs().branches)
        for b in branches:
            if b.name == "main" and b.target_commit:
                return b.target_commit
        if not branches:
            raise KeyError("main")
        raise WeightsError(
            f"Hugging Face repo {self.repo_id} has branches but no 'main': "
            "publishing needs the default branch to be main")


def _roots() -> tuple[list[str], str]:
    """(project directories as written and resolved, home directory)."""
    proj = [str(config.PROJECT_ROOT)]
    resolved = str(Path(config.PROJECT_ROOT).resolve())
    if resolved not in proj:
        proj.append(resolved)
    return proj, str(Path.home())


def _clean_text(text: str, needles: Sequence[str], roots: tuple[list[str], str]) -> str:
    if not any(n and n in text for n in needles):
        return text
    proj, home = roots
    for root in sorted(proj, key=len, reverse=True):
        if text == root:
            return ""
        if text.startswith(root.rstrip("/") + "/"):
            return text[len(root.rstrip("/")) + 1:]
    if home and home != "/" and (text == home or text.startswith(home.rstrip("/") + "/")):
        text = "~" + text[len(home.rstrip("/")):]
    if any(n and n in text for n in needles):
        return ""
    return text


def _clean_value(value, needles, roots):
    if isinstance(value, str):
        return _clean_text(value, needles, roots)
    if isinstance(value, dict):
        for k in list(value):
            value[k] = _clean_value(value[k], needles, roots)
    elif isinstance(value, list):
        for i, x in enumerate(value):
            value[i] = _clean_value(x, needles, roots)
    return value


def _clean_args(args, needles, roots) -> None:
    if isinstance(args, dict):
        _clean_value(args, needles, roots)
    elif hasattr(args, "__dict__"):
        _clean_value(vars(args), needles, roots)


def scrub_checkpoint(path: Path, *, now: float,
                     private: Sequence[str] | None = None) -> Path | None:
    """Remove this machine's paths and git metadata from a trained checkpoint.

    Returns the kept copy of the old file (best.<YYYYMMDD-HHMMSS>.pt beside it,
    which still has the paths and stays local), or None when there was nothing
    to scrub. The new file replaces the old one only after its bytes have been
    checked; weights.json beside it, now naming other bytes, is removed.
    """
    path = Path(path)
    needles = list(private) if private is not None else _default_private_strings()
    if not path.is_file():
        raise WeightsError(f"no weights file at {path}")
    if find_private(path, needles) is None:
        return None
    try:
        import torch
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:
        raise WeightsError(f"cannot load {path} to scrub it ({e})") from e
    if not isinstance(ckpt, dict):
        raise WeightsError(f"{path} is not a checkpoint this scrub understands")
    roots = _roots()
    ckpt.pop("git", None)
    _clean_args(ckpt.get("train_args"), needles, roots)
    for key in ("model", "ema"):
        obj = ckpt.get(key)
        if obj is None:
            continue
        _clean_args(obj.get("args") if isinstance(obj, dict) else getattr(obj, "args", None),
                    needles, roots)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.stem}.", suffix=".scrub")
    os.close(fd)
    tmp = Path(name)
    try:
        try:
            torch.save(ckpt, tmp)
        except Exception as e:
            raise WeightsError(f"cannot write the scrubbed {path.name} ({e})") from e
        if find_private(tmp, needles) is not None:
            raise WeightsError(
                f"the scrubbed copy of {path.name} still contains a path from this machine "
                "(somewhere the scrub does not know); nothing was changed")
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(now))
        kept = path.with_name(f"{path.stem}.{stamp}{path.suffix}")
        n = 0
        while kept.exists():
            n += 1
            kept = path.with_name(f"{path.stem}.{stamp}-{n}{path.suffix}")
        try:
            shutil.copy2(path, kept)
            os.replace(tmp, path)
            tmp = None
        except OSError as e:
            raise WeightsError(f"cannot replace {path}: {e}") from e
    finally:
        if tmp is not None:
            try:
                tmp.unlink()
            except OSError:
                pass
    try:
        path.with_name(config.WEIGHTS_INFO_NAME).unlink()
    except OSError:
        pass
    return kept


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
