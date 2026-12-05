"""Published weights: the training record (trained_on.json).

Light imports only: the scorer and the trainer both import this module, so it
must not pull in huggingface_hub, ultralytics, cv2 or torch at module level.
"""

import hashlib
import json
import os
from pathlib import Path

from dartscorer import config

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
