"""Tests for the training record (trained_on.json) in dartscorer.weights."""

import hashlib
import json
import sys
import types

import pytest

from dartscorer import config, train, weights

SOURCES = {
    "labels": [
        {"path": "data/v3/annotations.jsonl", "sha256": "a" * 64},
        {"path": "data/dartscorer/play_labels.jsonl", "sha256": "b" * 64},
    ],
    "frames": {"click": 40, "play": 7},
}


def _tips(tmp_path, sources=SOURCES):
    meta = {"format": "box"}
    if sources is not None:
        meta["sources"] = sources
    p = tmp_path / "tips.json"
    p.write_text(json.dumps(meta))
    return p


def _weights(tmp_path, data=b"weights-bytes"):
    p = tmp_path / "best.pt"
    p.write_bytes(data)
    return p


def test_write_trained_on_copies_sources_and_hashes_the_weights(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    w = _weights(tmp_path)
    out = weights.write_trained_on(run_dir, _tips(tmp_path), w, 1234.0)
    assert out == run_dir / config.TRAINED_ON_NAME
    rec = json.loads(out.read_text())
    assert rec["format"] == 1
    assert rec["weights_sha256"] == hashlib.sha256(b"weights-bytes").hexdigest()
    assert rec["created"] == 1234.0
    assert rec["labels"] == SOURCES["labels"]
    assert rec["frames"] == SOURCES["frames"]
    assert not list(run_dir.glob("*.tmp"))


def test_write_trained_on_without_sources_records_null(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    out = weights.write_trained_on(
        run_dir, _tips(tmp_path, None), _weights(tmp_path), 1.0)
    rec = json.loads(out.read_text())
    assert rec["labels"] is None and rec["frames"] is None


def test_write_trained_on_unknown_when_resumed(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    out = weights.write_trained_on(
        run_dir, _tips(tmp_path), _weights(tmp_path), 1.0, known=False)
    rec = json.loads(out.read_text())
    assert rec["labels"] is None and rec["frames"] is None
    assert rec["weights_sha256"]


def test_write_trained_on_missing_weights_raises_weights_error(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    with pytest.raises(weights.WeightsError):
        weights.write_trained_on(
            run_dir, _tips(tmp_path), tmp_path / "nope.pt", 1.0)


def test_write_trained_on_missing_or_bad_tips_raises_weights_error(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    w = _weights(tmp_path)
    with pytest.raises(weights.WeightsError):
        weights.write_trained_on(run_dir, tmp_path / "nope.json", w, 1.0)
    bad = tmp_path / "bad.json"
    bad.write_text("{not json")
    with pytest.raises(weights.WeightsError):
        weights.write_trained_on(run_dir, bad, w, 1.0)


def test_read_trained_on_roundtrip(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    weights.write_trained_on(run_dir, _tips(tmp_path), _weights(tmp_path), 5.0)
    assert weights.read_trained_on(run_dir)["frames"] == SOURCES["frames"]


def test_read_trained_on_missing_is_none(tmp_path):
    assert weights.read_trained_on(tmp_path) is None


@pytest.mark.parametrize("text", ["[1, 2]", "{nope", '{"format": 2}', '{}'])
def test_read_trained_on_rejects_garbage(tmp_path, text):
    (tmp_path / config.TRAINED_ON_NAME).write_text(text)
    with pytest.raises(weights.WeightsError):
        weights.read_trained_on(tmp_path)


def _stub_ultralytics(monkeypatch):
    class StubYOLO:
        def __init__(self, *a, **k):
            pass

        def train(self, **k):
            return None

    mod = types.ModuleType("ultralytics")
    mod.YOLO = StubYOLO
    monkeypatch.setitem(sys.modules, "ultralytics", mod)


def _tip_dataset(tmp_path, monkeypatch):
    data = tmp_path / "tip"
    data.mkdir()
    (data / "dataset.yaml").write_text("x: 1\n")
    (data / "tips.json").write_text(json.dumps({"format": "box"}))
    runs = tmp_path / "runs"
    monkeypatch.setattr(config, "TIP_DATASET_DIR", data)
    monkeypatch.setattr(config, "TIP_RUNS_DIR", runs)
    monkeypatch.setattr(
        config, "TIP_WEIGHTS_PATH",
        runs / config.TIP_RUN_NAME / "weights" / "best.pt")
    return data


def test_train_tip_survives_a_failed_record(tmp_path, monkeypatch, capsys):
    _tip_dataset(tmp_path, monkeypatch)
    _stub_ultralytics(monkeypatch)

    def boom(*a, **k):
        raise weights.WeightsError("disk on fire")

    monkeypatch.setattr(weights, "write_trained_on", boom)
    train.train_tip(epochs=1)
    out = capsys.readouterr().out
    assert "trained_on.json: not written (disk on fire)" in out


def test_train_tip_writes_the_record(tmp_path, monkeypatch, capsys):
    _tip_dataset(tmp_path, monkeypatch)
    _stub_ultralytics(monkeypatch)
    w = config.TIP_WEIGHTS_PATH
    w.parent.mkdir(parents=True)
    w.write_bytes(b"abc")
    train.train_tip(epochs=1)
    out = capsys.readouterr().out
    assert "Recorded what it was trained on:" in out
    run_dir = config.TIP_RUNS_DIR / config.TIP_RUN_NAME
    assert weights.read_trained_on(run_dir)["weights_sha256"] == \
        hashlib.sha256(b"abc").hexdigest()


# ---------------------------------------------------------------- Task 3: hub

import os
import time
from dartscorer import store as store_mod

REPO = "your-name/dart-tip"
NOW = 1_800_000_000.0
LABEL_PATHS = ["data/v3/annotations.jsonl", "data/dartscorer/play_labels.jsonl"]


class FakeHub:
    def __init__(self):
        self.commits = []
        self.tag_map = {}
        self.commit_calls = 0
        self.tag_calls = 0
        self.fail_tag_once = False
        self.on_commit = None

    def head(self):
        if not self.commits:
            raise KeyError("empty")
        return str(len(self.commits) - 1)

    def _tree(self, revision):
        if not self.commits:
            raise KeyError("empty")
        if revision is None:
            return self.commits[-1]
        if revision in self.tag_map:
            return self.commits[self.tag_map[revision]]
        try:
            return self.commits[int(revision)]
        except (ValueError, IndexError):
            raise KeyError(revision)

    def read(self, path, revision=None):
        return self._tree(revision)[path]

    def commit(self, files, message, parent):
        self.commit_calls += 1
        if self.on_commit:
            self.on_commit()
        expected = str(len(self.commits) - 1) if self.commits else None
        if parent != expected:
            raise weights.WeightsError(
                f"the repo changed while publishing (expected {parent}, now {expected})")
        tree = dict(self.commits[-1]) if self.commits else {}
        for k, v in files.items():
            tree[k] = v if isinstance(v, bytes) else open(v, "rb").read()

        self.commits.append(tree)
        return str(len(self.commits) - 1)

    def tag(self, name, revision):
        self.tag_calls += 1
        if self.fail_tag_once:
            self.fail_tag_once = False
            raise weights.WeightsError("tag failed")
        if name in self.tag_map:
            raise weights.WeightsError(f"tag {name} exists")
        self.tag_map[name] = int(revision)

    def tags(self):
        return set(self.tag_map)

    def download(self, path, revision, dest):
        dest.write_bytes(self._tree(revision)[path])


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _manifest(hashes=None, name="20261201-120000"):
    hashes = hashes or {p: "a" * 64 for p in LABEL_PATHS}
    return store_mod.Manifest(
        name=name, created=NOW, note="",
        files=tuple(store_mod.Entry(p, h, 1) for p, h in hashes.items()))


_UNSET = object()
DS = "d" * 64


def _setup(tmp_path, data=b"weights-v1", labels=_UNSET, trained_sha=None,
           with_trained=True, with_eval=True, eval_sha=None, e2e=0.9,
           eval_delta=10, split="test", eval_ds=DS, trained_ds=DS, frames=_UNSET,
           metrics=None):
    run = tmp_path / "run"
    run.mkdir(parents=True, exist_ok=True)
    w = run / "best.pt"
    w.write_bytes(data)
    sha = _sha(data)
    if with_trained:
        labels = labels if labels is not _UNSET else [
            {"path": p, "sha256": "a" * 64} for p in LABEL_PATHS]
        rec = {"format": 1, "weights_sha256": trained_sha or sha, "created": 1.0,
               "labels": labels,
               "frames": {"click": 40, "play": 7} if frames is _UNSET else frames}
        if trained_ds is not None:
            rec["dataset_sha256"] = trained_ds
        (run / config.TRAINED_ON_NAME).write_text(json.dumps(rec))
    ev = run / config.EVAL_JSON_NAME
    if with_eval:
        doc = {
            "format": 1, "weights_sha256": eval_sha or sha, "split": split,
            "frames": 10, "conf": 0.25, "imgsz": 640, "created": 2.0,
            "metrics": metrics if metrics is not None else {
                "darts": 30, "found": 29, "false_detections": 1,
                "frames_exact": 8, "tip_error_px_median": 2.0,
                "tip_error_px_p90": 5.0, "tip_error_mm_median": 1.0,
                "tip_error_mm_p90": 2.5, "scored_right": 27,
                "scored_known": 30, "end_to_end": e2e}}
        if eval_ds is not None:
            doc["dataset_sha256"] = eval_ds
        ev.write_text(json.dumps(doc))
        t = os.path.getmtime(w) + eval_delta
        os.utime(ev, (t, t))
    return run, w, ev, sha


def _publish(hub, tmp_path, model="tip", **kw):
    mf = kw.pop("manifest", _manifest())
    run, w, ev, _ = _setup(tmp_path, **kw.pop("setup", {}))
    return weights.publish(hub, model, w, manifest=mf, run_dir=run, eval_path=ev,
                           repo_id=REPO, now=NOW, **kw)


def _refused(hub, tmp_path, match, **kw):
    n = len(hub.commits)
    t = set(hub.tag_map)
    with pytest.raises(weights.WeightsError, match=match):
        _publish(hub, tmp_path, **kw)
    assert len(hub.commits) == n and set(hub.tag_map) == t


def test_publish_uploads_weights_versions_and_card_in_one_commit_then_tags(tmp_path):
    hub = FakeHub()
    run, w, ev, sha = _setup(tmp_path)
    mf = _manifest()
    res = weights.publish(hub, "tip", w, manifest=mf, run_dir=run, eval_path=ev,
                          note="first", repo_id=REPO, now=NOW)
    assert res == weights.Published("tip-v1", sha, False)
    assert len(hub.commits) == 1 and hub.tag_map == {"tip-v1": 0}
    tree = hub.commits[0]
    assert tree["tip/best.pt"] == b"weights-v1"
    assert REPO.encode() in tree["README.md"]
    (v,) = json.loads(tree["versions.json"])["versions"]
    assert v["tag"] == "tip-v1" and v["model"] == "tip" and v["sha256"] == sha
    assert v["date"] == time.strftime("%Y-%m-%d", time.gmtime(NOW))
    assert v["note"] == "first" and v["snapshot"] == mf.name
    assert v["manifest_sha256"] == mf.digest() and v["verified"] is True
    assert v["frames"] == {"click": 40, "play": 7} and v["eval"]["end_to_end"] == 0.9
    assert set(v) == {"tag", "model", "date", "sha256", "snapshot", "manifest_sha256",
                      "verified", "frames", "eval", "note"}
    info = json.loads((w.parent / config.WEIGHTS_INFO_NAME).read_text())
    assert info == {"format": 1, "tag": "tip-v1", "sha256": sha,
                    "snapshot": mf.name, "manifest_sha256": mf.digest(),
                    "verified": True}


def test_second_publish_is_v2(tmp_path):
    hub = FakeHub()
    _publish(hub, tmp_path)
    r = _publish(hub, tmp_path, setup={"data": b"weights-v2"})
    assert r.tag == "tip-v2" and len(hub.commits) == 2
    assert [v["tag"] for v in weights.load_versions(hub)] == ["tip-v1", "tip-v2"]


def test_versions_json_is_stable_bytes(tmp_path):
    hub = FakeHub()
    _publish(hub, tmp_path)
    raw = hub.commits[0]["versions.json"]
    assert raw == (json.dumps(json.loads(raw), indent=2, sort_keys=True) + "\n").encode()


def test_no_eval_is_refused(tmp_path):
    _refused(FakeHub(), tmp_path, "eval_tip.py --json", setup={"with_eval": False})


def test_old_eval_is_refused(tmp_path):
    _refused(FakeHub(), tmp_path, "eval_tip.py --json", setup={"eval_delta": -100})


def test_eval_for_other_weights_is_refused(tmp_path):
    _refused(FakeHub(), tmp_path, "eval_tip.py --json", setup={"eval_sha": "f" * 64})


def test_no_trained_on_is_refused(tmp_path):
    _refused(FakeHub(), tmp_path, "--unverified", setup={"with_trained": False})


def test_null_labels_is_refused(tmp_path):
    _refused(FakeHub(), tmp_path, "label files", setup={"labels": None})


def test_trained_on_for_other_weights_is_refused(tmp_path):
    _refused(FakeHub(), tmp_path, "for other weights", setup={"trained_sha": "e" * 64})


def test_label_missing_from_manifest_is_refused(tmp_path):
    mf = _manifest({LABEL_PATHS[0]: "a" * 64})
    _refused(FakeHub(), tmp_path, r"play_labels.jsonl in snapshot 20261201-120000 is not the file",
             manifest=mf)


def test_label_with_other_hash_is_refused(tmp_path):
    mf = _manifest({p: "c" * 64 for p in LABEL_PATHS})
    _refused(FakeHub(), tmp_path, "annotations.jsonl in snapshot 20261201-120000 is not the file", manifest=mf)


def test_absolute_label_path_is_refused(tmp_path):
    labels = [{"path": "/elsewhere/annotations.jsonl", "sha256": "a" * 64}]
    mf = _manifest({"/elsewhere/annotations.jsonl": "a" * 64})
    _refused(FakeHub(), tmp_path, "/elsewhere/annotations.jsonl in snapshot 20261201-120000 is not the file",
             setup={"labels": labels}, manifest=mf)


def test_no_manifest_needs_unverified(tmp_path):
    _refused(FakeHub(), tmp_path, "--snapshot is required", manifest=None)


def test_same_weights_already_published(tmp_path):
    hub = FakeHub()
    _publish(hub, tmp_path)
    _refused(hub, tmp_path, "already published as tip-v1")
    assert len(hub.commits) == 1 and hub.tag_map == {"tip-v1": 0}


def test_unknown_model_is_refused(tmp_path):
    _refused(FakeHub(), tmp_path, "unknown model 'nope'", model="nope")


def test_unverified_is_recorded_as_such(tmp_path):
    hub = FakeHub()
    run, w, ev, _ = _setup(tmp_path, with_trained=False)
    weights.publish(hub, "tip", w, manifest=None, run_dir=run, eval_path=ev,
                    unverified=True, repo_id=REPO, now=NOW)
    (v,) = json.loads(hub.commits[0]["versions.json"])["versions"]
    assert v["verified"] is False and v["snapshot"] is None
    assert v["manifest_sha256"] is None and v["frames"] is None
    assert "| unchecked | no |" in hub.commits[0]["README.md"].decode()
    # with a manifest
    hub2 = FakeHub()
    mf = _manifest()
    weights.publish(hub2, "tip", w, manifest=mf, run_dir=run, eval_path=ev,
                    unverified=True, repo_id=REPO, now=NOW)
    (v2,) = json.loads(hub2.commits[0]["versions.json"])["versions"]
    assert v2["verified"] is False and v2["snapshot"] == mf.name
    assert v2["manifest_sha256"] == mf.digest()


def test_publish_after_a_failed_tag_finishes_the_job(tmp_path):
    hub = FakeHub()
    hub.fail_tag_once = True
    run, w, ev, sha = _setup(tmp_path)
    kw = dict(manifest=_manifest(), run_dir=run, eval_path=ev, repo_id=REPO, now=NOW)
    with pytest.raises(weights.WeightsError):
        weights.publish(hub, "tip", w, **kw)
    assert len(hub.commits) == 1 and not hub.tag_map
    r = weights.publish(hub, "tip", w, **kw)
    assert r == weights.Published("tip-v1", sha, True)
    assert len(hub.commits) == 1 and hub.tag_map == {"tip-v1": 0}


def _published_two(tmp_path):
    hub = FakeHub()
    _publish(hub, tmp_path)
    _publish(hub, tmp_path, setup={"data": b"weights-v2"})
    return hub


def test_pull_writes_the_weights_and_the_info_file(tmp_path):
    hub = _published_two(tmp_path)
    dest = tmp_path / "out" / "best.pt"
    dest.parent.mkdir()
    assert weights.pull(hub, "tip-v2", dest, now=NOW) is None
    assert dest.read_bytes() == b"weights-v2"
    info = json.loads((dest.parent / config.WEIGHTS_INFO_NAME).read_text())
    assert info["tag"] == "tip-v2" and info["sha256"] == _sha(b"weights-v2")
    assert not list(dest.parent.glob("*.download"))


def test_pull_keeps_a_differing_local_file(tmp_path):
    hub = _published_two(tmp_path)
    dest = tmp_path / "out" / "best.pt"
    dest.parent.mkdir()
    dest.write_bytes(b"mine")
    kept = weights.pull(hub, "tip-v2", dest, now=NOW)
    assert kept is not None and kept.read_bytes() == b"mine"
    assert kept.name == "best." + time.strftime("%Y%m%d-%H%M%S", time.gmtime(NOW)) + ".pt"
    assert dest.read_bytes() == b"weights-v2"
    dest.write_bytes(b"mine2")
    kept2 = weights.pull(hub, "tip-v2", dest, now=NOW)
    assert kept2 != kept and kept.read_bytes() == b"mine" and kept2.read_bytes() == b"mine2"


def test_pull_leaves_matching_weights_alone(tmp_path):
    hub = _published_two(tmp_path)
    dest = tmp_path / "out" / "best.pt"
    dest.parent.mkdir()
    dest.write_bytes(b"weights-v2")
    t = 1_000_000_000
    os.utime(dest, (t, t))
    assert weights.pull(hub, "tip-v2", dest, now=NOW) is None
    assert os.path.getmtime(dest) == t
    assert (dest.parent / config.WEIGHTS_INFO_NAME).exists()
    assert sorted(p.name for p in dest.parent.iterdir()) == ["best.pt", "weights.json"]


def test_pull_rejects_a_download_that_does_not_match(tmp_path):
    hub = _published_two(tmp_path)
    hub.commits[1]["tip/best.pt"] = b"tampered"
    dest = tmp_path / "out" / "best.pt"
    dest.parent.mkdir()
    dest.write_bytes(b"mine")
    with pytest.raises(weights.WeightsError):
        weights.pull(hub, "tip-v2", dest, now=NOW)
    assert dest.read_bytes() == b"mine"
    assert [p.name for p in dest.parent.iterdir()] == ["best.pt"]


def test_pull_unknown_tag_lists_the_known_ones(tmp_path):
    hub = _published_two(tmp_path)
    with pytest.raises(weights.WeightsError, match="tip-v1.*tip-v2"):
        weights.pull(hub, "tip-v9", tmp_path / "best.pt", now=NOW)


def test_pull_an_older_tag_gets_that_version(tmp_path):
    hub = _published_two(tmp_path)
    dest = tmp_path / "out" / "best.pt"
    dest.parent.mkdir()
    weights.pull(hub, "tip-v1", dest, now=NOW)
    assert dest.read_bytes() == b"weights-v1"


def test_which(tmp_path):
    hub = _published_two(tmp_path)
    f = tmp_path / "w.pt"
    f.write_bytes(b"weights-v1")
    assert weights.which(hub, {"tip": f}) == {"tip": "tip-v1"}
    f.write_bytes(b"changed")
    assert weights.which(hub, {"tip": f}) == {"tip": None}
    assert weights.which(hub, {"tip": tmp_path / "missing.pt"}) == {"tip": None}
    assert weights.which(FakeHub(), {"tip": f}) == {"tip": None}


def test_card_lists_versions_newest_first_without_local_paths(tmp_path):
    hub = _published_two(tmp_path)
    card = weights.render_card(weights.load_versions(hub), REPO)
    assert config.PROJECT_URL in card and "agpl-3.0" in card
    assert card.index("tip-v2") < card.index("tip-v1")
    assert "90%" in card and "40 / 7" in card
    assert str(tmp_path) not in card and "/home/" not in card


def test_unverified_ignores_a_trained_on_for_other_weights(tmp_path):
    hub = FakeHub()
    run, w, ev, _ = _setup(tmp_path, trained_sha="e" * 64)
    weights.publish(hub, "tip", w, manifest=None, run_dir=run, eval_path=ev,
                    unverified=True, repo_id=REPO, now=NOW)
    (v,) = json.loads(hub.commits[0]["versions.json"])["versions"]
    assert v["frames"] is None


@pytest.mark.parametrize("labels", [[], ["data/x.jsonl"], [{"path": "data/x.jsonl"}],
                                    [{"sha256": "a" * 64}], "nope"])
def test_bad_labels_are_refused_cleanly(tmp_path, labels):
    _refused(FakeHub(), tmp_path, ".", setup={"labels": labels})


def test_empty_labels_say_the_record_does_not_know(tmp_path):
    _refused(FakeHub(), tmp_path, "label files", setup={"labels": []})


def test_publish_uploads_the_bytes_it_hashed(tmp_path):
    hub = FakeHub()
    run, w, ev, sha = _setup(tmp_path)
    hub.on_commit = lambda: w.write_bytes(b"changed during the upload")
    r = weights.publish(hub, "tip", w, manifest=_manifest(), run_dir=run,
                        eval_path=ev, repo_id=REPO, now=NOW)
    assert _sha(hub.commits[0]["tip/best.pt"]) == r.sha256 == sha


def test_pull_leaves_a_preexisting_download_file_alone(tmp_path):
    hub = _published_two(tmp_path)
    dest = tmp_path / "out" / "best.pt"
    dest.parent.mkdir()
    stale = dest.parent / "best.pt.download"
    stale.write_bytes(b"not mine")
    weights.pull(hub, "tip-v2", dest, now=NOW)
    assert stale.read_bytes() == b"not mine" and dest.read_bytes() == b"weights-v2"
    assert sorted(p.name for p in dest.parent.iterdir()) == [
        "best.pt", "best.pt.download", "weights.json"]


def test_pull_creates_the_destination_directory(tmp_path):
    hub = _published_two(tmp_path)
    dest = tmp_path / "new" / "dir" / "best.pt"
    weights.pull(hub, "tip-v1", dest, now=NOW)
    assert dest.read_bytes() == b"weights-v1"


def test_pull_unknown_model_prefix_is_refused(tmp_path):
    hub = _published_two(tmp_path)
    hub.commits[1]["versions.json"] = hub.commits[1]["versions.json"].replace(
        b"tip-v2", b"seg-v2")
    hub.tag_map["seg-v2"] = 1
    with pytest.raises(weights.WeightsError, match="seg"):
        weights.pull(hub, "seg-v2", tmp_path / "best.pt", now=NOW)


def test_pull_wraps_download_oserror(tmp_path):
    hub = _published_two(tmp_path)

    def boom(path, revision, dest):
        raise OSError("disk full")
    hub.download = boom
    dest = tmp_path / "out" / "best.pt"
    dest.parent.mkdir()
    with pytest.raises(weights.WeightsError, match="disk full"):
        weights.pull(hub, "tip-v2", dest, now=NOW)
    assert list(dest.parent.iterdir()) == []


def test_publish_survives_a_weights_info_failure(tmp_path):
    hub = FakeHub()
    run, w, ev, sha = _setup(tmp_path)
    (run / config.WEIGHTS_INFO_NAME).mkdir()
    r = weights.publish(hub, "tip", w, manifest=_manifest(), run_dir=run,
                        eval_path=ev, repo_id=REPO, now=NOW)
    assert r.tag == "tip-v1" and r.info_error and hub.tag_map == {"tip-v1": 0}


# ---------------------------------------------------------------- Task 4: HFHub

class _Resp:
    def __init__(self, status):
        self.status_code = status


class EntryNotFoundError(OSError):
    pass


class RevisionNotFoundError(OSError):
    pass


class RepositoryNotFoundError(OSError):
    def __init__(self, msg="repo"):
        super().__init__(msg)
        self.response = _Resp(401)


class HfHubHTTPError(OSError):
    def __init__(self, msg, status):
        super().__init__(msg)
        self.response = _Resp(status)


class _Ref:
    def __init__(self, name, target=None):
        self.name = name
        self.target_commit = target


class _Refs:
    def __init__(self, tags=(), branches=()):
        self.tags = [_Ref(t) for t in tags]
        self.branches = [_Ref(n, c) for n, c in branches]


class FakeApi:
    def __init__(self, tmp_path):
        self.tmp = tmp_path
        self.calls = []
        self.error = None
        self.refs = _Refs(tags=("tip-v1",), branches=(("main", "abc123"),))
        self.files = {}

    def _maybe_fail(self):
        if self.error is not None:
            raise self.error

    def create_commit(self, repo_id, *, operations, commit_message, repo_type=None, **kw):
        self.calls.append(("create_commit", repo_id, operations, commit_message, repo_type))
        self._maybe_fail()
        return types.SimpleNamespace(oid="deadbeef")

    def create_tag(self, repo_id, *, tag, revision=None, repo_type=None, **kw):
        self.calls.append(("create_tag", repo_id, tag, revision, repo_type))
        self._maybe_fail()

    def list_repo_refs(self, repo_id, *, repo_type=None, **kw):
        self.calls.append(("list_repo_refs", repo_id, repo_type))
        self._maybe_fail()
        return self.refs

    def hf_hub_download(self, repo_id, filename, *, revision=None, repo_type=None, **kw):
        self.calls.append(("hf_hub_download", repo_id, filename, revision, repo_type))
        self._maybe_fail()
        p = self.tmp / "cache" / filename.replace("/", "_")
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(self.files[filename])
        return str(p)


def _hf(tmp_path):
    api = FakeApi(tmp_path)
    return weights.HFHub(REPO, api=api), api


def test_hfhub_commit_sends_one_commit_with_three_operations(tmp_path):
    hub, api = _hf(tmp_path)
    big = tmp_path / "best.pt"
    big.write_bytes(b"W")
    oid = hub.commit({"tip/best.pt": big, "versions.json": b"[]", "README.md": b"card"},
                     "Publish tip-v1", None)
    assert oid == "deadbeef"
    (call,) = api.calls
    name, repo, ops, msg, rtype = call
    assert (name, repo, msg, rtype) == ("create_commit", REPO, "Publish tip-v1", "model")
    assert sorted(o.path_in_repo for o in ops) == ["README.md", "tip/best.pt", "versions.json"]
    by = {o.path_in_repo: o.path_or_fileobj for o in ops}
    assert by["versions.json"] == b"[]" and str(by["tip/best.pt"]) == str(big)


def test_hfhub_tag_and_tags_and_head(tmp_path):
    hub, api = _hf(tmp_path)
    hub.tag("tip-v2", "deadbeef")
    assert api.calls[-1] == ("create_tag", REPO, "tip-v2", "deadbeef", "model")
    assert hub.tags() == {"tip-v1"}
    assert hub.head() == "abc123"
    api.refs = _Refs()
    with pytest.raises(KeyError):
        hub.head()


def test_hfhub_read_and_download(tmp_path):
    hub, api = _hf(tmp_path)
    api.files["versions.json"] = b"[1]"
    assert hub.read("versions.json") == b"[1]"
    assert api.calls[-1] == ("hf_hub_download", REPO, "versions.json", None, "model")
    assert hub.read("versions.json", "tip-v1") == b"[1]"
    api.files["tip/best.pt"] = b"WW"
    dest = tmp_path / "out.bin"
    hub.download("tip/best.pt", "tip-v1", dest)
    assert dest.read_bytes() == b"WW"


@pytest.mark.parametrize("exc", [EntryNotFoundError("x"), RevisionNotFoundError("x")])
def test_hfhub_not_found_is_key_error(tmp_path, exc):
    hub, api = _hf(tmp_path)
    api.error = exc
    with pytest.raises(KeyError):
        hub.read("versions.json")
    with pytest.raises(KeyError):
        hub.download("tip/best.pt", "tip-v1", tmp_path / "o")


def test_hfhub_auth_failure_says_hf_auth_login(tmp_path):
    hub, api = _hf(tmp_path)
    api.error = HfHubHTTPError("forbidden", 403)
    for call in (lambda: hub.commit({"a": b"1"}, "m", None), lambda: hub.tag("t", "r"),
                 hub.tags, hub.head, lambda: hub.read("versions.json")):
        with pytest.raises(weights.WeightsError, match="hf auth login") as e:
            call()
        assert REPO in str(e.value)


def test_hfhub_missing_repo_and_other_failures_are_weights_errors(tmp_path):
    hub, api = _hf(tmp_path)
    api.error = RepositoryNotFoundError()
    with pytest.raises(weights.WeightsError, match=REPO):
        hub.tags()
    api.error = HfHubHTTPError("server broke", 500)
    with pytest.raises(weights.WeightsError, match="server broke"):
        hub.commit({"a": b"1"}, "m", None)
    api.error = OSError("network down")
    with pytest.raises(weights.WeightsError, match="network down"):
        hub.tag("t", "r")


def test_hfhub_does_not_import_huggingface_hub_at_module_level():
    import subprocess
    code = ("import sys; import dartscorer.weights; "
            "sys.exit(1 if 'huggingface_hub' in sys.modules else 0)")
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_versions_json_top_level_shape(tmp_path):
    hub = FakeHub()
    _publish(hub, tmp_path)
    doc = json.loads(hub.commits[0]["versions.json"])
    assert set(doc) == {"format", "versions"} and doc["format"] == 1
    assert isinstance(doc["versions"], list)


@pytest.mark.parametrize("bad", [b"[]", b'{"format": 2, "versions": []}',
                                 b'{"format": 1, "versions": {}}'])
def test_unknown_versions_format_is_refused(tmp_path, bad):
    hub = FakeHub()
    hub.commits.append({"versions.json": bad})
    with pytest.raises(weights.WeightsError, match="not in a format"):
        weights.load_versions(hub)
    _refused(hub, tmp_path, "not in a format")


def test_hfhub_any_library_exception_is_a_weights_error(tmp_path):
    hub, api = _hf(tmp_path)
    api.error = ValueError("bad thing")
    for call in (lambda: hub.read("versions.json"), hub.tags, lambda: hub.tag("t", "r"),
                 lambda: hub.commit({"a": b"1"}, "m", None)):
        with pytest.raises(weights.WeightsError, match="bad thing"):
            call()


# --- describe_local ---------------------------------------------------------

def _pulled(tmp_path, tag="tip-v2"):
    w = tmp_path / "best.pt"
    w.write_bytes(b"weights")
    weights.write_info(w, {"tag": tag, "sha256": weights.file_sha256(w),
                           "snapshot": None, "manifest_sha256": None, "verified": False})
    return w


def test_describe_local_names_a_pulled_version(tmp_path):
    w = _pulled(tmp_path)
    assert weights.describe_local(w) == "tip-v2"
    assert weights.describe_local(str(w)) == "tip-v2"


def test_describe_local_after_retraining_is_unpublished(tmp_path):
    w = _pulled(tmp_path)
    w.write_bytes(b"retrained")
    assert weights.describe_local(w) == "unpublished weights"


@pytest.mark.parametrize("text", ["", "[]", '{"format": 1, "tag": "tip-v1"}',
                                  '{"sha256": 5, "tag": "x"}'])
def test_describe_local_with_garbage_info(tmp_path, text):
    w = tmp_path / "best.pt"
    w.write_bytes(b"weights")
    (tmp_path / config.WEIGHTS_INFO_NAME).write_text(text)
    assert weights.describe_local(w) == "unpublished weights"


def test_describe_local_missing_weights(tmp_path):
    assert weights.describe_local(tmp_path / "nope.pt") == "unpublished weights"


def test_describe_local_does_not_import_huggingface_hub():
    import subprocess
    code = ("import sys; from dartscorer import weights; weights.describe_local('x'); "
            "assert 'huggingface_hub' not in sys.modules")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ------------------------------------------------- final review: I1, I2, I3, M-items

def test_repair_refuses_when_the_head_holds_other_weights(tmp_path):
    hub = FakeHub()
    hub.fail_tag_once = True
    with pytest.raises(weights.WeightsError, match="tag"):
        _publish(hub, tmp_path)                       # W1 committed, not tagged
    assert _publish(hub, tmp_path, setup={"data": b"weights-v2"}).tag == "tip-v2"
    n = len(hub.commits)
    with pytest.raises(weights.WeightsError, match=r"older commit.*Publish tip-v1"):
        _publish(hub, tmp_path)                       # W1 again: the head is W2
    assert len(hub.commits) == n and "tip-v1" not in hub.tag_map
    assert hub.commits[hub.tag_map["tip-v2"]]["tip/best.pt"] == b"weights-v2"


def test_repair_tags_the_head_when_it_holds_these_weights(tmp_path):
    hub = FakeHub()
    hub.fail_tag_once = True
    with pytest.raises(weights.WeightsError):
        _publish(hub, tmp_path)
    r = _publish(hub, tmp_path)
    assert r.repaired and hub.tag_map == {"tip-v1": 0}


def test_a_stale_read_is_refused_before_any_commit(tmp_path):
    hub = FakeHub()
    _publish(hub, tmp_path)
    hub.commits.append(dict(hub.commits[-1]))   # a website edit nobody tagged
    hub.head = lambda: "0"        # what a stale cache or a lost race looks like
    _refused(hub, tmp_path, "repo changed", setup={"data": b"weights-v3"})


def test_a_commit_that_lands_during_the_publish_is_refused(tmp_path):
    hub = _published_two(tmp_path)
    hub.on_commit = lambda: hub.commits.append(dict(hub.commits[-1]))
    n = len(hub.commits)
    with pytest.raises(weights.WeightsError, match="repo changed"):
        _publish(hub, tmp_path, setup={"data": b"weights-v3"})
    assert len(hub.commits) == n + 1 and set(hub.tag_map) == {"tip-v1", "tip-v2"}


def test_a_tag_that_already_exists_is_refused_before_any_commit(tmp_path):
    hub = FakeHub()
    _publish(hub, tmp_path)
    hub.tag_map["tip-v2"] = 0       # somebody made it by hand
    _refused(hub, tmp_path, "tip-v2 already exists", setup={"data": b"weights-v2"})
    assert hub.commit_calls == 1


def test_publish_on_an_empty_repo_commits_with_no_parent(tmp_path):
    hub = FakeHub()
    assert _publish(hub, tmp_path).tag == "tip-v1"


@pytest.mark.parametrize("kw,match", [
    ({"split": "val"}, "test split"),
    ({"split": "train"}, "test split"),
])
def test_an_evaluation_off_the_test_split_is_refused(tmp_path, kw, match):
    _refused(FakeHub(), tmp_path, match, setup=kw)
    _refused(FakeHub(), tmp_path, match, setup=kw, unverified=True, manifest=None)


def test_a_rebuilt_dataset_between_training_and_evaluation_is_refused(tmp_path):
    _refused(FakeHub(), tmp_path, r"rebuilt.*build, train, evaluate, publish",
             setup={"eval_ds": "e" * 64})


@pytest.mark.parametrize("kw", [{"eval_ds": None}, {"trained_ds": None}])
def test_verified_needs_both_dataset_hashes(tmp_path, kw):
    _refused(FakeHub(), tmp_path, "dataset", setup=kw)


def test_unverified_compares_dataset_hashes_only_when_both_are_there(tmp_path):
    for kw in ({"eval_ds": None}, {"trained_ds": None}):
        hub = FakeHub()
        assert _publish(hub, tmp_path / "a", manifest=None, unverified=True,
                        setup=kw).tag == "tip-v1"
    _refused(FakeHub(), tmp_path / "b", "rebuilt", manifest=None, unverified=True,
             setup={"eval_ds": "e" * 64})


def test_write_trained_on_records_the_dataset_hash(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    tips = _tips(tmp_path)
    rec = json.loads(weights.write_trained_on(
        run_dir, tips, _weights(tmp_path), 1.0).read_text())
    assert rec["dataset_sha256"] == hashlib.sha256(tips.read_bytes()).hexdigest()


def test_write_trained_on_uses_the_sources_it_was_given_at_the_start(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    tips = _tips(tmp_path)
    start_sha = hashlib.sha256(tips.read_bytes()).hexdigest()
    rec = json.loads(weights.write_trained_on(
        run_dir, tips, _weights(tmp_path), 1.0, sources=SOURCES,
        dataset_sha256=start_sha).read_text())
    assert rec["labels"] == SOURCES["labels"] and rec["dataset_sha256"] == start_sha
    # the dataset was rebuilt while training: the new sources are not the trained ones
    tips.write_text(json.dumps({"format": "box", "sources": {"labels": [], "frames": {}}}))
    rec = json.loads(weights.write_trained_on(
        run_dir, tips, _weights(tmp_path), 1.0, sources=SOURCES,
        dataset_sha256=start_sha).read_text())
    assert rec["labels"] is None and rec["frames"] is None
    assert rec["dataset_sha256"] == start_sha


def test_write_trained_on_resumed_has_no_dataset_hash(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    rec = json.loads(weights.write_trained_on(
        run_dir, _tips(tmp_path), _weights(tmp_path), 1.0, known=False).read_text())
    assert rec["dataset_sha256"] is None


def test_write_trained_on_marks_unverified_frames(tmp_path):
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    src = {**SOURCES, "include_unverified": True}
    rec = json.loads(weights.write_trained_on(
        run_dir, _tips(tmp_path, src), _weights(tmp_path), 1.0).read_text())
    assert rec["frames"] == {"click": 40, "play": 7, "include_unverified": True}


def test_train_tip_reads_tips_json_at_the_start(tmp_path, monkeypatch, capsys):
    data = _tip_dataset(tmp_path, monkeypatch)
    tips = data / "tips.json"
    tips.write_text(json.dumps({"format": "box", "sources": SOURCES}))
    start_sha = hashlib.sha256(tips.read_bytes()).hexdigest()

    class Rebuilding:
        def __init__(self, *a, **k):
            pass

        def train(self, **k):
            tips.write_text(json.dumps({"format": "box", "sources": {"labels": [], "frames": {}}}))

    mod = types.ModuleType("ultralytics")
    mod.YOLO = Rebuilding
    monkeypatch.setitem(sys.modules, "ultralytics", mod)
    w = config.TIP_WEIGHTS_PATH
    w.parent.mkdir(parents=True)
    w.write_bytes(b"abc")
    train.train_tip(epochs=1)
    rec = weights.read_trained_on(config.TIP_RUNS_DIR / config.TIP_RUN_NAME)
    assert rec["dataset_sha256"] == start_sha and rec["labels"] is None


def test_train_tip_without_a_rebuild_records_the_sources(tmp_path, monkeypatch):
    data = _tip_dataset(tmp_path, monkeypatch)
    (data / "tips.json").write_text(json.dumps({"format": "box", "sources": SOURCES}))
    _stub_ultralytics(monkeypatch)
    w = config.TIP_WEIGHTS_PATH
    w.parent.mkdir(parents=True)
    w.write_bytes(b"abc")
    train.train_tip(epochs=1)
    rec = weights.read_trained_on(config.TIP_RUNS_DIR / config.TIP_RUN_NAME)
    assert rec["labels"] == SOURCES["labels"] and rec["frames"] == SOURCES["frames"]


# --- M3: malformed versions.json entries

@pytest.mark.parametrize("entry", [
    "tip-v1", None, {"model": "tip", "sha256": "a" * 64},
    {"tag": "tip-v1", "model": "tip"}, {"tag": 1, "model": "tip", "sha256": "a" * 64},
    {"tag": "tip-v1", "model": "tip", "sha256": 5}])
def test_a_malformed_versions_entry_is_a_weights_error(tmp_path, entry):
    hub = FakeHub()
    doc = {"format": 1, "versions": [entry]}
    hub.commits.append({"versions.json": json.dumps(doc).encode()})
    with pytest.raises(weights.WeightsError, match=r"versions.json.*entry"):
        weights.load_versions(hub)
    _refused(hub, tmp_path, "entry")


def test_head_of_a_repo_without_main_is_a_weights_error(tmp_path):
    hub, api = _hf(tmp_path)
    api.refs = _Refs(branches=(("dev", "abc"),))
    with pytest.raises(weights.WeightsError, match="main"):
        hub.head()


# --- M4: only known, well-typed fields reach versions.json

def test_unknown_or_mistyped_metrics_do_not_reach_versions_json(tmp_path):
    hub = FakeHub()
    m = {"darts": 30, "end_to_end": 0.9, "secret": "/somewhere/x", "found": None}
    _publish(hub, tmp_path, setup={"metrics": m})
    (v,) = json.loads(hub.commits[0]["versions.json"])["versions"]
    assert v["eval"] == {"darts": 30, "end_to_end": 0.9, "found": None}
    _refused(FakeHub(), tmp_path / "b", "metric", setup={"metrics": {"darts": "lots"}})
    _refused(FakeHub(), tmp_path / "c", "metric", setup={"metrics": {"darts": True}})


def test_frames_are_checked_and_copied(tmp_path):
    hub = FakeHub()
    _publish(hub, tmp_path, setup={"frames": {"click": 4, "play": 2, "x": "/home/y"}})
    (v,) = json.loads(hub.commits[0]["versions.json"])["versions"]
    assert v["frames"] == {"click": 4, "play": 2}
    bads = ({"click": "4", "play": 2}, {"click": 4}, [1, 2], None, {"click": True, "play": 1})
    for i, bad in enumerate(bads):
        _refused(FakeHub(), tmp_path / f"bad{i}", "frame", setup={"frames": bad})


def test_unverified_frames_flag_is_kept_only_when_true(tmp_path):
    hub = FakeHub()
    _publish(hub, tmp_path, setup={"frames": {"click": 4, "play": 2, "include_unverified": True}})
    (v,) = json.loads(hub.commits[0]["versions.json"])["versions"]
    assert v["frames"] == {"click": 4, "play": 2, "include_unverified": True}
    card = hub.commits[0]["README.md"].decode()
    assert "4 / 2 / 0 *" in card and "* includes frames whose tips were not clicked by a person" in card
    hub2 = FakeHub()
    _publish(hub2, tmp_path / "b", setup={"frames": {"click": 4, "play": 2, "include_unverified": False}})
    (v2,) = json.loads(hub2.commits[0]["versions.json"])["versions"]
    assert v2["frames"] == {"click": 4, "play": 2}
    assert "includes frames" not in hub2.commits[0]["README.md"].decode()


def test_a_bad_frame_list_in_unverified_mode_is_dropped(tmp_path):
    hub = FakeHub()
    _publish(hub, tmp_path, manifest=None, unverified=True, setup={"frames": {"click": "x"}})
    (v,) = json.loads(hub.commits[0]["versions.json"])["versions"]
    assert v["frames"] is None


# --- automatic pictures (frames.auto)

AUTO_LABELS = "data/auto_labels.jsonl"
AUTO_SENTENCE = ("Auto counts pictures labelled by the previous tip model and checked by "
                 "Claude, not by a person; no test picture is one.")


def test_clean_frames_keeps_auto():
    assert weights.clean_frames({"click": 1, "play": 2, "auto": 3}) == \
        {"click": 1, "play": 2, "auto": 3}


@pytest.mark.parametrize("auto", ["3", 3.0, True, None])
def test_clean_frames_refuses_a_bad_auto(auto):
    assert weights.clean_frames({"click": 1, "play": 2, "auto": auto}) is None


def test_clean_frames_without_auto_adds_none():
    assert weights.clean_frames({"click": 1, "play": 2}) == {"click": 1, "play": 2}


def test_card_shows_auto_and_zero_for_older_versions(tmp_path):
    hub = FakeHub()
    _publish(hub, tmp_path / "a")
    _publish(hub, tmp_path / "b",
             setup={"data": b"weights-v2", "frames": {"click": 40, "play": 7, "auto": 2800}})
    card = hub.commits[1]["README.md"].decode()
    assert "training frames (click / play / auto)" in card
    assert "| 40 / 7 / 0 |" in card and "| 40 / 7 / 2800 |" in card
    before_table = card.split("\n| tag |")[0].rstrip()
    assert before_table.endswith(AUTO_SENTENCE)
    assert "counted as click / play / auto." in before_table


def test_automatic_count_goes_from_tips_json_to_the_published_version(tmp_path):
    data = b"weights-v1"
    run, w, ev, sha = _setup(tmp_path, data=data, with_trained=False)
    labels = [{"path": p, "sha256": "a" * 64} for p in [*LABEL_PATHS, AUTO_LABELS]]
    tips = tmp_path / "tips.json"
    tips.write_text(json.dumps({"format": "box", "sources": {
        "labels": labels, "frames": {"click": 40, "play": 7, "auto": 2800},
        "covered_tips": 12}}))
    weights.write_trained_on(run, tips, w, 1.0)
    assert weights.read_trained_on(run)["frames"]["auto"] == 2800
    doc = json.loads(ev.read_text())
    doc["dataset_sha256"] = _sha(tips.read_bytes())
    ev.write_text(json.dumps(doc))
    t = os.path.getmtime(w) + 10
    os.utime(ev, (t, t))
    hub = FakeHub()
    weights.publish(hub, "tip", w, manifest=_manifest({x["path"]: "a" * 64 for x in labels}),
                    run_dir=run, eval_path=ev, repo_id=REPO, now=NOW)
    (v,) = json.loads(hub.commits[0]["versions.json"])["versions"]
    assert v["frames"] == {"click": 40, "play": 7, "auto": 2800}
    assert "| 40 / 7 / 2800 |" in hub.commits[0]["README.md"].decode()


@pytest.mark.parametrize("have", [{}, {AUTO_LABELS: "f" * 64}], ids=["missing", "changed"])
def test_publish_refuses_when_the_automatic_label_file_is_not_the_snapshots(tmp_path, have):
    labels = [{"path": p, "sha256": "a" * 64} for p in [*LABEL_PATHS, AUTO_LABELS]]
    _refused(FakeHub(), tmp_path, r"auto_labels\.jsonl in snapshot .* is not the file",
             manifest=_manifest({**{p: "a" * 64 for p in LABEL_PATHS}, **have}),
             setup={"labels": labels})


# --- M5/M6: what the card says

def test_card_columns_and_unverified_rows(tmp_path):
    hub = FakeHub()
    _publish(hub, tmp_path, manifest=_manifest(), unverified=True, note="")
    _publish(hub, tmp_path, manifest=_manifest(), unverified=True, note="first | try\nit",
             setup={"data": b"weights-v2"})
    card = hub.commits[1]["README.md"].decode()
    assert "training frames (click / play / auto)" in card
    rows = [r for r in card.splitlines() if r.startswith("| tip-v")]
    assert rows[0].endswith("| unchecked | no, see note | first / try it |")
    assert rows[1].endswith("| unchecked | no |  |")
    assert "20261201-120000" not in card


def test_verified_row_shows_its_snapshot(tmp_path):
    hub = FakeHub()
    _publish(hub, tmp_path)
    assert "| 20261201-120000 | yes |" in hub.commits[0]["README.md"].decode()


# --- M7: pull after the replace

def test_pull_reports_a_weights_info_failure_after_the_replace(tmp_path, monkeypatch):
    hub = _published_two(tmp_path)
    dest = tmp_path / "out" / "best.pt"
    dest.parent.mkdir()

    def boom(*a, **k):
        raise weights.WeightsError("disk full")
    monkeypatch.setattr(weights, "write_info", boom)
    seen = []
    assert weights.pull(hub, "tip-v2", dest, now=NOW, warn=seen.append) is None
    assert dest.read_bytes() == b"weights-v2" and seen == ["disk full"]


# --- the temporary copy

def test_the_temporary_copy_is_removed(tmp_path, monkeypatch):
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    monkeypatch.setattr(__import__("tempfile"), "tempdir", str(scratch))
    hub = FakeHub()
    _publish(hub, tmp_path / "a")
    assert list(scratch.iterdir()) == []
    with pytest.raises(weights.WeightsError):
        _publish(hub, tmp_path / "b", setup={"eval_ds": "e" * 64})
    assert list(scratch.iterdir()) == []
    hub.on_commit = lambda: (_ for _ in ()).throw(weights.WeightsError("boom"))
    with pytest.raises(weights.WeightsError):
        _publish(hub, tmp_path / "c", setup={"data": b"weights-v3"})
    assert list(scratch.iterdir()) == []


# --- the real library's exception classes (M9)

def _real_exc(cls, status=None):
    try:
        import httpx2 as httpx
    except ImportError:
        httpx = pytest.importorskip("httpx")
    req = httpx.Request("GET", "https://example.invalid/x")
    resp = httpx.Response(status or 404, request=req)
    try:
        return cls("msg", response=resp)
    except TypeError:
        return cls("msg")


@pytest.mark.parametrize("name", ["RemoteEntryNotFoundError", "RevisionNotFoundError"])
def test_real_not_found_errors_are_key_errors(tmp_path, name):
    errors = pytest.importorskip("huggingface_hub.errors")
    hub, api = _hf(tmp_path)
    api.error = _real_exc(getattr(errors, name))
    with pytest.raises(KeyError):
        hub.read("versions.json")


def test_real_offline_error_is_not_mistaken_for_a_missing_file(tmp_path):
    errors = pytest.importorskip("huggingface_hub.errors")
    hub, api = _hf(tmp_path)
    api.error = errors.LocalEntryNotFoundError("offline, not cached")
    with pytest.raises(weights.WeightsError):
        hub.read("versions.json")


@pytest.mark.parametrize("name,status,text", [
    ("RepositoryNotFoundError", 401, "hf auth login"),
    ("GatedRepoError", 403, "hf auth login"),
    ("HfHubHTTPError", 403, "hf auth login"),
    ("HfHubHTTPError", 500, REPO)])
def test_real_http_errors_become_weights_errors(tmp_path, name, status, text):
    errors = pytest.importorskip("huggingface_hub.errors")
    hub, api = _hf(tmp_path)
    api.error = _real_exc(getattr(errors, name), status)
    with pytest.raises(weights.WeightsError, match=text):
        hub.tags()


def test_hfhub_commit_passes_the_parent(tmp_path):
    hub, api = _hf(tmp_path)
    api_kwargs = {}
    orig = api.create_commit

    def spy(repo_id, **kw):
        api_kwargs.update(kw)
        return orig(repo_id, **kw)
    api.create_commit = spy
    hub.commit({"a": b"1"}, "m", "abc123")
    assert api_kwargs["parent_commit"] == "abc123"
    hub.commit({"a": b"1"}, "m", None)
    assert api_kwargs["parent_commit"] is None


def test_train_tip_counts_jpeg_pictures_too(tmp_path, monkeypatch, capsys):
    data = _tip_dataset(tmp_path, monkeypatch)
    _stub_ultralytics(monkeypatch)
    for split, names in (("train", ("a.png", "b.jpg", "c.jpg")), ("val", ("d.jpg",))):
        (data / split / "images").mkdir(parents=True)
        for name in names:
            (data / split / "images" / name).write_bytes(b"x")
    monkeypatch.setattr(weights, "write_trained_on", lambda *a, **k: None)
    train.train_tip(epochs=1)
    assert "Tip dataset: 3 train / 1 val frames" in capsys.readouterr().out
