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

    def commit(self, files, message):
        self.commit_calls += 1
        if self.on_commit:
            self.on_commit()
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


def _setup(tmp_path, data=b"weights-v1", labels=None, trained_sha=None,
           with_trained=True, with_eval=True, eval_sha=None, e2e=0.9):
    run = tmp_path / "run"
    run.mkdir(exist_ok=True)
    w = run / "best.pt"
    w.write_bytes(data)
    sha = _sha(data)
    if with_trained:
        labels = labels if labels is not None else [
            {"path": p, "sha256": "a" * 64} for p in LABEL_PATHS]
        rec = {"format": 1, "weights_sha256": trained_sha or sha, "created": 1.0,
               "labels": labels, "frames": {"click": 40, "play": 7}}
        (run / config.TRAINED_ON_NAME).write_text(json.dumps(rec))
    ev = run / config.EVAL_JSON_NAME
    if with_eval:
        ev.write_text(json.dumps({
            "format": 1, "weights_sha256": eval_sha or sha, "split": "val",
            "frames": 10, "conf": 0.25, "imgsz": 640, "created": 2.0,
            "metrics": {"darts": 30, "found": 29, "false_detections": 1,
                        "frames_exact": 8, "tip_error_px_median": 2.0,
                        "tip_error_px_p90": 5.0, "tip_error_mm_median": 1.0,
                        "tip_error_mm_p90": 2.5, "scored_right": 27,
                        "scored_known": 30, "end_to_end": e2e}}))
        t = os.path.getmtime(w) + 10
        os.utime(ev, (t, t))
    return run, w, ev, sha


def _publish(hub, tmp_path, **kw):
    mf = kw.pop("manifest", _manifest())
    run, w, ev, _ = _setup(tmp_path, **kw.pop("setup", {}))
    return weights.publish(hub, "tip", w, manifest=mf, run_dir=run, eval_path=ev,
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
    (v,) = json.loads(tree["versions.json"])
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
    hub = FakeHub()
    run, w, ev, sha = _setup(tmp_path)
    t = os.path.getmtime(w) - 100
    os.utime(ev, (t, t))
    with pytest.raises(weights.WeightsError, match="eval_tip.py --json"):
        weights.publish(hub, "tip", w, manifest=_manifest(), run_dir=run,
                        eval_path=ev, repo_id=REPO, now=NOW)
    assert not hub.commits and not hub.tag_map


def test_eval_for_other_weights_is_refused(tmp_path):
    _refused(FakeHub(), tmp_path, "eval_tip.py --json", setup={"eval_sha": "f" * 64})


def test_no_trained_on_is_refused(tmp_path):
    _refused(FakeHub(), tmp_path, "--unverified", setup={"with_trained": False})


def test_null_labels_is_refused(tmp_path):
    hub = FakeHub()
    run, w, ev, sha = _setup(tmp_path)
    rec = json.loads((run / config.TRAINED_ON_NAME).read_text())
    rec["labels"] = None
    (run / config.TRAINED_ON_NAME).write_text(json.dumps(rec))
    with pytest.raises(weights.WeightsError, match="label files"):
        weights.publish(hub, "tip", w, manifest=_manifest(), run_dir=run,
                        eval_path=ev, repo_id=REPO, now=NOW)
    assert not hub.commits and not hub.tag_map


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
    hub = FakeHub()
    run, w, ev, _ = _setup(tmp_path)
    with pytest.raises(weights.WeightsError, match="--snapshot is required"):
        weights.publish(hub, "tip", w, manifest=None, run_dir=run, eval_path=ev,
                        repo_id=REPO, now=NOW)
    assert not hub.commits and not hub.tag_map


def test_same_weights_already_published(tmp_path):
    hub = FakeHub()
    _publish(hub, tmp_path)
    with pytest.raises(weights.WeightsError, match="already published as tip-v1"):
        _publish(hub, tmp_path)
    assert len(hub.commits) == 1 and hub.tag_map == {"tip-v1": 0}


def test_unknown_model_is_refused(tmp_path):
    hub = FakeHub()
    run, w, ev, _ = _setup(tmp_path)
    with pytest.raises(weights.WeightsError):
        weights.publish(hub, "nope", w, manifest=_manifest(), run_dir=run,
                        eval_path=ev, repo_id=REPO, now=NOW)


def test_unverified_is_recorded_as_such(tmp_path):
    hub = FakeHub()
    run, w, ev, _ = _setup(tmp_path, with_trained=False)
    weights.publish(hub, "tip", w, manifest=None, run_dir=run, eval_path=ev,
                    unverified=True, repo_id=REPO, now=NOW)
    (v,) = json.loads(hub.commits[0]["versions.json"])
    assert v["verified"] is False and v["snapshot"] is None
    assert v["manifest_sha256"] is None and v["frames"] is None
    assert "no, see note" in hub.commits[0]["README.md"].decode()
    # with a manifest
    hub2 = FakeHub()
    mf = _manifest()
    weights.publish(hub2, "tip", w, manifest=mf, run_dir=run, eval_path=ev,
                    unverified=True, repo_id=REPO, now=NOW)
    (v2,) = json.loads(hub2.commits[0]["versions.json"])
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
    (v,) = json.loads(hub.commits[0]["versions.json"])
    assert v["frames"] is None


@pytest.mark.parametrize("labels", [[], ["data/x.jsonl"], [{"path": "data/x.jsonl"}],
                                    [{"sha256": "a" * 64}], "nope"])
def test_bad_labels_are_refused_cleanly(tmp_path, labels):
    hub = FakeHub()
    run, w, ev, sha = _setup(tmp_path)
    rec = json.loads((run / config.TRAINED_ON_NAME).read_text())
    rec["labels"] = labels
    (run / config.TRAINED_ON_NAME).write_text(json.dumps(rec))
    with pytest.raises(weights.WeightsError):
        weights.publish(hub, "tip", w, manifest=_manifest(), run_dir=run,
                        eval_path=ev, repo_id=REPO, now=NOW)
    assert not hub.commits and not hub.tag_map


def test_empty_labels_say_the_record_does_not_know(tmp_path):
    run, w, ev, sha = _setup(tmp_path, labels=[])
    # labels=[] falls back to defaults in _setup, so write it directly
    rec = json.loads((run / config.TRAINED_ON_NAME).read_text())
    rec["labels"] = []
    (run / config.TRAINED_ON_NAME).write_text(json.dumps(rec))
    with pytest.raises(weights.WeightsError, match="label files"):
        weights.publish(FakeHub(), "tip", w, manifest=_manifest(), run_dir=run,
                        eval_path=ev, repo_id=REPO, now=NOW)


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
