import hashlib
import json
import os
import sys
import time

import pytest

from dartscorer import config, store, weights
from dartscorer.storebackends import load_remotes
from dartscorer.weightscli import main
from test_weights import FakeHub

OLD = 1_600_000_000
LABELS = {"data/v3/annotations.jsonl": b"clicks\n", "data/play_labels.jsonl": b"play\n"}


def _sha(b):
    return hashlib.sha256(b).hexdigest()


class Env:
    def __init__(self, tmp_path, monkeypatch):
        self.tmp = tmp_path
        self.root = tmp_path / "project"
        self.root.mkdir()
        for rel, data in LABELS.items():
            p = self.root / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(data)
            os.utime(p, (OLD, OLD))
        self.remote = tmp_path / "remote_a"
        self.other = tmp_path / "remote_b"
        self.remotes = tmp_path / "store.toml"
        self.remotes.write_text(
            'default = ["a"]\n'
            f'[remote.a]\nkind = "folder"\npath = "{self.remote}"\n'
            f'[remote.b]\nkind = "folder"\npath = "{self.other}"\n')
        self.run_dir = self.root / "runs" / "tip" / "run"
        self.weights_path = self.run_dir / "weights" / "best.pt"
        monkeypatch.setattr(config, "PROJECT_ROOT", self.root)
        monkeypatch.setattr(config, "TIP_WEIGHTS_PATH", self.weights_path)
        monkeypatch.setattr(config, "HF_REPO_ID", "")
        self.hub = FakeHub()
        self.lines = []

    def snapshot(self, remote="a", label=None):
        remotes, _ = load_remotes(self.remotes)
        result = store.push(self.root, [remotes[remote]],
                            include=tuple(LABELS), exclude=(), label=label,
                            index=None, settle_seconds=0.0)
        return result.manifest.name

    def train(self, data=b"weights-1", e2e=0.875):
        self.weights_path.parent.mkdir(parents=True, exist_ok=True)
        self.weights_path.write_bytes(data)
        sha = _sha(data)
        (self.run_dir / config.TRAINED_ON_NAME).write_text(json.dumps({
            "format": 1, "weights_sha256": sha, "created": 1.0,
            "labels": [{"path": p, "sha256": _sha(d)} for p, d in LABELS.items()],
            "dataset_sha256": "d" * 64, "frames": {"click": 40, "play": 7}}))
        ev = self.run_dir / config.EVAL_JSON_NAME
        ev.write_text(json.dumps({
            "format": 1, "weights_sha256": sha, "split": "test", "frames": 10,
            "dataset_sha256": "d" * 64,
            "conf": 0.25, "imgsz": 640, "created": 2.0,
            "metrics": {"darts": 30, "end_to_end": e2e}}))
        t = os.path.getmtime(self.weights_path) + 10
        os.utime(ev, (t, t))
        return sha

    def run(self, *argv, hub=True):
        self.lines = []
        return main(list(argv), hub=self.hub if hub else None,
                    remotes_path=self.remotes, out=self.lines.append)

    @property
    def text(self):
        return "\n".join(self.lines)


@pytest.fixture
def env(tmp_path, monkeypatch):
    return Env(tmp_path, monkeypatch)


def test_publish_then_list_then_which(env):
    sha = env.train()
    snap = env.snapshot()
    before = time.strftime("%Y-%m-%d", time.gmtime())
    assert env.run("which") == 0
    assert env.lines == ["tip  runs/tip/run/weights/best.pt  unpublished"]
    assert env.run("publish", "tip", "--snapshot", snap) == 0
    assert env.lines[0] == f"Published tip-v1 ({sha[:12]}) to (test)"
    assert env.run("list") == 0
    day = env.lines[0].split()[1]
    assert day in {before, time.strftime("%Y-%m-%d", time.gmtime())}
    assert env.lines == [f"tip-v1  {day}  87.5% end to end  {snap}  verified"]
    assert env.run("which") == 0
    assert env.lines == ["tip  runs/tip/run/weights/best.pt  tip-v1"]
    assert (env.weights_path.parent / config.WEIGHTS_INFO_NAME).exists()


def test_publish_reads_the_snapshot_from_the_named_remote(env):
    env.train()
    snap = env.snapshot("b", label="onb")
    assert env.run("publish", "tip", "--snapshot", snap) == 1   # default remote a lacks it
    assert snap in env.text and "\n" not in env.text
    assert env.run("publish", "tip", "--snapshot", snap, "--on", "b") == 0
    assert env.lines[0].startswith("Published tip-v1")


def test_publish_without_snapshot_is_usage_error(env):
    env.train()
    assert env.run("publish", "tip") == 2
    assert "--snapshot" in env.text and "--unverified" in env.text
    assert env.hub.commit_calls == 0


def test_publish_unverified_needs_no_snapshot_and_no_remotes_file(env):
    env.train()
    env.remotes.unlink()
    assert env.run("publish", "tip", "--unverified", "--note", "first") == 0
    assert env.lines[0].startswith("Published tip-v1")
    assert env.run("list") == 0
    assert env.lines[0].endswith("  unverified")


def test_publish_unknown_snapshot_exits_1_with_one_line(env):
    env.train()
    assert env.run("publish", "tip", "--snapshot", "20990101-000000") == 1
    assert len(env.lines) == 1 and "20990101-000000" in env.text
    assert env.hub.commit_calls == 0


def test_publish_missing_remotes_file_exits_1(env):
    env.train()
    env.remotes.unlink()
    assert env.run("publish", "tip", "--snapshot", "x") == 1
    assert len(env.lines) == 1


def test_publish_no_weights_file_exits_1(env):
    assert env.run("publish", "tip", "--unverified") == 1
    assert len(env.lines) == 1 and "best.pt" in env.text


def test_which_without_weights(env):
    assert env.run("which") == 0
    assert env.lines == ["tip  runs/tip/run/weights/best.pt  no weights file"]


def test_refusal_prints_one_line_and_exits_1(env):
    env.train()
    snap = env.snapshot()
    (env.run_dir / config.EVAL_JSON_NAME).unlink()
    assert env.run("publish", "tip", "--snapshot", snap) == 1
    assert len(env.lines) == 1 and "eval" in env.text
    assert env.hub.commit_calls == 0


def test_republish_after_failed_tag_prints_tagged(env):
    env.train()
    snap = env.snapshot()
    env.hub.fail_tag_once = True
    assert env.run("publish", "tip", "--snapshot", snap) == 1
    assert env.run("publish", "tip", "--snapshot", snap) == 0
    assert env.lines[0] == "Tagged tip-v1 (the upload was already there)"


def test_info_error_is_one_extra_line_and_exit_0(env, monkeypatch):
    env.train()
    snap = env.snapshot()

    def boom(*a, **k):
        raise weights.WeightsError("disk full")
    monkeypatch.setattr(weights, "write_info", boom)
    assert env.run("publish", "tip", "--snapshot", snap) == 0
    assert env.lines[0].startswith("Published tip-v1")
    assert env.lines[1] == "weights.json: not written (disk full)"


def test_pull_prints_where_and_what_it_kept(env):
    env.train(b"weights-1")
    snap = env.snapshot()
    assert env.run("publish", "tip", "--snapshot", snap) == 0
    env.weights_path.write_bytes(b"other local weights")
    assert env.run("pull", "tip-v1") == 0
    assert env.lines[0] == "Pulled tip-v1 to runs/tip/run/weights/best.pt"
    assert env.lines[1].startswith("Kept the old weights as best.")
    assert env.weights_path.read_bytes() == b"weights-1"
    assert env.run("pull", "tip-v9") == 1
    assert len(env.lines) == 1 and "tip-v1" in env.text


def test_unknown_model_is_usage_error(env):
    assert env.run("publish", "nope", "--unverified") == 2
    assert "nope" in env.text and "tip" in env.text
    assert env.run("pull", "nope-v1") == 2


def test_no_command_is_usage_error(env):
    assert env.run() == 2


def test_empty_repo_id_exits_2_and_says_how(env, monkeypatch):
    for argv in (["list"], ["which"], ["pull", "tip-v1"], ["publish", "tip", "--unverified"]):
        monkeypatch.delitem(sys.modules, "huggingface_hub", raising=False)
        assert env.run(*argv, hub=False) == 2
        assert "HF_REPO_ID" in env.text and len(env.lines) == 1
        assert "huggingface_hub" not in sys.modules


def test_list_on_an_empty_repo(env):
    assert env.run("list") == 0
    assert env.lines == ["No versions published."]


def test_list_without_an_evaluation_figure(env):
    env.train(e2e=None)
    assert env.run("publish", "tip", "--unverified") == 0
    assert env.run("list") == 0
    assert "  - end to end  " in env.text
    assert "%" not in env.text


def test_pull_of_matching_weights_says_already_have(env):
    env.train(b"weights-1")
    assert env.run("publish", "tip", "--unverified") == 0
    assert env.run("pull", "tip-v1") == 0
    assert env.lines == ["Already have tip-v1 at runs/tip/run/weights/best.pt"]


def test_pull_error_shows_project_relative_path(env, monkeypatch):
    env.train(b"weights-1")
    assert env.run("publish", "tip", "--unverified") == 0
    env.weights_path.write_bytes(b"other")
    import shutil
    def boom(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(weights.shutil, "copy2", boom)
    assert env.run("pull", "tip-v1") == 1
    assert "runs/tip/run/weights/best.pt" in env.text and str(env.root) not in env.text



def test_pull_tells_when_weights_json_could_not_be_written(env, monkeypatch):
    env.train(b"weights-1")
    assert env.run("publish", "tip", "--unverified") == 0
    env.weights_path.write_bytes(b"other")

    def boom(*a, **k):
        raise weights.WeightsError("disk full")
    monkeypatch.setattr(weights, "write_info", boom)
    assert env.run("pull", "tip-v1") == 0
    assert env.lines[0].startswith("Pulled tip-v1")
    assert env.lines[-1] == "weights.json: not written (disk full)"
    assert env.weights_path.read_bytes() == b"weights-1"


# --- scrub

def _leaky(env, monkeypatch):
    import torch
    monkeypatch.setenv("HOME", str(env.tmp / "home"))
    env.weights_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"train_args": {"data": str(env.root / "data" / "tip" / "dataset.yaml")},
                "git": {"root": str(env.root)}, "model": None}, env.weights_path)


def test_scrub_needs_no_hub_and_no_repo_id(env, monkeypatch):
    _leaky(env, monkeypatch)
    assert env.run("scrub", "tip", hub=False) == 0
    stamp = time.strftime("%Y%m%d")
    assert len(env.lines) == 1
    line = env.lines[0]
    assert line.startswith("Scrubbed runs/tip/run/weights/best.pt; kept the old file as best.")
    assert line.endswith("Evaluate again: uv run python scripts/eval_tip.py --json "
                         "runs/tip/run/" + config.EVAL_JSON_NAME)
    assert stamp in line and str(env.root) not in line
    assert str(env.root).encode() not in env.weights_path.read_bytes()


def test_scrub_with_nothing_to_scrub(env, monkeypatch):
    monkeypatch.setenv("HOME", str(env.tmp / "home"))
    env.train(b"clean bytes")
    assert env.run("scrub", "tip", hub=False) == 0
    assert env.lines == ["Nothing to scrub in runs/tip/run/weights/best.pt"]


def test_scrub_without_weights_exits_1(env):
    assert env.run("scrub", "tip", hub=False) == 1
    assert len(env.lines) == 1 and "best.pt" in env.text


def test_scrub_of_an_unknown_model_is_usage_error(env):
    assert env.run("scrub", "nope", hub=False) == 2
