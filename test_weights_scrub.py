"""The privacy guard on publish and weights.scrub_checkpoint (C1)."""

import os
import time
from pathlib import Path

import pytest

from dartscorer import config, weights
from test_weights import NOW, FakeHub, _refused, _setup, _publish


class _FakeModel:
    def __init__(self, args):
        self.args = args


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A made-up home directory and project under tmp_path."""
    home = tmp_path / "home" / "someone"
    proj = home / "code" / "proj"
    proj.mkdir(parents=True)
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setattr(config, "PROJECT_ROOT", proj)
    work = tmp_path / "work"
    work.mkdir()
    return types_ns(home=home, proj=proj, work=work, private=[str(home), str(proj)])


def types_ns(**kw):
    import types
    return types.SimpleNamespace(**kw)


def _checkpoint(m, extra=None):
    ck = {
        "train_args": {"data": str(m.proj / "data" / "tip" / "dataset.yaml"),
                       "project": str(m.proj / "runs" / "tip"), "epochs": 3,
                       "name": "darttip", "other": str(m.home / "elsewhere" / "x.yaml"),
                       "model": "yolo11n.pt"},
        "git": {"root": str(m.proj), "branch": "main"},
        "model": _FakeModel({"data": str(m.proj / "data" / "tip" / "dataset.yaml"), "epochs": 3}),
        "ema": None,
    }
    ck.update(extra or {})
    return ck


def _save(path, ck):
    import torch
    torch.save(ck, path)


def _load(path):
    import torch
    return torch.load(path, map_location="cpu", weights_only=False)


# --- the helpers

def test_private_strings_are_home_project_and_login(machine):
    got = weights.private_strings()
    assert str(machine.home) in got and str(machine.proj) in got
    assert "/someone/" in got
    assert str(machine.proj.resolve()) in got


def test_private_strings_skips_needles_that_would_match_everything(monkeypatch):
    monkeypatch.setenv("HOME", "/")
    assert "/" not in weights.private_strings() and "//" not in weights.private_strings()


def test_find_private_sees_a_needle_across_a_chunk_boundary(tmp_path, monkeypatch):
    monkeypatch.setattr(weights, "_SCAN_CHUNK", 16)
    needle = "/some/where/private"
    for pad in range(0, 40):
        f = tmp_path / "f.bin"
        f.write_bytes(b"x" * pad + needle.encode() + b"y" * 50)
        assert weights.find_private(f, [needle]) == needle
    f.write_bytes(b"x" * 100)
    assert weights.find_private(f, [needle]) is None


# --- publish refuses a leaking file

@pytest.mark.parametrize("which,kind", [(0, "home directory"), (1, "project directory")])
def test_publish_refuses_a_weights_file_with_a_machine_path(tmp_path, machine, which, kind):
    leaked = machine.private[which]
    hub = FakeHub()
    _refused(hub, tmp_path, rf"path from this machine \({kind}\).*weights scrub tip.*evaluate again",
             setup={"data": b"PK" + leaked.encode() + b"tail"},
             private_strings=machine.private[::-1])   # most specific first
    with pytest.raises(weights.WeightsError) as e:
        _publish(hub, tmp_path / "b", setup={"data": b"PK" + leaked.encode()},
                 private_strings=machine.private)
    assert leaked not in str(e.value)


def test_publish_refuses_the_login_name_as_a_path_component(tmp_path, machine):
    _refused(FakeHub(), tmp_path, r"\(user name\)",
             setup={"data": b"/someone/x"}, private_strings=["/someone/"])


def test_the_guard_applies_to_unverified_and_has_no_switch(tmp_path, machine):
    _refused(FakeHub(), tmp_path, "path from this machine", manifest=None, unverified=True,
             setup={"data": machine.private[1].encode()}, private_strings=machine.private)


def test_default_needles_come_from_this_machine(tmp_path, machine):
    _refused(FakeHub(), tmp_path, "home directory",
             setup={"data": str(machine.home).encode()})


def test_publish_accepts_a_clean_file_and_a_scrubbed_one(tmp_path, machine):
    hub = FakeHub()
    assert _publish(hub, tmp_path / "b", private_strings=machine.private,
                    setup={"data": b"nothing private"}).tag == "tip-v1"
    # a real checkpoint, scrubbed, then published
    p = machine.work / "best.pt"
    _save(p, _checkpoint(machine))
    assert weights.find_private(p, machine.private) is not None
    weights.scrub_checkpoint(p, now=NOW, private=machine.private)
    assert weights.find_private(p, machine.private) is None


# --- scrub_checkpoint

def test_scrub_rewrites_paths_drops_git_and_keeps_the_original(machine):
    p = machine.work / "best.pt"
    _save(p, _checkpoint(machine))
    (machine.work / config.WEIGHTS_INFO_NAME).write_text("{}")
    before = p.read_bytes()
    kept = weights.scrub_checkpoint(p, now=NOW, private=machine.private)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(NOW))
    assert kept == machine.work / f"best.{stamp}.pt" and kept.read_bytes() == before
    raw = p.read_bytes()
    assert all(s.encode() not in raw for s in machine.private)
    ck = _load(p)
    assert "git" not in ck
    assert ck["train_args"]["data"] == "data/tip/dataset.yaml"
    assert ck["train_args"]["project"] == "runs/tip"
    assert ck["train_args"]["other"] == "~/elsewhere/x.yaml"
    assert ck["train_args"]["epochs"] == 3 and ck["train_args"]["name"] == "darttip"
    assert ck["model"].args["data"] == "data/tip/dataset.yaml"
    assert not (machine.work / config.WEIGHTS_INFO_NAME).exists()
    assert sorted(x.name for x in machine.work.iterdir()) == [f"best.{stamp}.pt", "best.pt"]


def test_a_second_kept_copy_in_the_same_second_gets_a_suffix(machine):
    p = machine.work / "best.pt"
    _save(p, _checkpoint(machine))
    k1 = weights.scrub_checkpoint(p, now=NOW, private=machine.private)
    _save(p, _checkpoint(machine))
    k2 = weights.scrub_checkpoint(p, now=NOW, private=machine.private)
    assert k1 != k2 and k2.name.endswith("-1.pt") and k1.exists() and k2.exists()


def test_scrub_with_nothing_private_changes_nothing(machine):
    p = machine.work / "best.pt"
    _save(p, {"train_args": {"data": "data/tip/dataset.yaml"}, "model": None})
    t = 1_000_000_000
    os.utime(p, (t, t))
    before = p.read_bytes()
    assert weights.scrub_checkpoint(p, now=NOW, private=machine.private) is None
    assert p.read_bytes() == before and os.path.getmtime(p) == t
    assert [x.name for x in machine.work.iterdir()] == ["best.pt"]


def test_scrub_refuses_to_replace_the_file_with_one_that_still_leaks(machine):
    p = machine.work / "best.pt"
    _save(p, _checkpoint(machine, {"note": str(machine.proj / "x")}))
    before = p.read_bytes()
    with pytest.raises(weights.WeightsError, match="still contains"):
        weights.scrub_checkpoint(p, now=NOW, private=machine.private)
    assert p.read_bytes() == before
    assert [x.name for x in machine.work.iterdir()] == ["best.pt"]


def test_scrub_of_a_file_torch_cannot_read_is_a_weights_error(machine):
    p = machine.work / "best.pt"
    p.write_bytes(machine.private[0].encode() + b" not a checkpoint")
    with pytest.raises(weights.WeightsError):
        weights.scrub_checkpoint(p, now=NOW, private=machine.private)
    assert [x.name for x in machine.work.iterdir()] == ["best.pt"]


def test_scrub_missing_file_is_a_weights_error(machine):
    with pytest.raises(weights.WeightsError):
        weights.scrub_checkpoint(machine.work / "nope.pt", now=NOW, private=machine.private)


def test_a_scrubbed_checkpoint_publishes(tmp_path, machine):
    run, w, ev, sha = _setup(tmp_path)
    _save(w, _checkpoint(machine))
    weights.scrub_checkpoint(w, now=NOW, private=machine.private)
    sha = weights.file_sha256(w)
    import json
    rec = json.loads(ev.read_text())
    rec["weights_sha256"] = sha
    ev.write_text(json.dumps(rec))
    os.utime(ev, (os.path.getmtime(w) + 10,) * 2)
    hub = FakeHub()
    done = weights.publish(hub, "tip", w, manifest=None, run_dir=run, eval_path=ev,
                           unverified=True, repo_id="your-name/dart-tip", now=NOW,
                           private_strings=machine.private)
    assert done.tag == "tip-v1"
    assert all(s.encode() not in hub.commits[0]["tip/best.pt"] for s in machine.private)


# --- train_tip scrubs before it records

def _train_env(tmp_path, monkeypatch):
    import json
    import sys
    import types
    data = tmp_path / "tip"
    data.mkdir()
    (data / "dataset.yaml").write_text("x: 1\n")
    (data / "tips.json").write_text(json.dumps({"format": "box"}))
    runs = tmp_path / "runs"
    monkeypatch.setattr(config, "TIP_DATASET_DIR", data)
    monkeypatch.setattr(config, "TIP_RUNS_DIR", runs)
    monkeypatch.setattr(config, "TIP_WEIGHTS_PATH", runs / config.TIP_RUN_NAME / "weights" / "best.pt")

    class Stub:
        def __init__(self, *a, **k):
            pass

        def train(self, **k):
            return None
    mod = types.ModuleType("ultralytics")
    mod.YOLO = Stub
    monkeypatch.setitem(sys.modules, "ultralytics", mod)
    return config.TIP_WEIGHTS_PATH


def test_train_tip_scrubs_then_records_the_scrubbed_hash(tmp_path, monkeypatch, capsys, machine):
    from dartscorer import train
    w = _train_env(tmp_path, monkeypatch)
    w.parent.mkdir(parents=True)
    _save(w, _checkpoint(machine))
    train.train_tip(epochs=1)
    out = capsys.readouterr().out
    assert "Scrubbed" in out and "Recorded what it was trained on" in out
    assert weights.find_private(w, machine.private) is None
    rec = weights.read_trained_on(config.TIP_RUNS_DIR / config.TIP_RUN_NAME)
    assert rec["weights_sha256"] == weights.file_sha256(w)
    assert [p.name for p in w.parent.iterdir()] == ["best.pt"]   # the kept copy is gone


def test_train_tip_survives_a_failed_scrub(tmp_path, monkeypatch, capsys):
    from dartscorer import train
    w = _train_env(tmp_path, monkeypatch)
    w.parent.mkdir(parents=True)
    w.write_bytes(b"abc")

    def boom(*a, **k):
        raise weights.WeightsError("torch fell over")
    monkeypatch.setattr(weights, "scrub_checkpoint", boom)
    train.train_tip(epochs=1)
    out = capsys.readouterr().out
    assert "weights scrub: not done (torch fell over)" in out
    assert "Recorded what it was trained on" in out


def test_train_tip_does_not_delete_a_file_it_did_not_make(tmp_path, monkeypatch):
    from dartscorer import train
    w = _train_env(tmp_path, monkeypatch)
    w.parent.mkdir(parents=True)
    w.write_bytes(b"abc")
    older = w.parent / "best.20260101-000000.pt"
    older.write_bytes(b"older")
    train.train_tip(epochs=1)      # nothing to scrub: nothing is deleted
    assert older.exists()
