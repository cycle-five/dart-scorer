# Published Weights Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `uv run weights` publishes the tip model to one public Hugging Face model repo as numbered versions, each tied to the snapshot holding the label files it was trained on, and pulls, lists and identifies versions.

**Architecture:** `weights.py` holds everything: the training record (`trained_on.json`), the version list (`versions.json`), the generated model card, and publish / pull / which, all talking to a small `Hub` interface. `HFHub` (same file, `huggingface_hub` imported lazily inside it) is the only code that reaches Hugging Face; tests use a `FakeHub`. `weightscli.py` is the argparse front end. The dataset builder, the trainer and the evaluator each gain a few lines that write the facts `publish` later checks. The scorer reads one local file to name its weights and never contacts Hugging Face.

**Tech Stack:** Python 3.13, stdlib, `huggingface_hub`, the snapshot store from 0.9.0 (`store.load_manifest`, `storebackends.load_remotes`), pytest.

**Spec:** `docs/superpowers/specs/2026-12-05-storage-and-weights-design.md`, Part 2 ("Part 2: weights on Hugging Face (0.10.0)" and the Weights line under "Testing").

## Global Constraints

- Tests live in the repo root as `test_*.py` and run with `QT_QPA_PLATFORM=offscreen uv run python -m pytest <file> -q`. Use `uv` only.
- Tests never read or write `data/`, `runs/`, the real `store.toml`, the network, Hugging Face, a real host or a real bucket. Everything goes through `tmp_path`, monkeypatched `config` paths and `FakeHub`.
- Never run the scorer. Never run `uv run weights publish`, `pull` or `which`, or `uv run store`, against the real project: the first publish is the owner's (it is public and cannot be fully taken back). Never run `uv run train` or `scripts/eval_tip.py` for real.
- Only the tip model is published. `weights.MODELS = {"tip": config.TIP_WEIGHTS_PATH}`; the repo layout `<model>/best.pt` and tags `<model>-vN` leave room for another.
- Hugging Face repo files: `tip/best.pt`, `versions.json`, `README.md`. A version is a git tag `tip-vN` on that repo; N is the next free integer for that model, starting at 1.
- `versions.json` is `{"format": 1, "versions": [...]}`, oldest first, written with `json.dumps(..., indent=2, sort_keys=True) + "\n"`. Each version: `tag`, `model`, `date` (`YYYY-MM-DD`, UTC), `sha256` (of the weights), `snapshot` (name or `null`), `manifest_sha256` (or `null`), `verified` (bool), `frames` (`{"click": int, "play": int}` or `null`), `eval` (the eval JSON's `metrics` object), `note`.
- A published claim is checked, not trusted: `publish` refuses unless the named snapshot's manifest holds every label file recorded at training time with exactly the recorded SHA-256, unless `trained_on.json` names the weights being published, and unless the evaluation result is for these exact weights. `--unverified` skips only the snapshot and `trained_on.json` checks and records `"verified": false`.
- The card says licence `agpl-3.0`, links `config.PROJECT_URL` (`https://github.com/cycle-five/dart-scorer`), and contains no picture and no path, host or user name from the owner's machine.
- `config.HF_REPO_ID = ""` until the owner creates the repo; every `weights` sub-command that needs the hub exits 2 with one line saying to set it.
- No token handling in this code: authentication is whatever `hf auth login` stored. No secret, token or real account name in any committed file.
- The scorer never imports `huggingface_hub` and never raises because of anything in `weights.py`.
- Every commit message ends with exactly this trailer and no other `Co-Authored-By` line: `Co-Authored-By: Claude & Lothrop (cycle.five@proton.me)`
- Never `git add` anything under `.superpowers/`; commit with explicit paths.

## Review Focus

1. A publish that uploads the commit and then fails to tag (network drop): the next `publish` of the same weights must finish the job (create the missing tag) rather than refuse as "already published" and leave `versions.json` naming a tag that does not exist. (Task 3)
2. Play labels read from outside the project (`build_tip_dataset.py --labels /elsewhere/x.jsonl`): the recorded path cannot be in any snapshot, so `publish` must refuse with a message naming that file, not crash on a path error. (Tasks 1, 3)
3. `train --tip --resume` after the dataset was rebuilt, or a `tips.json` from before this change with no `sources`: `trained_on.json` must not claim label hashes it does not know; it is written with `"labels": null` and `publish` refuses it as unverifiable (suggesting `--unverified`). (Tasks 2, 3)
4. `pull TAG` when the download is truncated or the hub's file does not match `versions.json`: the local weights file must be untouched and no `weights.json` written. (Task 3)
5. A corrupt, empty or stale `weights.json` beside the weights (the file was retrained since): the scorer says "unpublished weights" and starts normally. (Task 5)

## File Structure

- Create `src/dartscorer/weights.py`: training record, versions, card, `Hub`, `HFHub`, publish/pull/which/describe.
- Create `src/dartscorer/weightscli.py`: `main(argv=None, *, hub=None, remotes_path=None, out=print) -> int`.
- Modify `scripts/build_tip_dataset.py`: `sources` in `tips.json`.
- Modify `scripts/eval_tip.py`: `--json PATH`.
- Modify `src/dartscorer/train.py` (`train_tip`): write `trained_on.json`.
- Modify `src/dartscorer/scorer.py`: one start-up line.
- Modify `src/dartscorer/config.py`: `HF_REPO_ID`, `PROJECT_URL`, `WEIGHTS_INFO_NAME = "weights.json"`, `TRAINED_ON_NAME = "trained_on.json"`, `EVAL_JSON_NAME = "eval.json"`.
- Modify `pyproject.toml`: `huggingface_hub` dependency, script `weights = "dartscorer.weightscli:main"`, version `0.10.0`.
- Create `docs/weights.md`; modify `README.md` (Models section), `CLAUDE.md`, `docs/store.md` (one cross-reference).
- Tests: `test_weights.py`, `test_weightscli.py`, additions to `test_build_tip_dataset.py`, new `test_eval_tip.py`.

---

### Task 1: The dataset and the evaluation record what they used

**Files:**
- Modify: `scripts/build_tip_dataset.py`, `scripts/eval_tip.py`, `src/dartscorer/config.py`
- Test: `test_build_tip_dataset.py` (add), `test_eval_tip.py` (create)

**Interfaces:**
- Produces: `tips.json` gains a top-level `"sources"`:
  `{"labels": [{"path": str, "sha256": str}, ...], "frames": {"click": int, "play": int}}`.
  `path` is relative to `config.PROJECT_ROOT` with forward slashes when the file is inside it, otherwise the absolute path. `labels` lists `config.DATASET_DIR / "annotations.jsonl"` always, and the play label file only when play frames were read from it (file exists and not `--no-play`). `frames` counts usable frames by source (collector clicks, play labels).
- Produces: `scripts/eval_tip.py --json PATH` writes
  `{"format": 1, "weights_sha256": str, "split": str, "frames": int, "conf": float, "imgsz": int, "created": float, "metrics": {...}}`
  where `metrics` has exactly these keys, each a number or `null`: `darts`, `found`, `false_detections`, `frames_exact`, `tip_error_px_median`, `tip_error_px_p90`, `tip_error_mm_median`, `tip_error_mm_p90`, `scored_right`, `scored_known`, `end_to_end` (a fraction `scored_right / scored_known`, `null` when no mapping or `scored_known == 0`).
- Produces: `eval_tip.build_metrics(n_gt, n_found, n_false, frames_exact, errs_px, errs_mm, seg_ok, n_known) -> dict` (pure; `main` calls it for the JSON) and `eval_tip.write_eval_json(path, weights_path, split, n_frames, conf, imgsz, metrics, now) -> None` (hashes the weights with `hashlib.sha256` in 1 MiB chunks, writes via a temp file and `os.replace`).
- Config: add `TRAINED_ON_NAME = "trained_on.json"`, `EVAL_JSON_NAME = "eval.json"`, `WEIGHTS_INFO_NAME = "weights.json"`, `HF_REPO_ID = ""`, `PROJECT_URL = "https://github.com/cycle-five/dart-scorer"` next to the tip weights constants.

- [ ] **Step 1: Failing tests in `test_build_tip_dataset.py`** (reuse `_run_main`; it monkeypatches `config.DATASET_DIR` and `config.TIP_DATASET_DIR` under `tmp_path`, so recorded paths are absolute there, which is the outside-the-project case):
  - `test_tips_json_records_label_hashes_and_counts`: after a build with play labels, `sources["labels"]` has two entries whose `sha256` equal `hashlib.sha256(file bytes).hexdigest()` of the annotations file and the play label file, and `sources["frames"] == {"click": <collector frames used>, "play": <play frames used>}`.
  - `test_tips_json_omits_play_labels_when_not_used`: with `--no-play`, and with a missing labels file, `sources["labels"]` has one entry and `frames["play"] == 0`.
  - `test_label_path_inside_the_project_is_relative`: monkeypatch `config.PROJECT_ROOT` to `tmp_path`; the recorded paths are relative with forward slashes.
  - `test_frames_key_is_unchanged`: `tips.json` still has `format` and `frames` exactly as before (compare with the existing expectations).
- [ ] **Step 2:** Run them; expect failures on the missing `sources` key.
- [ ] **Step 3:** Implement. `write_dataset(out_dir, frames, splits, fmt, sources=None)` writes `sources` when given; `main` hashes each label file before reading it and builds `sources`. `--stats` still writes nothing.
- [ ] **Step 4: Failing tests in `test_eval_tip.py`** (import the script the way `test_build_tip_dataset.py` imports its script; no model, no dataset):
  - `test_build_metrics_values`: `build_metrics(10, 9, 1, 3, [1.0, 2.0, 3.0], [0.5, 1.5, 2.5], 8, 10)` gives `darts 10, found 9, false_detections 1, frames_exact 3, tip_error_px_median 2.0, tip_error_mm_median 1.5, scored_right 8, scored_known 10, end_to_end 0.8`.
  - `test_build_metrics_without_a_mapping`: `errs_mm=[]` gives `null` for both mm keys and for `scored_right`, `scored_known`, `end_to_end`.
  - `test_build_metrics_with_nothing_found`: empty `errs_px` gives `null` px keys and does not raise.
  - `test_write_eval_json_names_the_weights`: a fake weights file in `tmp_path`; the JSON's `weights_sha256` is its hash, `format` is 1, and no `*.tmp` file is left behind.
- [ ] **Step 5:** Run; expect import/attribute failures. Implement `build_metrics`, `write_eval_json` and the `--json` flag (default `None`; `main` prints `Wrote <path>` after the existing output). The printed report is unchanged.
- [ ] **Step 6:** Run `test_build_tip_dataset.py test_eval_tip.py test_tipdata.py -q`; all pass.
- [ ] **Step 7: Commit** `scripts/build_tip_dataset.py scripts/eval_tip.py src/dartscorer/config.py test_build_tip_dataset.py test_eval_tip.py` as "Weights: the dataset records its label files, the evaluation writes JSON".

### Task 2: The training record

**Files:**
- Create: `src/dartscorer/weights.py`
- Modify: `src/dartscorer/train.py` (`train_tip` only)
- Test: `test_weights.py` (create)

**Interfaces:**
- Consumes: `tips.json` `sources` (Task 1), `config.TRAINED_ON_NAME`.
- Produces in `weights.py`:
  - `class WeightsError(Exception)`.
  - `file_sha256(path: Path) -> str`.
  - `write_trained_on(run_dir: Path, tips_path: Path, weights_path: Path, now: float) -> Path`: writes `run_dir / config.TRAINED_ON_NAME` as `{"format": 1, "weights_sha256", "created", "labels": [...] | null, "frames": {...} | null}` (labels and frames copied from `tips.json` `sources`; both `null` when `tips.json` has no `sources`), via a temp file and `os.replace`. Raises `WeightsError` when the weights file or `tips.json` is missing or unreadable.
  - `read_trained_on(run_dir: Path) -> dict | None`: `None` when the file is missing; `WeightsError` when it is not a JSON object with `format == 1`.
- `train_tip`: after `model.train(...)` returns, call `write_trained_on(run_dir, meta_path, config.TIP_WEIGHTS_PATH, time.time())` inside `try/except Exception` that prints one line `trained_on.json: not written (<error>)`; on success print `Recorded what it was trained on: <path>`. With `resume=True`, pass a flag so the record is written with `labels` and `frames` `null` (the dataset may have been rebuilt since the run began): `write_trained_on(..., known=not resume)`.

- [ ] **Step 1: Failing tests** in `test_weights.py`:
  - `test_write_trained_on_copies_sources_and_hashes_the_weights`.
  - `test_write_trained_on_without_sources_records_null` (old `tips.json`).
  - `test_write_trained_on_unknown_when_resumed` (`known=False` gives `null` even when `sources` exist).
  - `test_write_trained_on_missing_weights_raises_weights_error`.
  - `test_read_trained_on_missing_is_none`, `test_read_trained_on_rejects_garbage` (a list, bad JSON, `format: 2`).
  - `test_train_tip_survives_a_failed_record`: monkeypatch `weights.write_trained_on` to raise and `ultralytics.YOLO` to a stub whose `train` returns `None`, with `config.TIP_DATASET_DIR`, `TIP_RUNS_DIR`, `TIP_WEIGHTS_PATH` under `tmp_path`; `train.train_tip(epochs=1)` returns and the captured output has the `not written` line. (If stubbing `ultralytics.YOLO` proves impractical, factor the post-training lines into `train._record_trained_on(run_dir, meta_path, resume)` and test that function instead; say which in the report.)
- [ ] **Step 2:** Run; expect `ModuleNotFoundError: dartscorer.weights`.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `test_weights.py -q`; pass.
- [ ] **Step 5: Commit** `src/dartscorer/weights.py src/dartscorer/train.py test_weights.py` as "Weights: training records the label files it used".

### Task 3: Versions, the card, publish, pull and which over a Hub

**Files:**
- Modify: `src/dartscorer/weights.py`
- Test: `test_weights.py`

**Interfaces:**
- Consumes: `store.Manifest` (`.name`, `.files` of `Entry(path, sha256, size)`, `.digest()`), Task 1's eval JSON, Task 2's `read_trained_on`.
- Produces:
  ```python
  class Hub(Protocol):
      def read(self, path: str, revision: str | None = None) -> bytes: ...   # KeyError when absent (file or whole repo empty)
      def commit(self, files: dict[str, bytes | Path], message: str) -> str: ...   # one commit; returns its revision id
      def tag(self, name: str, revision: str) -> None: ...                    # WeightsError if the tag exists
      def tags(self) -> set[str]: ...
      def download(self, path: str, revision: str, dest: Path) -> None: ...   # writes dest; KeyError when absent

  MODELS: dict[str, Path]                      # {"tip": config.TIP_WEIGHTS_PATH}, read at call time via models()
  def models() -> dict[str, Path]
  def load_versions(hub: Hub, revision: str | None = None) -> list[dict]      # [] when versions.json is absent
  def next_tag(versions: list[dict], model: str) -> str
  def render_card(versions: list[dict], repo_id: str) -> str
  def check_training(trained_on: dict | None, weights_sha: str, manifest: Manifest) -> dict   # returns {"click","play"} frames or raises WeightsError
  def load_eval(path: Path, weights_path: Path, weights_sha: str) -> dict     # the metrics; WeightsError when missing, stale or for other weights
  @dataclass(frozen=True)
  class Published: tag: str; sha256: str; repaired: bool
  def publish(hub: Hub, model: str, weights_path: Path, *, manifest: Manifest | None, run_dir: Path,
              eval_path: Path, note: str = "", unverified: bool = False, repo_id: str, now: float) -> Published
  def pull(hub: Hub, tag: str, dest: Path, *, now: float) -> Path | None      # the kept copy of a differing old file, or None
  def which(hub: Hub, paths: dict[str, Path]) -> dict[str, str | None]        # model -> tag or None (None also when the file is missing)
  def write_info(weights_path: Path, version: dict) -> None                   # weights.json beside the weights
  ```
- Rules:
  - `publish` order: hash the weights; `load_eval`; unless `unverified`, `check_training` (needs `manifest`, else `WeightsError("--snapshot is required ...")`); `load_versions`; if a version with this `sha256` exists: when its tag is in `hub.tags()` raise `WeightsError("these weights are already published as <tag>")`, otherwise create the tag at the revision that holds that `versions.json` (the hub's current head; `commit` is not called) and return `Published(tag, sha, repaired=True)`. Otherwise append the version, `hub.commit({"<model>/best.pt": weights_path, "versions.json": bytes, "README.md": bytes}, "Publish <tag>")`, `hub.tag(tag, revision)`, `write_info`, return.
  - To repair, `Hub` needs the head revision: add `def head(self) -> str` to the protocol.
  - `check_training` messages (each names the fix): no `trained_on.json` ("these weights have no training record; publish them once with --unverified"); `labels` null (same advice, saying the record does not know its label files); `weights_sha256` differs ("trained_on.json is for other weights: retrain or re-run the evaluation for the file being published"); a label path absent from the manifest or with another hash: `"<path> in snapshot <name> is not the file the model was trained on (or is missing): push a snapshot before the labels change again (push, build the dataset, train, evaluate, publish)"`.
  - `load_eval`: missing file, `format != 1`, `weights_sha256` differs, or the eval file's mtime older than the weights file's mtime each raise `WeightsError` naming `uv run python scripts/eval_tip.py --json <path>`.
  - `unverified=True` records `"verified": false`, `snapshot`/`manifest_sha256` from `manifest` when one was given else `null`, `frames` from `trained_on` when known else `null`.
  - `pull`: read `versions.json` at revision `tag` (`WeightsError` for an unknown tag, listing known tags); download `<model>/best.pt` at that tag to `dest.with_name(dest.name + ".download")`; its hash must equal the version's `sha256`, else delete the download and raise; if `dest` exists with another hash, copy it to `best.<YYYYMMDD-HHMMSS>.pt` beside it (never overwrite an existing kept copy: add `-1`, `-2`); `os.replace` the download onto `dest`; `write_info`. A `dest` that already has the right hash is left alone (still writes `weights.json`).
  - `weights.json`: `{"format": 1, "tag", "sha256", "snapshot", "manifest_sha256", "verified"}`.
  - `render_card`: YAML front matter (`license: agpl-3.0`, `library_name: ultralytics`, `tags: [object-detection, darts]`), a title, two or three sentences on what the model is (one class, the point where a dart enters the board; the scorer turns it into a score with the board calibration), the GitHub link, how to use it (`uv run weights pull <newest tag>` then `uv run scorer`), the licence line, and a table of versions newest first: tag, date, frames (click / play), end to end (as a percentage, `-` when null), snapshot, verified (`yes` / `no, see note`), note. Ends with a line saying the card is generated.

- [ ] **Step 1: `FakeHub` in `test_weights.py`**: in-memory commits (`list[dict[str, bytes]]`, each a full tree), tags (`dict[str, int]`), counters for calls, and a `fail_tag_once` switch. `read`/`download` resolve a revision (`None` = head, a tag, or a commit id).
- [ ] **Step 2: Failing tests** (helpers build a weights file, `trained_on.json`, `eval.json` and a `Manifest` in `tmp_path`):
  - publish: `test_publish_uploads_weights_versions_and_card_in_one_commit_then_tags` (one commit, tag `tip-v1`, `versions.json` content field by field, `weights.json` written); `test_second_publish_is_v2`; `test_versions_json_is_stable_bytes` (indent 2, sorted keys, trailing newline).
  - refusals, each asserting on `match=` and that the hub has no new commit and no tag: no eval; eval older than the weights; eval for other weights; no `trained_on.json`; `labels` null; `trained_on.json` for other weights; label file missing from the manifest; label file with another hash (message names the path and the snapshot); absolute label path; no manifest without `unverified`; same weights already published.
  - `test_unverified_is_recorded_as_such` (with and without a manifest; card says `no`).
  - `test_publish_after_a_failed_tag_finishes_the_job`: `fail_tag_once`; first call raises; second returns `repaired=True`, no second commit, tag exists.
  - pull: `test_pull_writes_the_weights_and_the_info_file`; `test_pull_keeps_a_differing_local_file` (old bytes found in `best.<stamp>.pt`); `test_pull_leaves_matching_weights_alone`; `test_pull_rejects_a_download_that_does_not_match` (hub tampered: `dest` untouched, no `weights.json`, no `.download` left); `test_pull_unknown_tag_lists_the_known_ones`; `test_pull_an_older_tag_gets_that_version`.
  - which: published file gives its tag; changed file gives `None`; missing file gives `None`; empty hub gives `None`.
  - card: contains the repo link, `agpl-3.0`, every tag, newest first; contains neither `str(tmp_path)` nor `/home/`.
- [ ] **Step 3:** Run; expect attribute errors. Implement.
- [ ] **Step 4:** Run `test_weights.py -q`; pass.
- [ ] **Step 5: Commit** `src/dartscorer/weights.py test_weights.py` as "Weights: versions, the model card, publish, pull and which".

### Task 4: The Hugging Face adapter and the `weights` command

**Files:**
- Modify: `src/dartscorer/weights.py` (`HFHub`), `pyproject.toml`, `uv.lock`
- Create: `src/dartscorer/weightscli.py`
- Test: `test_weights.py` (HFHub against a fake API object), `test_weightscli.py` (create)

**Interfaces:**
- Consumes: Task 3; `storebackends.load_remotes(path) -> (remotes, default)`, `store.load_manifest(backend, name) -> Manifest`, `store.StoreError`, `storebackends.BackendError`, `config.STORE_REMOTES_PATH`, `config.HF_REPO_ID`.
- Produces:
  - `class HFHub` implementing `Hub`: `HFHub(repo_id: str, *, api=None)`. `huggingface_hub` is imported inside `__init__` (only when `api is None`) and inside the methods that need its classes, never at module top. Uses `HfApi.create_commit(repo_id, operations=[CommitOperationAdd(path_in_repo=..., path_or_fileobj=...)], commit_message=..., repo_type="model")` (returns an object with `.oid`), `create_tag(repo_id, tag=..., revision=..., repo_type="model")`, `list_repo_refs(repo_id, repo_type="model")` (`.tags` with `.name`; the `main` branch's `.target_commit` is the head), and `hf_hub_download(repo_id, filename, revision=...)` (returns a local cache path: `read` returns its bytes, `download` copies it to `dest`). Missing file or revision (`EntryNotFoundError`, `RevisionNotFoundError`) becomes `KeyError`; a missing repo (`RepositoryNotFoundError`) and any other `HfHubHTTPError` or `OSError` becomes `WeightsError` with the repo id and, for a 401/403, the words `hf auth login`. Check the installed `huggingface_hub` version's names and signatures before relying on these (`uv run python -c "import huggingface_hub, inspect; ..."`), and say in the report what you confirmed.
  - `weightscli.main(argv=None, *, hub=None, remotes_path=None, out=print) -> int`; exit codes as `storecli`: 0 done, 1 refused or failed (one line), 2 usage (including an empty `HF_REPO_ID` when `hub is None`).
  - Sub-commands:
    - `publish tip --snapshot NAME [--on REMOTE] [--note TEXT] [--unverified] [--eval PATH]`: loads the manifest from the remote (`--on`, else the first default); `--snapshot` is optional only with `--unverified`; `run_dir` is `weights_path.parent.parent`; default `--eval` is `run_dir / config.EVAL_JSON_NAME`. Prints `Published tip-v2 (<first 12 of sha256>) to <repo id>` or `Tagged tip-v2 (the upload was already there)`.
    - `list`: one line per version, newest first: `tip-v2  2026-12-05  87.5% end to end  20261205-101500  verified`; `No versions published.` when empty.
    - `pull TAG`: the model is the tag's prefix; prints `Pulled tip-v1 to <path>` and, when a copy was kept, `Kept the old weights as <name>`.
    - `which`: `tip  <path relative to the project>  tip-v2` or `... unpublished` or `... no weights file`.
  - `pyproject.toml`: add `huggingface_hub` (run `uv add huggingface_hub`), script `weights = "dartscorer.weightscli:main"`.

- [ ] **Step 1: Failing tests** in `test_weightscli.py` (an `Env` helper like `test_storecli.py`'s: `FakeHub` passed as `hub=`, `config` paths monkeypatched under `tmp_path`, a folder remote in a temp `store.toml` holding a real pushed snapshot made with `store.push` on a temp tree):
  - `test_publish_then_list_then_which`; `test_publish_reads_the_snapshot_from_the_named_remote`; `test_publish_without_snapshot_is_usage_error`; `test_publish_unverified_needs_no_snapshot_and_no_remotes_file`; `test_publish_unknown_snapshot_exits_1_with_one_line`; `test_refusal_prints_one_line_and_exits_1`; `test_pull_prints_where_and_what_it_kept`; `test_unknown_model_is_usage_error`; `test_empty_repo_id_exits_2_and_says_how` (no `hub=` given, `HF_REPO_ID == ""`; must not import `huggingface_hub`); `test_list_on_an_empty_repo`.
  - In `test_weights.py`, `HFHub` with a recording fake `api`: `commit` sends one `create_commit` with three operations and returns the oid; `tag` calls `create_tag` with the revision; a not-found from the fake becomes `KeyError`; an auth failure becomes `WeightsError` mentioning `hf auth login`.
- [ ] **Step 2:** Run; expect import errors. Implement.
- [ ] **Step 3:** Run `test_weights.py test_weightscli.py test_storecli.py -q`; pass.
- [ ] **Step 4: Commit** `src/dartscorer/weights.py src/dartscorer/weightscli.py pyproject.toml uv.lock test_weights.py test_weightscli.py` as "Weights: the Hugging Face adapter and the weights command".

### Task 5: The scorer names its weights; documentation; 0.10.0

**Files:**
- Modify: `src/dartscorer/weights.py`, `src/dartscorer/scorer.py`, `README.md`, `CLAUDE.md`, `docs/store.md`, `pyproject.toml`, `uv.lock`
- Create: `docs/weights.md`
- Test: `test_weights.py`

**Interfaces:**
- Produces: `weights.describe_local(weights_path) -> str`: `"tip-v2"` style tag when `weights.json` beside the file is a JSON object whose `sha256` equals the file's hash; `"unpublished weights"` otherwise (no file, bad JSON, wrong hash, any exception). Never raises, never touches the network, does not import `huggingface_hub`.
- `scorer.py`: right after the `Model: ...` line, `print(f"Weights version: {weights.describe_local(detector.weights)}")`, with the import inside a `try/except Exception` that prints nothing on failure.

- [ ] **Step 1: Failing tests**: `test_describe_local_names_a_pulled_version`; `test_describe_local_after_retraining_is_unpublished`; `test_describe_local_with_garbage_info`(empty file, a JSON list, missing key); `test_describe_local_missing_weights`; `test_describe_local_does_not_import_huggingface_hub` (run in a subprocess: `python -c "import sys; from dartscorer import weights; weights.describe_local('x'); assert 'huggingface_hub' not in sys.modules"`).
- [ ] **Step 2:** Run; fail. Implement, and add the scorer line. Do not run the scorer.
- [ ] **Step 3:** `docs/weights.md`: what is published and where; one-time set-up (account, create the public model repo, `hf auth login`, set `HF_REPO_ID` in `config.py`); the order that makes a verifiable version (`uv run store push`, `build_tip_dataset.py`, `train --tip`, `eval_tip.py --json runs/tip/darttip/eval.json`, `weights publish tip --snapshot NAME`); publishing today's model once with `--unverified`; `list`, `pull`, `which`; what a refusal means for each message; that a publish is public and a tag cannot be fully taken back; fetching the weights on a new machine. Use only made-up account and repo names (`your-name/dart-tip`).
- [ ] **Step 4:** `README.md`: a "Models" section linking the Hugging Face repo as `https://huggingface.co/<HF_REPO_ID>` with a sentence that the id is set once the repo exists, plus the commands. `CLAUDE.md`: a "Published weights (0.10.0)" section after the snapshot store section in the same style (rules, not narration), `weights.py` and `weightscli.py` in the layout, the new tests in both test lists, the commands under Key commands, and the store section's last line no longer says Part 2 is not built. `docs/store.md`: one line pointing to `docs/weights.md`.
- [ ] **Step 5:** Version `0.10.0` in `pyproject.toml`; `uv lock`.
- [ ] **Step 6:** Run the whole suite, output to a file, and check the exit code: `QT_QPA_PLATFORM=offscreen uv run python -m pytest -q > /tmp/weights-suite.txt 2>&1; echo $?`. If only `test_record.py::test_two_threads_open_a_part1_database_together` fails with "database is locked" (issue #6, a known flake), run once more and report both runs.
- [ ] **Step 7: Commit** the files above as "Weights: the scorer names its version; documentation and version 0.10.0".
