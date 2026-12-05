# Snapshot Store Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `uv run store` pushes the project's data to append-only remotes (a folder, SSH, S3) as named snapshots, and pulls, verifies and copies them.

**Architecture:** `storebackends.py` moves bytes (one `Backend` interface, three kinds, the remotes file). `store.py` holds everything about snapshots (selection, hashing, manifests, push, pull, verify, copy) and only talks to a `Backend`. `storecli.py` is the argparse front end. Nothing else in the project imports any of them.

**Tech Stack:** Python 3.13, stdlib (`hashlib`, `sqlite3`, `tomllib`, `subprocess`, `concurrent.futures`), `boto3` for S3, system `ssh` and `rsync` for the RAID, pytest.

**Spec:** `docs/superpowers/specs/2026-12-05-storage-and-weights-design.md`, Part 1. Part 2 (weights on Hugging Face) has its own plan later; do not build any of it here.

## Global Constraints

- Tests live in the repo root as `test_*.py` and run with `QT_QPA_PLATFORM=offscreen uv run python -m pytest <file> -q`. Use `uv` only.
- Tests never read or write `data/`, `runs/`, the real `store.toml`, the network, a real host or a real bucket. Everything goes through `tmp_path` and injected fakes.
- Never run the scorer. Never run `uv run store` against the real project root; the first real push is the owner's.
- A remote is append-only: no code path deletes or overwrites `objects/...` or `snapshots/...`. Only `probe/check` may be overwritten.
- Remote layout: `objects/<first two hex>/<sha256 hex>` and `snapshots/<name>.json`.
- Manifest JSON: `{"format": 1, "name", "created", "note", "files": [{"path", "sha256", "size"}]}`; paths relative to the project root, forward slashes, sorted by path; serialised with `json.dumps(..., sort_keys=True, separators=(",", ":"))` so the bytes, and therefore the manifest hash, are stable.
- Snapshot name: `YYYYMMDD-HHMMSS` in UTC, plus `-<label>` when a label is given; a label matches `[A-Za-z0-9_-]+`.
- No secrets, bucket names or host names in any committed file except the obviously fake ones in `store.example.toml`.
- Host and path for SSH are passed as argv elements to `subprocess.run` (never `shell=True`).
- Every commit message ends with exactly this trailer and no other `Co-Authored-By` line: `Co-Authored-By: Claude & Lothrop (cycle.five@proton.me)`
- Never `git add` anything under `.superpowers/`; commit with explicit paths.

## Review Focus

1. A manifest fetched from a remote names a path that escapes the destination (`../x`, `/etc/x`, a path through a symlink): pull must refuse the whole snapshot before writing anything. (Task 4)
2. An include path that does not exist on this machine (no `data/audio` on a fresh clone): skipped quietly, not an error; an empty selection still makes a valid snapshot. (Task 2)
3. Two remotes, one unreachable: the other gets its objects and its manifest, the result says which failed, exit code is non-zero. (Task 3)
4. File names with spaces, non-ASCII characters or a leading dash: survive the SSH backend (`rsync --from0`, `--` before paths) and the manifest round trip. (Tasks 2 and 5)
5. Two paths with the same content, and a zero-byte file: one object is sent, and a pull restores both paths. (Tasks 3 and 4)

---

### Task 1: Backend interface, folder backend, remotes file

**Files:**
- Create: `src/dartscorer/storebackends.py`
- Create: `test_storebackends.py`
- Create: `store.example.toml`
- Modify: `.gitignore` (add `store.toml` and `.store-index.json`)

**Interfaces — Produces:**

```python
class BackendError(Exception): ...

class Backend(Protocol):
    name: str
    def list(self, prefix: str) -> dict[str, int]: ...          # key -> size in bytes, every key under prefix; {} when none
    def put_many(self, pairs: Iterable[tuple[Path, str]]) -> None: ...   # (local file, key); a key that exists is left as it is
    def get_many(self, pairs: Iterable[tuple[str, Path]]) -> None: ...   # (key, local file); parent directories are created
    def read(self, key: str) -> bytes: ...                       # KeyError when the key is missing
    def write(self, key: str, data: bytes, overwrite: bool = False) -> None: ...  # FileExistsError when it exists and not overwrite

class FolderBackend:            # FolderBackend(name: str, path: Path)
def load_remotes(path: Path) -> tuple[dict[str, Backend], list[str]]   # (remotes by name, default names)
def make_backend(name: str, table: dict) -> Backend
```

Every other failure (cannot connect, permission, a get of a missing key) is `BackendError` with a message naming the remote and the key or file.

- [ ] **Step 1: Write failing tests** in `test_storebackends.py`:
  - `test_folder_put_list_get_round_trip`: put two files under `objects/ab/..` and `objects/cd/..`, `list("objects/")` returns both keys with their sizes, `get_many` restores identical bytes into nested destination paths.
  - `test_folder_put_leaves_an_existing_key_alone`: put a key, put different bytes under the same key, `read` still returns the first bytes.
  - `test_folder_put_leaves_no_partial_file`: monkeypatch `shutil.copyfile` to write half the bytes and raise; assert `BackendError` and that `list("")` is empty.
  - `test_folder_write_refuses_an_existing_key` (`FileExistsError`), `test_folder_write_overwrites_when_told`, `test_folder_read_missing_key` (`KeyError`), `test_folder_get_missing_key` (`BackendError`).
  - `test_folder_list_of_missing_prefix_is_empty`.
  - `test_load_remotes_reads_kinds_and_defaults`: a toml with a folder remote and `default = ["a"]` returns a `FolderBackend` and `["a"]`.
  - `test_load_remotes_missing_file`: `BackendError` whose message names the path and `store.example.toml`.
  - `test_load_remotes_rejects`: unknown `kind`, a default naming no remote, a remote name not matching `[A-Za-z0-9_-]+`, an ssh `host` starting with `-` or containing whitespace, an ssh `path` that is not absolute; each a `BackendError`.
- [ ] **Step 2:** Run them; expect import failure.
- [ ] **Step 3: Implement.** `FolderBackend` writes to `<final>.tmp-<pid>` in the same directory and `os.replace`s. Keys always use `/`; reject a key that is absolute or has a `..` part with `BackendError`. `load_remotes` uses `tomllib`; kinds `folder` (`path`), `ssh` (`host`, `path`), `s3` (`bucket`, `prefix`, optional `profile`, `endpoint_url`). For `ssh` and `s3`, `make_backend` imports the class lazily by name from this module; until Tasks 5 and 6 add them, raise `BackendError("kind ... is not built yet")`.
- [ ] **Step 4:** `store.example.toml`: the example from the spec plus a commented `folder` remote; the comment at the top says to copy it to `store.toml`, that it holds no secrets, and how each kind authenticates.
- [ ] **Step 5:** Run the tests; all pass. Commit.

### Task 2: Selection, hashing, manifests

**Files:**
- Create: `src/dartscorer/store.py`
- Create: `test_store.py`
- Modify: `src/dartscorer/config.py` (new block at the end)

**Interfaces — Produces:**

```python
# config.py
STORE_REMOTES_PATH = PROJECT_ROOT / "store.toml"
STORE_INDEX_PATH = PROJECT_ROOT / ".store-index.json"
STORE_SETTLE_SECONDS = 10.0
STORE_WRITE_ONCE_SUFFIXES = (".png", ".jpg", ".jpeg", ".wav")
STORE_INCLUDE = (...)   # the spec's "In" list as root-relative strings; the two weights paths computed from TIP_WEIGHTS_PATH and SEGMENT_WEIGHTS_PATH with .relative_to(PROJECT_ROOT).as_posix()
STORE_EXCLUDE = (...)   # the spec's "Out" list, including "data/dartscorer.db*"

# store.py
class StoreError(Exception): ...
@dataclass(frozen=True)
class Entry: path: str; sha256: str; size: int
@dataclass(frozen=True)
class Manifest:
    name: str; created: float; note: str; files: tuple[Entry, ...]
    def to_bytes(self) -> bytes
    @classmethod
    def from_bytes(cls, data: bytes) -> "Manifest"     # StoreError on bad JSON, a format other than 1, a missing field
    def digest(self) -> str                              # sha256 hex of to_bytes()
    @property
    def total_size(self) -> int
def object_key(sha256: str) -> str
def snapshot_key(name: str) -> str
def snapshot_name(now: float, label: str | None = None) -> str      # StoreError on a bad label
def select(root: Path, include: Sequence[str], exclude: Sequence[str]) -> list[str]   # sorted root-relative posix paths
def file_sha256(path: Path) -> str
class HashIndex:                 # HashIndex(path: Path | None)
    def sha256(self, root: Path, rel: str) -> str     # cached by (rel, size, mtime_ns)
    def save(self) -> None                             # atomic; a corrupt or missing index file is treated as empty
```

`select` rules: each include is expanded with `root.glob(pattern)`; a directory contributes every regular file under it, recursively; symlinks are skipped; a pattern matching nothing contributes nothing. A path is excluded when any exclude pattern `fnmatch`es its relative path, or (for a pattern with no glob characters) equals it or is a parent directory of it.

- [ ] **Step 1: Write failing tests** in `test_store.py`:
  - `test_select_walks_directories_and_globs`, `test_select_missing_include_is_not_an_error` (Review Focus 2), `test_select_excludes_by_glob_and_by_directory`, `test_select_skips_symlinks`, `test_select_is_sorted_and_posix`.
  - `test_default_rules_on_a_project_shaped_tree`: build in `tmp_path` a tree with `data/v3/images/a.png`, `data/v3/train/x.png`, `data/v3/labels.cache`, `data/tip/t.txt`, `data/frames/1/f.png`, `data/dartscorer.db`, `data/dartscorer.db-wal`, `data/board_homography.20261204_194159.npz`, `data/crop_roi.npz`, `data/demo/demo.db`, `data/play_labels.jsonl`; with `config.STORE_INCLUDE`/`STORE_EXCLUDE` exactly `a.png`, `f.png`, the two npz and `play_labels.jsonl` are selected.
  - `test_manifest_round_trip_and_stable_bytes`: entries given unsorted come back sorted; `to_bytes()` twice is identical; `digest()` equals `hashlib.sha256(to_bytes()).hexdigest()`; a path `"data/frames/été – 1.png"` survives (Review Focus 4).
  - `test_manifest_rejects`: not JSON, `format` 2, no `files`: `StoreError`.
  - `test_snapshot_name`: `snapshot_name(1796460000.0)` is the UTC `YYYYMMDD-HHMMSS` for that time (compute the expected value with `datetime.fromtimestamp(..., timezone.utc)`), with `label="tip-v2"` ends `-tip-v2`; `label="a b"` and `label="../x"` raise.
  - `test_keys`: `object_key("ab" + "0"*62) == "objects/ab/ab" + "0"*62`; `snapshot_key("n") == "snapshots/n.json"`.
  - `test_hash_index_caches_and_invalidates`: count calls to `file_sha256` through monkeypatch: one for two lookups; a rewrite with a different size or an `os.utime` change causes a second; `save()` then a new `HashIndex` on the same path still hits; a garbage index file loads as empty.
- [ ] **Step 2:** Run; expect failure.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `test_store.py`; all pass. Commit.

### Task 3: Push, status, list

**Files:**
- Modify: `src/dartscorer/store.py`
- Modify: `test_store.py`

**Interfaces — Consumes:** `Backend`, `FolderBackend` (Task 1); Task 2's names.

**Produces:**

```python
def backup_record(source: Path, dest: Path) -> None      # sqlite3 backup API; source opened read-only (file:...?mode=ro); StoreError on failure
@dataclass
class PushResult:
    name: str
    manifest: Manifest | None
    sent_files: dict[str, int]        # remote name -> objects uploaded
    sent_bytes: dict[str, int]
    unsettled: list[str]              # write-once files left for the next snapshot
    changed: list[str]                # write-once files that changed during the push
    record_error: str | None
    errors: dict[str, str]            # remote name -> what failed
    @property
    def ok(self) -> bool              # no errors, no changed, no record_error
def push(root: Path, backends: Sequence[Backend], *, include, exclude, label: str | None = None,
         note: str = "", record_path: Path | None = None, index: HashIndex | None = None,
         settle_seconds: float = 10.0, write_once: Sequence[str] = (".png", ".jpg", ".jpeg", ".wav"),
         now: Callable[[], float] = time.time) -> PushResult
def status(root: Path, backend: Backend, *, include, exclude, index=None, settle_seconds=10.0,
           write_once=(...), now=time.time) -> list[Entry]     # what a push would upload now; writes nothing anywhere except the index
def list_snapshots(backend: Backend) -> list[Manifest]         # newest first by name; an unreadable manifest is skipped
```

The push algorithm, in this order:

1. `select`. Split by suffix (case-insensitive) into write-once and the rest.
2. Write-once files modified less than `settle_seconds` before `now()` go to `unsettled` and are out.
3. Every other selected file is copied (`shutil.copy2`) into a `tempfile.TemporaryDirectory`; the copies are what get hashed and uploaded. When `record_path` is given and exists, `backup_record` writes a copy into the same temporary directory, entered in the manifest under `record_path` relative to `root`; on `StoreError` set `record_error` and carry on without it. The live record file is never selected (the exclude rule covers it) and never opened for writing.
4. Hash: write-once files through the index (remember each one's size and `mtime_ns`), copies directly.
5. For each backend separately, inside `try`: `list("objects/")`, `put_many` the objects it lacks (one per distinct hash). A `BackendError` goes into `errors[backend.name]` and that backend is done.
6. Stat every write-once file again; one whose size or `mtime_ns` differs goes to `changed` and is left out of the manifest.
7. Build the manifest, name from `snapshot_name(now(), label)`, and `write` it to each backend with no error so far. `FileExistsError` or `BackendError` goes into `errors`.
8. `index.save()`.

- [ ] **Step 1: Write failing tests** (a `make_tree(tmp_path)` helper builds a small project; all files get old mtimes with `os.utime` unless the test is about settling; remotes are `FolderBackend`s in `tmp_path`):
  - `test_push_stores_objects_and_a_manifest`: every selected file's hash is a key under `objects/`, the manifest reads back, its entries match the tree, `result.ok`.
  - `test_second_push_sends_nothing`: `sent_files == {"a": 0}` and a second manifest exists (use a `now` that advances).
  - `test_identical_content_is_sent_once_and_zero_byte_files_work` (Review Focus 5): two paths with equal bytes and one empty file; three manifest entries, two objects.
  - `test_unsettled_picture_waits`: a `.png` with mtime `now - 2` is in `unsettled`, not in the manifest, and `ok` is still True; a `.jsonl` just as new is included.
  - `test_picture_changed_during_push_is_left_out`: a backend wrapper whose `put_many` rewrites one `.png` after delegating; that path is in `changed`, absent from the manifest, `ok` False.
  - `test_label_file_appended_during_push_is_stored_as_copied`: same wrapper appending a line to the `.jsonl`; the stored object's bytes equal the file's content before the append.
  - `test_record_is_stored_as_a_consistent_copy`: a WAL-mode SQLite database with rows and a connection still open holding an uncommitted write; push with `record_path`; fetch the object named by the manifest entry `data/dartscorer.db`, open it, the committed rows are there; the source file's bytes and mtime are unchanged; no `-wal` object is stored.
  - `test_unreadable_record_is_reported_and_the_rest_is_pushed`: `record_path` pointing at a file of garbage; `record_error` set, `ok` False, other files stored, no record entry.
  - `test_one_remote_failing_does_not_stop_the_other` (Review Focus 3): a backend whose `list` raises `BackendError`; the good one has the manifest, `errors` names the bad one, `ok` False.
  - `test_interrupted_push_lists_no_snapshot_and_the_next_one_completes`: a backend whose `put_many` raises after storing half; `list_snapshots` is empty; a retry with the plain backend succeeds and uploads only the missing objects.
  - `test_same_name_twice_is_refused`: two pushes with a fixed `now`; the second has an error for that remote and the first manifest is unchanged.
  - `test_status_reports_what_a_push_would_send_and_writes_nothing`: before a push it lists everything; the remote directory is still empty afterwards; after a push it is `[]`.
  - `test_list_snapshots_newest_first_and_skips_garbage`.
- [ ] **Step 2:** Run; expect failure.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `test_store.py`; all pass. Commit.

### Task 4: Pull, verify, copy

**Files:**
- Modify: `src/dartscorer/store.py`
- Modify: `test_store.py`

**Produces:**

```python
def load_manifest(backend: Backend, name: str) -> Manifest      # "latest" = newest; StoreError when there is none or the name is unknown
@dataclass
class PullResult:
    written: list[str]; same: list[str]; differing: list[str]
    replaced: dict[str, str]          # path -> where the old file was kept
    record_skipped: bool; 
    @property
    def ok(self) -> bool               # no differing left untouched
def pull(backend: Backend, name: str, dest: Path, *, only: Sequence[str] = (), force: bool = False,
         record_rel: str | None = None, index: HashIndex | None = None,
         now: Callable[[], float] = time.time) -> PullResult
def verify(backend: Backend, name: str | None = None, *, deep: bool = False) -> list[str]   # problems, [] when intact; name None = every snapshot
def copy_snapshot(source: Backend, target: Backend, name: str) -> int                       # objects copied
```

Rules:

- Before anything is written, every manifest path is checked: not absolute, no `..` part, and `(dest / path).resolve()` stays inside `dest.resolve()`. One bad path raises `StoreError` and nothing is written (Review Focus 1).
- `only` is a list of `fnmatch` patterns against the manifest path; empty means everything.
- `record_rel` is the record's path in manifests (the CLI passes it when pulling into the project, `None` with `--into`). With it set: the record entry is skipped and `record_skipped` is True unless a pattern in `only` equals it exactly; when asked for, raise `StoreError` if `<record>-wal` or `<record>-shm` exists in `dest`.
- A destination file with the same hash goes in `same`. A differing one goes in `differing` and is untouched, unless `force`: then it is first copied to `<path>.<YYYYMMDD_HHMMSS>` beside it (local time, from `now()`), recorded in `replaced`, and overwritten.
- Files are fetched to `<final>.part` and `os.replace`d. Files in `dest` that the snapshot does not name are never touched.
- `verify`: each entry's object exists and `list` reports the manifest's size; `deep` downloads to a temporary directory and re-hashes. Problems are strings naming the snapshot, the path and what is wrong.
- `copy_snapshot`: objects the target lacks go through a temporary directory in batches of at most 200 files, then the manifest bytes are written unchanged (so the digest is the same). If the target already has that snapshot name with identical bytes, that is success; with different bytes, `StoreError`.

- [ ] **Step 1: Write failing tests:**
  - `test_pull_into_an_empty_directory_gives_identical_files` (compare every path's bytes with the source tree; include the duplicate-content and zero-byte files from Task 3).
  - `test_pull_leaves_matching_files_alone` (mtime unchanged, listed in `same`).
  - `test_pull_does_not_touch_a_differing_file` (`differing`, bytes unchanged, `ok` False) and `test_pull_force_keeps_a_copy` (the kept copy has the old bytes; `replaced` names it).
  - `test_pull_never_deletes_extra_local_files`.
  - `test_pull_only_patterns`.
  - `test_pull_latest`, `test_pull_unknown_snapshot` (`StoreError`).
  - `test_pull_refuses_a_manifest_with_an_escaping_path`: hand-write manifests with `../evil`, `/abs/evil`, and a path through a symlink in `dest` that points outside; each raises `StoreError` and creates nothing outside or inside `dest`.
  - `test_pull_skips_the_record_unless_named`, `test_pull_of_the_record_refuses_beside_a_wal_file`, `test_pull_of_the_record_when_named_restores_it`, `test_pull_with_no_record_rel_treats_the_record_as_a_file`.
  - `test_verify_intact_is_empty`, `test_verify_reports_a_missing_object`, `test_verify_reports_a_wrong_size`, `test_verify_deep_reports_corrupt_content_that_shallow_misses` (overwrite an object file on disk with same-length garbage).
  - `test_copy_snapshot_between_remotes`: after it, a pull from the target matches; manifest digests are equal; a second copy returns 0; a target holding a different manifest under that name raises.
- [ ] **Step 2:** Run; expect failure.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `test_store.py`; all pass. Commit.

### Task 5: SSH backend

**Files:**
- Modify: `src/dartscorer/storebackends.py`
- Modify: `test_storebackends.py`

**Produces:** `SSHBackend(name: str, host: str, path: str, *, run: Callable = subprocess.run, local: bool = False)`, satisfying `Backend`; `make_backend` builds it for `kind = "ssh"`.

Commands (each an argv list; `run` is injectable so tests can record them):

- `list(prefix)`: `ssh <host> -- find <path>/<prefix> -type f -printf '%P\t%s\n'` semantics, written so that a missing directory gives `{}`: run `["ssh", host, "--", "sh", "-c", 'cd "$1" 2>/dev/null || exit 0; find . -type f -printf "%P\\t%s\\n"', "sh", f"{path}/{prefix}"]`; keys are `prefix` joined with each printed path; files ending `.tmp-*` or starting with `.` (rsync temporaries) are ignored.
- `put_many`: make a temporary directory, create a symlink per pair at `<tmp>/<key>` pointing at the local file, write the keys NUL-separated to a list file, run `rsync -a --copy-links --ignore-existing --from0 --files-from=<list> -- <tmp>/ <host>:<path>/`.
- `get_many`: `rsync -a --from0 --files-from=<list> -- <host>:<path>/ <tmp>/`, then move each file to its destination; a key that did not arrive is a `BackendError` naming it.
- `read`: `ssh <host> -- cat <path>/<key>` semantics through the same `sh -c '...' sh <arg>` form; a missing file is `KeyError` (test with `[ -f "$1" ] || exit 44`).
- `write`: through `put_many` of a temporary file when the key is new; `FileExistsError` when `list` shows it and not `overwrite`; with `overwrite`, the same rsync without `--ignore-existing`.
- A non-zero exit is `BackendError` carrying the remote's name and the last line of stderr. `rsync` or `ssh` missing locally (`FileNotFoundError`) is `BackendError` saying which program is not installed.
- `local=True` (tests only) drops the `ssh host --` prefix and uses plain local paths as the rsync target, so the same code runs against a directory.

- [ ] **Step 1: Write failing tests:**
  - With a recording fake `run`: `test_ssh_commands_never_use_a_shell_string` (every call is a list, `shell` not passed), `test_ssh_rsync_uses_from0_ignore_existing_and_double_dash`, `test_ssh_nonzero_exit_is_a_backend_error_with_stderr`, `test_ssh_missing_program_is_reported`.
  - With `local=True` and real `rsync` (`pytest.mark.skipif(shutil.which("rsync") is None)`): the folder backend's round-trip, existing-key, write/read/missing-key and empty-prefix tests, parametrised over both backends where practical; plus `test_ssh_awkward_names`: local source files named `a b.png`, `-dash.png`, `été.png` upload and come back (Review Focus 4).
  - `test_make_backend_builds_ssh`.
- [ ] **Step 2:** Run; expect failure. **Step 3:** Implement. **Step 4:** Run `test_storebackends.py` and `test_store.py`; all pass. Commit.

### Task 6: S3 backend

**Files:**
- Modify: `src/dartscorer/storebackends.py`, `test_storebackends.py`, `pyproject.toml` (add `"boto3>=1.35"`), `uv.lock` (via `uv lock`)

**Produces:** `S3Backend(name: str, bucket: str, prefix: str = "", *, profile: str | None = None, endpoint_url: str | None = None, client=None, workers: int = 8)`, satisfying `Backend`; `make_backend` builds it for `kind = "s3"`.

- `boto3` is imported inside the constructor, only when `client` is None: `boto3.Session(profile_name=profile).client("s3", endpoint_url=endpoint_url)`.
- Keys on S3 are `<prefix>/<key>` (no leading slash; an empty prefix adds nothing). `list` uses the `list_objects_v2` paginator and strips the prefix. `put_many` skips keys already present (one `list` of the common prefix), uploads with `upload_file` on a `ThreadPoolExecutor`. `get_many` uses `download_file` to `<dest>.part` then `os.replace`. `read` uses `get_object`; a `NoSuchKey`/404 client error is `KeyError`. `write` checks with `head_object` unless `overwrite`, then `put_object`.
- Any other `botocore` exception becomes `BackendError` naming the remote and the key. No call that deletes exists in the class.

- [ ] **Step 1: Write failing tests** against a small in-memory `FakeS3` class in the test file implementing `get_paginator("list_objects_v2")`, `upload_file`, `download_file`, `get_object`, `head_object`, `put_object` and raising `botocore.exceptions.ClientError` with code `404`/`NoSuchKey` for missing keys: the same behaviour tests as the folder backend; `test_s3_prefix_is_applied_and_stripped`; `test_s3_lists_more_than_one_page` (fake pages of 2); `test_s3_other_client_error_is_a_backend_error`; `test_s3_class_has_no_delete_calls` (the source of `S3Backend` does not contain `delete`); `test_make_backend_builds_s3_without_touching_the_network` (monkeypatch `boto3.Session` to a recorder and assert the profile name).
- [ ] **Step 2:** Run; expect failure. **Step 3:** `uv add boto3`, implement. **Step 4:** Run both test files; all pass. Commit (including `uv.lock`).

### Task 7: The `store` command

**Files:**
- Create: `src/dartscorer/storecli.py`, `test_storecli.py`
- Modify: `src/dartscorer/store.py` (add `check_remote`), `pyproject.toml` (`store = "dartscorer.storecli:main"`)

**Produces:**

```python
# store.py
def check_remote(backend: Backend) -> list[str]     # [] when it works; writes "probe/check" (overwrite=True), reads it back, lists "probe/"
# storecli.py
def main(argv: Sequence[str] | None = None, *, root: Path | None = None, remotes_path: Path | None = None,
         index_path: Path | None = None, out: Callable[[str], None] = print) -> int
```

`root`, `remotes_path` and `index_path` default to `config.PROJECT_ROOT`, `config.STORE_REMOTES_PATH`, `config.STORE_INDEX_PATH`; tests always pass all three. Sub-commands and flags exactly as the spec's "Commands" section, plus `check [NAME ...]`. Remote selection: `--to`/`--on`/`--from` name remotes; without them `push` uses the file's `default` list and the single-remote commands use the first default. An unknown name, or no default when one is needed, is exit 2 with a message listing the remotes that exist.

Exit codes: 0 success; 1 when a result is not `ok`, `verify` or `check` found problems, or a `StoreError`/`BackendError` was raised (printed as one line, no traceback); 2 for usage errors.

Output (plain lines through `out`):
- `push`: per remote `"<remote>: sent <n> files, <size>"`; then `"Snapshot <name> (<count> files, <size>)"`; then one line per unsettled count (`"<n> new pictures left for the next snapshot"`), per changed file, the record error, and each remote error.
- `list`: `"<name>  <count> files  <size>  <note>"` newest first, or `"No snapshots on <remote>."`.
- `status`: `"<n> files, <size> to send to <remote>"` and up to 20 paths.
- `pull`: counts of written and unchanged; each differing path with `"differs, left alone (use --force to replace it; the old file is kept)"`; `"The dart record was not restored. Ask for it by name: --only <record path>"` when skipped.
- `verify`: `"<remote>: <n> snapshots intact"` or the problems.
- Sizes print as `B`, `kB`, `MB`, `GB` with one decimal above bytes.

`pull` passes `record_rel` (the record path relative to root, from `config.RECORD_DB_PATH`) only when `--into` is not given; `push` passes `record_path=config.RECORD_DB_PATH` only when `root` is the default, otherwise `root / "data" / "dartscorer.db"`.

- [ ] **Step 1: Write failing tests** (a helper writes a `store.toml` with two folder remotes into `tmp_path` and builds a small tree; `out` collects lines):
  - `test_push_then_list_then_pull_into_another_directory`: exit 0 each; the pulled tree equals the source.
  - `test_push_to_default_and_to_named_remotes`.
  - `test_status_before_and_after`.
  - `test_pull_differing_file_exits_1_and_force_exits_0`.
  - `test_pull_into_the_project_skips_the_record_and_says_how` and `test_pull_into_elsewhere_restores_it`.
  - `test_verify_exit_codes` (delete one object file by hand between runs).
  - `test_copy_between_remotes`.
  - `test_check_reports_a_remote_that_cannot_be_written` (a folder remote whose path is a regular file) with exit 1, and a good one with exit 0.
  - `test_unknown_remote_is_exit_2_and_lists_the_real_ones`, `test_missing_remotes_file_is_one_line_exit_1`.
  - `test_errors_print_one_line_not_a_traceback`.
  - `test_size_formatting`: 512 → `512 B`, 2048 → `2.0 kB`, 7_300_000_000 → `7.3 GB`.
- [ ] **Step 2:** Run; expect failure. **Step 3:** Implement. **Step 4:** Run all three store test files; pass. Run `uv run store --help` (this reads nothing) and check the sub-commands are listed. Commit.

### Task 8: Documentation and version

**Files:**
- Create: `docs/store.md`
- Modify: `README.md`, `CLAUDE.md`, `pyproject.toml` (version `0.9.0`), `uv.lock`

- [ ] **Step 1:** `docs/store.md`: what the store is in three sentences; setting up each kind of remote (the spec's "What the owner has to set up", with `uv run store check` as the confirmation; the S3 user needs get, put and list and no delete, and must not be a bucket whose lifecycle rules expire objects); each command with one example; restoring onto a new machine (clone, `store.toml`, `uv run store pull latest`, then `--only data/dartscorer.db` for the record); a systemd user service and timer pair that runs `uv run store push` nightly from the project directory, marked as an example to install by hand.
- [ ] **Step 2:** `README.md`: a "Backing up the data" section of a few lines linking to `docs/store.md`, and the command in the command list. `CLAUDE.md`: a section "The snapshot store (0.9.0)" in the style of the neighbouring sections (append-only remotes; layout; what a snapshot holds and leaves out; the record is copied with the backup API and never restored unless named; pictures settle, other files are copied first; `store.toml` is gitignored and holds no secrets; nothing in the scorer imports the store; never run it against the real data in tests or to try it; spec path), the three new modules in the layout, the three new test files in both test lists, and the command in Key commands.
- [ ] **Step 3:** Bump the version, `uv lock`. Run the whole suite: `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_*.py -q`; all pass. Commit.
