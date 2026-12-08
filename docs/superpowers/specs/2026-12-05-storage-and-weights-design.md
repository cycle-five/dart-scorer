# Storage for the data, and published weights

Date: 2026-12-05. Status: draft, waiting for the owner's approval.

## Why

Everything the project has learned lives on one disk. `data/` (7.3 GB, 8,767
training pictures, the clicks, the play frames, the dart record) and `runs/`
(the weights) are gitignored and have no copy anywhere. Retraining the tip
model overwrites `runs/tip/darttip/weights/best.pt`, and nothing records which
pictures and clicks a set of weights came from.

The owner wants a flexible store for backup, resync and retraining that can
use the Proxmox RAID, S3, or both; the weights published on Hugging Face,
public, linked from the GitHub repo; and a licence on the repo. The owner has
said scope is deliberately loose here: this is recreational software that gets
used a lot.

## Goals

- Push the data to one or more remotes, pull it back onto this or another
  machine, and check a remote is intact.
- A named snapshot that fixes exactly which files, with which contents, the
  data consisted of at one moment.
- Weights published to a public Hugging Face model repo, each version saying
  which snapshot it was trained on and how it scored.
- Getting a published version back onto a machine with one command.
- A licence on the GitHub repo, the same one on the Hugging Face repo.

## Non-goals

- The scorer, collector and label page do not use the store. They keep reading
  and writing local files. Nothing fetches at start-up.
- No public dataset. The pictures show the owner's room; remotes are private.
- No deleting from a remote, no pruning, no retention rules. Remotes only grow.
- No encryption by the store (the RAID is on the LAN; S3 uses the bucket's own
  settings).
- The old `train.py --snapshot` feature for the segment model is left alone.
- Creating the bucket, the IAM user, the ZFS dataset or the Hugging Face repo.
  The design says what is needed; the owner makes them.

## Anti-goals

- A push or pull that can lose data: never overwrite a local file that differs
  without being told to, never delete anything on a remote.
- Credentials, bucket names or host names committed to the public repo.
- A copy of the live SQLite file taken while the scorer is writing to it.
- Anything in tests that reads `data/`, `runs/`, a real bucket, a real host or
  Hugging Face.

## Approaches considered

1. **DVC.** Does multi-remote push and pull already. Every backup is a git
   commit of pointer files in a public repo, which suits occasional training
   snapshots and not a nightly backup of a folder that keeps growing. Large
   dependency tree.
2. **Our own snapshot store in Python (chosen by the owner).** One small
   backend interface, three backends, append-only remotes, snapshots as
   manifests. Runs from a timer without touching git. We write and test the
   transfer code.
3. The same design with rclone doing the transfers. Any destination for free,
   but rclone is not installed and becomes a requirement on every machine
   that trains.

## Part 0: licence (its own small PR, no version bump)

- `LICENSE`: the full text of the GNU AGPL, version 3. The scorer imports
  Ultralytics, which is AGPL-3.0, and Ultralytics treats trained weights as
  covered, so one licence for code and weights is the simple choice. The owner
  said AGPL is fine.
- `pyproject.toml`: `license = "AGPL-3.0-or-later"`. Copyright line: "Cycle
  Five" (the git author name already public on the repo).
- `README.md`: a short Licence section.

## Part 1: the snapshot store (0.9.0)

### Layout on a remote

Content-addressed, the same on every kind of remote:

```
objects/ab/abcdef0123...      one file per distinct content, named by SHA-256
snapshots/20261205-093100-tip-v2.json
```

A file's name on the remote is its hash, so two files with the same content
are stored once, a changed file never collides with its old version, and
"is this file already there?" is a name check. Nothing is ever overwritten.

A snapshot manifest:

```json
{"format": 1, "name": "20261205-093100-tip-v2", "created": 1796460000.0,
 "note": "before the tip-and-tail experiment",
 "files": [{"path": "data/v3/images/20260322_203419_873_raw_1371x1080.png",
            "sha256": "ab...", "size": 812345}, ...]}
```

Paths are relative to the project root, forward slashes, sorted. The manifest's
own SHA-256 is the snapshot's identity ("manifest hash"); it is what a set of
weights quotes.

A snapshot name is `YYYYMMDD-HHMMSS` (UTC) plus an optional `-label`
(letters, digits, `-`, `_`). A name that already exists on a remote is refused.

### What goes in a snapshot

Chosen by include and exclude patterns in `config.py` (`STORE_INCLUDE`,
`STORE_EXCLUDE`), relative to the project root. Defaults:

- In: `data/v3/images`, `data/v3/labels`, `data/v3/annotations.jsonl`,
  `data/v3/unlabeled.jsonl`, `data/frames`, `data/play_labels.jsonl`,
  `data/audio`, `data/verified`, `data/verified.jsonl`, `data/detections.csv`,
  every `data/board_homography*.npz`, `data/crop_roi*.npz`,
  `data/lens_params.npz`, and the two weights files named in `config.py`
  (`TIP_WEIGHTS_PATH`, `SEGMENT_WEIGHTS_PATH`) when they exist.
- Out: anything rebuilt from the above (`data/tip`, `data/v3/train`,
  `data/v3/val`, `data/v3/_balanced`, `data/v3/_focused`, `*.cache`,
  `data/v3/dataset.yaml`), `data/demo`, and the live record files
  (`data/dartscorer.db`, `-wal`, `-shm`).
- The dart record goes in as a consistent copy: the store opens the record
  read-only, uses SQLite's backup API to write a temporary file, and stores
  that under the path `data/dartscorer.db`. It never copies the live file and
  never writes to the record. If the record cannot be read the push says so
  and continues without it (the manifest then has no record entry, and the
  push ends with a non-zero exit code).

### Pushing while the scorer is running

A nightly push will meet a running scorer or label page, so a file can change
under it. The rules:

- Pictures and sound (`.png`, `.jpg`, `.wav`) are written once. One modified
  in the last `STORE_SETTLE_SECONDS` (10) is left for the next snapshot.
- Every other file (the clicks, the label file, calibration files) is first
  copied into a temporary directory, and the copy is what gets hashed and
  uploaded. Appends are whole lines under a lock, so a copy is at worst one
  line behind.
- A picture or sound file a remote does not have yet is copied into the
  temporary directory too, in batches of about `STORE_BATCH_BYTES` (256 MiB)
  so a first push of many gigabytes does not need that much space at once.
  The copy is hashed and the copy is uploaded under that hash, so no object on
  a remote ever differs from its key. If the copy does not match the hash
  taken earlier (the file was rewritten), another path with the same earlier
  hash is tried; if none matches, every path with it is left out of the
  manifest, named in the output, and the push ends non-zero. An object already
  on the remote is skipped without a copy.
- After the uploads, each picture's size and modification time are compared
  with what was hashed. One that changed is left out of the manifest, named
  in the output, and the push ends non-zero.
- A file that vanished or cannot be read is left out, named in the output,
  and the push ends non-zero.

### Backends

One interface, in `store.py`; a backend moves bytes and knows nothing about
snapshots:

- `list(prefix) -> set of keys`
- `put_many(pairs of (local path, key))`
- `get_many(pairs of (key, local path))`
- `read(key) -> bytes` and `write(key, bytes)` for manifests

Three kinds:

- `folder`: a directory, local or mounted. Also what the tests use.
- `ssh`: a host and a path, for the RAID host. Transfers use the system
  `rsync` with `--files-from`, so thousands of files go over one connection;
  listing is `ssh host find`, manifests are read with `ssh host cat` and
  written by rsync to a temporary name and then `mv`. So the host needs
  `rsync`, `find`, `cat`, `mv` and `mkdir` and a POSIX shell, which a Proxmox
  node has. Authentication is whatever `~/.ssh/config` provides. Host and
  path are passed as arguments, never through a local shell.
- `s3`: a bucket and a prefix, through `boto3`, with a small thread pool.
  Credentials come from a named AWS profile; the store never reads or stores
  keys. Works with any S3-compatible endpoint (`endpoint_url` optional).

A backend writes an object under a temporary name and renames it (folder,
ssh) or relies on S3's atomic put, so a broken transfer never leaves a
half-written object under a real name.

### Remotes file

`store.toml` in the project root, gitignored; `store.example.toml` is
committed. No secrets in either.

```toml
default = ["raid"]            # where a bare `push` goes

[remote.raid]
kind = "ssh"
host = "nas.example"
path = "/srv/dartscorer"

[remote.s3]
kind = "s3"
bucket = "example-bucket"
prefix = "dartscorer"
profile = "dartscorer"
```

### Commands (`uv run store ...`)

- `check [NAME ...]`: try a remote before trusting it: connect, write a small
  file under `probe/`, read it back, list it. Says exactly what failed (no
  `rsync` on the host, no permission, no such bucket). The probe file is
  left there.
- `push [--to NAME ...] [--label TEXT] [--note TEXT]`: hash what the include
  rules select, upload the objects each remote lacks, then write the manifest.
  The manifest is written last, so a snapshot that is listed is complete.
  Prints how many files and bytes were sent and the snapshot name.
- `list [--on NAME]`: snapshots on a remote, newest first, with file count,
  size, note.
- `status [--on NAME]`: what a push would send now; reads only.
- `pull SNAPSHOT [--from NAME] [--only GLOB ...] [--into DIR] [--force]`:
  fetch a snapshot's files into the project (or `--into` another directory).
  A local file with the right content is left alone. A local file that
  differs is not touched and is listed; the pull then ends non-zero.
  `--force` replaces them, after copying each to `<name>.<timestamp>` beside
  it. Local files that are not in the snapshot are never deleted. `latest` is
  accepted as a snapshot name.
  The dart record is special: a pull into the project skips
  `data/dartscorer.db` and says so, unless it is asked for by name
  (`--only data/dartscorer.db`). Then it refuses while `-wal` or `-shm`
  files exist beside the record (something has it open), and replacing an
  existing record needs `--force` like any other file. With `--into` another
  directory it is an ordinary file.
- `verify [--on NAME] [--deep] [SNAPSHOT]`: every object a snapshot names is
  present and has the right size; `--deep` downloads and re-hashes.
- `copy SNAPSHOT --from A --to B`: copy a snapshot and its objects from one
  remote to another without needing them locally (resync between the RAID
  and S3). Streams through a temporary directory.

Hashing 7 GB takes seconds to tens of seconds; a local index
(`.store-index.json` in the project root, gitignored) remembers the hash for
a path with unchanged size and modification time, so a nightly push only
hashes new files.

Errors: a failed transfer names the file and the remote and ends non-zero; a
second run picks up where the first stopped, because present objects are
skipped. With several `--to` remotes, a failure on one does not stop the
others.

### Running it on a schedule

`docs/` gets a short page with a systemd user timer that runs `uv run store
push` nightly. It is an example to install by hand, not something the project
installs.

## Part 2: weights on Hugging Face (0.10.0)

### The repo

One public model repo, named in `config.py` (`HF_REPO_ID`, empty until the
owner creates it), licence `agpl-3.0`. Files:

```
tip/best.pt
versions.json
README.md          the model card, generated
```

Only the tip model is published in this build. The segment model is a
fallback that learns one camera position and has no comparable evaluation;
the layout (`<model>/best.pt`, tags `<model>-vN`) leaves room for it.

A version is a git tag on the Hugging Face repo: `tip-v1`, `tip-v2`. `versions.json` lists every version: tag, model, date, the
weights' SHA-256, the snapshot name and manifest hash it was trained on, how
many training frames of each source, and the evaluation numbers.

The model card is rebuilt from `versions.json` on every publish: what the
model is, a link to the GitHub repo, the licence, how to use it with the
scorer, and the table of versions. No pictures of the owner's room.

The GitHub README gets a Models section linking to it.

### Commands (`uv run weights ...`)

- `publish tip --snapshot NAME [--on REMOTE] [--note TEXT]`: requires an
  evaluation result and a snapshot that holds the data the weights were
  trained on, and checks the second (see "Tying weights to a snapshot"). Uploads
  the weights, the updated `versions.json` and card in one commit, then tags
  it. The version number is the next free one. Refuses when these exact
  weights (by hash) are already published.
- `list`: the versions, from `versions.json`.
- `pull TAG`: download that version to the path `config.py` names for that
  model. A differing local file is first copied to
  `best.<timestamp>.pt` beside it. Writes `weights.json` beside the weights
  (tag, hash, snapshot).
- `which`: which published version, if any, each local weights file is.

The evaluation result: `scripts/eval_tip.py` gains `--json PATH`, writing the
numbers it already prints. `publish` reads that file (default
`runs/tip/<run>/eval.json`) and refuses if it is missing or older than the
weights.

### Tying weights to a snapshot

A version's claim about its training data is public and permanent, so it is
checked, not trusted:

- `build_tip_dataset.py` records, in the `tips.json` it already writes, the
  SHA-256 of each label file it read (`data/v3/annotations.jsonl` and the
  play labels when used) and the frame counts by source.
- `train --tip` copies that into `runs/tip/<run>/trained_on.json` when
  training finishes, with the SHA-256 of the resulting `best.pt`.
- `publish` reads the named snapshot's manifest from the remote and refuses
  unless it contains those label files with exactly those hashes, and unless
  `trained_on.json` names the weights file being published. The message says
  which file differs and that a snapshot must be pushed before the labels
  change again (in practice: push, build the dataset, train, evaluate,
  publish).
- "The snapshot it was trained on" therefore means a snapshot holding the
  same label files. That the snapshot may also hold a weights file does not
  matter.
- Weights trained before this change have no `trained_on.json`. They can be
  published once with `--unverified`, which records `"verified": false` in
  `versions.json` and on the card. This is for `tip-v1`, the model in use
  today.

The scorer prints one line at start-up naming the weights version when a
`weights.json` matches the file's hash, and "unpublished weights" otherwise.
It never contacts Hugging Face.

Authentication is the token `hf auth login` stores. The first publish is the
owner's to run: it is public and cannot be fully taken back.

### Dependencies

`boto3` and `huggingface_hub` are added as ordinary dependencies.

## What the owner has to set up (not done by the build)

- RAID: a dataset or directory on the RAID host (`zfs create pool/dartscorer` or
  similar) that the workstation's user can write over SSH, and `rsync` on
  the host. `uv run store check raid` confirms both.
- S3: a bucket of its own, not one shared with other backups. An IAM user
  with get, put and list on the prefix and no delete, as an AWS profile.
- Hugging Face: an account, the model repo, `hf auth login`.
- `store.toml` from the example.

## Order and versions

1. Licence: own PR, no bump.
2. Store: 0.9.0.
3. Weights: 0.10.0.

Games part A (issue #7) moves to 0.11.0.

## Calls made by me, not the owner

- AGPL-3.0-or-later for code and weights, copyright "Cycle Five".
- Content-addressed objects (I first described files stored under their own
  paths; hashes remove every overwrite question).
- What is in and out of a snapshot, including that the weights files are in
  it as well as on Hugging Face.
- SSH with rsync for the RAID rather than a mounted share.
- `store.toml` gitignored in the project root; no secrets in it.
- Pull never deletes and never overwrites without `--force`.
- Two commands, `store` and `weights`, and their sub-commands.
- One Hugging Face repo for both models, versions as tags, a generated card.
- The scorer's start-up line about the weights version.
- Three PRs and the version numbers.
- After the reviewer's questions: `publish` checks the snapshot against
  hashes recorded at training time, with `--unverified` for today's model;
  only the tip model is published for now; the rules for pushing while the
  scorer runs; what the SSH host must have, and `store check`; a pull skips
  the dart record unless asked for it by name.

## Left to the builder

- Module split inside `src/dartscorer/` (suggested: `store.py` for manifests
  and backends, `storecli.py`, `weights.py`).
- Thread-pool size, progress output, exact wording of messages.
- How the S3 and Hugging Face clients are injected for tests.

## Testing

- Manifests: hashing, include and exclude rules, stable ordering, the index
  cache invalidating on size or time change.
- Folder backend end to end in `tmp_path`: push, list, status, pull into an
  empty directory gives identical files; a second push sends nothing; pull
  leaves differing files alone and `--force` keeps a copy; verify catches a
  missing and a corrupted object; copy between two folder remotes.
- A push interrupted before the manifest leaves no snapshot listed, and the
  next push completes it.
- The record copy: made from a database in WAL mode with an open writer; the
  copy opens and has the rows; the source is unchanged.
- S3 backend against a fake client; SSH backend by the commands it builds,
  plus a real `rsync` to a local path when `rsync` is installed.
- Weights: publish, list, pull and which against a fake Hugging Face API;
  refusals (no eval, stale eval, already published, no snapshot, a snapshot
  whose label files differ, weights that are not the trained ones);
  `--unverified` is recorded as such.
- Pushing under change: a picture newer than the settle time is left out; a
  picture rewritten during the push is never stored under the old hash (every
  object on the remote hashes to its key), is left out and reported; a label
  file appended to during the push is stored as the copy that was taken.
- Pull and the record: skipped by default, refused beside `-wal`, restored
  when named.
- Nothing touches `data/`, `runs/`, the network or the real `store.toml`.
