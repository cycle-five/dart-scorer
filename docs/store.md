# The snapshot store

The store copies the project's data (training pictures, clicks, play frames, calibration, weights and the dart record) to one or more remotes. A snapshot is a named list of files and their hashes, so it fixes exactly what the data was at one moment. You can pull a snapshot back onto this machine or another.

Published model weights are tied to a snapshot: see [weights.md](weights.md).

Remotes only grow. Nothing is ever deleted from one, and nothing is overwritten. Each file is stored under the SHA-256 of its content, so two identical files are stored once and a changed file never replaces its old version.

Things to know before you rely on it:

- A remote cannot be browsed by file name. Files are stored under their hash. Use `uv run store list` and `uv run store pull`.
- `status` does not count the dart record. It lists the files a push would send, and the record is copied separately at push time.
- A picture or sound file written in the last 10 seconds waits for the next snapshot. What is sent is a copy, hashed after it is copied, so a picture rewritten during a push is left out and reported, never stored under the wrong hash.
- The store does not encrypt. Use the encryption your disk or bucket offers.
- The scorer, the collector and the label page do not use the store. They read and write local files as before.

## Setting up a remote

Copy the example file and edit it. `store.toml` is gitignored and holds no secrets.

```bash
cp store.example.toml store.toml
```

`default` names the remotes a bare `push` goes to. Each `[remote.NAME]` table has a `kind`: `folder`, `ssh` or `s3`. After setting one up, try it:

```bash
uv run store check NAME
```

`check` connects, writes a small file under `probe/`, reads it back and lists it. If something fails it says what: no `rsync` on the host, no permission, no such bucket. The probe file stays on the remote.

### A folder

A directory on this machine, a second disk or a mounted share. Whatever can read and write the directory is enough.

```toml
[remote.disk]
kind = "folder"
path = "/mnt/backup/dartscorer"
```

### An SSH host

A host and a path. Transfers use the system `rsync` over SSH. The host needs `rsync`, GNU `find` (the list uses `-printf`; BusyBox and BSD `find` will not do) and `cat` and a POSIX shell. Sign-in is whatever your `~/.ssh/config` and agent provide (keys, `ProxyJump`, host aliases). No password is stored.

Make the directory on the host first, in a place your SSH user can write. For example, on a ZFS host:

```bash
zfs create pool/dartscorer
```

```toml
[remote.nas]
kind = "ssh"
host = "nas.example"
path = "/srv/dartscorer"
```

### S3

A bucket and a prefix, through `boto3`. It works with any S3-compatible service; add `endpoint_url` for one that is not AWS. Credentials come from an AWS profile in `~/.aws` (named by `profile`), or from the default credential chain if you leave `profile` out. The store never reads or stores keys.

```toml
[remote.s3]
kind = "s3"
bucket = "example-bucket"
prefix = "dartscorer"
profile = "dartscorer"
```

Use a bucket of its own. A bucket whose lifecycle rules expire objects will delete your data. Give the user that the profile signs in as get, put and list on the prefix, and no delete. The store never deletes, so it does not need the permission.

A key that a remote's kind does not use (a typo such as `prefx`) is an error that names the key and the allowed ones, so a misspelling cannot quietly change where data goes.

## Commands

Every command exits 0 on success, 1 on a failure and 2 when the command line is wrong: it names something that does not exist (an unknown remote, or no remote given and no default) or has a usage error.

### push

Hashes what the include rules select, uploads the objects each remote lacks, then writes the snapshot's manifest. The manifest goes last, so a snapshot that is listed is complete.

```bash
uv run store push --label tip-v2 --note "before the tip-and-tail experiment"
uv run store push --to nas s3
```

Without `--to` it goes to the `default` remotes. A snapshot is named `YYYYMMDD-HHMMSS` in UTC, plus `-LABEL` when you give one. A label may use letters, digits, `-` and `_`. A name that already exists on a remote is refused.

The output has one line per remote (`nas: sent 120 files, 340.2 MB`), then `Snapshot NAME (N files, SIZE)`. It also reports pictures left for the next snapshot, files that changed while being sent or could not be read (they are left out of the manifest), and a record that could not be read. Any of the last three, or a failure on a remote, makes the exit code 1. With several remotes, a failure on one does not stop the others. A second run picks up where a failed one stopped, because objects already present are skipped.

What a snapshot holds is set by `STORE_INCLUDE` and `STORE_EXCLUDE` in `src/dartscorer/config.py`. In short: the training pictures and labels, the clicks, play frames, play and dart labels, the automatic labels and the paid answers behind them (`data/auto_labels.jsonl`, `data/auto_answers.jsonl`, see [autolabel.md](autolabel.md)), audio, calibration files, the two weights files, and the dart record. It leaves out what can be rebuilt (`data/tip`, the train and val splits, caches) and `data/demo`.

The dart record is copied with SQLite's backup API into a temporary file, and that copy is stored. The live file is never copied, and the record is never written to. Other files that can change while the scorer runs (the clicks, the label file) are copied to a temporary directory first, and the copy is hashed and uploaded.

### list

Snapshots on a remote, newest first, with file count, size and note.

```bash
uv run store list --on nas
```

### status

What a push would send now. It reads only, and writes nothing to the remote.

```bash
uv run store status --on nas
```

It prints a count and size, then the first 20 paths. It does not count the dart record.

### pull

Fetches a snapshot's files into the project, or into another directory with `--into`. `latest` is accepted as a snapshot name.

```bash
uv run store pull latest
uv run store pull 20261205-093100-tip-v2 --from nas --only "data/v3/*"
uv run store pull latest --into /tmp/restore
```

A local file with the right content is left alone. A local file that differs is not touched and is listed, and the pull then exits 1. `--force` replaces it, after keeping the old file as `NAME.TIMESTAMP` beside it. Local files that are not in the snapshot are never deleted.

A pull into the project skips the dart record and says so. Ask for it by name:

```bash
uv run store pull latest --only data/dartscorer.db
```

That refuses while the record looks in use: a `-wal` file with content beside it, a `-shm` with no `-wal`, or a `-shm` that another process has locked. The empty `-wal` and the `-shm` that a push leaves beside the record (SQLite makes them when it opens the record read-only) do not count. The same refusal applies to any file restored next to such sidecars, wherever the destination is. Replacing an existing record needs `--force`. `--into` the project directory (by any path) is the same as no `--into`. With `--into` another directory, the record is an ordinary file, but the refusal above still applies.

A pull prints `Pulled snapshot NAME from REMOTE` first. `latest` skips a snapshot whose manifest cannot be read, and says which.

### verify

Checks that every object a snapshot names is present and has the right size. `--deep` downloads each one and hashes it again. Without a snapshot name it checks every snapshot on the remote.

```bash
uv run store verify --on nas
uv run store verify --on nas --deep 20261205-093100-tip-v2
```

### copy

Copies a snapshot and its objects from one remote to another, without needing them locally. Use it to resync between two remotes.

```bash
uv run store copy 20261205-093100-tip-v2 --from nas --to s3
```

### check

Tries remotes, as described above. With no name it tries every remote in `store.toml`.

```bash
uv run store check
```

## Restoring onto a new machine

1. Clone the repository and run `uv sync`.
2. Copy `store.example.toml` to `store.toml` and fill in the remote. Run `uv run store check NAME`.
3. Pull the latest snapshot:

```bash
uv run store pull latest
```

4. Pull the dart record by name, once nothing has it open:

```bash
uv run store pull latest --only data/dartscorer.db
```

## Running it every night

This is an example to install by hand. The project does not install it. Replace `PROJECT_DIR` with the project directory relative to your home, for example `code/dartscorer`.

`~/.config/systemd/user/dartscorer-store.service`:

```ini
[Unit]
Description=Push a dartscorer snapshot

[Service]
Type=oneshot
WorkingDirectory=%h/PROJECT_DIR
ExecStart=/usr/bin/env uv run store push --label nightly
```

`~/.config/systemd/user/dartscorer-store.timer`:

```ini
[Unit]
Description=Nightly dartscorer snapshot

[Timer]
OnCalendar=*-*-* 03:00:00
Persistent=true

[Install]
WantedBy=timers.target
```

Enable it:

```bash
systemctl --user daemon-reload
systemctl --user enable --now dartscorer-store.timer
```

If `uv` is not on the unit's `PATH`, give `ExecStart` its full path. Check the last run with `journalctl --user -u dartscorer-store.service`.
