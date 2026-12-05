# Published weights

The tip model's weights are published to one public Hugging Face model repo as numbered versions (`tip-v1`, `tip-v2`, ...). Each version is tied to the snapshot (see [store.md](store.md)) that holds the label files the model was trained on, so a published model can be traced back to its data. Only the tip model is published.

## What is on the hub

- `tip/best.pt`: the weights.
- `versions.json`: every version, oldest first (tag, date, weights hash, snapshot, label-file hash, verified or not, frame counts, evaluation numbers, note).
- `README.md`: the model card, generated from `versions.json`. It names the licence and links the project. It holds no picture and no path or name from this machine.
- A git tag `tip-vN` on the repo for each version.

The scorer never contacts Hugging Face. `weights.json` beside the local weights records which version they are; the scorer reads only that file and prints `Weights version: tip-v2` (or `unpublished weights`) at start-up.

## One-time set-up

1. Make a Hugging Face account and create a public model repo, for example `your-name/dart-tip`.
2. Log in on this machine: `hf auth login`. This code never handles a token; it uses whatever that stored.
3. Put the repo id in `HF_REPO_ID` in `src/dartscorer/config.py` (it is empty until you do, and every command that needs the hub then exits 2 with a line saying so).

## Publishing a verified version

The order matters. A published claim is checked, not trusted: the labels the model was trained on must still be in a snapshot with exactly the recorded hashes.

```bash
uv run store push --label tip-v2                              # 1. snapshot the labels first
uv run python scripts/build_tip_dataset.py                    # 2. build the dataset
uv run train --tip --epochs 100                               # 3. train (writes trained_on.json)
uv run python scripts/eval_tip.py --json runs/tip/darttip/eval.json   # 4. evaluate these exact weights
uv run weights publish tip --snapshot 20261205-120000-tip-v2  # 5. publish
```

Push the snapshot before the labels change again: if you click more tips between steps 1 and 3, the label files no longer match the snapshot and publish refuses. `--on REMOTE` picks the remote that holds the snapshot (default: the remotes file's default). `--eval PATH` reads the evaluation from somewhere else.

`--note TEXT` is printed on the public model card exactly as typed, so keep paths, host names and your own name out of it.

Publishing copies the weights to the temporary directory first and hashes and uploads that copy, so training cannot change the file mid-upload.

## Publishing today's model once (`--unverified`)

The weights trained before this feature have no training record. Publish them once with:

```bash
uv run python scripts/eval_tip.py --json runs/tip/darttip/eval.json
uv run weights publish tip --unverified
```

`--unverified` skips only the snapshot and `trained_on.json` checks, and the version is recorded with `"verified": false`. The evaluation is still required.

## Other commands

```bash
uv run weights list      # published versions, newest first
uv run weights which     # which published version the local weights are
uv run weights pull tip-v2
```

`list` prints one line per version: `tip-v2  2026-12-05  91.2% end to end  20261205-120000-tip-v2  verified`.

`which` prints `tip  runs/tip/darttip/weights/best.pt  tip-v2`, or `unpublished`, or `no weights file`.

`pull` downloads the weights to a temporary file in the same directory, checks them against the hash in `versions.json`, and only then replaces the local file. A differing old file is kept as `best.<timestamp>.pt`. A truncated or mismatching download changes nothing and writes no `weights.json`. If you already have that version it says `Already have tip-v2 at ...`.

## Fetching the weights on a new machine

Set up `HF_REPO_ID` (and nothing else; no login is needed to read a public repo), then `uv run weights pull tip-v2`. The scorer finds the weights at the path in `config.TIP_WEIGHTS_PATH`, which is where `pull` puts them.

## What a refusal means

- `no evaluation at PATH: run uv run python scripts/eval_tip.py --json PATH`: evaluate the weights first. Also printed as `PATH is not a format 1 evaluation`, `PATH is for other weights` or `PATH is older than the weights`: the evaluation file is stale, so run the evaluation again.
- `--snapshot is required: name the snapshot that holds the labels the model was trained on (or publish with --unverified)`: give `--snapshot NAME`, or publish unverified.
- `these weights have no training record; publish them once with --unverified`: the weights were not trained with a version of `train --tip` that writes `trained_on.json`.
- `the training record does not know its label files; publish these weights once with --unverified`: the run was resumed after the dataset was rebuilt, or the dataset predates this feature, so the record cannot name the labels. Unverified is the only honest option.
- `trained_on.json is for other weights: retrain or re-run the evaluation for the file being published`: the weights file changed since training.
- `PATH in snapshot NAME is not the file the model was trained on (or is missing): push a snapshot before the labels change again (push, build the dataset, train, evaluate, publish)`: the snapshot lacks a label file, or holds a different version of it. Play labels read from outside the project (`build_tip_dataset.py --labels /elsewhere/x.jsonl`) can never be in a snapshot and are refused the same way.
- `these weights are already published as tip-vN`: nothing to do.
- `unknown tag 'X'; known tags: ...` (pull): name one of the listed tags.
- `the download for TAG does not match its recorded hash; nothing was changed`: try again; the local file was not touched.

## A publish is public

Everything uploaded is public at once, and a tag cannot be fully taken back (it may be cached or mirrored even if deleted). Check the evaluation numbers and the note before you run `publish`.

If a publish uploads the files but fails before the tag is made (a dropped connection), run the same command again: it makes the missing tag (`Tagged tip-vN (the upload was already there)`) rather than refusing.
