# Published weights

The tip model's weights are published to one public Hugging Face model repo as numbered versions (`tip-v1`, `tip-v2`, ...). Each version is tied to the snapshot (see [store.md](store.md)) that holds the label files the model was trained on, so a published model can be traced back to its data. Only the tip model is published.

## What is on the hub

- `tip/best.pt`: the weights.
- `versions.json`: every version, oldest first (tag, date, weights hash, snapshot, manifest hash of the snapshot, verified or not, frame counts, evaluation numbers, note).
- `README.md`: the model card, generated from `versions.json`. It names the licence and links the project. It holds no picture and no path or name from this machine.
- A git tag `tip-vN` on the repo for each version.

The scorer never contacts Hugging Face. `weights.json` beside the local weights records which version they are; the scorer reads only that file and prints `Weights version: tip-v2` (or `unpublished weights`) at start-up.

## Keeping this machine out of the upload

A trained `best.pt` is a pickle that carries what ultralytics saved with it: the absolute path of the dataset and of the run directory (so your home directory and login name), and git metadata (`git.root` and the commit). The model card is clean, but the weights file is public too, so `publish` looks inside the file first.

- `publish` refuses, before it contacts the hub, when the file's bytes contain your home directory, the project directory or your login name as a path component. The message names which kind (never the string itself): `the weights file contains a path from this machine (home directory); run: uv run weights scrub tip, then evaluate again`. This applies to `--unverified` too and there is no flag to switch it off.
- `uv run weights scrub tip` rewrites the local checkpoint: the `git` entry is removed, and in `train_args` and the model's `args` a path under the project becomes project-relative (`data/tip/dataset.yaml`), another path under your home directory starts with `~`, and anything else that still names this machine becomes empty. It checks the new file's bytes before replacing the old one and never replaces it with a file that still leaks. It needs no hub and no `HF_REPO_ID`.
- The old file is kept as `best.<timestamp>.pt` beside it. **That copy still contains your paths and stays on this machine**; it is never uploaded (only `best.pt` is), but do not share or publish it by hand. Delete it when you no longer need it.
- Scrubbing changes the file, so its hash changes: the evaluation (`eval.json`) and `weights.json` no longer name it. `scrub` removes the stale `weights.json`; you evaluate again.
- `train --tip` scrubs the new checkpoint itself, before it records the hash in `trained_on.json`, and deletes the pre-scrub copy it just made (the same model from seconds ago, which nothing refers to). If the scrub fails it prints `weights scrub: not done (...)`, and `publish` will refuse until you run `weights scrub tip`.

## One-time set-up

1. Make a Hugging Face account and create a public model repo, for example `your-name/dart-tip`.
2. Log in on this machine: `hf auth login`. This code never handles a token; it uses whatever that stored.
3. Put the repo id in `HF_REPO_ID` in `src/dartscorer/config.py` (it is empty until you do, and every command that needs the hub then exits 2 with a line saying so).
4. Before the first publish, run the read-only `uv run weights list` against the new repo. It proves the repo id and the login work and that an empty repo reads as `No versions published.`; nothing is written.

## Publishing a verified version

The order matters: push, build, train, evaluate on the test split, publish. A published claim is checked, not trusted: the labels the model was trained on must still be in a snapshot with exactly the recorded hashes, and the evaluation must be of the same dataset the model was trained on.

```bash
uv run store push --label tip-v2                              # 1. snapshot the labels first
uv run python scripts/build_tip_dataset.py                    # 2. build the dataset
uv run train --tip --epochs 100                               # 3. train (scrubs the checkpoint, writes trained_on.json)
uv run python scripts/eval_tip.py --json runs/tip/darttip/eval.json   # 4. evaluate these exact weights, test split
uv run weights publish tip --snapshot 20261205-120000-tip-v2  # 5. publish
```

Push the snapshot before the labels change again: if you click more tips between steps 1 and 3, the label files no longer match the snapshot and publish refuses. Do not rebuild the dataset between steps 3 and 4: `trained_on.json` and `eval.json` both record the SHA-256 of `data/tip/tips.json`, and publish refuses when they differ (a rebuild reshuffles the split, so the "test" frames may have been trained on). The training record reads `tips.json` when training starts, so a rebuild during training is caught too: it leaves `labels` and `frames` null. The evaluation must be on the test split (`eval_tip.py` default); an evaluation on `train` or `val` is refused. `--on REMOTE` picks the remote that holds the snapshot (default: the remotes file's default). `--eval PATH` reads the evaluation from somewhere else. The end-to-end figure on the card only means something when the test frames and the calibration belong together: when the camera has been recalibrated since the test frames were taken, evaluate with `--calibration data/board_homography.<timestamp>.npz` (the file that was in use then). When the test split spans several camera positions, use `--calibration by-time`: each frame is scored with the file that was in use when it was taken. A ceiling line far below 100% is the sign.

`--note TEXT` is printed on the public model card as typed, except that `|` becomes `/` and line breaks become spaces (the card is a table); it is stored raw in `versions.json`. Keep paths, host names and your own name out of it.

The frame counts on the card (`training frames (click / play / auto)`) count the training split only. Auto counts pictures labelled by the previous tip model and checked by Claude, not by a person ([autolabel.md](autolabel.md)); no test picture is one, and versions published before show 0. A dataset that used them records `data/auto_labels.jsonl` with its hash, so verified publishing needs it in the snapshot: run `autolabel` before the push, not between the push and the build. If the dataset was built with `--include-unverified`, the count shows a `*` and the card says the frames include ones whose tips were not clicked by a person.

Publishing reads `versions.json` at the repo's newest commit and commits on top of exactly that commit, so a stale read or an edit made on the website at the same moment is refused (`the repo changed while publishing`) instead of silently dropping a version. It also refuses when the next tag already exists on the repo without being in `versions.json`.

Publishing copies the weights to the temporary directory first and hashes and uploads that copy, so training cannot change the file mid-upload.

## Publishing today's model once (`--unverified`)

The weights trained before this feature have no training record, and they still carry this machine's paths. Publish them once with:

```bash
uv run weights scrub tip                                              # removes the paths, keeps best.<timestamp>.pt
uv run python scripts/eval_tip.py --json runs/tip/darttip/eval.json   # the scrub changed the file, so evaluate again
uv run weights publish tip --unverified
```

`--unverified` skips only the snapshot and `trained_on.json` checks, and the version is recorded with `"verified": false`. The privacy guard and the evaluation (on the test split) are still required. On the card an unverified version shows `unchecked` in the snapshot column and `no, see note` (or just `no` when the note is empty) as verified. The evaluation and the training record are compared on their dataset hash whenever both have one; old files without it are accepted only unverified.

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

- `the weights file contains a path from this machine (home directory | project directory | user name); run: uv run weights scrub tip, then evaluate again`: see "Keeping this machine out of the upload".
- `no weights file at PATH`: there is nothing at the local weights path; train first or `weights pull TAG`.
- `no evaluation at PATH: run uv run python scripts/eval_tip.py --json PATH`: evaluate the weights first. Also printed as `PATH is not a format 1 evaluation`, `cannot read the evaluation PATH (...)`, `PATH is for other weights` or `PATH is older than the weights`: the evaluation file is stale or unreadable, so run the evaluation again.
- `PATH is an evaluation on the 'val' split; publishing needs the test split`: run `eval_tip.py` without `--split`.
- `the dataset was rebuilt between training and evaluation ...: do it in this order: build, train, evaluate, publish`: `tips.json` changed after training. Evaluate on the dataset the model was trained on, or build, train and evaluate again. `the training record has no dataset hash` / `the evaluation has no dataset hash` mean the file is from before this check: train again or evaluate again (unverified publishing needs neither).
- `--snapshot is required: name the snapshot that holds the labels the model was trained on (or publish with --unverified)`: give `--snapshot NAME`, or publish unverified.
- `these weights have no training record; publish them once with --unverified`: the weights were not trained with a version of `train --tip` that writes `trained_on.json`.
- `the training record does not know its label files; publish these weights once with --unverified`: the record has no label list. That happens for any resumed run (`train --tip --resume`: the dataset may have been rebuilt since the run began), for a dataset whose `tips.json` has no `sources` (built before this feature), and when the dataset was rebuilt while the model trained. Unverified is the only honest option.
- `the training record's label list is malformed; publish these weights once with --unverified`: `trained_on.json` was edited or damaged.
- `trained_on.json is for other weights: retrain or re-run the evaluation for the file being published`: the weights file changed since training.
- `PATH in snapshot NAME is not the file the model was trained on (or is missing): push a snapshot before the labels change again (push, build the dataset, train, evaluate, publish)`: the snapshot lacks a label file, or holds a different version of it. Play labels read from outside the project (`build_tip_dataset.py --labels /elsewhere/x.jsonl`) can never be in a snapshot and are refused the same way.
- `these weights are already published as tip-vN`: nothing to do.
- `unknown tag 'X'; known tags: ...` (pull): the tag looks like `tip-vN` but is not published; name one of the listed tags. A name for a model this project does not know (`weights pull foo`) prints `unknown model 'foo'; known: tip` and exits 2.
- `no --on given and no default remote in the remotes file` / `no remote named 'X'; remotes that exist: ...` (exit 2): `--snapshot` needs a remote; see [store.md](store.md).
- `the repo changed while publishing` or `the tag tip-vN already exists on the repo but is not in versions.json`: someone (you, on the website) changed the repo, or made the tag by hand. Look at the repo, then run the publish again; nothing was committed.
- `the upload of tip-vN is on an older commit, not the newest one, so it cannot be tagged from here`: see below.
- `the download for TAG does not match its recorded hash; nothing was changed`: try again; the local file was not touched.

## A publish is public

Everything uploaded is public at once, and a tag cannot be fully taken back (it may be cached or mirrored even if deleted). Check the evaluation numbers and the note before you run `publish`.

If a publish uploads the files but fails before the tag is made (a dropped connection), `versions.json` is ahead of the tags. Run the same command again: when the repo's newest commit lists the version and holds exactly those weights, it makes the missing tag (`Tagged tip-vN (the upload was already there)`) rather than refusing. It checks that by downloading `tip/best.pt` at the newest commit and hashing it.

If something else was committed since (another version, or an edit on the website), the newest commit is not the one that holds the weights, and tagging it would put the tag on the wrong files. The command then refuses with `the upload of tip-vN is on an older commit ...`. Make the tag by hand: on the repo's website open the commit history, find the commit titled `Publish tip-vN`, and create the tag `tip-vN` on that commit (Files and versions, then the branch and tag menu, then "New tag", choosing that revision). Then run `uv run weights pull tip-vN` to check it.
