# Automatic labels

`uv run autolabel` labels the play pictures you have not labelled, so that they can train the tip model without anyone clicking. The tip model marks where it thinks each tip is, Claude checks each mark, and only what both agree on is kept. It never changes the dart record or your own labels.

Your own word always wins: a picture you have labelled, skipped or cleared never uses an automatic label. Nor does a later picture of the round whose automatic tips disagree with yours, or from which you said a dart is gone.

## Before the first run

1. Run `uv sync` once, to install the Claude library.
2. Install Claude's `ant` command and sign in:

   ```bash
   curl -fsSL https://platform.claude.com/install/ant.sh | sh
   ant auth login
   ```

3. The Claude account needs credit.

## Run it

Close the scorer first: the tip model needs the graphics card. The history page may stay open.

```bash
uv run autolabel
```

It first looks for tips on your own machine, which costs nothing, then asks:

```
142 new pictures, about 190 spots to check
about $0.65, limit $5.00. Go ahead? [y/N]
```

When it is done it says how many pictures it labelled, how many rounds are worth a look, how many pictures it left out and what it spent. It writes `data/auto_sample.jpg`, up to 20 random pictures it labelled, with a green ring on each tip and an orange one on a tip that another dart covers. Look at it now and then.

Left out means not used; that includes every picture of a round that does not hold three darts in the record. When you add the missed one in History, the pictures from its place on are decided again; earlier ones stay left out, because it may already be on them. That is fine: pictures are cheap, and it would rather leave one out than guess.

| Option | What it does |
|--------|--------------|
| `--dry-run` | Only says what it would cost. Writes no labels |
| `--limit 2` | Stop at $2 instead of $5 |
| `--yes` | Do not ask before spending |
| `--session ID` | Only this session |
| `--weights PATH` | Propose with these weights; give it again to use several |
| `--db PATH` | Another dart record |

## Cost and limit

As a rough guide, 100 spots cost about 30 cents, plus 5 cents per 100 pictures (prices checked 2026-12-24, in `config.py`).

The limit is for one run. No question is started that could take the run past it, so it stops a little short.

## Going on after a stop

Run it again. Every answer is saved as it arrives, so nothing already answered is paid for twice. This covers the limit, Ctrl+C, no network and running out of credit. It says in one line why it stopped.

Running it after the next session labels only what is new or still open.

## Worth a look

The Label page has one more filter, "Worth a look", with a count. The command prints its address; the scorer or `uv run dartboard` serves it, so one of them must be running for it to open. Two kinds of round are listed:

- **the scorer and autolabel disagree**: this is about what the scorer recorded, not about your labels. Most often a dart that is not there, or one the scorer missed; sometimes the record is right and autolabel could not see a dart. If the record is wrong, press "Another dart here" to add a missed dart, or "Open in History" to delete one that is not there. A picture that only shows darts the scorer scored a moment later is not counted as a mismatch.
- **a hidden tip**: a dart is there but its tip was never visible. Only you can teach the model these. Label it, and place the hidden tip with Shift+click or "Hidden (guess)".

A round leaves the list when you have labelled it, saved or skipped the pictures in question, or, for a mismatch, fixed the record. At most 30 rounds are shown, newest first, and the end says how many more there are. It is an offer, not a chore: nothing waits for it.

After a fix in History, the next run decides that picture again, at most for the price of counting its darts.

## Training with them

```bash
uv run python scripts/build_tip_dataset.py
uv run train --tip --epochs 40
```

Automatic pictures go into the training set only, never into the validation or test set, and never from a round that is in either. When there are more of them than your own, 40 epochs are enough, and the builder says so.

- `--no-auto` leaves all automatic labels out. This is the way back if they ever do harm.
- `--no-covered` leaves out the pictures that hold a covered tip.

To publish a model trained on them, take the snapshot (`uv run store push`) after the last `autolabel` run and before building: the label file must be the one the snapshot holds. The model card counts these pictures separately (see [weights.md](weights.md)).

## Measuring it

```bash
uv run autolabel --test 200
```

Runs the whole thing on about 200 pictures you have labelled, as if you had not, and writes no labels. It costs money like a normal run and asks first. It uses only rounds where you labelled every picture, and prints:

- how many it labelled, and how many of those are exactly right (every dart, nothing else, each within 6 px of your click)
- how many covered tips it placed, and how many of them are right
- how far its points are from your clicks
- what it left open, and why
- each wrong picture, with its `/?label=` address
- what it did with tips you could only guess, where leaving the picture open is right

In two test runs on pictures you had clicked, every picture it labelled was right (162 of 162 and 160 of 160). On sessions no model had trained on, 252 of 252 were right, judged by eye rather than against clicks, and 8 of 106 rounds were worth a look. The rules were partly made from these same pictures, so expect a little worse on new ones.

## What is sent to Anthropic

Small crops of the picture around each mark, the whole cropped picture of the board, and the question. No file name, path, name, score or session. A picture can have a hand or an arm in it.

## The files

Both are beside the record, only ever added to, and in the store's snapshots.

- `data/auto_labels.jsonl`: one line per picture: the tips, or why it is not settled. If you delete it, the next run builds it again; with the same weights it uses the saved answers and costs nothing.
- `data/auto_answers.jsonl`: every answer you paid for. Keep it.
