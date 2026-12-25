# Automatic labels: design

Date: 2026-12-24. Size: a project. Ships as 0.18.0 (the
command) and 0.19.0 (the list, the dataset, publishing). Approved by the owner
2026-12-24.

## Why

The tip model gets better with more labelled pictures, and above all with
pictures of flights it has not seen. Play makes thousands of pictures; labelling
them by hand does not keep up, and the owner would rather throw than label.

A trial on 2026-12-24 showed that most pictures can be labelled without a
person: the tip model proposes, a Claude model checks each proposal on an
enlarged crop, and only what both agree on is kept. Trained twice with and twice
without 2,166 such pictures, the models with them had fewer false tips on
rounds none had seen (4 and 4, against 6 and 7) and found more of the disputed
darts (15 and 16 of 19, against 10 and 7). In play (46 rounds, flights it never
trained on) the best of them recorded no false dart. The three darts it missed
all had their tip hidden under another dart's flight: the trial had thrown such
pictures away.

The trial was a pile of scripts, and its labels were lost when the computer
restarted.

## What the owner sees

One command after playing:

    uv run autolabel

    142 new pictures, about 190 spots to check
    about $0.20, limit $5.00. Go ahead? [y/N] y
    ...
    119 pictures labelled automatically, 9 rounds worth a look, 14 pictures left out, $0.17 spent
    20 random examples: data/auto_sample.jpg
    http://127.0.0.1:8766/label?filter=needs_you

The Label page gets one more filter, with its count:

    Everything  Reviewed  ...  Unlabelled  [Worth a look 9]

    round 18                 0 / 3
    a hidden tip
    Thu 24 Dec, 21:52
    ------------------------------
    round 13                 0 / 3
    the record does not match the picture
    Thu 24 Dec, 17:50

Clicking a round opens the labeller as today. A round leaves the list when it is
labelled, when its pictures are skipped, or when the mistake in the record is
fixed in History. The list is an offer, not a chore: it is sorted so that the top
is worth most, it shows at most 30 rounds, and nothing waits for it.

## Goals

- Most play pictures become training pictures without anyone clicking.
- A dart whose tip gets covered is in the training data, at the right place.
- The owner is asked only about what the program could not settle, with the
  reason.
- Mistakes in the record (a false dart, a missed one) come to light.
- Anything paid for is on disk, backed up, and never paid for twice.
- `tip-v3` can be trained on this and published with its label files recorded.

## Not in this version

- A button on the live page, or starting by itself (later, the same code).
- Asking a Claude model during play.
- Automatic tails.
- Showing automatic tips in the labeller.
- Changing the record: the command never writes to it.

## Must never happen

- An automatic label is stored as, or counted as, a click.
- An automatic label is used where a person has said anything about that picture.
- A model is tested on automatic labels, or trained on a round it is tested on.
- Money is spent without a yes, or beyond the limit.
- The scorer needs the network, or imports the Claude library.

## Approaches

1. **By picture, in a file of its own (picked by the owner).** One line says
   "these are all the tips in this picture". Right even when the record has a
   false or missing dart, and the difference is itself useful. The labeller does
   not show the tips; a sheet of random examples stands in for that.
2. By dart, in the form of the owner's own labels. The tips could be shown and
   accepted in the labeller, but a mistake in the record spoils the label, and
   the labelling code would have to change in many places.
3. In `dart_labels.jsonl` with another `source`. Dropped: every reader would
   have to remember to tell guesses from clicks.

## How a picture gets labelled

Input: every saved play picture that no person has said anything about. A picture
counts as spoken for when it has a line of its own in either label file (skipped
and cleared included) or is already usable through labels clicked on earlier
pictures. Pictures of darts later deleted are included: they show what fooled the
model. A picture that was already handled is not done again.

1. **Propose.** The tip model marks possible tips, at a low threshold (0.2) so
   that little is missed. `--weights` can be given more than once; proposals
   within 7 px of each other are one, and the first model's point is kept.
2. **One question per spot, not per picture.** In the pictures of one round,
   proposals within 3.5 px of each other are the same spot and are asked about
   once, on the earliest picture. A spot within 3.5 px of a tip the owner clicked
   in that round, on that picture or an earlier one, is settled for free.
3. **Check.** Haiku sees the surroundings with a ring on the spot, and an 8 times
   enlargement whose centre is shifted at random so that "the middle" is not an
   answer. It says whether a dart's tip is there, whether the tip is visible, and
   where. A spot is *settled* when it says yes, visible, and its point is within
   3 px of the model's; the model's point is stored (it is the more exact one).
   It is *not a tip* when it says no and the model was not confident (below 0.6).
4. **Second look.** Sonnet gets the same question for the rest, with the same
   rules. Its "no" does not beat a confident tip model either: on the test
   pictures that would have dropped 16 of 288 real darts instead of 4.
5. **Carry forward.** A settled tip stays where it is in the later pictures of the
   round, whether or not the model still sees it there. Where it is covered
   (the picture around the point has changed) it is marked `covered`. An
   unsettled spot within 20 px of a covered tip is taken to be that dart guessed
   again a little further along, and is dropped; the count in step 6 is the guard
   against a second dart there. A carried tip within 6 px of a settled tip the
   later picture proposed itself, or of another carried one that began later, is
   the same dart and is dropped; two further apart but within 12 px cannot be told
   from two darts, so the picture is open as unsure. Spots that any picture of the
   round proposed side by side are two darts, however close.
6. **Count.** Haiku sees the whole picture with numbered rings on all its tips and
   says whether every dart has a ring and every ring has a dart. A dart that was
   knocked away or pulled shows up here.
7. **Verdict.** *Labelled* when every spot is settled or not a tip, there is at
   least one tip, and the count agrees. *No darts* when nothing was found and the
   count agrees; such a picture is remembered so that it is not paid for again,
   and is not trained on. Otherwise *open*, with reasons. The dart record can
   withhold a label but never make one, and it does so in both directions: where
   there are not as many tips as it has darts in the picture, or a dart's recorded
   tip has none within 12 px, the picture is open with the reason "record"; two
   tips within 12 px that its recorded points do not both back are open as unsure.
   Such a picture is not counted. Edits made later count too: a line the record
   now contradicts is not trained on, and the next run decides the picture again
   from the stored answers.
   In a round whose record does not hold exactly three live darts no automatic
   label is used (reason "short", quiet): the scorer missed a dart there, or
   something else was going on, and a dart hidden from the start would go
   unnoticed. So too a picture that a dart added by hand is placed after: it may
   already be on it. Such pictures are still counted. Once the missed dart is
   added, the pictures from its place on are decided again; earlier ones stay
   left out.

An answer that is refused, cut short or malformed counts as no answer: the spot
stays open and is asked again on the next run.

Measured on 2026-12-24 on pictures the owner had clicked (288 real tips, 96 false
ones): Haiku settles 191 real tips at $0.0005 each; Sonnet settles 57 of the 97
left at $0.0073 each; Opus settled 50 at $0.0124, so it is not used. False tips
let through: one by Haiku (a real dart whose tip is hidden, 12 px off), none by
Sonnet. No model can place a hidden tip (median error 19.5, 10.1 and 7.7 px for
Haiku, Sonnet and Opus on 35 known ones), which is why step 5 exists and why a
dart that was hidden from the moment it landed goes to the owner.

Step 5 and the second half of step 6 are new and untested. They are measured
before the first paid run over everything (see "Proving it").

## What the owner is asked

Only two things are listed, newest round first whatever the reason. Everything
else that is open is left out without a word, because pictures are cheap.

1. **The record disagrees,** and that is all that is wrong: the picture is clear,
   and its tips are not the record's darts (step 7). Checked again each time the
   list is read, so fixing it in History takes the round off the list. Not
   listed where the round as a whole is right: every dart of the picture has its
   tip, and every further tip is another dart of the round, scored a moment later
   (a dart added by hand has no point, and stands for one unexplained tip).
2. **A hidden tip.** A Claude model says a dart is there but its tip is not
   visible, and no earlier picture shows it. Most wanted: only a person can teach
   the model these, with the labeller's "Hidden (guess)". A picture with a hidden
   tip counts as this, whatever else it says.

A round shows its first reason. Rounds the owner has fully labelled are never
listed. The list holds at most 30 (`AUTO_LIST_MAX`); the chip shows the number
listed, and the end of the list says how many more there are.

## Files

Both beside the record, append-only, newest line wins, damaged lines skipped, and
both in the snapshot store.

- `data/auto_labels.jsonl`: one line per picture. `kind: "picture"`, `source:
  "auto"`, `picture`, `round_id`, `session_id`, `frame`, `taken_at`, `width`,
  `height`, `state` (`labelled`, `no_darts`, `open`), `tips` (`x`, `y`,
  `covered`, `by`: `haiku`, `sonnet`, `click`), `reasons`, `weights` (SHA-256 of
  each proposing model), `check` (version of the questions and rules),
  `timestamp`. A line whose `frame` is no longer that dart's picture is ignored.
- `data/auto_answers.jsonl`: every answer as it comes in: what was asked (picture,
  spot, question version, model), the answer, tokens and cost. A run that stops
  half way goes on from here, and changing a rule needs no new questions.

## Training

- `build_tip_dataset.py` splits the frames a person labelled exactly as today, so
  the test rounds do not move. Only then does it add automatic pictures, to
  `train` only, and none from a round that is in `val` or `test`, nor from a day
  kept out by `--holdout-from`.
- A picture any person has said anything about never uses its automatic label.
- `--no-auto` leaves them out; `--no-covered` leaves out pictures with a covered
  tip.
- `tips.json` records the file and its hash like the other label files, and the
  number of automatic pictures (`frames.auto`) and covered tips.
- `weights publish` checks that file against the snapshot like the others. The
  model card's column becomes "training frames (click / play / auto)", and the
  card says in one sentence what an automatic label is. Versions published before
  this show 0.
- With this many pictures 40 epochs are enough (the trial: about 15 minutes). The
  builder's last line suggests it; the default stays 100.

## Money, network, privacy

- The cost is estimated from the number of spots before anything is sent, and the
  command asks. `--yes` skips the question, `--limit` (default $5) stops the run
  when the money counted from the answers reaches it, `--dry-run` only estimates.
  Prices are in `config.py` with the date they were checked.
- The owner signs in with `ant auth login`; the command uses that sign-in and
  never asks for a key. Not signed in, no credit, no network: one plain line, and
  everything already answered is kept.
- What is sent: crops and the whole cropped board picture, and the question. No
  file name, path, name, score or session. A hand or arm reaching for the board
  can be in a picture; the owner has agreed to that.
- The Claude library is imported only when something is about to be asked.
- The proposals need the graphics card, so the command refuses while the scorer is
  running and says so. The history page alone may run.

## Proving it

`uv run autolabel --test N` runs the whole thing on N pictures the owner has
clicked, writes no labels, and prints how many were labelled, how many of those
are exactly right, how far off the points are, and the cost. It is how a change
to a question, a rule or a model is judged from now on.

Order of work, because the owner's credits are thought to end with the year:

1. The command and its files, tested with a fake Claude.
2. `--test` on pictures with covered tips and on ordinary ones. Go on only when at
   least 98% of the labelled test pictures are exactly right (every dart, nothing
   else, within 6 px). I look at each one that is not: the owner's labels have a
   few gaps too (picture 2196 misses a dart beside the 4). If covered tips are
   what fails, they are left out and the rest goes ahead. The test uses the dart
   record with the owner's corrections in it, which rounds nobody has looked at do
   not have: there a few more pictures may be left open or be wrong.
3. The run over all pictures: about $16, limit $25, started by the owner. I look
   over 100 random results before any training.
4. The Label page's list, the builder, the publishing record.
5. A comparison, two runs each: the owner's labels only; with automatic pictures;
   with automatic pictures but without covered tips. Everything from 24 December
   (sessions 62 to 69) is kept out of all six, and they are compared on the
   owner's labelled pictures of that day and on sessions 66 to 69, judged by eye. Then `tip-v3` is trained the
   winning way on everything, by the ordinary commands, and the owner plays with
   it before publishing it.

## Left to the builder

The module split, how the cost estimate is worked out, how many questions run at
once, the wording of the output, the layout of the sample sheet, the threshold
for "the picture has changed".
