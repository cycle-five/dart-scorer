# Remove a false dart while the darts are still up: design

Date: 2026-12-23. Size: a small change. Ships as 0.14.0.

## Why

A round read S20, S13, S5. The S13 was a false dart: a box on the barrel of the
first dart. The real third dart, an S4, was never looked at, because the scorer
stops looking once it holds three darts. While the darts are still in the board
this can be repaired; once they are pulled the picture is gone.

The owner plays with the web History open far more than the scorer window, so
the repair has to work from both places.

## Goals

- `x` in the scorer window, then `1`, `2` or `3`, removes that dart from the
  round: record, overlay, lights and the 301/501 score.
- The scorer then looks again, and finds the real dart by itself or through
  `SPACE`. That dart is recorded like any other, with its picture.
- The place where the false dart was is ignored until the round ends, so it is
  not scored again.
- Deleting, restoring, adding or correcting a dart of the current round in
  History has the same effect on the running scorer.

## Not in this change

- Rounds already ended: History edits them, as today.
- Replacing the weakest dart by itself when a fourth appears. It could silently
  delete a real dart.
- Changing how darts are found, the schema, the web pages or the label files.
- Joining the scorer, History and the labeller into one thing. That is the
  owner's longer-term idea and needs its own design.

## Approaches

1. **The scorer follows the record, and `x` is a key on top (picked).** The
   scorer already reads the round every 0.3 s for the lights. The tracker now
   takes that list as the truth about which darts the round holds.
2. History only. Same mechanism, no key: means going to the browser mid-throw.
3. A key only. Leaves today's fault, where a dart added by hand in History can
   be scored a second time because the scorer does not know about it.

## How it behaves

- Following: a tracked dart that is no longer live in the record is removed. A
  removed dart that is live again comes back. A live dart the scorer has never
  seen (added in History) takes a slot with no tip. A changed segment is taken
  over. The darts are numbered as the record numbers them.
- When the record is off or cannot be read, nothing is followed; `x` still works
  on the scorer's own list.
- After any change: fewer than three darts and `p` not pressed means looking for
  darts again; three darts means waiting for them to be pulled.
- A round ends after 10 frames with no box at all, or 90 frames (about 3 s) in
  which the only boxes are on ignored places: such a box may be a dart still up.
- A dart in the round's last place that `y`/`n` was asking about, once removed,
  is no longer asked about.
- An ignored place swallows one box within `SCORER_MATCH_RADIUS_PX`. A real dart
  that lands that close to it is not found by itself; `SPACE` then opens the
  typed prompt, because `SPACE` does not take a box on an ignored place either.
- 301/501: the round's points are replaced and the remaining score recomputed.
- Known limit, as today for a typed dart: a dart added in History has no tip, so
  if the model later finds that same dart while a slot is free, it is counted
  again. `x` removes it.

## Must never happen

- A History edit or a record failure raises into the camera loop.
- `x` removes a dart without a number being pressed.
- An edit to an earlier round changes the current one.
