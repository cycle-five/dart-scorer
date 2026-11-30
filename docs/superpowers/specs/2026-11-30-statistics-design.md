# Statistics — design proposal

Date: 2026-11-30
Status: **approved by the owner 2026-11-30**, with the answers below.
Depends on: part 1 (the dart record, `docs/superpowers/specs/2026-11-29-dart-record-history-editor-design.md`).

This is part 2 of 3. Part 3 is games (X01, cricket, around the world).

## The owner's answers

1. **What the numbers lead with:** tonight's session first, long-term trend
   second. Agreed as proposed.
2. **Declaring a target:** yes, wanted, and it belongs to part 3 (games), not
   here. This part has no targets and no accuracy-against-a-target.
3. **Scorer accuracy panel:** yes.

The owner also mentioned "there will maybe be an audience thing" (people
watching in voice chat or on stream). Nothing here is built for it; it is
noted so part 3 and the overlay can ask about it.

## Changes made while planning (designer's calls)

- **No automatic backfill inside the migration.** The migration only adds the
  two board-position columns. A separate script,
  `scripts/backfill_board_positions.py`, fills in darts that have a pixel tip
  but no board position, using the current calibration, and only for sessions
  that started after the calibration file was last written. The record module
  stays free of calibration code.
- **Schema version lives in SQLite's `PRAGMA user_version`**, not a `meta`
  column. Opening a database that is already current does no writes, which
  also removes the schema script that part 1 ran on every web request.
- **`list_sessions` counts move into SQL** (deferred from part 1's review).
- **Round bands, best round and round streaks use full rounds only** (exactly
  three live darts). Short and over-full rounds are skipped by them.
- **Day scope is by round start time**, in the machine's local time zone.
- **The board picture shows at most the 3000 most recent darts** of a scope.
- **A bull counts as number 25 for the same-number streak**; a miss ends it.

## Intent and why

The owner asked for "more tracking of statistics, current game, current
session (free throwing, but still assuming three darts a round is the
default), all time". Part 1 saves every dart with a corrected value; this
part turns that record into numbers, at three scopes, on the same page.

## Goals

1. Numbers for three scopes: **this session**, **all time**, and (once part
   3 exists) **this game**. Plus **today**, because one evening is often
   several scorer runs.
2. A correction made in the history editor changes every number that
   includes that dart, immediately, with no rebuild step.
3. The session numbers update live as darts land.
4. A long-term view: how the three-dart average and the hit rates move from
   session to session.
5. Nothing new to run: it is another view of the page part 1 serves.

## Non-goals

- Game logic, players, turns, checkouts (part 3). This part only makes sure
  its functions can be pointed at "the darts of one game" later.
- Declared practice targets and accuracy against a target (part 3).
- The OBS overlay and animations. Streaks are *counted* here because part 3
  and the overlay will want them; nothing is animated.
- Exporting, sharing, comparing with other players.

## Anti-goals

- **Numbers that disagree with the history list.** If the list says a round
  was 23, no statistic may count it as anything else.
- **Stale numbers after an edit.** No cached totals that a correction can
  leave behind.
- **Precision the data cannot support.** About one dart in sixteen is
  missed by the camera and wire-huggers are coin flips; a scope with
  unreviewed flagged darts says so next to its numbers rather than
  presenting two decimal places as fact.

## Approaches considered

**A. Compute on request, straight from the record (proposed).** Each scope
is a filter over `darts`; every number is an aggregate query or a short
Python pass over the filtered rows. Nothing is stored. A year of heavy use
is tens of thousands of rows, which SQLite aggregates in milliseconds.
Corrections cannot go stale because there is nothing to go stale.

**B. Running totals stored per session and updated on every write.** Faster
at very large sizes. Rejected: every edit path in part 1 (confirm, correct,
delete, restore, add) would have to update the totals correctly, and one
missed path silently breaks the anti-goal. The size that would justify it is
decades away.

**C. Compute in the browser from the session JSON.** No new server code for
session scope. Rejected: all-time scope would ship the whole record to the
page, and part 3's game engine needs the same numbers in Python anyway.

## Design

### Which darts count

- Only darts that are not `deleted`. The value used is always `segment`
  (the current truth), never `model_segment`.
- Unreviewed darts count as the model scored them.
- A round with more than three live darts (possible when the scorer saw a
  phantom and nobody has sorted it out) is left out of round-based numbers
  and counted under "rounds needing attention", with a link to it.
- A round with fewer than three darts is a short round: its darts count
  everywhere, but it is not eligible for "best round" style records.

### The numbers

Per scope:

| group | numbers |
|---|---|
| volume | darts, rounds, sessions, time on the board (first to last dart per session) |
| scoring | three-dart average (points per dart × 3, so short rounds do not skew it), best round, round-score bands: 180, 140+, 100+, 60+, under 60 |
| where they land | count and share per ring (single, double, triple, outer bull, bull, miss); count per number 1–20; the ten most-hit segments |
| streaks | longest run of rounds scoring 60+ and 100+; longest run of darts in one number; current run of each (session scope) |
| caveat | flagged darts still unreviewed in this scope; rounds needing attention |

All-time adds a per-session series (date, darts, three-dart average, triple
share, miss share) for the trend chart, and personal bests (best round, best
session average with at least 30 darts) with the date and a link to the
session.

### Where darts land on the board (needs a small record change)

A picture of the board with a dot per dart is the most informative single
view, and it is the obvious thing for the overlay later. The record stores
tips in **camera pixels**, which stop meaning anything as soon as the camera
is moved and recalibrated. Proposal: the scorer also stores each dart's
position **on the board in millimetres** (`board_x_mm`, `board_y_mm`, from
the calibration in force when it was scored). Two new columns, added by a
schema migration; added and older darts have none and are simply not
plotted. The by-segment counts above do not depend on this.

Darts recorded before this part have no board position until the backfill
script is run (see "Changes made while planning").

### Scorer accuracy panel

From `status`, `model_segment`, the flag and the session's `model`:
of reviewed darts, the share confirmed; the same split by flag (`[?]`,
`[~]`, none) and by model; darts added (missed by the camera) and deleted
(phantoms) per hundred; the most common corrections (for example
"S5 → S20"). It shows how many darts it is based on, since only reviewed
darts say anything.

### Code

- `src/dartscorer/stats.py`: pure functions over a `Record`, no HTTP, no
  OpenCV. One entry point taking a scope and returning one JSON-ready dict;
  the scope is a small value (`session id`, `day`, `all`, and later `game
  id`) that becomes a filter. Part 3 adds a scope, not a second statistics
  module.
- `webapp.py`: `GET /api/stats?scope=…`. Read-only.
- The page: a **Stats** view beside the history list, with a scope switch
  (This session · Today · All time). It refetches on the same version poll
  the history list uses. The history header also gains a one-line session
  summary (darts · rounds · three-dart average).
- Charts are drawn by hand in SVG (trend line, ring bars, the board with
  dots). No chart library; the page still has no dependencies.
- Schema changes go through a numbered migration in `record.py`
  (`PRAGMA user_version`), which part 3 will need too.

### What the owner sees (session scope)

```
[ History ]  [ Stats ]        This session · Today · All time

Sat 29 Nov, 22:51 · live          54 darts · 18 rounds · 41 min

  3-dart average   38.7           best round  100 (T20 S20 S20)
  rounds  180: 0   140+: 0   100+: 1   60+: 4   <60: 13

  triples   4  ( 7%)    doubles  3 ( 6%)    bulls  1    misses  2 ( 4%)
  most hit  S20 ×9   S5 ×7   S1 ×6   T20 ×3

  streaks   60+ rounds: best 2, now 0     same number: best 4 (20s)

  ! 6 flagged darts not reviewed yet — numbers may shift     [review them]

        (board with a dot per dart)
```

## Testing

- `stats.py`: a seeded temporary record with known darts; every number
  checked against a hand-computed value, including short rounds, over-full
  rounds, deleted darts, a corrected dart (uses `segment`), and empty scopes
  (no division by zero, sensible empty output).
- A property check: for any seeded session, the sum of round totals from
  `get_session` equals the points total from `stats`.
- Migration: a part-1 database opens, gains the columns, keeps its data.
- Endpoint: each scope, an unknown scope (400), an unknown session (404).
- The page: by hand in a browser against `scripts/seed_record.py --live`.

## Housekeeping

Own branch and PR after part 1 merges; version 0.3.0 → 0.4.0.

## Calls made by the designer (not decided by the owner)

- Computed on request, nothing cached.
- "Today" as a fourth scope.
- Three-dart average is points per dart × 3.
- Over-full rounds are excluded from round numbers until sorted out.
- Unreviewed darts count, with a visible caveat.
- Board positions in millimetres are added to the record.
- Hand-drawn SVG charts, no library.
