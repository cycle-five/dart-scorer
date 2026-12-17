# Force a dart the scorer missed — design

Date: 2026-12-16. Size: a small change. Ships as 0.11.0.

## Why

Some darts land and the scorer never calls them (about 6% today). The only
repair is the History page, which adds a dart with no picture and no tip. The
owner wants one key, during play, that says: a dart landed, make the best
call you can now, and record it.

## Goals

- `SPACE` in the scorer window records one more dart in the current round.
- The dart is recorded with its picture, and with a tip whenever the model
  can offer one.
- The round count, the overlay lights and `y` / `n` behave as for any dart.

## Not in this change

- The collector. Its `SPACE` already captures a frame by hand and a person
  clicks the tip, so there is nothing to guess.
- No schema change (issue #6 is still open).
- No change to how darts are found without the key.

## Must never happen

- A forced dart is never scored twice, and never matches a dart already
  scored this round.
- A guess is never stored as a click: the label page and the dataset
  builder treat a forced dart like any other play dart.
- Nothing here raises into the camera loop.

## Approaches

1. **Low-bar second look, then ask (chosen).** On `SPACE`, run the model once
   more on the current frame at a very low confidence. Take the strongest box
   that is not a dart already scored this round and is not an edge artifact.
   If there is none, ask the owner to type the segment.
2. Low-bar look, refuse when nothing is found. Leaves the round wrong until
   the History page is opened; the owner turned this down.
3. Record a miss to be corrected later. Puts a wrong score on the overlay;
   turned down.

Also dropped: promoting the tracker's unsettled candidates only. A dart the
model sees below 25% never becomes a candidate, so it would miss the main case.

## Behaviour

`SPACE` works in the WAITING state when the round holds fewer than three
darts and no correction is being typed. Otherwise it prints one line saying
why not and does nothing.

**The model offers a box.**

- The detector gets `force_dart(frame)`: one `predict` at
  `config.FORCE_DART_CONF` (new, 0.02), the same edge-artifact rule, boxes
  within `SCORER_MATCH_RADIUS_PX` of a scored dart dropped, highest
  confidence wins. A tracker candidate that has not settled yet counts as a
  box like any other.
- The tracker takes it as confirmed at once (new `DartTracker.force(det)`),
  with the next ordinal, so later frames never report it again.
- It goes through the same path as a normal dart: console line, game score,
  `recorder.dart_scored`, review prompt. The console line and the on-screen
  label say `forced`.
- In the record it is an ordinary `unreviewed` dart. Its mark is its
  `yolo_confidence`, which is usually below `YOLO_DEFAULT_CONF`; there is no
  certain mark (an unsettled candidate above it can be forced). (Builder's call: no new column.)

**The model offers nothing.**

- The existing `really: _` prompt opens. ENTER with a valid segment records
  the dart; ESC records nothing.
- It is recorded with `Record.add_missed_dart`, which gains an optional
  `frame_path`. Status `added`, no tip, no model segment, with the picture
  taken when `SPACE` was pressed. New `SessionRecorder.dart_typed(text, frame)`.
- The tracker counts it (a confirmed dart with no tip; matching skips it), so
  the third dart still ends the round.

**Pulling the darts.** Today the round ends when the model sees no darts for
a while. A forced dart is one the model does not see, so a round whose only
darts are forced would end at once. Rule: the no-darts test ends a round only
when the round holds at least one dart the model found by itself. A round
made only of forced darts ends with `p` (darts pulled): the round closes once the board has looked empty for the usual run of frames, so darts the model can still see are not scored again. It is not `r`, which also resets a 301/501 game.
(Builder's call.)

## Left to the builder

- Exact wording of the printed lines and the on-screen hint.
- Whether the History page shows a `forced` marker from `yolo_confidence`
  (nice to have; skip if it grows the change).

## Tests

Tracker: `force` gives the next ordinal, refuses a fourth dart, and a forced
dart is not reported again. Detector helper that picks the box: pure function
over a list of boxes, tested without a model. Record: `add_missed_dart` with
a frame. Recorder: `dart_typed` swallows its own errors. Scorer loop pieces
that can be pulled out as pure functions (the round-end rule) get unit tests;
the camera loop itself is not run.
