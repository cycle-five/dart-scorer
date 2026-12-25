# Whole darts in the scorer: design

Date: 2026-12-25. Version 0.20.0. Approved by the owner on 2026-12-25.

## Why

The tip model looks at a small square around the tip. A dart whose tip is
covered by another dart's flight is missed, and the front edge of a flight can
look like a tip. A second model now looks at whole darts, tip to tail. It knows
better which darts are there; the tip model knows better where a tip is.

**Goal:** fewer darts for the owner to add or remove, with the beds at least as
good as today.

**Not in this part:** a command to build and train the whole-dart model,
automatic tails as a feature, publishing it, a new label file, a smaller model.
They follow only if this proves itself in play.

**It has failed if** the owner corrects more than with the tip model alone.

## What was measured

Sessions 66 to 69: 338 pictures, 670 tips, each judged by a whole-dart model that
never saw its round. Session 71: 81 pictures, 161 tips, flights new to every
model. Two tip models with two whole-dart models each on 66 to 69; the tip model
now in play with four whole-dart models on 71. False / missed:

| Rule | 66 to 69 | Session 71 |
|---|---|---|
| Tip model alone (today) | 16 to 19 / 16 to 18 | 3 / 4 |
| Only tips on a whole dart | 2 to 4 / 22 to 24 | 0 / 6 to 8 |
| Whole darts, point from the tip model | 14 to 15 / 9 to 12 | 6 to 7 / 4 to 7 |
| **The same, plus sure lone tips (0.6)** | 15 to 17 / 6 to 10 | 6 to 7 / 1 to 4 |

- "False" here means a point more than 12 px from a dart. The 14 pictures of one
  pairing that were still wrong were looked at: a real dart with its covered tip
  guessed too far off, or one dart counted twice. No dart was invented.
- The answers for session 71 are mostly the tip model's own points, which favours
  it. One of the "false" ones there is the dart it missed in round 9.
- Of 96 darts found without a tip, 92 were within 30 px of a real one, 70 within
  12 px and 24 within 5 px. **Such a dart is real; its bed is a guess.**
- Distance to the owner's clicks, median: 2 px for the whole-dart model's own
  point, 1.4 px with the tip model's.
- Both models take about 14 ms a picture on the graphics card (7 ms today); the
  camera leaves 33 ms.

These are single pictures. The scorer waits for a dart to hold still, which no
saved picture can test. The rule was also chosen on these same pictures.

## Approaches

1. **The whole-dart model decides, the tip model points** (chosen by the owner).
   Finds covered darts. Needs both models, and a way to say "this bed is a guess".
2. The tip model decides, the whole-dart model can only object. Hardly a false
   tip left, but it misses more, and a missed dart is as much work to fix.
3. The whole-dart model alone. Simplest, but its point is less exact, which costs
   beds near a wire.

## What the owner sees

- `uv run scorer --darts PATH` uses the second model. Without `--darts` nothing
  changes. `--weights` still names the tip model.
- A dart with a covered tip is scored after about a second, from the best guess,
  and always shows as unsure: amber on the live page, "needs review" in History.
  One look, then right or corrected as today.
- All else (`SPACE`, `x`, `p`, `y`/`n`, History, labels) works as it does now.

## How it works

1. **Two looks at each picture.** Whole darts from 0.25 up; tips as today.
2. **One dart once.** Of whole darts whose tails lie within 12 px of each other,
   the surest stays. The same when their tips lie within 8 px and their tails
   within 25 px.
3. **Pairing.** A tip belongs to the whole dart whose tip end is nearest, within
   15 px, one to one.
4. **Three kinds of dart:**
   - whole dart with a tip: the point is the tip model's;
   - whole dart without one: the point is the whole-dart model's, `hidden`;
   - a tip with no whole dart, at 0.6 or surer and more than 12 px from every
     dart above: counts as today. If it lies within 30 px of a `hidden` dart's
     guess, it is taken for that dart's tip: otherwise one dart could be scored
     twice, and a false dart is worse than a missed one. A weaker one is never
     scored, but it keeps the round open and may be a scored or removed dart
     that is still there.

   A `hidden` dart whose box is cut off by the picture's edge and whose tip lies
   beyond the board's rim is dropped, as for tips today.
   **No dart too many** (added 2026-12-25, after the model for play was tried on
   sessions 71 and 72). Where two darts lie close together the whole-dart model can
   see a third across them: the flight of one, with a guessed tip on the barrel of
   the other. It holds as still as a real dart. In 1 picture of 20 that would have
   been a false dart. So:
   - a sure lone tip also takes a `hidden` dart whose tail could be its own: 60 to
     195 px away and within 40 degrees of the usual lean (36 degrees below level, to
     the right), and whose guess is within 60 px of the tip: further away it is more
     likely a covered dart of its own; of several the one nearest to the usual
     length, 118 px;
   - what is still `hidden` after that and has its guess within 20 px of another
     dart's seen tip is dropped. The tracker, too, takes a hidden dart within 20 px
     of a scored dart's tip for that dart.

   With both rules none was left in sessions 71 and 72 (177 pictures, 10 before) and
   two in 66 to 69 (338 pictures); missed tips stayed at 1 and 1 against 4 and 1 for
   the tip model alone.

5. **Holding still.** 6 pictures, as today. A `hidden` dart needs 30, so that
   a tip lost for a moment, or a dart just landing, is not guessed at. A dart with a
   tail may be missing from two pictures in a row without starting again, and its
   tail may move 8 px. If its
   tip turns up while waiting, it goes on as an ordinary dart.
6. **The same dart again.** A scored dart is known by its tail as well as its tip:
   either within the match radius (12 px) is that dart. Otherwise a covered dart
   whose tip is guessed a little differently would be scored twice. The same goes
   for the place of a dart removed with `x`. Where a guessed tip meets a dart with
   no known tail, 30 px counts as the same dart, because a guess can be that far off.
7. **The record.** No new column. A `hidden` dart is stored with
   `geo_confidence` 0, which already means "unsure" everywhere. The session's
   `model` names both files. The tail is not stored.
8. **Round end** as today: a picture is empty when neither model reports a dart.
   A tip too weak to count as a dart is still reported.

`SPACE` first takes a whole dart that is not scored yet, then does what it does now.

If the second model cannot be loaded, the scorer says so and does not start: the
owner asked for it by name. If it fails while running, one line is printed and the
scorer goes on with the tip model alone. Nothing here may raise into the camera loop:
should the tracker itself fail, the scorer prints one line, drops what was settling
and the second model, and keeps the darts already scored.

## Where it goes

- `wholedarts.py` (new): reading the model's answer, one dart once, pairing. Pure
  functions, tested without a model.
- `yolo_detector.py`: the detector takes an optional second model; `DartTracker`
  learns tails and the longer wait.
- `scorer.py`: `--darts`, the debug drawing (a line from tip to tail).
- `config.py`: the numbers above.

With no second model the tracker must behave exactly as before; today's tests stay
unchanged and hold that.

## Before it is played with

- The camera loop with a fake camera and both models faked: a covered dart, a tip
  that comes and goes, two darts in line, a dart nudged by the next one, `x` on a
  hidden dart, the second model failing half way.
- The real models over the saved pictures: the numbers above must come out again.
- **Empty boards and hands** (done 2026-12-25). Nine pictures of an empty board in
  today's view: no dart. Twenty pictures with arms, hands and cables in them: one
  fingertip taken for a dart (by the tip model as well) and a few shapes in a
  picture that was nearly black. In the wider view of the old collector pictures it
  saw darts at the right edge, on something colourful on the wall; the rule for cut
  off boxes covers those.
- One whole-dart model is trained on all usable pictures but session 71 (about
  20 minutes, scorer closed), and goes beside `auto-trial` in `runs/tip/`.

Then the owner plays. To compare with: `auto-trial` in session 71 needed 3
corrections in 81 darts (one missed, two beds). If it is no better after two or
three sessions, `--darts` stays off and the next step is thought over again.

## Left to the builder

The names of functions and constants, the drawing's colours, the wording of the
printed lines.
