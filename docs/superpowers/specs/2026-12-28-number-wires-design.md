# The board's own number wires (0.22.0)

Status: approved by the owner on 2026-12-28.

## Why

A dart in plain view is sometimes scored one number over: S11 for S14, S9 for
S12, S1 for S20. The tip is found in the right place. What is wrong is where the
scorer thinks the wire between the two numbers is.

`calibrate --auto` fits the rings (0.3 to 0.5 mm) and one turn for the whole
board. It then takes the 20 number wires to be evenly spaced and to meet at the
centre of the rings. On this board they do not.

Measured on sessions 74 to 82, against each session's own calibration:

- The wires meet 1.6 to 2.0 mm below the centre, in every session. The red bull
  is where the calibration puts it, within 0.7 mm.
- The same wires are off each time, by up to about 2 mm: 8/11, 11/14, 14/9 and
  9/12 near the bull, 1/18 and 20/1 further out.
- Letting the calibration bend to suit the wires does not help: the wires stay
  0.55 mm rms out and the rings get worse. The board is uneven, not the fit.

What it would have changed, for 3,034 darts since session 39. Wires measured on
sessions 74 to 82, never on the session being judged:

| Darts | Number | Change with the real wires |
|---|---|---|
| Corrected by the owner | 58 | 17 become right by themselves |
| Confirmed by the owner | 314 | 2 change; both lie on a wire |
| Never reviewed | 2,662 | 31 change; not known which are right |

In the four newest sessions (79 to 82) it is 2 of 9 corrections. The gain is
real and modest: a few darts in a hundred rounds.

## Goals

- Calibration also measures the 20 number wires, with nothing new to do.
- The score, the lights, the overlay and the label checks all use them, so the
  light always covers the bed that was scored.
- If the wires cannot be measured, everything works as today and says so.

## Not goals

- Old darts are not scored again. The record is not touched.
- Covered tips: the guess is as good or bad as before.
- Rings, camera drift after calibrating, and the models.
- The drawn boards (neon page, statistics) stay evenly spaced.

## Approaches

1. **Inside the mapping (chosen).** `BoardMapping` turns camera pixels into board
   millimetres. It also turns each point a little about the bull, so that the
   real wires land where evenly spaced ones would be. Everything after it keeps
   its simple 18 degree sums, and all users of the mapping follow at once. Cost:
   board millimetres become "place on an ideal board", up to about 2.4 mm from
   the true place. For drawing on an ideal board that is an advantage.
2. **Wires passed to the scoring code.** Millimetres stay true, but `get_sector`,
   `classify_dart`, the lights, the overlay and the label checks each need the
   wires as well. One forgotten place and the light and the score disagree.
3. **Bend the calibration to the wires.** No new idea to store, but it was tried
   above and does not fit.

A simpler description, one shift and one turn for all wires together, was also
tried: 0.65 mm rms left over, against 0.18 mm for a line per wire, and only 8 of
the 17 corrections.

## Design

### The wires

Wire `i` is the one between `SECTOR_ORDER[i]` and the next number clockwise.
Its offset is a straight line: `c + a * r` millimetres clockwise of the evenly
spaced wire, at `r` millimetres from the bull. Twenty pairs `(c, a)`.

### `board.py`

- `BoardMapping(..., wires=None)`; `wires` is a (20, 2) array or `None`.
- `to_board_many`: as now, then turn each point about the bull. At the point's
  radius the 20 real wire angles are known; between two wires the angle is moved
  in proportion. `to_image_many` does the reverse first. The radius never
  changes, so rings, bull, misses and the picture check are not affected.
- Inside the outer bull (15.9 mm) and beyond the double ring (170 mm) the turn is
  that of the nearest of these two radii. There are no numbers there.
- With `wires=None` both functions give exactly what they give today.
- `without_wires()` gives the same mapping with no wires.
- `load_board_mapping` reads the wires when the file has them. A file with
  damaged wires (wrong shape, not finite, crossing, unreadable) loads without them.

### `boardfit.py`

`measure_wires(image, mapping)` gives `(wires, report)`:

- For each wire, at ten radii between 30 and 155 mm in the single beds, find
  where the picture goes from black to cream within 9 mm (at most 6.5 degrees)
  of the expected place. A step under 35 grey levels does not count.
- Fit one line per wire. Points more than 1 mm from it (a smudge, a scratch) are
  dropped and the line is fitted again to the rest.
- Accept only if all 20 wires have at least 6 of the 10 points, no line leaves
  more than 0.5 mm rms, no offset exceeds 5 mm between 15.9 and 170 mm, and every
  bed keeps at least half its width everywhere. Otherwise `None` and the reason,
  naming the wire. All or nothing: half-measured wires would be hard to explain.

It measures against the mapping without wires, after the ring fit. The ring fit
itself never sees the wires.

### `calibrate.py`

`--auto` and `--board` / `--refine` measure the wires from the same picture of
the empty board and save `wire_offsets` and `wire_rms_mm`. A new calibration
never carries over old wires. A failure to measure never fails the calibration.
It prints one line:

    Number wires: measured, largest offset 1.9 mm (8/11)
    Number wires: not measured (14/9: only 4 of 10 points). Evenly spaced wires are used.

A dart or a hard shadow left on the board can cost a wire some points and bend it
by up to 2 mm. The wires are still saved, and a second line names them:

    Number wires: not all points found at 6/10, 10/15. Was the board empty? If not, calibrate again.

### Everything else

- `scorer.py` says at start-up whether the calibration has measured wires.
- `live._flat`, the matrix that shows the board head on, is fitted to
  `without_wires()`: it straightens a picture, and must not lean towards uneven
  wires.
- Lights, overlay cells, label checks and `eval_tip.py` go through the mapping
  already and need no change. A bed's sides stay straight lines.
- `board_x_mm` and `board_y_mm` of new darts are places on the ideal board, so
  the statistics page shows a dart in the bed it was scored in. No schema change.

## Known limits

- The place measured is where black meets cream, not the metal of the wire. A
  dart resting exactly on a wire can still go either way.
- On the neon page a dart close to a wire can stand up to about 2 mm into the
  next bed, as today; the lit bed is the scored one.
- A session's calibration made before this has no wires. Judging old pictures
  with `eval_tip.py` uses the calibration of their time, so gives today's score.
- Turning or changing the board needs a new calibration, as it already does.

## How it is checked

- Tests on a drawn board with wires moved by known amounts: measured within
  0.3 mm; every bed scored right on both sides of each wire; there and back
  through the mapping gives the same point; the lit cell and the scored bed agree
  along every wire.
- Without wires: identical results to 0.21.0. Damaged or missing wires load.
- Each reason for refusing has a test, and the calibration is still saved.
- On scratch copies of the real pictures, the finished code must give the table
  above again (17 of 58, 2 of 314), and I look at the measured wires drawn on the
  board.
- Then the owner calibrates, sees the line, and plays. Calibration is already the
  first thing done in a session.
