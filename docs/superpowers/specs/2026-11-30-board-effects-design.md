# Board effects — design

Date: 2026-11-30
Status: **proposal, awaiting the owner's go.** A small change; this is the
short form.

## What the owner asked for

"Can we do an overlay on the board, like how we draw where it hits, but it
lights up the section on the board where you hit, and then if you hit it
again it's brighter, and at the end of the three it like flashes the score
in some fancy text or something?"

This is for the board window (the live camera picture `uv run scorer`
shows), which is also what goes on stream.

## What gets built

1. **The section lights up.** When a dart is scored, the cell it landed in
   is filled with a translucent colour, drawn on the real board in the
   camera picture using the calibration, so it follows the board's tilt and
   the lens. "Cell" means the exact piece between the wires: the triple 20
   bed, the outer single 20, the inner single 20, the double, the outer
   bull or the bull. It pulses once as it appears.
2. **Hit it again, it gets brighter.** A second dart in the same cell makes
   it clearly brighter, a third brighter still. Lights stay until the darts
   are pulled.
3. **The round's score flashes.** When the third dart lands, the round
   total appears large over the board for about two and a half seconds,
   scaling in with an outline and glow, then fades. Bigger rounds get more:
   60+, 100+, 140+ step up in colour and size, and 180 gets its own
   treatment. A short round (darts pulled after one or two) shows its total
   the same way, smaller, when the darts come out.
4. **A miss** lights nothing and shows a small "miss" by the dart.

## How it stays right

The lights follow **the record**, not the scorer's first guess. The scorer
re-reads the current round from the record a few times a second (a tiny
query), so:

- correcting a dart with `n`, or on the page, moves the light to the right
  cell and changes the flashed total;
- deleting a phantom on the page turns its light off.

This is the first time the scorer reads the record. The read is guarded like
every other record call: if it fails, the effects stop and scoring carries
on.

## Approaches considered

- **Draw from the record, in the scorer's window (chosen).** One place
  decides what is lit; corrections just work; nothing new to run.
- **Draw from the scorer's own detections.** Slightly simpler, but a
  correction on the page would leave the wrong cell lit, on stream.
- **A separate transparent overlay page for OBS.** Prettier text for free
  (browser fonts), but it would have to be lined up with the camera picture
  by hand in OBS, and it is a second thing to run. Could come later for the
  stream; the board window is where the owner looks.

## Designer's calls

- **Colour** is by ring, warm for the valuable beds: triples and the bull
  hottest, doubles next, singles a calmer tone. Brightness, not colour,
  shows repeat hits.
- **Fancy text** is drawn with Pillow (already installed, as a dependency of
  the detector; it becomes an explicit dependency) using a bold system
  font, with an outline and a soft glow. OpenCV's built-in stick fonts are
  not up to it.
- **The existing markers stay**: the small tip circle per dart, and in
  `--debug` the boxes.
- **`--no-fx`** turns the effects off.
- New module `src/dartscorer/boardfx.py`: pure drawing from (frame,
  calibration, list of darts, time), so it is testable without a camera by
  checking which pixels changed. The scorer gains about ten lines.
- Version 0.4.0 → 0.5.0, own PR, built before games. Games later add to the
  same overlay: a line of game state and a dim outline of what to aim at.

## Not in this change

Sounds; streak or bull animations beyond the round total tiers; anything
game-aware; a separate OBS page.
