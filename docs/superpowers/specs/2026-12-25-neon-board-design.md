# The neon board, and the light under the dart: design

Date: 2026-12-25. Version 0.21.0, after `--darts` (0.20.0). Approved by the owner on 2026-12-25.

## Why

The stream is where the owner's games are seen. Two wishes, in their words:

- "a entirely digital representation instead of actually using the image from the
  camera". Of three cyberpunk versions they chose the **neon wire** one; of the
  moving version they said "That's sick, hell yeah!"
- "could the highlighted section that the dart hit be displayed under the dart?
  Like keep a background snap from after the most recent dart pull". The mockup is
  "exactly what I was hoping for".

**Goal:** two board pages for OBS, a drawn one and the camera one, with the darts
where they really are.

**Not in this part:** sound, games on the board, a new scoreboard, themes to choose
from, the scorer's own window.

**It has failed if** a dart on the page lies in another bed than the one scored, if
the page stutters in OBS, or if the scorer gets slower.

## What the owner sees

### The neon board, `/overlay/neon`

- Dark purple glass; the wires are the light. Numbers in thin neon strokes.
- **A dart lands:** it flies in along its own direction, a ring bursts from the tip,
  two sparks run out along the wires beside the bed, the bed flickers on and its
  number lights up. Singles blue, doubles, trebles and bulls pink.
- **After the third dart** the board dims and the round total lights up in the middle.
  A 180 also sends a spark along every wire.
- **Darts pulled:** they fly out, the board powers down and up again.
- A miss shows the dart where it is, if that is on the board's face, and lights nothing.
- A dart whose place is a guess (`hidden`) is drawn a little fainter. A dart added by
  hand has no place: its bed lights up without a dart.
- Darts have the two strongest colours of the real flights. Dark or colourless
  flights glow white.
- `total=off` as on the camera page. Transparent outside the board.

### The camera board, `/overlay`

- The board is a still picture of the empty board, taken after the last pull. The
  light lies on it, and the real dart, cut out of the camera's picture with its
  shadow, lies on top.
- Hands are not seen any more, and nothing moves between darts.
- Until there is a picture of the empty board (the scorer was started with darts up),
  it looks as it does today. `under=off` always gives today's page.
- The live page frames `/overlay` and so changes with it.

OBS: `obs/neon.html` beside `obs/board.html`, so each look can be its own scene.

## Approaches

1. **The scorer sends where each dart is and two pictures; the pages draw**
   (recommended). The neon page is only drawing, sharp at any size. The camera page
   lays three still layers over each other. Little to send, and the animations stay
   CSS as now.
2. The scorer paints finished pictures and streams them. One simple page, but
   nothing is sharp or smooth, and painting costs time in the camera loop.
3. The page cuts out the darts itself from the live stream. The dart would stay
   live, hands too, but a browser source would compare pictures all the time.

## How it works

1. **The empty board.** The scorer keeps the picture when no model reports anything
   and the picture has not changed for a second (the rule `RoundPicture` has), at
   the start and after each round. A new one replaces it. A hand in front of the
   board moves, so it does not hold still for a second; a wrong one lasts until the
   next pull.
2. **The cut.** When the round's darts change, on a worker thread: where the picture
   differs from the empty board: the whole changed patch that a dart's tip (or its
   line from tip to tail) lies in, as far as 150 px from the tip, softened at the
   edge. So no flight is cut off when the direction is only guessed. One PNG with
   transparency for all darts of the round.
3. **Direction and length** of a dart: its tail when `--darts` is on; else the far end
   of its changed patch, looked for only near the usual lean (down to the right);
   else that lean.
4. **Colours:** the two strongest hues inside the cut round the flight.
5. **The state** (`/api/overlay/events`) gains, per dart, `tail`, `colours` and
   `hidden`, and `pictures`: a stamp for the empty board and one for the cut.
   `/overlay/empty.jpg` and `/overlay/darts.png` serve them. Everything stays a full
   snapshot; the pages compare and decide what to animate, with the present
   `diffState`.
6. **On the page** both use the present head-on matrix, so a tip is where the
   geometry says. The neon board is drawn from the board's measures, the dart from its
   tip and tail through the matrix, a little shorter than it looks to the camera.
   The bed that lights is always the scored one: after a correction the dart stays
   and the light moves.
7. The camera page waits for the new cut before it lights the bed, at most 300 ms;
   then the light comes without it and the dart follows.

`LiveHub` never raises into the camera loop, and neither does the new part: at its
first failure it prints one line and both pages go on, the camera page as today, the
neon page with the usual lean and white flights.

## Rules for the look

- **No large flashing.** The whole board never flashes more than three times in a
  second: viewers can be sensitive to it. Flicker is for one bed or one number.
  The prototype's power down and up is slowed to fit.
- `prefers-reduced-motion`: darts appear, beds light, nothing flickers.
- Every animation is a seekable CSS animation, for the `still=` pictures.
- The glow of the resting board is one picture made once by the page, not blurred
  again for every frame. In OBS the page must hold 60 frames a second.
- No fonts, pictures or scripts from outside. The numbers are own strokes.

## Where it goes

- `dartcut.py` (new): empty board, cut, direction, colours. Pure functions and one
  worker, tested with made-up pictures.
- `live.py`: the new state fields and the two pictures.
- `neonpage.py` (new): the neon page. `overlaypage.py`: the three layers.
- `webapp.py`: `/overlay/neon` and the two pictures. `scorer.py`: hands the tracker's
  tails to the hub.
- `scripts/preview_overlay.py`: both pages without a camera, for looking at and for OBS.

## Before it is done

- Stills of every moment looked at, on several rounds of saved pictures: three darts
  in one bed, darts in line, a miss, a dart in the number ring, dark flights, a
  corrected dart, a removed one.
- The camera loop's time per picture with both pages open, before and after.
- The owner tries both in OBS.

## Left to the builder

Sizes, timings and colour values start from the prototype and may be tuned by eye.
