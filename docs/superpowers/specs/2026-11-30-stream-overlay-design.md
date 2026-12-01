# Stream overlay — design

Date: 2026-11-30
Status: **direction approved by the owner 2026-11-30** ("This is right on
point, you have a go to take it all the way through"). What the owner said
is marked as theirs; everything else is the designer's call and is listed
under "Designer's calls".

## What the owner asked for

"One of the primary, if not the primary way this is going to be used is as an
overlay for my OBS ... what could we change or add to make it look better,
crisper, smoother." They chose all five proposals:

1. Draw the overlay in an OBS browser source instead of into the camera frame.
2. A clean stream picture: no debug boxes, no HUD text.
3. Lights that look like light, not a flat sticker over the bed and the dart.
4. Motion with a beginning and an end.
5. A scoreboard that lives off the board.

Their scene today: the face cam fills the frame and the board is a window
capture of the scorer window, inset top-left, with the scorer's debug boxes
and Hershey-font HUD on stream.

## Why the current way cannot get there

Everything is painted by OpenCV into the cropped camera frame (632x557 at
the moment). OBS scales that up, so every light, edge and letter is scaled
with the video, and motion only ticks at camera-loop speed. The operator's
text (`WAITING | Darts: 1/3`, `y = right   n = wrong`) is in the same window
that goes on stream.

## Approaches

- **A. One page carries the picture and the overlay (chosen by the owner).**
  The scorer serves the clean cropped picture as MJPEG on its existing web
  server; a page shows it with vector lights on top. One OBS browser source
  replaces the window capture. Alignment is guaranteed because the picture
  and the overlay share one coordinate space.
- **B. A transparent page over the existing window capture.** Smallest
  change, but the two sources must be lined up by hand and the scorer window
  needs a clean mode. This is what the board-effects design rejected.
- **C. The scorer feeds a virtual camera, with a transparent page on top.**
  Native video in OBS, but it needs a second `v4l2loopback` device (a system
  change) and a new dependency.

**Spike result (owner ran it, 2026-11-30):** with A, the browser source was
"way smoother" than the window capture, the demo lights sat on the right
beds ("perfect alignment"), capture and stream both held 29.5 fps, JPEG
encode cost 1.0–1.1 ms a frame at 85 kB, and the page ran about 37 ms (one
frame) behind the window capture.

## Goals

- The stream shows a clean board picture with lights, per-dart scores and
  the round total drawn at the stream's own resolution and frame rate.
- A separate scoreboard the owner can place anywhere in the scene.
- What the stream shows always follows the record, so a correction made
  with `n` or on the History page fixes the stream.
- OBS never needs a manual refresh: the sources are empty and transparent
  while the scorer is off and come alive when it starts.

## Non-goals

- Sound.
- Anything game-aware (remaining score, checkouts). The games work adds its
  line to the scoreboard later.
- Changing the scorer window. It keeps its debug boxes, HUD and the OpenCV
  board effects exactly as they are, and becomes the operator's view.
- Changing the History or Stats pages.
- Access from another machine. Loopback only, as now.

## Anti-goals

- Anything in the overlay that can stall, slow or raise into the camera
  loop.
- Operator text or debug marks reaching the stream.
- Lights that disagree with the record.
- Requests to anything but the scorer itself (no web fonts, no CDN).

## What gets built

### 1. The live hub (`src/dartscorer/live.py`)

One thread-safe object, `LiveHub`, owned by the scorer and read by the web
server's threads. It holds three things:

- **the newest picture** as JPEG bytes with a sequence number;
- **the newest state** (below) as JSON bytes with a sequence number;
- **the geometry** (below), built once the picture size is known.

Scorer-side calls, all on the camera thread, none of which may raise (first
internal failure prints one `overlay: disabled (...)` line and the hub
becomes a no-op, like `BoardFX`):

- `frame(frame)` — the clean cropped frame, before anything is drawn on it.
  Records the size; builds the geometry on the first frame and again if the
  size changes. Encodes a JPEG **only while at least one stream viewer is
  connected**, so the overlay costs nothing when OBS is not showing it.
- `set_session(session_id)`
- `set_round(darts)` — the record's live darts for the round in progress,
  exactly what `SessionRecorder.current_round_darts()` returns. `None` (a
  failed read) is ignored. Publishes a new state only when it differs.
- `round_ended(flash=True)` — darts pulled (`flash=True`) or a reset
  (`flash=False`).
- `close()` — wakes every waiting reader so their threads end.

Reader-side calls for the web server: wait for a picture newer than a given
sequence number (with a timeout), wait for a state newer than a given
sequence number (with a timeout), read the geometry, and register as a
stream viewer for the life of a connection.

A slow viewer skips to the newest picture; pictures are never queued.

### 2. The state

A full snapshot every time, never a delta, so a page that connects late or
reconnects needs nothing else:

```json
{
  "build": "0.6.0+1796083304",
  "seq": 12,
  "session_id": 4,
  "round": {
    "darts": [
      {"id": 311, "segment": "T20", "label": "T20", "score": 60,
       "ring": "triple", "cells": ["triple:20"],
       "tip": [301.2, 140.8], "miss": false}
    ],
    "total": 60,
    "tier": "good"
  },
  "ended": null,
  "last_total": 100
}
```

- `build` is the package version plus the hub's creation time. A page that
  sees a different `build` from the one it first saw reloads itself, which
  picks up new page code and new geometry after a scorer restart.
- `cells` comes from `boardfx.cells_for(segment, board position)`, as
  `"<ring>:<number>"`, with `"bull"` and `"outer_bull"` for the two bull
  cells. The page lights cells by key and does no geometry.
- `label` is short: `T20`, `D16`, `20` for a single, `BULL` for the bull
  (50), `25` for the outer bull, `MISS`.
- `tip` is the stored tip in cropped-frame pixels, or `null`.
- `tier` is `boardfx.tier_for(total)`: `low`, `good` (60+), `ton` (100+),
  `high` (140+) or `max` (180).
- `ended` is `null` while darts are in, and `{"how": "pulled" | "reset",
  "total": N, "tier": "...", "darts": N}` from the moment the round is
  cleared until the next dart.
- `last_total` is the total of the most recent round that ended by being
  pulled with at least one dart; `null` before the first.

### 3. The geometry

`GET /api/overlay/geometry` returns the picture size and the outline of
every cell, already projected through the board calibration (including the
lens term) into cropped-frame pixels:

```json
{"width": 632, "height": 557,
 "centre": [317.4, 301.0], "px_per_mm": 1.42,
 "cells": {"triple:20": "M301.2 129.2 L... Z", "bull": "M... Z"}}
```

82 cells: four rings times twenty numbers, plus the two bull cells. Arcs are
stepped finely enough to look round at twice the picture size. Without a
calibration, `cells` is empty and no bed lights; the landing ring, the
points and the totals, which need no outlines, still show.

### 4. Web server routes (`webapp.py`)

`make_server` and `start_in_thread` take an optional `live=` hub. All routes
go through the existing Host check.

| Route | Gives |
| --- | --- |
| `GET /overlay` | the board page |
| `GET /overlay/score` | the scoreboard page |
| `GET /overlay/stream.mjpg` | the picture, `multipart/x-mixed-replace` |
| `GET /overlay/ping.gif` | a 1x1 transparent GIF, `no-store` |
| `GET /api/overlay/events` | the state, as server-sent events |
| `GET /api/overlay/geometry` | the geometry |

- Events: the current state at once, then each new one, as
  `event: state` / `data: <json>`; a comment line as a heartbeat every
  `config.OVERLAY_HEARTBEAT_SECONDS` so a dead connection is noticed.
- With no hub (`uv run dartboard`), the two pages and the ping are still
  served; the stream, events and geometry answer 503 and the pages sit
  empty.
- Geometry answers 503 until the first frame has arrived.
- The MJPEG writer sends the next part's boundary with each frame (the
  spike did this so the browser shows a frame without waiting for the one
  after) and sets `TCP_NODELAY`.
- A client that goes away ends its handler quietly: no traceback, no 500.

### 5. The scorer (`scorer.py`)

- Creates the hub unless `--no-web`, and hands it to the web server.
- Calls `live.frame(frame)` right after the crop, before detection.
- Reads the round from the record once per refresh and gives the same list
  to `BoardFX` and to the hub (today the read happens only when the effects
  are on; it must also happen when only the overlay is on).
- Calls `live.round_ended(...)` at the three places `fx.round_ended(...)` is
  called, `live.set_session(...)` after the recorder starts, and
  `live.close()` on the way out.
- Prints the two overlay URLs at start, and (once the picture size is known)
  the browser-source size to use: twice the picture size.

`--no-fx` still means only the OpenCV effects.

### 6. The board page (`/overlay`)

The picture, at its own aspect ratio, filling the page width, with an SVG
on top in picture coordinates.

- **A dart lands:** a ring of light spreads from the tip, the bed flashes
  and settles to a steady glow, and the dart's points pop beside the tip,
  drift up and fade.
- **Same bed again:** the glow steps up, twice, as now.
- **Third dart:** the round total counts up and holds, then fades, sized and
  coloured by the existing tiers (60, 100, 140, 180). A corrected dart that
  changes the total of a full round shows the new total.
- **Short round pulled:** its total shows the same way, smaller.
- **Darts pulled or reset:** every light fades out; a reset shows no total.
- **A correction:** the light moves to the right bed without the landing
  ring.
- **A miss:** no bed lights; a small "miss" by the tip.
- **A page that connects mid-round** shows the darts already in as steady
  lights, with no landing animation.

URL parameters: `total=off` (the scoreboard carries the total alone),
`points=off` (no per-dart pop), `video=off` (lights only, transparent, for
anyone who wants to keep a native capture underneath), and `still=<ms>` (see
"Looking at it").

### 7. The scoreboard page (`/overlay/score`)

Transparent page, one plate that fills the page width:

```
┌───────────────────────────────┬─────────────┐
│  T20       20        5        │             │
│  60        20        5        │     85      │
├───────────────────────────────┴─────────────┤
│  average 52.3            last round 100     │
└─────────────────────────────────────────────┘
```

- Three dart slots, empty until thrown; each shows the label and the points.
- The round total at the right counts up with each dart.
- The session's three-dart average comes from the existing
  `GET /api/stats?scope=session:<id>`, fetched after each change, so a
  correction changes it. `last round` is `last_total` from the state.
- When the darts are pulled the slots empty and the total returns to rest.

### 8. Never needing a refresh

- Each page keeps one events connection. When it drops, the page clears to
  empty and transparent (the picture is hidden too) and retries about once
  a second; on reconnect it re-requests the stream and the geometry.
- A browser source pointed straight at `http://127.0.0.1:8766/overlay`
  cannot recover if OBS starts before the scorer, because the page itself
  never loaded. So the repo ships two small local files, `obs/board.html`
  and `obs/scoreboard.html`, for OBS's "Local file" option. Each probes
  `/overlay/ping.gif` about once a second and, once it answers, loads the
  real page in a full-size transparent frame. The port is one constant at
  the top of each file.

### 9. Looking at it (`scripts/preview_overlay.py`)

Serves the real pages from a real hub with no camera and never the real
record (a throwaway database feeds the scoreboard's average): a saved frame
and its calibration file, both given as paths (or a drawn board when none is
given), as the picture, and a scripted set of rounds. `--loop` plays them on a timer for watching;
`--scene NAME` holds one state for stills.

`still=<ms>` on either page treats the first state as if everything in it
had just happened, then freezes every animation at that many milliseconds.
With headless Chromium this gives repeatable pictures of each moment of each
animation, which is how the look is reviewed. So every animation must be
seekable: CSS animations or Web Animations, including the count-up, with no
hand-rolled timer loops.

### 10. The board alone (added 2026-12-01)

The owner, after seeing it in OBS: "it's a circle in a square ... I'd like
to not have the corners that show the wall show up. Can we use the outer
wire to interpolate that circle and crop everything on the outside to
transparent?"

The picture is masked to the board's own edge, so the wall in the corners
is transparent and whatever is behind the source in OBS shows through.

- The edge is a circle of `config.OVERLAY_BOARD_EDGE_MM` (219.0, about 6 mm
  inside the 225.5 mm rim of a standard 451 mm board; at 225.5 the owner's
  frame was exact on the right but showed 4 to 7 mm of wall on the left and
  bottom-left),
  about the board centre, projected through the calibration like every
  other outline. The calibration is fitted on the rings out to the double
  wire (170 mm), so the cut is an extrapolation of it.
- The geometry carries it as `edge` (an SVG path in picture pixels, which
  may run past the picture where the board is cut off by the frame) and
  `feather` (the width of the soft edge in picture pixels, from
  `config.OVERLAY_EDGE_FEATHER_MM`, 2.0). Both are `null` without a
  calibration.
- The board page masks the picture to `edge` with a soft edge `feather`
  wide. Outside it the page is fully transparent. Where the frame cuts the
  board off, the picture simply ends at the frame, as now.
- `mask=off` on the page URL shows the whole rectangle again. With no
  calibration there is nothing to mask to and the whole picture shows.
- The lights, points and totals are not masked.

This is done in the page rather than in OBS because the page already knows
where the board is: an OBS image mask would have to be drawn and lined up
by hand and redone after every recalibration.

Designer's calls: the rim radius and the feather width (both in
`config.py`, since the extrapolation may be a few millimetres out and the
owner may want the cut tighter or looser), and leaving the lights unmasked.

## The look

Subject: a bristle board under a webcam, in a dim room, on a stream. The
overlay should look like it belongs to the board, not like software laid
over it.

**Principles**

1. *The board is the display.* Light comes out of the beds. Nothing opaque
   is drawn on the board; the sisal texture, the wires and the dart stay
   visible through every light.
2. *Numbers on the board are wire.* The round total is drawn as hollow,
   glowing outlines, like the bent-wire number ring, so the board shows
   through it. Only 180 fills in.
3. *The scoreboard is made of the board:* a black plate, sisal-coloured
   numerals, and the board's own red and green as the only accents.
4. *Each motion has one job:* the ring says where, the settle says what,
   the total says how much, the fade says the round is over.

**Colour** (starting values; tuned by eye on real frames and kept as CSS
custom properties at the top of each page)

| Name | Value | Use |
| --- | --- | --- |
| Sisal | `#ecd9a8` | numerals, wire-outline totals |
| Bed black | `#0a0a0a` at 86% | scoreboard plate |
| Ring red | `#e8364f` | accents, sampled from the board |
| Ring green | `#17a06a` | accents, sampled from the board |
| Cold light | `#59d8ff` | singles |
| Hot light | `#ffb21f` | doubles, triples, both bulls |

Two light colours, not five: cool for singles, hot for the beds that score.
Blue is the one hue the board does not have, so it reads on cream and on
black alike.

**Making a bed look lit.** One blend mode cannot do it: `screen` shows on
the black beds and washes out on the cream ones, `multiply` does the
reverse. Each lit bed is therefore two stacked layers of the same shape, a
tint (`multiply` or `color`) and a glow (`screen`), plus a thin bright rim
and a soft bloom past the wires. The exact recipe is the builder's to tune
on the real frames; the test is that a lit black bed and a lit cream bed
both read at a glance as lit, in the same colour, with the texture and any
dart in the bed still visible.

**Type.** Fira Sans Compressed and Fira Sans Condensed (both installed on
the owner's machine), heavy weights, tabular figures, with Roboto Condensed
and the generic sans as fallbacks. Words are lower case and plain
("average", "last round", "miss"). No web fonts.

**Timing** (starting values)

| Moment | Length |
| --- | --- |
| landing ring | 600 ms |
| bed flash before it settles | 180 ms |
| points pop | 1400 ms |
| total: count-up, then hold, then fade | 700 ms, to 2600 ms in all, last 500 ms fading |
| clear | 450 ms |

## Constraints

- Standard library web server; no new dependencies.
- Loopback only; Host header checked on every route.
- A record or web failure must never raise into the camera loop; neither
  may the hub.
- The saved frame and the published picture are both the clean cropped
  frame. Overlay drawing never touches either.
- The calibration is in cropped-frame pixels; nothing adds a crop offset.
- Geometry comes from `board.BoardMapping` via `to_image_many`; nothing
  reads the homography by hand.
- OBS 33's browser is Chromium 150 on this machine, so current CSS is
  available.
- Never run the scorer or the camera, and never touch `data/`, while
  building. Read-only copies of six saved frames and the calibration file
  are in the session scratch folder for tuning the look (the owner agreed
  on 2026-11-30); they are never committed.

## Testing

- `live.py`: unit tests for the state (labels, cells, totals, `ended`,
  `last_total`, change detection), the geometry, viewer counting, the
  no-raise guarantee and `close()`.
- `webapp.py`: the new routes over real sockets, including the first events
  message, a state change arriving, the heartbeat, the first MJPEG part, the
  503s without a hub, and the Host check.
- Pages: Python tests that the pages name the routes and the parameters,
  and `node --check` on each page's script when `node` is installed
  (skipped otherwise).
- `preview_overlay.py`: a test that it serves pages and a state from a
  temporary port without a camera or the real record.
- The look is checked by eye from `still=` screenshots on the real frames,
  and finally by the owner in OBS. It has no automated test.

## Version and order

0.5.0 → 0.6.0, own PR, built before games (which becomes 0.7.0).

## Designer's calls

Unreviewed by the owner; each is a proposal they can overturn.

- The scorer window keeps the OpenCV effects unchanged.
- State is a full snapshot over server-sent events; the page works out what
  to animate by comparing snapshots.
- The picture is JPEG-encoded only while someone is watching.
- The scoreboard's average is the session's, fetched from the stats API.
- The two-colour light scheme, the wire-outline totals, the sisal-on-black
  scoreboard and the typeface.
- The total appears on the board picture (hollow, so the board shows
  through) and counts up on the scoreboard; `total=off` removes the first.
- The local shell files in `obs/` as the recommended way to add the sources.
- `video=off`, which gives approach B for free.

## Not verified by the designer

- The `obs/` shell files inside OBS (a `file://` page framing a loopback
  page). If OBS refuses, the fallback is the plain URL plus OBS's "Refresh
  browser when scene becomes active".
- Anything live: the scorer has never been run by the designer.

## After the build (2026-11-30)

Built as 0.6.0 on branch `stream-overlay`; 397 tests.

Checked in headless Chromium against the preview server with a real board
picture (not in OBS): the page shows the picture about 0.15 s after it
opens; it clears when the server goes away and is back about 0.4 s after
the server restarts; a shell file opened with no server stays empty and
loads the page about 0.3 s after the server appears.

Known gaps, left for a follow-up:

- **"last round" and the average after a late correction.** `last_total`
  is taken from the hub's own snapshot when the darts are pulled, so a
  correction made on the History page after the pull does not change it
  until the next round is pulled, and the average is only re-fetched when
  the round's darts change. This falls short of "what the stream shows
  always follows the record" for those two figures. It needs the recorder
  to remember the previous round so the hub can re-read it.
- **Wake-ups.** The picture and the state share one condition variable, so
  the events threads wake on every frame while someone is watching, only to
  go back to sleep. Harmless but wasteful; two conditions over one lock
  would fix it.
- **Six connections.** Chromium allows six connections to one host; a board
  source holds two and a scoreboard one. Whether OBS browser sources share
  that allowance is not confirmed. The README says to add each page once
  and reuse it.

## Left to the builder

- Module layout inside `live.py`, lock structure, and how the pages share
  their connection code.
- The exact SVG and CSS recipe for the lights, the ring, the pop, the
  wire-outline total and the scoreboard, within "The look".
- Where on the picture the total sits (the lower third is the starting
  point), and its size per tier.
- Scene names and the script of the preview loop.
