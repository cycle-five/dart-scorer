# Dart record, web page and history editor — design

Date: 2026-11-29
Status: approved in conversation; this document is the written form
Branch: `dart-record` (stacked on `tip-keypoint`, PR #1)

This is part 1 of 3. Part 2 is statistics (game, session, all time). Part 3 is
games (X01, cricket, around the world; solo, two players in the room, and a
remote opponent whose rounds are typed in). Parts 2 and 3 get their own
designs. Part 1 must leave them a foundation, and must not build them.

## Intent and why

The live scorer is right most of the time and wrong in known ways: darts
within about a millimetre of a wire are a coin flip, about one dart in sixteen
is not detected at all, and now and then a dart is seen that is not there.
Today a wrong score can only be fixed for the most recent dart (`y`/`n` in the
board window), and nothing is remembered once the scorer exits.

The owner wants to throw, glance at a list of what was scored, and fix any
line, at any time, including after the session. Their words, about the
scorer's terminal output: "If I could just even after the fact go through and
edit the result ... like the 9 with the yolo of 62 and geo of 8 was actually a
12. That would be amazing."

Statistics and games (parts 2 and 3) will be computed from the same record, so
a correction made later must flow through to them without extra work.

## Goals

1. Every dart the scorer scores is saved durably, with enough context to
   judge it later: what the model called it, both confidence numbers, where
   the tip was, and the frame it was scored from.
2. A local web page lists the darts of a session, grouped by round, and lets
   the owner confirm, correct, delete, restore and add darts.
3. Editing works with the camera off, on any past session.
4. The record keeps the model's original call next to the owner's correction,
   always.
5. `y`/`n` in the board window keep working and write to the same record.

## Non-goals

- Statistics beyond a round total and simple session counts (part 2).
- Any game logic, players or turns (part 3). The existing `--game 301/501`
  countdown in `scorer.py` stays exactly as it is and is not connected to the
  page; `y`/`n` keep adjusting it as they do today.
- An OBS overlay. (The page may one day be used as a browser source; do not
  design for it now.)
- Editing a dart's tip position, or reordering darts by dragging.
- Using corrections as training data.
- Accounts, authentication, access from other machines.
- Importing `data/detections.csv` or `data/verified.jsonl` into the record.

## Anti-goals (these would make it a failure even if it "works")

- **Losing the model's original call.** An edit must never overwrite it.
- **The record or the page slowing or breaking scoring.** If the database
  cannot be written or the port is taken, the scorer prints one clear line and
  keeps scoring. No web request may block the camera loop.
- **Silent data loss.** A crash or Ctrl-C must not lose darts already scored.
- **Being reachable from the network.** The server binds to `127.0.0.1` only.

## Constraints

- Python 3.13, `uv` only. **No new dependencies**: standard library
  `sqlite3`, `http.server`, `json`, `threading`. (The label debugger,
  `scripts/label_analyzer.py`, already serves a page this way on port 8765.)
- The page is one HTML document with inline CSS and JavaScript. No CDN, no
  build step; it must work offline.
- All data lives under `data/` (gitignored).
- Package code goes in `src/dartscorer/`; tests are root-level `test_*.py`
  run with `uv run python -m pytest`.
- The scorer's main loop is a single thread doing camera read, inference and
  `cv2.imshow`. The web server runs in a daemon thread in the same process.
- Do not modify or build on anything in `old/`.

## Approaches considered

**A. Everything inside the scorer.** History in memory, page served by the
scorer. Least code. Rejected: history is editable only while the camera runs,
and a crash loses the session, which contradicts "after the fact".

**B. A SQLite file as the centre (chosen).** Every dart is a row. The scorer
writes; the page reads and edits; the scorer starts the page, and the page can
also run on its own. Each row keeps the model's call and the current value
side by side. Chosen by the owner: it makes after-the-fact editing literally
true, survives restarts, gives real accuracy numbers for free, and parts 2
and 3 can query it directly.

**C. Append-only log with edits as extra entries.** Complete audit trail.
Rejected: every view replays the whole log, and all-time statistics become
slow and fiddly, for an audit trail nobody asked for beyond "keep the
original call" (which B does with one column).

## Design

### Vocabulary

- **Session**: one run of the scorer, from start to exit.
- **Round**: the darts thrown between two removals from the board. Normally
  three. The scorer already detects removal (`scorer.py`, states `WAITING` /
  `WAITING_FOR_REMOVAL`, `detector.reset()`).
- **Dart**: one scored throw.
- **Segment**: the existing names from `classes_v2.py` — `S1`..`S20`,
  `D1`..`D20`, `T1`..`T20`, `S_BULL`, `D_BULL`, plus `MISS`. Typed shorthand
  (`t20`, `d16`, `s5`, `sb`, `db`, `m`) is parsed by the existing
  `classes_v2.segment_shorthand`; score and label come from
  `classes_v2.parse_class_name` (`MISS` scores 0, label "Miss → 0").

### The record (`src/dartscorer/record.py`)

SQLite file at `config.RECORD_DB_PATH = data/dartscorer.db`. WAL mode, so the
scorer thread, the server thread and a separately started page can all use it.
One connection per thread; never share a connection across threads.

Tables (names are the contract for parts 2 and 3; column types are the
builder's to pick):

- `sessions`: id, started_at, ended_at (null while running), `model` (path of
  the weights file scoring this session) and `model_kind` (`tip` or
  `segment`, from `detector.tip_model`), so later accuracy numbers can be
  split by model.
- `rounds`: id, session_id, number (1-based within the session), started_at.
- `darts`: id, round_id, position (1-based order within the round),
  created_at, tip_x, tip_y (crop pixels, float; null for added darts),
  `model_segment` (what the model scored it as; null for a dart the owner
  added), `segment` (the current truth), score (derived from `segment`),
  yolo_confidence, geo_confidence, `geo_agrees` (all null for added darts),
  `status`, reviewed_at, frame_path (relative to `data/`; null for added
  darts).
- `meta`: a single `version` integer, incremented in the same transaction as
  every write. The page polls it to know when to refresh.

`status` is one of:

| status | meaning | `segment` vs `model_segment` |
|---|---|---|
| `unreviewed` | scored by the model, nobody has looked | equal |
| `confirmed` | owner said it was right | equal |
| `corrected` | owner changed it | differ |
| `added` | owner added a dart the model missed | model_segment is null |
| `deleted` | owner removed a dart that was not there | unchanged, excluded from totals |

Rules:

- Delete is soft. A deleted dart stays in the table, is shown struck through,
  and can be restored to the status it had before (store what is needed to do
  that).
- Correcting a dart to the segment the model already gave is a confirm.
  Correcting a `corrected` dart back to `model_segment` makes it `confirmed`.
- Confirming or correcting an `added` dart keeps it `added` (there is no
  model call to agree with); only its segment changes.
- A round holds at most three darts that are not deleted, **as far as the
  owner's edits go**: adding to a full round, or restoring a deleted dart into
  a full round, is refused with a clear message. (Delete the phantom first,
  then add.) A dart scored by the scorer is never refused, even if page edits
  have already filled the round; a round can therefore exceed three, and the
  owner sorts it out on the page.
- A restored dart goes back to the position it had, and the round is
  renumbered.
- `position` is assigned by the record. It is not the tracker's
  `det["ordinal"]`; the two diverge as soon as a dart is added or deleted.
- Adding takes a segment and an optional position (default: last). Positions
  of the round's non-deleted darts are renumbered 1..n so order is always
  unambiguous. Order within a round will matter to part 3 (busts, checkouts).
- A round total is the sum of scores of its non-deleted darts.
- Rounds with no darts are not created: a round row is written when its first
  dart is scored.
- A dart is "flagged" when the model was unsure. The markers match what the
  scorer prints today (`scorer.py`, "Confidence indicator"): `[!geo]` when
  `geo_agrees` is false, else `[?]` when `geo_confidence <
  config.GEO_CONF_MODERATE` (0.4), else `[~]` when `geo_confidence <
  config.GEO_CONF_HIGH` (0.75). Flagged is derived from the stored columns,
  not stored itself. "Needs review" means flagged and `unreviewed`.
- Both kinds of model record to the same table. `model_segment` is
  `det["segment"]`, i.e. whatever the scorer scored the dart as. With the tip
  model `geo_agrees` is always true, so `[!geo]` only appears in sessions
  scored by the 62-class fallback.

`record.py` exposes plain functions or a small class (builder's choice) for:
start/end session, start round, add scored dart, confirm, correct, delete,
restore, add missed dart, list sessions, read one session with rounds and
darts, read version. It contains no HTTP and no OpenCV, so it is unit-testable
with a temporary database file.

### Frames

When a dart is scored, the clean cropped frame is saved as JPEG, quality about
92, under `config.RECORD_FRAMES_DIR = data/frames/<session id>/`, and its path
stored on the dart. "Clean" means the loop's `frame` after undistort and crop
and before `display = frame.copy()` is drawn on. It is the frame of the loop
iteration in which the tracker confirmed the dart. The stored tip is
`det["tip_f"]` (the tracker's averaged tip, falling back to `det["tip"]`),
which is in that same cropped-frame pixel space, so the page can draw the tip
on the saved frame directly. Roughly 60–80 KB per dart. No automatic clean-up
in this part. The page shows "no frame" when the file is missing.

Saving a frame is file IO on the camera thread; one JPEG write per dart is
acceptable. If it fails, the dart is still recorded with a null frame_path.

### Scorer changes (`src/dartscorer/scorer.py`)

- The scorer only ever **writes** to the record. Its own control flow (the
  tracker, the three-dart round, waiting for removal) never reads it back, so
  deleting a phantom on the page does not change what the scorer is doing.
- On start: close any session left open by a crash (set its `ended_at` to the
  time of its last dart, or its start if it has none). Then
  open the record, start a session, start the web server thread,
  print the page's address, and open it in the default browser
  (`webbrowser.open`). Flags: `--no-web` (record still written, no server),
  `--no-browser` (server, but do not open a tab), `--port` (default
  `config.WEB_PORT = 8766`).
- When the tracker confirms a dart (the existing `for det in new_darts` loop):
  write the dart, creating the round if this is its first dart.
- When darts are removed (both places that call `detector.reset()` after
  removal) and on `r`: the current round is over and is kept as it is; the
  next dart starts a new round.
- If the port is already in use (for example a standalone `dartboard` is
  running on the same database), print one line, do not start a second
  server, and still open the browser tab, since that page shows this session
  too.
- The scorer remembers the record id of the last dart it scored (when several
  are confirmed in one frame, the last of them). `y` / `n` act on that id
  through the same record functions the page uses. If the page has already
  dealt with that dart, the record's rules decide: confirming a corrected
  dart is refused, anything on a deleted dart is refused. A refusal prints one
  line in the terminal and changes nothing. The on-screen `y = right  n =
  wrong` hint keeps its current behaviour.
- A correction made on the page does not reach the `--game` countdown; a
  correction made with `n` still calls `game.replace` as today. That
  mismatch is accepted until part 3 replaces the countdown.
- `y` / `n`: confirm or correct the last dart **in the record**, replacing the
  current `log_verdict` writes to `data/verified.jsonl` and
  `data/verified/`. Remove `log_verdict`, `config.VERIFIED_LOG` and
  `config.VERIFIED_FRAMES_DIR`; leave any existing files on disk alone.
- On exit (including Ctrl-C): set the session's `ended_at`.
- `data/detections.csv` logging is left untouched.
- Every record call from the scorer is wrapped so that a failure prints one
  line and scoring continues.

### The page (`src/dartscorer/webapp.py`)

A `ThreadingHTTPServer` bound to `127.0.0.1`. Started by the scorer in a
daemon thread, or alone with `uv run dartboard` (new entry point in
`pyproject.toml`, `dartboard = "dartscorer.webapp:main"`), which serves the
same page for past sessions with no camera.

JSON API (paths are the builder's to finalise; this is the surface needed):

- list sessions (id, start, end, dart count, round count, needs-review count)
- one session: rounds, newest first, each with its darts in position order
  and its total
- current version (cheap; polled about once a second; the page refetches the
  session only when it changes)
- confirm a dart; correct a dart (body: shorthand or segment); delete;
  restore; add a dart to a round (body: segment, optional position)
- the saved frame for a dart, looked up by dart id (never by a path taken
  from the request)

Writes are `POST` with a JSON body. Invalid segments, unknown ids and full
rounds return a 4xx with a message the page shows next to the row.

What the owner sees, newest round at the top, in a monospace list that reads
like the scorer's terminal output:

```
Session  Sat 29 Nov, 22:51            54 darts · 18 rounds     [needs review: 6]

Round 18                                                            total 23
  1  Single 9      9    yolo 88%  geo 100%
  2  Single 9      9    yolo 62%  geo   8%   [?]
  3  Single 5      5    yolo 89%  geo 100%
Round 17                                                            total 24
  1  Single 2      2    yolo 89%  geo 100%
  2  Single 12    12    yolo 88%  geo   7%   [?]  ✓ confirmed
  3  Single 10    10    yolo 90%  geo 100%
                                                        [+ add a missed dart]
```

Behaviour:

- Clicking a dart opens it for editing in place: a text box for shorthand
  (Enter applies, Esc cancels), a "right" button (confirm), and a "not a
  dart" button (delete). It also shows the saved frame with the tip marked
  (drawn in the browser from tip_x/tip_y).
- A corrected dart shows both: `Single 12 (was Single 9)`. An added dart is
  marked as added; a deleted one is struck through with a restore control.
- Every round has an "add a missed dart" control (hidden when the round is
  full): type the segment, optionally choose the position.
- A "needs review" toggle filters to flagged, unreviewed darts; the count is
  in the header.
- A session picker lists past sessions, newest first; the running session
  (the newest one with no `ended_at`, if any, else the newest session) is
  selected by default and updates as darts land, without losing an edit in
  progress or the scroll position.
- Keyboard: the page should be usable without the mouse for the common case
  (move between darts, type a correction, confirm). Exact keys are the
  builder's call.

Visual design is the builder's call within: readable at a glance from a
couple of metres beside the board window, dark background, one page, no
framework.

## Testing

- `record.py`: unit tests on a temporary database for every status
  transition above, soft delete and restore, the three-dart limit, position
  renumbering, round totals, version increments, and two connections (writer
  and reader) seeing each other's writes.
- `webapp.py`: start the server on an ephemeral port in a thread and exercise
  each endpoint with `urllib`, including each 4xx case, and that the frame
  endpoint cannot be made to read outside `data/frames/`.
- Scorer integration: the dart-confirm, round-end and `y`/`n` paths factored
  so they can be tested without a camera or a model (a fake detector feeding
  detections is enough).
- The page itself: exercised by hand in a real browser against a seeded
  database before calling it done — edit, confirm, delete, restore, add,
  filter, live update while another process inserts darts.
- Existing suite stays green: `uv run python -m pytest test_board.py
  test_tipdata.py test_boardfit.py`.

## Housekeeping

- Version bump 0.2.0 → 0.3.0 (feature).
- Update `CLAUDE.md`: new modules, `uv run dartboard`, the record as the
  source of truth for scored darts, the removal of `data/verified.jsonl`.
- Own PR, opened against `tip-keypoint` if PR #1 has not merged yet,
  otherwise against `master`.

## Left to the builder

Exact SQL types and indexes; module internals; API paths and JSON shapes;
page layout, colours and key bindings; how the page keeps an in-progress edit
across a refresh; how restore remembers the prior status; test file names.

## Calls made by the designer (not decided by the owner)

- A session is one scorer run.
- Soft delete with restore.
- At most three live darts per round; add takes an optional position.
- Frames stored as JPEG, one per dart, never cleaned up automatically.
- `data/verified.jsonl` is dropped in favour of the record, with no import.
- Port 8766; the scorer opens the browser tab itself unless told not to.
- Newest round at the top.
- After the reviewer's read: scored darts are never refused by the three-dart
  limit; restore is refused into a full round; `geo_agrees` is stored and
  `[!geo]` shown; sessions record which model scored them; `y`/`n` go through
  the record's rules and a refusal is just a printed line; a stale open
  session is closed on the next scorer start; a taken port is not an error.
