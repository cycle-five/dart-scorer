# The neon board, and the light under the dart: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `/overlay/neon` draws the board and the darts in neon; `/overlay` shows a still of the empty board with the light on it and the real darts, cut out, on top.

**Architecture:** A pure module compares the camera picture with a kept picture of the empty board and gives, per dart, its direction and colours, and one transparent picture of all darts. `LiveHub` runs it on a worker thread and publishes the result with the state. Two pages draw it, sharing the present connection and `diffState`.

**Tech Stack:** Python, OpenCV, stdlib HTTP server, plain JavaScript, SVG and CSS, pytest, node for script tests.

**Spec:** `docs/superpowers/specs/2026-12-25-neon-board-design.md`

## Global constraints

- Nothing raises into the camera loop, and nothing slow runs in it: comparing and cutting happen on the worker. The first failure prints one line `overlay: darts disabled (...)`; the state, the lights and the pages go on without the new fields.
- The state stays a full snapshot. Existing fields keep name and meaning: the scoreboard, the live page and the OBS files must work unchanged.
- Constants in `config.py`: `CUT_LEVEL = 20`, `CUT_NEAR_SHAFT_PX = 17`, `CUT_NEAR_FLIGHT_PX = 34`, `CUT_FLIGHT_AT = 0.84`, `CUT_USUAL_LEAN_MM = (95.0, 70.0)` (from tip to tail, x right, y down), `EMPTY_BOARD_STILL_SECONDS = 1.0`, `OVERLAY_CUT_WAIT_MS = 300`.
- Pages: no request to anywhere but the scorer; no web fonts; every animation a seekable CSS animation (`still=<ms>`); no `setInterval`, no timer loops. The whole board never flashes more than three times in any second. `prefers-reduced-motion: reduce` shows no flicker, no flight, no sparks.
- Animated elements change only `opacity`, `transform` and stroke dash; blur is not animated.
- Version 0.21.0. The repo is public: no real path, host, name or camera picture in committed files.
- Never run the scorer, never touch the real `data/`. Look at pages with `scripts/preview_overlay.py` or headless chromium.
- Test command, from the worktree root: `PYTHONPATH=$PWD/src TZ=UTC QT_QPA_PLATFORM=offscreen PYTHONDONTWRITEBYTECODE=1 <venv>/bin/python -m pytest <files> -q -p no:cacheprovider`
- Commits use an explicit pathspec and end with the one trailer line `Co-Authored-By: Claude & Lothrop (cycle.five@proton.me)`.
- Plain English, short, no em dashes.

## Review focus

1. The scorer is started with darts in the board: no empty picture yet. Both pages must look right until there is one.
2. A dart is corrected, removed or added in History while the worker is still cutting: an old result must never be shown for a newer round.
3. Two darts in one bed or in line: both are drawn, neither takes the other's direction or colours.
4. The light in the room or the camera's exposure changes between the empty picture and the dart: no confetti all over the board.
5. The page reconnects or the scorer restarts in the middle of a round: darts stand there at once, without flying in again.

---

### Task 1: What changed on the board

**Files:** Create `src/dartscorer/dartcut.py`, `test_dartcut.py`. Modify `src/dartscorer/config.py`, `src/dartscorer/roundpicture.py` (only: `_small` and `_differs` become `small` and `differs`), its test if it names them.

**Interfaces (produces):**

```python
class Seen(NamedTuple):            # a dart of the round, in picture pixels
    id: int
    tip: tuple[float, float]
    tail: tuple[float, float] | None   # from the whole-dart model
    hidden: bool

class Look(NamedTuple):
    tail: tuple[float, float]
    colours: tuple[str, str]       # "#rrggbb", the flight's two strongest

class EmptyBoard:
    def __init__(self, clock=time.monotonic): ...
    picture: np.ndarray | None     # its own copy
    def frame(self, frame, clear: bool) -> bool   # True when `picture` has just been replaced

def cut(frame, empty, darts: list[Seen], lean: Callable[[tuple], tuple]) -> tuple[np.ndarray, dict[int, Look]]
```

- `EmptyBoard.frame`: `clear` says that no model reports anything and no dart is scored. Kept after `EMPTY_BOARD_STILL_SECONDS` in which `clear` held and the picture did not differ (`roundpicture.differs`, measured from where the stillness began). It is replaced only once per clear spell; a spell ends when `clear` is False. A new picture size starts over and drops the old picture.
- `cut`: the changed places are where the blurred pictures differ by more than `CUT_LEVEL` in any channel, after the difference of the overall brightness and colour has been taken out (the median difference over the picture, per channel). Kept only near a dart: within `CUT_NEAR_SHAFT_PX` of the line from tip to tail and within `CUT_NEAR_FLIGHT_PX` of the point `CUT_FLIGHT_AT` of the way. Small holes closed, edge softened. Returns the frame with that as alpha (BGRA, zero outside), and a `Look` per dart.
- Tail: the given one; else the far end of the changed patch that touches the tip (within 8 px), measured from the tip, if between 40 and 200 px and not beyond another dart's tip; else `lean(tip)`.
- Colours: the two strongest hues, by saturation times brightness, among changed pixels within half of `CUT_NEAR_FLIGHT_PX` of the flight point, at least 36 degrees of hue apart, given as bright neon colours (lightness about 0.62, full saturation). With one strong hue the second is `#eef4ff`; with none `("#eef4ff", "#8fa3c8")`. A pixel nearer to another dart's flight point counts for that dart only.

- [ ] **Step 1: Failing tests** on drawn pictures (a board of two greys, darts as thick lines with coloured blobs): the empty board kept after a second and not before; not while something moves; not twice in one spell; a new one after darts; another size. The cut: alpha on the dart and none far from it; a brightness shift of 15 over the whole picture gives nothing outside the darts; tail given, found, usual lean (each), a found tail that would run past another dart's tip is not used; two colours, one, none; two darts in line keep their own colours; no darts give an all-clear picture; pictures of different size raise ValueError.
- [ ] **Step 2: Run, see them fail. Step 3: Implement. Step 4: Run, with `test_roundpicture.py` and `test_scorer.py`. Commit** `Overlay: cut the darts out of the picture`.

### Task 2: The hub and the scorer hand it on

**Files:** Modify `src/dartscorer/live.py`, `src/dartscorer/webapp.py`, `src/dartscorer/scorer.py`, `test_live.py`, `test_webapp.py`. Create `test_live_darts.py`.

**Interfaces:**

- `LiveHub.board(frame, clear: bool)`: once per camera picture after the models have looked. Cheap: hands the picture to the worker only when the worker is idle.
- `LiveHub.set_round(darts, seen=None)`: `seen` is `{dart id: {"tail": (x, y) | None, "hidden": bool}}`.
- State, per dart: `tail` `[x, y]` or null, `colours` `[a, b]` or null, `hidden` bool. Top level: `pictures`: `{"empty": n | null, "darts": n | null, "of": [dart ids in the cut]}`; `n` grows with each new picture.
- `LiveHub.empty_jpeg()`, `LiveHub.darts_png()`: bytes or None. Routes `/overlay/empty.jpg`, `/overlay/darts.png` (no-store; 404 without a picture, 503 without a hub), loopback and Host check as all others.
- The state with a new dart is published at once, as today (`tail` when known, `colours` null). The worker's result is published as a second state for the same darts. A result for darts that are no longer the round's is thrown away. When the round's darts change in any way, a new cut is made from the newest picture; a round without darts has `darts` null.
- `scorer.py`: calls `live.board(frame, not detections and detector.round_dart_count == 0)` and passes `seen` from the tracker's confirmed darts that have a `dart_id`. `frame` is the clean cropped picture. Weak detections count as detections.
- `lean` for `cut` comes from the mapping: `CUT_USUAL_LEAN_MM` from the tip on the board, back in picture pixels.
- `close()` ends the worker.

- [ ] **Step 1: Failing tests**, with a hub whose worker can be waited for: the two states in order; Review focus 1, 2 and 5; a removed dart leaves the cut; a dart with no tip (typed) is in the state with null fields and not in `of`; a failing `cut` prints one line, once, and the state goes on; `board` and `set_round` never raise and return fast while the worker is stuck; the routes; through `run_loop`: `seen` carries the tail and `hidden` of a covered dart, and without `--darts` a dart gets a tail from the picture.
- [ ] **Step 2: Run, see them fail. Step 3: Implement. Step 4: All `test_*.py`. Commit** `Overlay: the hub publishes where the darts lie`.

### Task 3: The neon board

**Files:** Create `src/dartscorer/neonpage.py`, `test_neonpage.py`, `obs/neon.html`. Modify `src/dartscorer/webapp.py` (route `/overlay/neon`), `scripts/preview_overlay.py`, `test_preview_overlay.py`.

**The look** is the prototype the owner approved ("That's sick, hell yeah!"): `prototype.html` in the plan's work folder, a picture and a script to read, not code to keep. Same colours, numerals, dart shape, sparks, ring, total. What the spec changes: the power down and up obeys the flash rule; a `hidden` dart at 0.6 opacity; a 180 sends one spark along all twenty wires; `total=off`; reduced motion.

- `neonpage.py` holds `NEON_PAGE`; the script starts with `overlaypage.COMMON_JS` (connection, `diffState`, `still`). Board measures and `SECTOR_ORDER` come from `config`, put in by the module. The page draws in a square of 640 units, the bull in the middle; a picture point goes through `geometry.flat.matrix`, times `640 / flat.size`. Without `flat` there are lights and no darts.
- The dart is drawn from its tip towards its tail, its length 0.95 of the distance, at most 142 units, at least 60. Until `colours` are there, wait at most `OVERLAY_CUT_WAIT_MS` after a dart appears if `pictures.empty` is not null; then draw it white.
- Actions from `diffState`: `land` flies in; `steady` stands; `move` (a correction) moves the light only; `gone` flies out; `clear` with `pulled`: all fly out, power down and up; `reset`: a plain fade; `total`.
- The resting board, with its glow, is drawn once into one image and again only when the size changes.
- `obs/neon.html` is `obs/board.html` with `PAGE = "/overlay/neon"`.
- Preview: prints the third address; `draw_board` scenes get drawn darts in the picture, so that the real cut runs; new scenes `inline` (three darts in line), `dark` (black flights), `typed` (one dart without a place); `--shots` also takes the neon page at `still` 60, 180, 600, 2000 for `one`, and 350, 900, 2400 for `three`, `max`, `short`, `miss`, `inline`, `dark`.

- [ ] **Step 1: Failing tests:** in node: a picture point to its place on the board (the bull, 20 at the top, against the hub's real geometry); bed paths against `boardfx.cell_polygon_mm`; the numerals of 0 to 9; each action's effect on a stand-in document; the wait for colours, and its end; reduced motion. In Python: names no other host, no fonts, no `setInterval`; the script parses; the keyframes of the whole board hold at most three rises in any second (computed from the CSS); the route; the OBS file; the preview's scenes and shots.
- [ ] **Step 2: Run, see them fail. Step 3: Implement. Step 4: Take the shots, look at every one, and fix what looks wrong; put the final ones in the work folder. Step 5: Tests. Commit** `Overlay: the neon board`.

### Task 4: The light under the dart

**Files:** Modify `src/dartscorer/overlaypage.py`, `test_overlaypage.py`, `scripts/preview_overlay.py` and its test where needed.

- In `#plane`, bottom to top: `#pic` (the live stream), `#empty`, the three light layers, `#cut`. `#empty` and `#cut` carry the same mask as `#pic`.
- With `pictures.empty` set and neither `under=off` nor `video=off`: `#empty` and `#cut` show, `#pic` is off and its stream is closed. Otherwise exactly today's page.
- A dart that lands waits until the cut that holds it (`pictures.of`) has been loaded and decoded, at most `OVERLAY_CUT_WAIT_MS`, then dart and light come together. A cut that comes later just appears. A cut without a dart that is gone replaces the old one at once.
- `clear`: the cut fades with the lights. A new empty picture is loaded and decoded before it takes the old one's place.
- A picture that fails to load leaves what is there and is asked for again with the next state.

- [ ] **Step 1: Failing tests** in node with a stand-in document: today's page with `under=off`, `video=off` and without an empty picture; the switch when the first empty picture comes; the layers' order; the wait and its end; a late cut; clear; reconnect in the middle of a round; a failed load. In Python: the parameters, no timer loops.
- [ ] **Step 2: Run, see them fail. Step 3: Implement. Step 4: Shots of the camera page at 60, 350, 900, 2400 for `one`, `three`, `inline`, `spread`, looked at. Step 5: All `test_*.py`. Commit** `Overlay: the light lies under the dart`.

### Task 5: Documents

**Files:** `CLAUDE.md`, `README.md`, `pyproject.toml`, `uv.lock`.

- `CLAUDE.md`: a section "The neon board and the light under the dart (0.21.0)": what each page shows, the state's new fields, the worker and its rules, the empty board, the flash rule, how to look at it. Correct every older sentence in "The stream overlay" and "The live page" that is no longer true. Layout and test command. `README.md`: the third address, the parameters, the OBS file, that hands no longer show and `under=off`.
- [ ] Version 0.21.0; all `test_*.py`. Commit `Document the neon board`.

### After the tasks (the controller, not an implementer)

- Real saved pictures through the real hub and both pages: three darts in one bed, in line, a miss, the number ring, dark flights, a corrected and a removed dart. Looked at.
- The camera loop's time per picture with both pages open, before and after.
- Whole-branch review, one fix wave, pull request.
