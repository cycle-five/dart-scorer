# Board Effects Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** In the scorer's board window, light up the cell each dart landed in (brighter on repeat hits) and flash the round total in large styled text after the third dart, always drawn from the record so corrections move the lights.

**Architecture:** `boardfx.py` is a pure drawing module: given a frame, the board calibration, the current round's darts and a clock, it draws onto the frame. It knows nothing of the camera, the model or SQLite. The scorer asks the recorder for the current round's darts a few times a second and hands them to it.

**Tech Stack:** Python 3.13, OpenCV (`fillPoly`, blending), NumPy, Pillow for text (made an explicit dependency; it is already installed transitively), pytest.

**Spec:** `docs/superpowers/specs/2026-11-30-board-effects-design.md` — read it first.

## Global Constraints

- `uv` only. The only dependency change allowed is adding `pillow` to `pyproject.toml` (already in `uv.lock`). Do not touch `old/`.
- Never read or write anything under `data/` in tests or while working, and never run `uv run scorer` (it opens the owner's camera). Tests use synthetic frames and `tmp_path`.
- Package code in `src/dartscorer/`; tests are root-level `test_*.py`, run with `QT_QPA_PLATFORM=offscreen uv run python -m pytest <files> -q`.
- **Nothing in `boardfx.py` or the new recorder read may raise into the scorer's camera loop.** `BoardFX`'s public methods catch everything; on the first internal failure it prints one line (`board effects: disabled (<error>)`) and becomes a no-op.
- Board coordinates: millimetres, centre origin, x right, y **down**, 20 at the top. Canonical coordinates (what `BoardMapping.to_image_many` takes) are board mm plus `config.CANONICAL_CENTER`. The calibration is in cropped-frame pixels; never add a crop offset.
- Use `board.as_mapping(...)` / `BoardMapping.to_image_many`; never invert a homography by hand.
- Per-frame cost must stay small: text is rendered once and cached, never per frame.
- Full suite stays green (255 tests before this plan): `test_board.py test_tipdata.py test_boardfit.py test_record.py test_webapp.py test_recorder.py test_seed_record.py test_stats.py test_backfill.py`, plus the new `test_boardfx.py`.
- Every commit message ends with exactly this trailer and no other `Co-Authored-By` line:
  `Co-Authored-By: Claude & Lothrop (cycle.five@proton.me)`

## Review Focus

1. **No calibration, or a calibration that throws** (mapping is None; `to_image_many` raises; it returns NaN): the frame comes back untouched, scoring continues, one line is printed once. → Task 1 tests.
2. **A board partly outside the frame** (polygon points with negative or beyond-edge pixel coordinates; text that would overflow the frame): drawing is clipped, no exception, no wrap-around. → Task 1 and Task 2 tests.
3. **Darts without a board position** (added by hand, or recorded before 0.4.0) and **corrected darts** whose stored position is in a different cell from their segment: the segment decides the wedge; the position only picks inner or outer single. → Task 1 tests.
4. **A round that changes under the overlay** (a dart deleted on the page, a total corrected after the flash has started, a fourth dart): lights and the flashed number follow the record without stale leftovers. → Task 1 and Task 2 tests.
5. **No usable font on the machine**: the flash still renders with Pillow's built-in font. → Task 2 test.

---

### Task 1: Cells and lights

**Files:**
- Create: `src/dartscorer/boardfx.py`
- Modify: `src/dartscorer/config.py` (new "Board effects" section after the scorer display section)
- Test: `test_boardfx.py`

**Interfaces — Produces:**

```python
# config.py
FX_RING_COLORS = {            # BGR
    "triple": (40, 90, 255), "bull": (40, 60, 255), "outer_bull": (40, 170, 255),
    "double": (200, 80, 255), "inner_single": (220, 200, 60), "outer_single": (220, 200, 60),
}
FX_HIT_ALPHAS = (0.30, 0.55, 0.80)   # 1, 2, 3+ darts in one cell
FX_PULSE_SECONDS = 0.45
FX_PULSE_EXTRA_ALPHA = 0.30
FX_REFRESH_SECONDS = 0.3             # how often the scorer re-reads the round

# boardfx.py
RING_BOUNDS_MM: dict[str, tuple[float, float]]
    # "bull": (0, 6.35), "outer_bull": (6.35, 15.9), "inner_single": (15.9, 99),
    # "triple": (99, 107), "outer_single": (107, 162), "double": (162, 170) — from config's radius constants

def cells_for(segment: str, board_xy) -> list[tuple[str, int | None]]
    # "T20" -> [("triple", 20)]; "D16" -> [("double", 16)]; "S_BULL" -> [("outer_bull", None)]; "D_BULL" -> [("bull", None)]
    # "S5" with board_xy whose radius < 103 mm -> [("inner_single", 5)]; radius >= 103 -> [("outer_single", 5)]
    # "S5" with board_xy None -> [("inner_single", 5), ("outer_single", 5)];  "MISS" or anything unknown -> []
def cell_polygon_mm(ring: str, number: int | None, step_deg: float = 3.0) -> np.ndarray     # (N, 2) float, board mm
def cell_polygon_px(mapping, ring: str, number: int | None) -> np.ndarray                   # (N, 2) int32 image pixels

class BoardFX:
    def __init__(self, mapping, clock=time.monotonic, out=print)
    enabled: bool                        # False when mapping is None or after an internal failure
    def set_round(self, darts: list[dict] | None) -> None
        # the current round's LIVE darts from the record, in position order; each has at least
        # id, segment, score, board_x_mm, board_y_mm, tip_x, tip_y. None means "could not read": keep what is shown.
    def draw(self, frame: np.ndarray) -> np.ndarray      # draws in place and returns the frame
```

Rules:

- A sector's wedge is centred on its number: sector `k` of `config.SECTOR_ORDER` spans angles `18k − 9` to `18k + 9` degrees, clockwise from the top. A point at angle `a`, radius `r` is `(r·sin a, −r·cos a)` in board mm. Bull cells are full discs/rings.
- The inner/outer single split is by the stored position's radius against 103 mm (the middle of the triple ring), so a corrected dart whose position sits in another wedge still lights the right single of **its segment's** wedge.
- Lighting: for each cell, alpha is `FX_HIT_ALPHAS[min(n, 3) − 1]` where `n` is how many of the round's darts map to that cell, plus a pulse of `FX_PULSE_EXTRA_ALPHA` that decays linearly to 0 over `FX_PULSE_SECONDS` from the moment a dart id is first seen by `set_round`. Total alpha is capped at 0.92. Colour is `FX_RING_COLORS[ring]`. Blend only inside the polygon (`fillPoly` on a mask or overlay, then blend that region), then draw the polygon's outline 1 px in the same colour at full strength.
- A dart with segment `MISS` lights nothing; draw the text `miss` (OpenCV font, scale 0.5) just right of `(tip_x, tip_y)` when the tip is known.
- `set_round([])` clears the lights. A dart that disappears from the list (deleted) loses its light; a dart whose segment changed lights its new cell and is **not** re-pulsed (the pulse is per dart id).
- Polygons are cached per `(ring, number)` for the life of the object.
- A polygon with any non-finite pixel coordinate is skipped. OpenCV clips polygons that run off the frame; do not pre-clip.

- [ ] **Step 1: Write failing tests in `test_boardfx.py`.** Fixtures: `mapping = np.eye(3)` (so image pixels equal canonical millimetres: board centre at pixel (170, 170)), `frame()` returns a fresh `np.zeros((340, 340, 3), np.uint8)`, a `FakeClock` with `.t` and `__call__`, `dart(id, seg, xy=None, tip=None, score=None)`. Helper `px(board_x, board_y)` → pixel `(170 + x, 170 + y)`; helper `lit(img, board_x, board_y)` → `img[py, px].sum() > 0`.

```python
def test_cells_for_each_ring()                 # the six cases in the Interfaces comment, incl. S5 inner (radius 60) and outer (radius 135)
def test_cells_for_single_without_position_lights_both()
def test_cells_for_miss_and_garbage_are_empty()          # "MISS", "unknown", "", "T21", None
def test_cells_for_corrected_dart_uses_segment_wedge()   # segment "S20", position in the S5 wedge at radius 135 -> [("outer_single", 20)]
def test_polygon_contains_its_bed_and_not_neighbours()   # T20 polygon: pointPolygonTest inside at (0, -103); outside at (0, -130), (0, -95), and at the T1 bed centre
def test_bull_polygons()                                 # bull contains (0, 0) not (0, 10); outer_bull contains (0, 10) not (0, 0) (ring: use the lit-pixel check via draw instead of pointPolygonTest if the polygon is a ring)
def test_one_dart_lights_only_its_cell()                 # T20: lit at (0,-103); not lit at (0,-130), at T1's bed, at (0, 103)
def test_second_dart_in_same_cell_is_brighter()          # compare pixel sum at (0,-103) with 1 vs 2 T20 darts, both read after the pulse has ended
def test_third_dart_is_brighter_still_and_fourth_is_no_brighter()
def test_pulse_fades()                                   # brighter at t+0.05 than at t+1.0; equal at t+1.0 and t+5.0
def test_deleted_dart_loses_its_light_and_corrected_dart_moves()   # set_round without it -> unlit; same id with new segment -> old cell unlit, new lit, and not brighter than a settled light
def test_set_round_none_keeps_lights()
def test_miss_lights_nothing_and_labels_the_tip()        # frame changes only near the tip
def test_board_partly_off_frame_does_not_raise()         # mapping translating the board so half is off-frame; draw returns; frame shape unchanged
def test_no_mapping_is_a_noop()                          # BoardFX(None): enabled False, draw leaves the frame all zero
def test_mapping_that_raises_disables_once()             # object whose to_image_many raises: draw returns the untouched frame, out got exactly one line starting "board effects: disabled", second draw prints nothing
def test_nan_from_mapping_is_skipped()                   # mapping returning NaN pixels: no exception, nothing drawn
def test_draw_returns_same_array_object()
```

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_boardfx.py -q` — fails on import.
- [ ] **Step 3: Implement** the config block and `boardfx.py` as specified.
- [ ] **Step 4: Run** the same command — all pass.
- [ ] **Step 5: Commit** `Board effects: light up the cell each dart landed in`.

---

### Task 2: The round-total flash

**Files:**
- Modify: `src/dartscorer/boardfx.py`, `src/dartscorer/config.py`, `pyproject.toml` (add `"pillow>=11"` to dependencies; run `uv sync`), `uv.lock`
- Test: `test_boardfx.py` (append)

**Interfaces — Consumes:** Task 1's `BoardFX`.

**Produces:**

```python
# config.py
FX_FLASH_SECONDS = 2.6          # total time on screen
FX_FLASH_IN_SECONDS = 0.25      # scale-in
FX_FLASH_OUT_SECONDS = 0.5      # fade-out at the end
FX_FONT_PATH = None             # set to a .ttf/.otf path to force a font
FX_TIERS = {                    # name: (fraction of frame height for the text, BGR fill)
    "low":  (0.22, (235, 235, 235)),   # under 60
    "good": (0.26, (120, 230, 120)),   # 60-99
    "ton":  (0.30, (60, 200, 255)),    # 100-139
    "high": (0.34, (60, 130, 255)),    # 140-179
    "max":  (0.40, (60, 60, 255)),     # 180
}

# boardfx.py
def tier_for(total: int) -> str
def find_font_path() -> str | None      # config.FX_FONT_PATH, else `fc-match -f %{file} sans:bold` (subprocess, 2 s timeout, any failure -> None)
def render_text(text: str, height_px: int, fill_bgr, font_path=None) -> np.ndarray
    # BGRA image tightly cropped around the text: fill colour, a dark outline about 6% of the height, and a soft glow in the fill colour
class BoardFX:
    def round_ended(self) -> None        # the darts were pulled
    flash: dict | None                   # {"text": str, "tier": str, "started": float} while a flash is showing, else None
```

Rules:

- The flash starts when `set_round` first sees **three or more** live darts in the round; its text is the sum of their `score` (as a plain integer string; for the `max` tier the text is `180!`).
- If a later `set_round` in the same round gives a different total (a correction, a deletion, a fourth dart), the flash restarts with the new total — whether or not the old flash is still showing. The same total does not restart it.
- `round_ended()`: if the round had one or two darts and no flash has been shown for it, start a flash of their total, using a text height 0.7 times the tier's. Then clear the lights and forget the round, so the next `set_round` starts a fresh round. A flash already showing keeps running to its end after the lights are gone. `round_ended()` with no darts does nothing.
- A new round is recognised by the dart ids: when none of the ids in a non-empty `set_round` were in the previous non-empty list, it is a new round.
- Drawing the flash: centred on the board centre in the image (`mapping` applied to `config.CANONICAL_CENTER`; if that is non-finite or outside the frame, the frame centre). Scale grows from 0.6 to 1.0 over `FX_FLASH_IN_SECONDS` (ease-out), opacity is 1 until the last `FX_FLASH_OUT_SECONDS`, then falls linearly to 0. The text is scaled down if needed so it never exceeds 90% of the frame width. Alpha-blend the BGRA image onto the frame, clipped to the frame.
- `render_text` uses Pillow (`ImageFont.truetype` when a path is found, else `ImageFont.load_default(size=...)`), draws on an RGBA canvas with padding for the glow (`ImageFilter.GaussianBlur`), and is called once per (text, height, colour): `BoardFX` caches the result and only `cv2.resize`s it per frame during the scale-in.
- Lights are drawn first, the flash on top.

- [ ] **Step 1: Append failing tests.**

```python
def test_tier_boundaries()                       # 0, 59 -> low; 60, 99 -> good; 100, 139 -> ton; 140, 179 -> high; 180 -> max
def test_render_text_is_bgra_with_visible_pixels()         # shape[2] == 4; alpha max 255; height within [0.9, 1.9] x requested (outline + glow padding)
def test_render_text_without_any_font_path(monkeypatch)    # find_font_path patched to return None; and a nonexistent path given: still renders
def test_find_font_path_survives_missing_fc_match(monkeypatch)   # subprocess.run raising FileNotFoundError -> None
def test_flash_starts_on_third_dart_with_the_total()       # T20 S20 S5 -> flash["text"] == "85", tier "good"; no flash after two darts
def test_180_is_special()                                  # text "180!", tier "max"
def test_flash_draws_then_ends()                           # pixels near the board centre differ from the lights-only picture during the flash; identical after FX_FLASH_SECONDS; flash is None then
def test_flash_scales_in_and_fades_out()                   # non-zero text-pixel count at t+0.05 < at t+1.0; at t+FX_FLASH_SECONDS-0.1 the text is dimmer than at t+1.0
def test_same_total_does_not_restart_but_new_total_does()  # started unchanged on an identical set_round; changes (and text changes) when a dart is corrected, deleted, or a fourth is added
def test_short_round_flashes_smaller_when_darts_are_pulled()   # two darts, round_ended -> flash with their total; lights gone
def test_round_ended_after_a_full_round_clears_lights_but_not_the_flash()
def test_round_ended_with_no_darts_does_nothing()
def test_new_round_is_recognised_by_new_ids()              # after round_ended, or without it: a list with all-new ids starts fresh (old lights gone, no stale flash restart)
def test_flash_never_exceeds_frame_width_or_raises_off_frame()  # tiny 120x90 frame; board centre mapped outside the frame -> drawn at frame centre, no exception
def test_text_is_rendered_once_per_flash(monkeypatch)      # count calls to render_text across 30 draws of one flash -> 1
```

- [ ] **Step 2: Run** — new tests fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_boardfx.py -q` — all pass.
- [ ] **Step 5: Commit** `Board effects: flash the round total`.

---

### Task 3: Wire it into the scorer; preview tool; docs

**Files:**
- Modify: `src/dartscorer/record.py`, `src/dartscorer/recorder.py`, `src/dartscorer/scorer.py`, `pyproject.toml` (version `0.5.0`), `uv.lock`, `CLAUDE.md`, `README.md`
- Create: `scripts/preview_fx.py`
- Test: `test_record.py`, `test_recorder.py` (append), `test_preview_fx.py` (new)

**Interfaces — Consumes:** `BoardFX(mapping, clock, out)`, `.set_round`, `.round_ended`, `.draw`, `.enabled` (Tasks 1–2).

**Produces:**

```python
# record.py
class Record:
    def round_darts(self, round_id: int) -> list[dict]     # live darts of the round in position order, as dart dicts ([] for an unknown round)

# recorder.py
class SessionRecorder:
    def current_round_darts(self) -> list[dict] | None
        # the live darts of the round in progress; [] when no round has started since the last round_over();
        # None when the recorder is disabled or the read fails (guarded like every other call; a read failure
        # prints one `record: ...` line and does NOT disable writing)

# scripts/preview_fx.py
def render_sequence(frame, mapping, darts: list[dict], out_dir: Path) -> list[Path]
    # writes numbered PNGs: after dart 1, 2, 3 (each just after it lands and once settled), mid-flash, late flash, after the flash
def main(argv=None) -> int      # --frame IMG --calibration NPZ --out DIR [--segments t20,t20,s5]
```

Scorer wiring (`scorer.py`), all of it outside the detection logic:

- New flag `--no-fx` ("Do not draw the board effects").
- After the recorder is created: `fx = BoardFX(homography)` unless `--no-fx` (import inside `main` is fine). With no calibration `BoardFX(None)` is already a no-op.
- In the loop, after the scoring/removal block and before the HUD is drawn: when `time.monotonic()` is at least `config.FX_REFRESH_SECONDS` past the last refresh, **or** a dart was scored / `y` / a correction happened since the last refresh, call `fx.set_round(recorder.current_round_darts())` and note the time. (Set a local `fx_dirty = True` at those three places.)
- At the three places that call `recorder.round_over()`: call `fx.round_ended()` just before it.
- Draw: `fx.draw(display)` immediately after `display = frame.copy()` has been through `get_debug_frame` (debug) and before any `cv2.putText` HUD text, so the HUD stays on top.
- Nothing else in the loop changes. `time` is imported again at module top.

`preview_fx.py`: loads the frame with `cv2.imread` and the calibration with `board.load_board_mapping(path)`; builds darts for `--segments` (default `t20,t20,s5`) with a board position at the centre of each bed (use `boardfx.cell_polygon_mm` centroid) and a tip from the mapping; drives a `BoardFX` with a fake clock through the sequence and writes the PNGs. It never opens a camera or a database.

Docs: version `0.5.0` (`uv sync`); `CLAUDE.md` — add `boardfx.py` and `scripts/preview_fx.py` to the layout, `test_boardfx.py test_preview_fx.py` to the test command, `--no-fx` to the scorer flags, and two terse bullets in the dart-record section: the board effects are drawn from the record's current round (the scorer's only read of the record, every `FX_REFRESH_SECONDS`), and `BoardFX` never raises. `README.md` — two sentences under Live Scoring.

- [ ] **Step 1: Append failing tests.**

```python
# test_record.py
def test_round_darts_are_live_in_position_order(tmp_path)     # 3 darts, delete the middle one, add a missed dart at position 1 -> ids in the expected order; deleted absent; unknown round -> []

# test_recorder.py
def test_current_round_darts_follows_the_round(tmp_path)       # [] before any dart; grows as darts are scored; reflects a correction made through a second Record; [] again after round_over()
def test_current_round_darts_is_none_when_disabled(tmp_path)   # recorder whose start() failed -> None, no extra output
def test_read_failure_does_not_disable_writing(tmp_path)       # monkeypatch Record.round_darts to raise once: returns None, one "record: " line; the next dart_scored still records

# test_preview_fx.py (load the script with importlib, like test_seed_record.py)
def test_render_sequence_writes_distinct_images(tmp_path)      # 340x340 grey frame, np.eye(3) mapping, three darts -> at least 6 PNGs; the mid-flash image differs from the after-flash image; the after-dart-1 image differs from the plain frame
def test_main_with_segments(tmp_path)                          # writes a frame PNG and an .npz the way board.load_board_mapping expects (read board.py for the keys), runs main([...]) -> 0 and files exist
def test_main_missing_inputs_returns_1(tmp_path)
```

- [ ] **Step 2: Run** the three files — new tests fail.
- [ ] **Step 3: Implement** the record/recorder reads, the scorer wiring, the preview script, the version bump and the docs.
- [ ] **Step 4: Run** the full suite: `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_board.py test_tipdata.py test_boardfit.py test_record.py test_webapp.py test_recorder.py test_seed_record.py test_stats.py test_backfill.py test_boardfx.py test_preview_fx.py -q` — all pass. `uv run scorer --help` lists `--no-fx`.
- [ ] **Step 5: Commit** in two commits: `Scorer: draw board effects from the record's current round` and `Bump to 0.5.0; document board effects`.
- [ ] **Step 6 (controller):** copy one saved frame and the calibration file out of `data/` into the scratchpad (read-only use of the originals), run `scripts/preview_fx.py` on the copies, and look at the images: cells sit on the real beds, brightness steps are visible, the flash is legible and centred.
