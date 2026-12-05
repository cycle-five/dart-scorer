# Picture Check Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** The scorer warns, in its own window, when the live picture no longer matches what the board calibration was made on (crop, size, board position, light, colour, focus).

**Architecture:** `conditions.py` is pure: it measures a picture and compares a measurement with a baseline. Calibration writes the baseline into `board_homography.npz`. `picturecheck.py` holds the stateful `PictureCheck` the scorer calls once per frame; it never raises. A script reports the same measures over training and play pictures.

**Tech Stack:** Python 3.13, numpy, OpenCV, pytest, `uv`. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-02-picture-check-design.md`

## Global Constraints

- Run everything with `uv run`; tests with `QT_QPA_PLATFORM=offscreen uv run python -m pytest <files> -q`.
- Never read or write anything under `data/`. Tests use `tmp_path` and boards painted by `test_boardfit.render_board` / `true_mapping`.
- Never load `["homography"]` from the npz directly; mappings come from `board.load_board_mapping`.
- Nothing may raise into the scorer's camera loop.
- Nothing is drawn on the frame the scorer saves or publishes: only on `display`.
- Commit with an explicit pathspec (`git add <the files named in the task>`); other agents may share the checkout. Never `git add -A`, never add anything under `.superpowers/`.
- Every commit message ends with exactly this trailer and no other `Co-Authored-By` line:
  `Co-Authored-By: Claude & Lothrop (cycle.five@proton.me)`
- Do not touch `pyproject.toml`, `CLAUDE.md` or the spec; the coordinator does those.

## Review Focus

1. **A hand or body in front of the board while pulling darts** must not raise a warning: fewer than `PICTURE_CHECK_STRIKES` consecutive bad measurements show nothing (Task 3).
2. **A calibration file from before this change** (no `baseline_*` keys) must load, give `crop` and `moved` only, and never crash (Tasks 1 and 3).
3. **A dim room** must be reported as `light`, not also as "the board has moved" merely because fewer ring edges were found (Task 1).
4. **A picture with no board in it at all** (camera pointed at the wall, lens covered): `measure` returns without raising, ring error `None`, and `moved` fires through the ring-points rule (Task 1).
5. **A narrow window**: the band's text must fit a 400 px wide display without running off the edge (Task 3).

---

### Task 1: `conditions.py` — measure, baseline, compare

**Files:**
- Create: `src/dartscorer/conditions.py`
- Modify: `src/dartscorer/config.py` (append a "Picture check" block)
- Test: `test_conditions.py` (new, repo root)

**Interfaces:**
- Consumes: `boardfit.find_ring_edges(image_bgr, mapping) -> (points, radii, angles)`, `boardfit.ring_errors(mapping, points, radii) -> ndarray` (mm), `boardfit._colourfulness(image_bgr) -> float32 array`, `boardfit.lens_center_in_crop(crop_roi, rotation) -> (x, y)`, `board.as_mapping`, `BoardMapping.to_image_many`, `config.CANONICAL_CENTER`, `config.DOUBLE_OUTER_RADIUS`.
- Produces (later tasks rely on these exact names):

```python
# config.py
PICTURE_CHECK_SECONDS = 5.0        # how often the scorer measures the picture
PICTURE_CHECK_STRIKES = 3          # consecutive bad (or clean) measurements before a warning shows (or clears)
PICTURE_MOVED_MM = 1.0             # median ring error above this: the board has moved
PICTURE_RING_POINTS_SHARE = 0.5    # ring edge points below this share of the baseline: moved
PICTURE_RING_POINTS_FLOOR = 400    # the same limit when the calibration has no baseline
PICTURE_MIN_RING_POINTS = 30       # fewer edge points than this: no ring error is reported
PICTURE_LIGHT_BAND = 0.25          # brightness outside baseline * (1 +/- this)
PICTURE_COLOUR_SHARE = 0.75        # colour strength below this share of baseline
PICTURE_FOCUS_SHARE = 0.60         # sharpness below this share of baseline

# conditions.py
@dataclass(frozen=True)
class Conditions:
    brightness: float
    contrast: float
    colour: float
    sharpness: float
    ring_error_mm: float | None    # None without a mapping or with too few edge points
    ring_points: int | None        # None without a mapping

@dataclass(frozen=True)
class Baseline:
    brightness: float | None       # the four measures are None for a calibration made before this change
    contrast: float | None
    colour: float | None
    sharpness: float | None
    ring_points: int | None
    crop: tuple[int, int, int, int] | None    # (x, y, w, h); None = no crop, or unknown when crop_known is False
    crop_rotation: int
    crop_known: bool               # False for an old file: fall back to lens_center
    image_size: tuple[int, int] | None        # (w, h) of the calibration picture
    lens_center: tuple[float, float] | None

@dataclass(frozen=True)
class Problem:
    kind: str                      # one of KINDS
    text: str
    fix: str

KINDS = ("crop", "size", "moved", "light", "colour", "focus")   # worst first

def measure(image_bgr, mapping=None) -> Conditions
def baseline_fields(image_bgr, mapping, crop_roi, crop_rotation) -> dict[str, np.ndarray]
def load_baseline(path=None) -> Baseline | None
def compare(now: Conditions, baseline: Baseline, crop_now, rotation_now, frame_size) -> list[Problem]
```

Decisions the signatures do not settle:

- `measure`: the four picture measures are taken over the pixels inside the outer double wire. Build the mask by `cv2.fillPoly` of 180 points on the circle of radius `DOUBLE_OUTER_RADIUS` about `CANONICAL_CENTER`, mapped with `to_image_many`. If the mask is empty or `mapping is None`, use the whole picture. `brightness`/`contrast` = mean/std of grey; `colour` = mean of `_colourfulness`; `sharpness` = variance of `cv2.Laplacian(grey, cv2.CV_64F)` over the mask. `ring_error_mm` = median of `abs(ring_errors)`, or `None` with fewer than `PICTURE_MIN_RING_POINTS` points.
- `baseline_fields` returns npz-ready arrays under these keys: `baseline_brightness`, `baseline_contrast`, `baseline_colour`, `baseline_sharpness`, `baseline_ring_points`, `baseline_crop_roi` (4 int32, or an empty int32 array when `crop_roi is None`), `baseline_crop_rotation`, `baseline_image_size` (`[w, h]`).
- `load_baseline(path=None)`: `path` defaults to `config.BOARD_HOMOGRAPHY_PATH` (a `Path`). Returns `None` when the file is missing. `crop_known` is True exactly when `baseline_crop_roi` is in the file. `lens_center` is read when present.
- `compare`, in order, returns problems sorted by `KINDS`:
  - `crop`: when `crop_known`, fires if `(crop_now, rotation_now) != (baseline.crop, baseline.crop_rotation)`. When not `crop_known`: only if `lens_center` is present and `rotation_now == 0`; fires if `lens_center_in_crop(crop_now, 0)` differs from it by more than 0.5 px on either axis.
  - `size`: fires if `image_size` is known and `frame_size != image_size`.
  - If `crop` or `size` fired, stop: return only those.
  - `light`: baseline brightness known and `now.brightness` outside `baseline * (1 ± PICTURE_LIGHT_BAND)`.
  - `moved`: `ring_error_mm > PICTURE_MOVED_MM`; or, only when `light` did not fire, `ring_points` below `PICTURE_RING_POINTS_SHARE * baseline.ring_points` (or below `PICTURE_RING_POINTS_FLOOR` when the baseline has none). Skipped entirely when `now.ring_points is None`.
  - `colour`: `now.colour < PICTURE_COLOUR_SHARE * baseline.colour`.
  - `focus`: `now.sharpness < PICTURE_FOCUS_SHARE * baseline.sharpness`.
- Exact copy. `RECALIBRATE = "Empty the board, then: uv run calibrate --auto --no-undistort"`.

| kind | text | fix |
|---|---|---|
| crop | `The crop has changed since the board was calibrated. Scores will be wrong.` | `RECALIBRATE` |
| size | `The picture is {w}x{h}; the board was calibrated at {w0}x{h0}. Scores will be wrong.` | `RECALIBRATE` |
| moved (error) | `The board has moved {e:.1f} mm since calibration. Scores may be wrong.` | `RECALIBRATE` |
| moved (points) | `The rings are not where the calibration says ({n} edge points found). Scores may be wrong.` | `RECALIBRATE` |
| light | `The picture is darker than at calibration ({now:.0f} against {base:.0f}).` (or `brighter`) | `Check the room light, or recalibrate in this light.` |
| colour | `The ring colours look washed out ({now:.0f} against {base:.0f}).` | `Check the room light, or recalibrate in this light.` |
| focus | `The picture is blurrier than at calibration.` | `Check the camera's focus and lens.` |

- [ ] **Step 1: Write the failing tests** in `test_conditions.py`. Import the helpers with `from test_boardfit import true_mapping, render_board, SIZE, LENS_CENTER`. Tests, by name and assertion:

```python
def base_for(img, m, crop=None, rot=0):
    """Round-trip the baseline through an npz, as calibration will."""
    # np.savez(tmp, homography=m.H, lens_k1=m.k1, lens_center=..., **baseline_fields(img, m, crop, rot)); return load_baseline(tmp)

def test_measure_on_a_painted_board():
    c = conditions.measure(render_board(m), m)
    assert c.ring_error_mm < 0.3 and c.ring_points > 400
    assert 0 < c.brightness < 255 and c.colour > 0 and c.sharpness > 0

def test_measure_without_a_mapping_uses_the_whole_picture():
    c = conditions.measure(img)            # ring_error_mm is None and ring_points is None

def test_a_shifted_board_reads_as_moved():
    shifted = np.roll(img, 8, axis=1)      # 8 px sideways is several mm
    kinds(compare(measure(shifted, m), base, None, 0, (640, 540))) == ["moved"]
    # and the text names millimetres: " mm since calibration"

def test_a_dim_picture_is_light_and_not_moved():
    dim = (img * 0.5).astype(np.uint8)
    assert "light" in kinds(...) and "moved" not in kinds(...)
    assert "darker" in the light problem's text

def test_a_bright_picture_says_brighter():       # cv2.convertScaleAbs(img, alpha=1.5)
def test_a_blurred_picture_is_focus():           # cv2.GaussianBlur(img, (0, 0), 6): "focus" in kinds
def test_washed_out_colours():                   # blend img 50/50 with its grey version: "colour" in kinds
def test_the_same_picture_has_no_problems():     # compare(...) == []
def test_a_changed_crop_reports_only_the_crop():
    base = base_for(img, m, crop=(89, 0, 632, 557))
    kinds(compare(measure(shifted, m), base, (106, 1, 631, 561), 0, (640, 540))) == ["crop"]
def test_a_changed_size_reports_only_the_size():  # frame_size (631, 561) against image_size (640, 540): ["size"], text has "631x561" and "640x540"
def test_an_old_calibration_checks_crop_by_lens_centre_and_movement_only():
    # npz with homography, lens_k1, lens_center=(423.0, 288.0) only
    b = load_baseline(path); assert b.brightness is None and not b.crop_known
    compare(measure(dim, m), b, (89, 0, 632, 557), 0, (640, 540)) == []          # 1024/2-89 = 423, 576/2-0 = 288; no light check
    kinds(compare(measure(img, m), b, (106, 1, 631, 561), 0, (640, 540))) == ["crop"]
    kinds(compare(measure(shifted, m), b, (89, 0, 632, 557), 0, (640, 540))) == ["moved"]
def test_an_old_calibration_without_a_lens_centre_skips_the_crop_check():
def test_no_board_in_the_picture_is_moved_by_points():
    blank = np.full((540, 640, 3), 90, np.uint8)
    c = measure(blank, m); assert c.ring_error_mm is None
    kinds(compare(c, base, None, 0, (640, 540))) contains "moved"; text has "edge points found"
def test_load_baseline_missing_file_is_none(tmp_path):
def test_problems_come_worst_first():            # dim + blurred picture: kinds order follows KINDS
```

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_conditions.py -q`. Expected: fails on `import conditions`.
- [ ] **Step 3: Implement** the config block and `conditions.py` as specified above.
- [ ] **Step 4: Run** the same command, then `... -m pytest test_boardfit.py -q`. Expected: all pass. If a synthetic test cannot fire its kind at the given distortion (for example the blur), strengthen the distortion in the test, never the tolerance in `config.py`.
- [ ] **Step 5: Commit** `git add src/dartscorer/conditions.py src/dartscorer/config.py test_conditions.py`, message `Picture check: measure a picture and compare it with a calibration baseline`.

---

### Task 2: Calibration writes the baseline

**Files:**
- Modify: `src/dartscorer/calibrate.py` — the three `np.savez` calls that write `config.BOARD_HOMOGRAPHY_PATH`: in `calibrate_board` (click save), `refine_saved_calibration`, `auto_calibrate_board`.
- Test: `test_boardfit.py` (append)

**Interfaces:**
- Consumes: `conditions.baseline_fields(image_bgr, mapping, crop_roi, crop_rotation) -> dict`, `conditions.load_baseline(path) -> Baseline | None` (Task 1).
- Produces: every calibration file written from now on carries the `baseline_*` keys.

Decisions:

- Add `_baseline_for(image_bgr, mapping) -> dict` in `calibrate.py`: calls `baseline_fields` with `load_crop_roi()` and `load_crop_rotation()`; on any exception prints `Picture baseline not saved: <error>` and returns `{}`. A baseline failure must never fail a calibration.
- Each of the three saves merges `**_baseline_for(image, mapping)`: the click save measures with the plain homography (`board.as_mapping(H)`) on `captured_frame`; refine and auto measure with the fitted mapping on the image they were given. `refine_saved_calibration` re-saves a `dict` loaded from the old file: the new baseline keys replace any old ones.
- `auto_calibrate_board` prints one more line after "Saved to": `Picture baseline saved: brightness {b:.0f}, {n} ring edge points.`

- [ ] **Step 1: Write the failing tests** (append to `test_boardfit.py`):

```python
def test_auto_calibration_saves_a_picture_baseline(tmp_path, monkeypatch):
    # as test_auto_calibrate_board_writes_a_loadable_file, with load_crop_roi -> (89, 0, 632, 557)
    b = conditions.load_baseline(path)
    assert b.crop_known and b.crop == (89, 0, 632, 557) and b.crop_rotation == 0
    assert b.image_size == (640, 540) and b.brightness > 0 and b.ring_points > 400
    assert conditions.compare(conditions.measure(img, board.load_board_mapping(path)), b,
                              (89, 0, 632, 557), 0, (640, 540)) == []

def test_refining_saves_a_picture_baseline(tmp_path, monkeypatch):
    # write a click calibration the way test_boardfit's refine tests do, call refine_saved_calibration(img)
    assert conditions.load_baseline(path).brightness is not None

def test_a_failing_baseline_does_not_fail_the_calibration(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(conditions, "baseline_fields", lambda *a, **k: 1 / 0)
    assert calibrate.auto_calibrate_board(render_board(truth))
    assert "Picture baseline not saved" in capsys.readouterr().out
    assert board.load_board_mapping(path) is not None
```

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_boardfit.py -q`. Expected: the three new tests fail.
- [ ] **Step 3: Implement** as decided above.
- [ ] **Step 4: Run** the same command. Expected: all pass.
- [ ] **Step 5: Commit** `git add src/dartscorer/calibrate.py test_boardfit.py`, message `Calibration saves the picture baseline the scorer checks against`.

---

### Task 3: `PictureCheck` and the scorer

**Files:**
- Create: `src/dartscorer/picturecheck.py`
- Modify: `src/dartscorer/scorer.py`
- Test: `test_picturecheck.py` (new, repo root)

**Interfaces:**
- Consumes: Task 1's `conditions.measure`, `compare`, `load_baseline`, `Baseline`, `Problem`, `KINDS`; `config.PICTURE_CHECK_SECONDS`, `config.PICTURE_CHECK_STRIKES`.
- Produces:

```python
class PictureCheck:
    def __init__(self, mapping, baseline, crop_roi, crop_rotation,
                 clock=time.monotonic, out=print, measure=conditions.measure): ...
    def frame(self, image_bgr) -> None      # measures at most every PICTURE_CHECK_SECONDS; the first call always measures
    def problems(self) -> list[Problem]     # showing and not dismissed, worst first, at most 3
    def dismiss(self) -> None               # hide the kinds showing now, until this object is gone
    def draw(self, display) -> None         # draws the band on display, in place; nothing when problems() is empty
```

Decisions:

- Modelled on `BoardFX` in `boardfx.py` (read its `_disable` and the try/except around every public method). Every public method swallows every exception; the first one prints `picture check: disabled (<error>)` once through `out` and the object becomes a no-op for good.
- With `mapping is None` or `baseline is None` the object is a no-op from the start (the scorer already prints that there is no calibration).
- Strikes: a kind shows after `PICTURE_CHECK_STRIKES` consecutive measurements report it; `crop` and `size` show on the first. A showing kind clears after `PICTURE_CHECK_STRIKES` consecutive measurements without it. While showing, its text follows the newest measurement that reported it.
- Each time a kind goes from not showing to showing, print once through `out`: `picture: <text> <fix>`. A dismissed kind prints nothing more and stays hidden even if it clears and comes back.
- `draw`: an amber (BGR `(0, 170, 255)`) filled band along the bottom of `display`, ending 22 px above the bottom edge so the scorer's state line stays readable; black text; per problem one line `! <text>` and one line `  <fix>`; a last line `w = dismiss`. Choose the font scale with `cv2.getTextSize` so the longest line fits the display width minus 12 px, never above 0.5; the band's height follows the line count.
- `scorer.py`:
  - `--no-picture-check` flag, help `Do not check the picture against the calibration`.
  - After the crop is loaded: unless the flag is set, `baseline = conditions.load_baseline()`, `check = PictureCheck(homography, baseline, crop_roi, crop_rotation)`, both inside one `try`/`except Exception` that prints `picture check: disabled (<error>)` and leaves `check = None`. If the baseline loaded and `baseline.brightness is None`, print: `Picture check: this calibration has no lighting baseline; recalibrate with the board empty to turn the lighting and focus checks on.`
  - In the loop: `check.frame(frame)` right after `live.frame(frame)` (the clean cropped frame); `check.draw(display)` immediately before `cv2.imshow`.
  - Key `w` (in the non-typing branch): `check.dismiss()`. Add `  w = dismiss a picture warning` to the printed controls.

- [ ] **Step 1: Write the failing tests** in `test_picturecheck.py`. Use a fake clock (`t = [0.0]; clock=lambda: t[0]`), `out=lines.append`, and a fake `measure` that returns queued `Conditions`, with a `Baseline` built by hand (brightness 100, colour 24, sharpness 1500, ring_points 860, crop None, crop_known True, image_size (640, 540)). `good = Conditions(100, 50, 24, 1500, 0.3, 860)`, `moved = replace(good, ring_error_mm=2.3)`.

```python
def test_a_warning_needs_three_bad_measurements_in_a_row():
    # moved, moved, good, moved, moved -> problems() == [] throughout; a third consecutive moved -> ["moved"]
def test_measures_only_every_picture_check_seconds():
    # 10 calls to frame() at the same clock time call measure once; advancing 5.0 s allows one more
def test_a_changed_crop_shows_at_once():       # PictureCheck(..., crop_roi=(1, 2, 3, 4)): after one frame() -> ["crop"]
def test_a_warning_clears_after_three_clean_measurements():
def test_dismiss_hides_until_a_new_object():
    # showing moved; dismiss(); problems() == []; 3 clean then 3 moved again: still []; a new PictureCheck shows it again
def test_dismiss_does_not_hide_a_kind_that_was_not_showing():
    # dismiss moved; then 3 dim measurements -> ["light"]
def test_a_new_warning_is_printed_once():       # exactly one line starting "picture: The board has moved 2.3 mm"
def test_at_most_three_problems_worst_first():
def test_a_measure_that_raises_disables_the_check_and_says_so_once():
    # measure raises RuntimeError("boom"): frame() returns None, lines == ["picture check: disabled (boom)"],
    # later frame()/draw()/dismiss()/problems() do nothing and add no lines
def test_no_mapping_or_no_baseline_is_a_no_op():   # measure is never called
def test_draw_leaves_the_picture_alone_without_problems():   # display unchanged, byte for byte
def test_draw_paints_a_band_at_the_bottom_and_keeps_the_state_line():
    # display 541x640 zeros: rows above the band and the last 22 rows unchanged; amber pixels present in between
def test_the_band_fits_a_narrow_window():
    # display 300x400 with crop+size... three problems: draw does not raise, and no amber or black text
    # pixel is written outside the display (shape unchanged) and the columns right of x = 394 inside the band hold no text (all amber)
def test_draw_never_raises():                   # display=None -> returns None, prints the disabled line once
```

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_picturecheck.py -q`. Expected: fails on import.
- [ ] **Step 3: Implement** `picturecheck.py`.
- [ ] **Step 4: Run** the same command. Expected: pass.
- [ ] **Step 5: Wire `scorer.py`** as decided above. `scorer.main` has no unit test; check by `uv run python -c "import dartscorer.scorer"` and `uv run scorer --help | grep picture` (prints the new flag). Do NOT run `uv run scorer` itself: it opens the camera and writes the real record.
- [ ] **Step 6: Render the band** for the coordinator to look at: a throwaway snippet (not committed) that paints a board with `test_boardfit.render_board`, builds a `PictureCheck` showing `moved` and `light`, calls `draw`, and writes a PNG to the path the coordinator gives. Look at it yourself with the Read tool and fix anything unreadable.
- [ ] **Step 7: Run** the whole suite: `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_*.py -q`. Expected: all pass.
- [ ] **Step 8: Commit** `git add src/dartscorer/picturecheck.py src/dartscorer/scorer.py test_picturecheck.py`, message `Scorer: warn when the picture no longer matches the calibration`.

---

### Task 4: `scripts/analyze_conditions.py`

**Files:**
- Create: `scripts/analyze_conditions.py`
- Test: `test_analyze_conditions.py` (new, repo root; import the script the way `test_seed_record.py` imports `scripts/seed_record.py`)

**Interfaces:**
- Consumes: `conditions.measure(image_bgr)` (no mapping), `config.TIP_DATASET_DIR`, the saved-frames directory constant in `config.py` (find its name there; the directory is `data/frames`).
- Produces: `main(argv=None) -> int`, `measure_folder(folder: Path, every: int = 1) -> list[Conditions]`, `report(training: list[Conditions], play: list[Conditions]) -> str`.

Decisions:

- Flags: `--dataset DIR` (default `config.TIP_DATASET_DIR`), `--frames DIR` (default the frames directory), `--every N` (default 1; measure every Nth picture, sorted by path). Pictures are `*.jpg` and `*.png`, recursive. Unreadable files are skipped and counted. Reads pictures only; writes nothing.
- `report` prints, for brightness, colour and sharpness: count, minimum, 5th, 50th, 95th percentile and maximum, for training and for play, in aligned columns. Then a brightness table in bands 20 wide (0-19 ... 240-255) with each side's share in percent. Then one line per band where play has at least 2% of its pictures and training's share is under a quarter of play's: `Brightness 60-79: 3.1% of play, 0.0% of training. Training barely covers this.` If there are none: `Training covers every brightness that play reaches.`
- A missing or empty folder is reported in one line (`No pictures in <dir>.`) and its side is left out; with both empty, exit code 1.

- [ ] **Step 1: Write the failing tests:**

```python
def test_reports_a_band_that_training_barely_covers(tmp_path):
    # training: 20 pictures of grey 100; play: 18 of grey 100 and 2 of grey 70
    out = report(measure_folder(train), measure_folder(play))
    assert "Brightness 60-79: 10.0% of play, 0.0% of training. Training barely covers this." in out
def test_says_so_when_training_covers_play(tmp_path):
def test_every_takes_every_nth_picture(tmp_path):          # 10 pictures, every=3 -> 4 measured
def test_unreadable_pictures_are_skipped(tmp_path):        # a .jpg holding text: not counted, no exception
def test_main_with_no_pictures_returns_1(tmp_path, capsys):
def test_main_writes_nothing(tmp_path):                    # the file listing of both folders is identical before and after
```

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_analyze_conditions.py -q`. Expected: fails on import.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command. Expected: pass. Do not run the script against `data/`.
- [ ] **Step 5: Commit** `git add scripts/analyze_conditions.py test_analyze_conditions.py`, message `analyze_conditions: lighting, colour and sharpness of training against play`.
