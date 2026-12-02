# Picture check: warn when the scorer's picture no longer matches the calibration

Date: 2026-12-02. Status: approved by the owner 2026-12-02; three points adjusted while planning (band position, where the loader lives, `light` against `moved`).

## Why

On 2026-12-02 the camera was bumped during play and the room light dropped. The
scorer kept scoring against a calibration that no longer fitted and said
nothing. Later a new crop was saved and the scorer ran against the old
calibration, again silently. The owner wants the scorer to compare what it can
measure against a known-good range and show a warning, dismissable until
restart, when something may be amiss.

## What the saved frames show

Measured on about 330 saved play frames (every fourth one), darts in the board:

| Measure | Normal play (29 Nov to 2 Dec 05:58) | 2 Dec 06:19 onwards |
|---|---|---|
| Brightness (mean grey, 0-255) | 99 to 110, session medians 100 to 107 | 63, then 46, then back to 110 |
| Ring colour strength | 22.7 to 25.9 | 17.8, 14.1, then 21.8 |
| Rings against calibration (median error) | 0.3 to 0.4 mm | 2.3 to 2.4 mm, and it stayed there |
| Ring edge points found | 850 to 875 | 156 to 362 |
| Sharpness (Laplacian variance) | about 1500 to 1900 | 1400 to 2080 |

So the bump happened between 05:58 and 06:19 on 2 December, and both the
position and the lighting check separate cleanly from normal play even with
darts in the board. Sharpness moves with the scene and needs a wide tolerance.

## Goals

- A warning in the scorer window when the live picture is outside the range
  the calibration was made in, naming what is wrong and what to do.
- Dismissable with one key, until the scorer restarts.
- The same measurements usable on any saved picture, so the training data can
  be described by them.

## Non-goals

- No automatic recalibration, no auto crop.
- Nothing on the stream overlay (it is public) or the history page.
- Nothing stored in the dart record, no schema change. Every measure is a pure
  function of a saved picture and a calibration, so it can be recomputed.
- The measurements are not fed to the tip model (see "Training data").
- Frame rate is not checked: there is no baseline for it at calibration time.

## Anti-goals

- A warning that fires in normal play. A hand in front of the board while
  pulling darts must not raise one.
- Anything that can raise into the camera loop or slow it noticeably.
- Anything drawn on the saved frame or the published overlay picture.

## Approaches considered

1. **Snapshot at calibration (chosen by the owner).** Calibration stores what
   it measured; the scorer warns on drift past a tolerance. The range always
   belongs to the current set-up.
2. Fixed numbers in `config.py`. Simplest, wrong as soon as the room or camera
   changes.
3. Learned from saved play frames. No set-up step, but the frames include
   whatever went wrong, so "normal" grows to include it.

## Design

### `conditions.py` (new, pure: no camera, no HTTP, no record)

`measure(image_bgr, mapping) -> Conditions`, a frozen dataclass:

- `brightness`, `contrast`: mean and standard deviation of grey inside the
  board (within the outer double wire, taken from the mapping).
- `colour`: mean of `boardfit._colourfulness` inside the board.
- `sharpness`: variance of the Laplacian inside the board.
- `ring_error_mm`: median absolute ring error from `boardfit.find_ring_edges`
  and `ring_errors`; `ring_points`: how many edge points were found.
- With no mapping, the board measures use the whole picture and the ring
  measures are `None`.

`compare(now, baseline, crop_now, crop_at_calibration, frame_size) -> list[Problem]`.
A `Problem` has a stable `kind`, a one-line `text` and a one-line `fix`.

| Kind | Fires when | Tolerance (in `config.py`) |
|---|---|---|
| `crop` | the crop differs from the one the calibration was made with | exact |
| `size` | the cropped picture is not the size the calibration saw | exact |
| `moved` | ring error above the limit, or ring points below a share of baseline | 1.0 mm; 50% |
| `light` | brightness outside a band around baseline | plus or minus 25% |
| `colour` | colour strength below a share of baseline | 75% |
| `focus` | sharpness below a share of baseline | 60% |

When `crop` or `size` fires, nothing else is reported: it would only repeat the
same cause. When `light` fires, `moved` is reported on the ring error alone,
not on the count of ring points, because a dim picture shows fewer ring edges
without the board having moved.

### Baseline, written by calibration

`calibrate --auto`, `--board` and `--refine` add to `board_homography.npz`:
`baseline_brightness`, `baseline_contrast`, `baseline_colour`,
`baseline_sharpness`, `baseline_ring_points`, and `crop_roi`, `crop_rotation`,
`image_size` as used. `conditions.load_baseline` reads them (not `board.py`:
the baseline type lives in `conditions.py`); the mapping loader is unchanged.

A calibration from before this change has no baseline. Then:

- `crop` still works when the crop is unrotated, from the stored lens centre
  (frame centre minus crop origin). `moved` works on the ring error alone.
- `light`, `colour` and `focus` are skipped, and the scorer prints one line at
  start-up saying a recalibration turns them on.

### In the scorer

- `PictureCheck` wraps the above the way `BoardFX` is wrapped: it never
  raises; on its first internal failure it prints one `picture check: disabled
  (...)` line and becomes a no-op.
- It measures the clean cropped frame at start-up and then every
  `PICTURE_CHECK_SECONDS` (5). One measurement costs about 13 ms on the
  owner's machine. If it is found to disturb detection, it moves to a worker
  thread; that is the builder's call after measuring.
- A problem is shown only after `PICTURE_CHECK_STRIKES` (3) consecutive
  measurements report it, so about 15 seconds. `crop` and `size` show at once.
  A shown problem clears by itself after the same number of clean
  measurements.
- Shown as an amber band along the bottom of the display copy only, just above
  the state line (the top of the window holds the last score, which must stay
  readable):

  ```
  ! The board has moved 2.3 mm since calibration. Scores may be wrong.
    Empty the board, then: uv run calibrate --auto --no-undistort     w = dismiss
  ```

  One line of text and one of fix per problem, at most three problems, worst
  first (`crop`, `size`, `moved`, `light`, `colour`, `focus`).
- Each newly shown problem is also printed once in the terminal.
- `w` dismisses the problems currently shown, by kind, until restart. A kind
  that was not showing when `w` was pressed can still appear later.
- `--no-picture-check` turns the whole thing off.

### Training data

The tip model takes pixels only, and these numbers are computed from those
same pixels, so adding them as inputs would give it nothing new. What they are
good for is describing the data:

- `scripts/analyze_conditions.py [--dataset DIR] [--frames DIR]` prints the
  spread of brightness, colour and sharpness over the tip dataset images and
  over saved play frames, and points out ranges that play reaches and training
  barely covers. It needs no calibration and reads pictures only.
- Splitting `eval_tip.py` accuracy by lighting is left for later, once the
  report shows whether there are enough dim labelled frames to say anything.

## Calls made by me, not the owner

- The tolerances above. They come from the table: normal play stays within
  about 7% on brightness and under 0.7 mm on ring error.
- `w` as the dismiss key, and dismissal per kind.
- Three strikes before showing, and self-clearing.
- Amber band at the bottom of the scorer window; nothing on the web pages.
- The training-data part is a report script, not a change to training.

## Left to the builder

- Exact drawing of the band, within "display copy only".
- Whether measuring runs inline or in a worker thread, after timing it.
- Test fixtures: `test_boardfit.render_board` already paints a board from a
  mapping; shifted, dimmed and blurred versions of it cover every kind.

## Testing

- `conditions.measure` on a rendered board: values stable; a shifted mapping
  gives a large `ring_error_mm`; dimming and blurring move the right measures.
- `compare`: each kind fires alone at the right threshold, and `moved` is
  suppressed under `crop` and `size`.
- Old calibration without baseline: `crop` and `moved` only, one notice.
- `PictureCheck`: strikes, self-clearing, dismissal until a new instance, the
  never-raises rule (a measuring function that throws).
- Calibration writes a baseline that loads; the mapping loader still reads
  both old and new files.
- Never run against `data/`: tests use rendered boards and `tmp_path`.
