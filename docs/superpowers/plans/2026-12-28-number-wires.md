# The board's own number wires: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `calibrate` measures where the board's 20 number wires really are, and scoring, lights and label checks use them.

**Architecture:** `BoardMapping` gains optional wires. It turns points about the bull so that real wires land on evenly spaced ones, which leaves all code after it unchanged. `boardfit.measure_wires` finds the wires in the picture of the empty board; `calibrate` saves them with the calibration.

**Tech Stack:** Python, numpy, scipy, OpenCV, pytest.

**Spec:** `docs/superpowers/specs/2026-12-28-number-wires-design.md`

## Global Constraints

- With no wires, every result is exactly what 0.21.0 gives. Every existing test passes unchanged.
- Wire `i` lies between `SECTOR_ORDER[i]` and the next number clockwise, evenly spaced place `9 + 18 * i` degrees. Its row `(c, a)` means an offset of `c + a * r` mm clockwise at radius `r` mm. `wires` is a (20, 2) float array.
- The radius of a point never changes because of wires.
- Limits: at least 6 of 10 points per wire, at most 0.5 mm rms left, offset at most 5 mm between 15.9 and 170 mm, every bed at least half (9 degrees) wide. All 20 wires or none.
- A failure to measure never fails a calibration. No new command or option. No record change, no schema change.
- Version 0.22.0. The repo is public: no real path, host or name in committed files.
- Tests need no camera, model or `data/`. Never run the scorer, `calibrate` or any command against the real project; tests use `tmp_path`.
- Test command, from the worktree root: `PYTHONPATH=$PWD/src TZ=UTC QT_QPA_PLATFORM=offscreen PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest <files> -q -p no:cacheprovider`
- Commit with an explicit pathspec. The message ends with the one trailer line `Co-Authored-By: Claude & Lothrop (cycle.five@proton.me)`.
- Plain English in docstrings, comments and printed lines; short; no em dashes.

## Review Focus

1. A dart in the 20, either side of straight up, where the angle passes 360: scored 20, not 5 or 1 (Task 1).
2. A calibration file from before 0.22.0, or one with damaged wires: loads and scores as today (Task 1).
3. A smudge or scratch across a wire at one radius: the other points decide, the wire is not pulled (Task 2).
4. Recalibrating when the wires cannot be measured, after a calibration that had them: the old wires are gone, not kept (Task 2).
5. A light shining on one part of the board so that black and cream look alike there: refused with the wire named, calibration still saved (Task 2).

---

### Task 1: The mapping knows the wires

**Files:**
- Modify: `src/dartscorer/board.py` (`BoardMapping`, `load_board_mapping`), `src/dartscorer/live.py` (`_flat`)
- Create: `test_wires.py`

**Interfaces (produces):**
- `BoardMapping(homography, k1=0.0, lens_center=(0.0, 0.0), wires=None)`; attribute `wires` (a float copy or `None`). `ValueError` when `wires` is not (20, 2), not finite, or `wires_problem` finds a crossing (see below).
- `BoardMapping.without_wires() -> BoardMapping` (returns `self` when it has none).
- `board.wire_angles(wires, r) -> np.ndarray`: (N, 20) degrees of the real wires at radii `r` (N,), `9 + 18 * i + degrees((c + a * rr) / rr)` with `rr = clip(r, OUTER_BULL_RADIUS, DOUBLE_OUTER_RADIUS)`. Not reduced modulo 360.
- `load_board_mapping` reads the key `wire_offsets`.

**Algorithm (turning a point), for `to_board_many`, vectorised over points:** with `real = wire_angles(wires, r)` and `theta` the point's angle, `rel = (theta - real[:, 0]) % 360`, `edge = real - real[:, 0]` plus a last column of 360; `k` is the bed with `edge[k] <= rel < edge[k + 1]`; the ideal angle is `9 + 18 * (k + (rel - edge[k]) / (edge[k + 1] - edge[k]))`. `to_image_many` does the same with ideal and real exchanged, before the homography. Bed widths are linear in `1 / r`, so a check at 15.9 mm and at 170 mm covers every radius between.

- [ ] **Step 1: Write the failing tests** in `test_wires.py`. Use one uneven set of wires close to the measured board, as a helper `uneven_wires()` that Task 2 reuses: wires that meet 1.8 mm below the bull plus some unevenness, `c = 1.8 * sin(radians(9 + 18 * i)) + rng.uniform(-0.3, 0.3)`, `a = rng.uniform(-0.006, 0.006)`, `rng = np.random.default_rng(4)`, and `true_mapping()` from `test_boardfit` as the camera.
  - `test_there_and_back_is_the_same_point`: 5,000 random points, radius 0 to 225 mm, `to_board_many(to_image_many(p))` equals `p` within 1e-6 mm.
  - `test_the_radius_never_changes`: for the same points, the radius with and without wires is equal within 1e-9.
  - `test_a_dart_is_scored_by_the_real_wire`: for each wire and `r` in (20, 60, 103, 135, 166), a point 0.3 mm before and 0.3 mm after the real wire (built with the plain mapping, from `c + a * r`) scores the number before and the number after with `classify_from_camera`.
  - `test_twenty_across_the_top`: with wires, points at 355, 359.9, 0 and 5 degrees, `r` 60 and 135, all score 20.
  - `test_the_light_covers_the_scored_bed`: for the same points beside each wire, `cv2.pointPolygonTest` of `boardfx._polygon_float(mapping, ring, number)` for the scored bed is at least 0 for points 0.5 mm from the wire, and below 0 for the bed on the other side.
  - `test_no_wires_changes_nothing`: `BoardMapping(H, k1, c)` and one with `wires=np.zeros((20, 2))` agree within 1e-9; `wires` is `None` by default.
  - `test_bad_wires_are_refused`: wrong shape, a NaN, and two wires that cross at 15.9 mm raise `ValueError`.
  - `test_files_with_and_without_wires_load`: good `wire_offsets` load; a file without the key, one with shape (3, 2) and one with a NaN load with `wires is None` and the same `H` and `k1`.
  - `test_the_head_on_view_ignores_wires`: `live._flat(m, 1.5) == live._flat(m.without_wires(), 1.5)`.
- [ ] **Step 2: Run** `test_wires.py`. Expected: FAIL (`unexpected keyword argument 'wires'`).
- [ ] **Step 3: Implement** in `board.py`; in `live._flat` use `mapping.without_wires()` when the mapping has that method.
- [ ] **Step 4: Run** `test_wires.py test_board.py test_boardfit.py test_boardfx.py test_live.py test_live_darts.py test_overlaypage.py test_neonpage.py test_conditions.py test_picturecheck.py test_dartlabels.py`. Expected: all pass.
- [ ] **Step 5: Commit** `Board mapping: score by the board's own number wires`.

### Task 2: Calibration measures the wires

**Files:**
- Modify: `src/dartscorer/boardfit.py`, `src/dartscorer/calibrate.py` (`refine_saved_calibration`, `auto_calibrate_board`), `src/dartscorer/scorer.py` (start-up line)
- Test: `test_wires.py`, `test_scorer.py`

**Interfaces:**
- Consumes: Task 1's `BoardMapping(..., wires=)`, `without_wires()`.
- Produces: `boardfit.measure_wires(image_bgr, mapping) -> (wires | None, report)`. `report`: `ok`, `reason` (`""` when ok), `rms_mm` (over all points used), `largest_mm` (signed, over the probe radii), `largest_wire` (for example `"8/11"`). Constants `WIRE_PROBE_RADII_MM = (30, 45, 60, 75, 90, 115, 125, 135, 145, 155)`, `WIRE_SEARCH_MM = 9.0`, `WIRE_SEARCH_DEG = 6.5`, `MIN_WIRE_CONTRAST = 35.0`, `MIN_WIRE_POINTS = 6`, `WIRE_OUTLIER_MM = 1.0`, `MAX_WIRE_RMS_MM = 0.5`, `MAX_WIRE_OFFSET_MM = 5.0`, `MIN_BED_DEG = 9.0`.
- Calibration file keys: `wire_offsets` (20, 2) and `wire_rms_mm`, only when measured.

**How a wire is found:** grey picture after a 3x3 Gaussian blur; on the arc at each radius, 161 samples over plus or minus `min(6.5 degrees, 9 mm)` around the evenly spaced place, through `mapping.without_wires().to_image_many`. An arc that leaves the picture is skipped. The median of the first 35 and of the last 35 samples are the two beds. The step must be at least 35 and go the right way (`SECTOR_ORDER[i]` is black for even `i`). The point is the crossing of the middle value nearest the expected place, interpolated between samples. One robust line per wire (`least_squares`, `soft_l1`, `f_scale=0.3`); points more than 1 mm from it are dropped and the line fitted again to the rest, of which 6 must remain.

- [ ] **Step 1: Write the failing tests** in `test_wires.py`. `test_boardfit.render_board(mapping)` paints whatever the mapping says, so a mapping with wires paints a board with moved wires.
  - `test_wires_are_measured`: paint with the uneven wires, measure with the plain mapping; every offset at every probe radius within 0.3 mm; `rms_mm < 0.3`; `largest_wire` names the right wire.
  - `test_an_even_board_measures_even`: every offset below 0.3 mm.
  - `test_measuring_ignores_wires_already_there`: same result for a mapping that already has wires.
  - `test_a_smudge_does_not_pull_a_wire`: paint a 6 mm grey blot over one wire at one radius; that wire still within 0.3 mm.
  - `test_refused_and_named`, parametrised: a wedge around 14/9 painted one flat grey gives `None` and a reason starting `14/9: only `; black painted as cream over the whole board gives `None`; a board with one wire moved 6 mm gives `None`; two wires moved 2.6 mm towards each other at 20 mm (bed under 9 degrees) gives `None`.
  - `test_auto_calibration_saves_the_wires`: `auto_calibrate_board` on the uneven board (paths monkeypatched to `tmp_path` as `test_auto_calibrate_board_writes_a_loadable_file` does) prints `Number wires: measured, largest offset`, and points on the true wires (radii 30 to 155), taken to the picture with the true mapping and back with the loaded one, land within 0.4 mm of the evenly spaced wires. (Compare points, not `(c, a)`: the calibration's own turn takes up part of the offsets.)
  - `test_refine_saves_the_wires`: the same through `refine_saved_calibration`.
  - `test_old_wires_are_not_kept`, for both functions: a file with wires, then a calibration in which `measure_wires` is monkeypatched to refuse: the new file has neither key, the function returns `True`, and the line reads `Number wires: not measured (<reason>). Evenly spaced wires are used.`
  - `test_a_crash_while_measuring_does_not_lose_the_calibration`: `measure_wires` monkeypatched to raise; the calibration is saved without wires and the same line is printed.
  - In `test_scorer.py`, through `run_loop`: start-up prints `Number wires: as measured on the board.` with wires, and `Number wires: evenly spaced (uv run calibrate --auto measures them).` without.
- [ ] **Step 2: Run** `test_wires.py`. Expected: the new tests FAIL (`no attribute 'measure_wires'`).
- [ ] **Step 3: Implement.** In `calibrate.py` one helper, `_wire_fields(image_bgr, mapping) -> dict`, measures, prints the line, never raises, and returns the two keys or `{}`; both savers use it. Measure before the old file is moved aside.
- [ ] **Step 4: Run** `test_wires.py test_boardfit.py test_scorer.py test_scorer_whole_darts.py test_conditions.py`. Expected: all pass.
- [ ] **Step 5: Commit** `Calibration: measure the number wires`.

### Task 3: Version and documents

**Files:** Modify `pyproject.toml`, `uv.lock`, `CLAUDE.md`, `README.md`, `docs/ARCHITECTURE.md` (only where they describe the calibration or list tests and files).

- [ ] **Step 1:** Version `0.22.0` in `pyproject.toml` and in the `dartscorer` entry of `uv.lock`, nothing else in the lock file.
- [ ] **Step 2:** `CLAUDE.md`: a section `## The number wires (0.22.0)` of at most 12 lines: what is stored, the sign and the numbering, that the mapping's millimetres are places on an ideal board, that `without_wires()` is for straightening pictures and for measuring, all or nothing, old files score as before, never score old darts again, spec path. Add `test_wires.py` to the test list and the test command.
- [ ] **Step 3:** `README.md`: one or two sentences where calibration is described.
- [ ] **Step 4:** Run the whole suite (the full test command in `CLAUDE.md`, with this plan's prefix). Expected: all pass, except the known flake of issue #6.
- [ ] **Step 5: Commit** `0.22.0: number wires, documents`.

### Afterwards, by the session lead

- Run the finished code on the scratch copies: 17 of 58 corrections right, 2 of 314 confirmed changed, wires drawn over the board and looked at.
- Whole-branch review, then push the branch and open the pull request. The owner merges.
