# Remove a False Dart Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Remove a falsely scored dart mid-round, from the scorer window (`x` + number) or from History, so the scorer looks for the real one.

**Architecture:** `DartTracker` learns to remove a dart (remembering its place as ignored) and to `follow` the record's list of live darts. The scorer already reads that list every `config.FX_REFRESH_SECONDS`; it now hands it to the tracker. `x` deletes through the recorder and the tracker directly.

**Tech Stack:** Python, OpenCV, SQLite, pytest.

**Spec:** `docs/superpowers/specs/2026-12-23-remove-dart-design.md`

## Global Constraints

- No schema change; `record.py`, `webapp.py`, `webpage.py`, `labelkit.py` and `collect.py` are not modified. Nothing in `old/` is touched.
- Nothing raises into the camera loop: recorder methods go through `_guard`.
- Never run the real scorer, never read or write the main checkout (a live scorer runs there) except to execute its Python. Tests use `tmp_path`.
- Every reader of a confirmed or removed dart's `tip` must skip `None`.
- Run Python only like this, from the worktree root: `PYTHONPATH=$PWD/src QT_QPA_PLATFORM=offscreen <main checkout>/.venv/bin/python -m pytest <files> -q`. Never `uv run`, never `uv sync`.
- Commit with an explicit pathspec, never anything under `.superpowers/`. Every commit message ends with exactly this trailer and no other `Co-Authored-By` line: `Co-Authored-By: Claude & Lothrop (cycle.five@proton.me)`

## Review Focus

- A dart deleted in History and one added there between two reads: both applied in one `follow`, count right (Task 1).
- The false box is still seen in every frame after removal: never scored again, never drawn as "settling...", while the real dart is scored (Tasks 1 and 2).
- A dart removed while `n` is typing a correction for it: the prompt closes and nothing else is corrected (Task 2).
- `x` with a held key, a wrong number, or an empty round: nothing is removed (Task 2).
- Removing a dart in a 501 game, then correcting another with `n`: the remaining score matches the three darts shown (Task 2).

---

### Task 1: The tracker removes darts and follows the record

**Files:**
- Modify: `src/dartscorer/yolo_detector.py` (`DartTracker`, `force_dart`, `_draw_tip_model`)
- Test: `test_tipdata.py` (beside the existing tracker tests; reuse its `_tracker()` and `_run()` helpers)

**Interfaces:**
- Consumes: record rows as `Record.round_darts` returns them: dicts with at least `id`, `segment`, `position`, in position order.
- Produces, on `DartTracker`:
  - `removed: list[dict]`, darts taken out this round; emptied by `reset()`
  - `remove(ordinal: int) -> dict | None`
  - `follow(rows: list[dict]) -> list[tuple[str, dict]]`, changes in the order made; kinds `"removed"`, `"restored"`, `"added"`, `"changed"`
  - `ignores(det) -> bool`, True when `det["tip"]` is within `match_radius` of a removed dart's tip
  - a tracked dart may carry `det["dart_id"]` (int, its record id) or not have one

Rules:
- `remove` pops the dart, appends it to `removed`, renumbers the rest 1..n (both the dict key and `det["ordinal"]`) and empties `candidates` so what is seen next must settle afresh. An unknown ordinal returns `None` and changes nothing.
- `update` step 1 matches detections against confirmed darts first, then removed ones; each takes at most one detection, skipping `tip is None`.
- `follow`: a confirmed dart whose `dart_id` is set and not in `rows` is removed; a removed dart whose `dart_id` is in `rows` comes back; a row whose id is in neither list becomes a dart built like `scorer.typed_det` builds one (`tip` None, `yolo_confidence` 0.0, `confidence` 0.0, `geo_agrees` True, `classification` None, `yolo_class` "typed", segment/score/label) plus `forced: True` and `dart_id`; a confirmed dart whose `segment` differs from its row takes the row's segment, score and label. Move the shared construction into `yolo_detector.py` (`segment_fields(segment: str) -> dict` with keys `segment`, `score`, `label`; `"MISS"` gives score 0 and label `"Miss → 0"`; others from `parse_class_name`) and have `scorer.apply_correction` use it. Final order: rows' order, then darts with no `dart_id` in their old order. Nothing differs: returns `[]` and leaves `candidates` alone. Any `"removed"`, `"restored"` or `"added"` empties `candidates`.
- `follow` never drops a dart with no `dart_id`.
- `force_dart` passes confirmed and removed darts to `pick_forced`.
- `_draw_tip_model` skips an unmatched detection that `ignores` is True for.

- [ ] **Step 1: Write the failing tests** (names and what each asserts)

```python
def test_removed_dart_is_ignored_and_the_real_one_is_scored():
    t = _tracker()
    a, ghost, c, real = {"tip": (100, 100)}, {"tip": (200, 200)}, {"tip": (300, 300)}, {"tip": (400, 100)}
    assert len(_run(t, [[a, ghost, c]] * 4)) == 3
    ordinal = next(o for o, d in t.confirmed.items() if d["tip"] == (200, 200))
    assert t.remove(ordinal)["tip"] == (200, 200)
    assert sorted(t.confirmed) == [1, 2]
    assert [d["ordinal"] for d in t.confirmed.values()] == [1, 2]
    assert _run(t, [[a, ghost, c, real]] * 10) == [(3, (400, 100))]
    assert t.ignores(ghost) and not t.ignores(real)
    t.reset()
    assert t.removed == [] and len(_run(t, [[ghost]] * 4)) == 1
```

Also, each as its own test:
- `test_remove_unknown_ordinal_changes_nothing`
- `test_follow_removes_restores_adds_and_changes`: three darts with ids 1, 2, 3 (S20, S13, S5). `follow` rows 1, 3 gives `[("removed", dart 2)]`, count 2; same rows again gives `[]`; rows 1, 3, 9 (S4) gives one `"added"` with tip None, score 4, ordinal 3; rows 1, 2, 3 gives 9 removed and 2 restored, ordinals 1, 2, 3 in rows' order; row 3 as T5 gives one `"changed"` with score 15.
- `test_follow_applies_a_delete_and_an_add_in_one_read`: rows 1, 3, 9 from the start state; count stays 3; kinds `removed` and `added`.
- `test_follow_keeps_a_dart_without_a_record_id`
- `test_follow_without_a_difference_keeps_candidates_settling`: a candidate with 3 of 4 hits is confirmed on the next frame after a no-op `follow`.
- `test_force_dart_skips_a_removed_spot`: extend the way the existing `force_dart` tests stub the detector; the only box is on the removed dart, result is `None`.
- `test_debug_drawing_skips_an_ignored_box`: drawing with the ignored detection equals drawing with no detections (array equality), and works when a removed dart has tip None.

- [ ] **Step 2: Run them, see them fail** on the missing `remove` / `follow` / `ignores`.
- [ ] **Step 3: Implement** by the rules above.
- [ ] **Step 4: Run** `test_tipdata.py test_scorer.py`: all pass.
- [ ] **Step 5: Commit** `Tracker: remove a dart, ignore its place, follow the record`

---

### Task 2: The `x` key, following History, the game score, docs, 0.14.0

**Files:**
- Modify: `src/dartscorer/recorder.py`, `src/dartscorer/scorer.py`, `pyproject.toml`, `uv.lock` (the `dartscorer` version line only, edited by hand), `CLAUDE.md`, `README.md`
- Test: `test_recorder.py`, `test_scorer.py`, `test_tipdata.py` (the existing `GameTracker` test, if `replace` goes)

**Interfaces:**
- Consumes: Task 1's `remove`, `follow`, `removed`, `det["dart_id"]`; `SessionRecorder.dart_scored` / `dart_typed`, which already return the record id or None; `SessionRecorder.current_round_darts() -> list[dict] | None`.
- Produces:
  - `SessionRecorder.delete_dart(dart_id: int | None) -> bool`: through `_guard`; False for None, no record, or a refusal; if it was `last_dart_id`, that becomes None (also after a refusal)
  - `GameTracker.replace_round(old_count: int, points: list[int]) -> int`: replaces the last `old_count` entries of `history` by `points`, sets `darts_thrown`, recomputes and returns `remaining` by the rule `replace` uses. It takes over from `replace` and `review["index"]`, which are removed.
  - `scorer.state_after_edit(count: int, pulled: bool) -> State`: `WAITING_FOR_REMOVAL` when `pulled` or `count >= 3`, else `WAITING`
  - `scorer.removal_prompt(confirmed: dict) -> str`: `"remove which dart?  1=S20  2=S13  3=S5   ESC=cancel"`

Behaviour in `main()`:
- `register_dart` stores the id the recorder returns in `det["dart_id"]`.
- The record is read every `FX_REFRESH_SECONDS` or when `fx_dirty`, whether or not `fx` / `live` exist. When the result is not None it goes to `detector.tracker.follow(rows)` first, then to `fx` / `live` as now.
- One local function handles the aftermath of any removal, restore, addition or change (from `x` or from `follow`), given the dart count before it: `game.replace_round(count_before, [scores in ordinal order])`; `state = state_after_edit(...)` with `empty_frames = 0`; `fx_dirty = True`; if the dart under review was removed, `review = None` and an open correction prompt (`typing` set, `pending_frame` None) closes; one printed line and `last_score_label` per change: `removed S13`, `restored S13`, `added in History: S4`, `now T5`. A `"changed"` alone does not touch `state` or `empty_frames`. An open missed-dart prompt (`pending_frame` set) stays open; its ENTER already refuses a full round.
- `x` (not while typing) with darts in the round opens the prompt, drawn where the `y`/`n` hint is; with none it prints `    x: no dart to remove`. In the prompt `1`-`3` removes that dart if it exists: `recorder.delete_dart(det.get("dart_id"))`, then `tracker.remove(n)`, whatever the recorder answered; a number with no dart, and any other key but ESC, does nothing and leaves it open; ESC cancels. Keys in the prompt do nothing else (no `q`, `r`, `y`). The prompt closes when the round ends or is empty.
- After a removal print `    looking again: SPACE records the dart if it is not found`.
- The start-up list of controls gains `  x = remove a false dart (then its number)`.

- [ ] **Step 1: Write the failing tests**
  - `test_recorder.py`: `test_delete_dart_removes_it_from_the_round`, `test_delete_dart_twice_prints_one_line_and_scoring_continues`, `test_delete_last_dart_leaves_nothing_to_confirm`, `test_delete_dart_none_is_false_and_silent`.
  - `test_scorer.py`, pure: `state_after_edit` for (2, False), (3, False), (2, True), (0, False); `removal_prompt`; `replace_round`: 501 with an earlier round `[60, 60, 60]` then `[20, 13, 5]` → `replace_round(3, [20, 5])` leaves 296 and `darts_thrown` 5; `replace_round(2, [20, 5, 4])` leaves 292.
  - `test_scorer.py`, the loop: a helper `run_loop(tmp_path, monkeypatch, frames, keys, extra_args=(), on_frame=None)` drives the real `scorer.main()` with nothing real behind it: a fake camera (black frames, `read` returns False when the script ends), `board.load_board_mapping` returning None and `tip_model = False` on the fake detector, a fake detector around a real `DartTracker` whose `process_frame` returns copies of the scripted detections, crop loaders stubbed, `cv2.namedWindow/imshow/waitKey/putText` recorders (`waitKey` returns the scripted key; `putText` texts are kept), `config.RECORD_DB_PATH`, `RECORD_FRAMES_DIR`, `LOG_FILE` and `FX_REFRESH_SECONDS = 0` monkeypatched into `tmp_path`, `sys.argv` with `--no-web --no-fx --no-picture-check --no-undistort`. `on_frame(i)` lets a test edit the record through a second `Record` connection, as History does. It returns the record's rounds. The tests assert the config paths are under `tmp_path` before `main()` is called.
    - `test_x_removes_the_false_dart_and_the_fourth_is_scored`: S20, S13 (ghost), S5 and S4 all detected in every frame, the S4 only from the frame after the third is confirmed; `x`, `2` → the round's live darts are S20, S5, S4 in positions 1 to 3, the S4 has a `frame_path`, the S13 is `deleted`, and there is one round.
    - `test_deleting_in_history_does_the_same`: same frames, no keys, `on_frame` deletes the S13.
    - `test_dart_added_in_history_is_not_scored_twice`: `on_frame` deletes the S13 and adds `s4` in the same call → three live darts, one S4.
    - `test_x_ignores_a_missing_number_and_esc_cancels`: two darts; `x`, `3`, `x`, ESC, → both still live.
    - `test_removed_dart_under_correction_closes_the_prompt`: one dart; `n`, then `on_frame` deletes it, then `t`, `2`, `0`, ENTER → no dart corrected, no exception.
    - `test_x_in_a_501_game`: `--game 501`, then `x`, `2`; the last "Remaining" text drawn is 501 - 29 = 472.
- [ ] **Step 2: Run them, see them fail.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Docs and version.** `pyproject.toml` and `uv.lock` to 0.14.0. `README.md`: a short paragraph after the `SPACE` one (line 221). `CLAUDE.md`: a section `## Removing a false dart (0.14.0)` after "Forcing a missed dart", stating what the code cannot show: the scorer follows the record's current round, ignored places, the `replace_round` rule (a round's darts are always the tail of the game history), the known limit from the spec, and that `run_loop` in `test_scorer.py` is how to test the camera loop. Update the sentence in the dart-record section that says effects are the scorer's only read of the record: the same read now also drives the tracker.
- [ ] **Step 5: Run the whole suite**, all pass. **Commit** `Scorer: x removes a false dart, History edits reach the live round (0.14.0)`
