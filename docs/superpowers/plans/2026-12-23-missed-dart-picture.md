# Missed Dart Picture Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A missed dart added in History is saved with a picture that shows it, before or after the darts are pulled.

**Architecture:** The scorer keeps one JPEG per round at a path derived from the round's id, replaced whenever the board is still and the picture is new. The web server reads that file: it shows it in the add form and copies it to a name of its own when the dart is added. No message ever goes from the web server to the camera loop.

**Tech Stack:** Python, OpenCV, SQLite, stdlib HTTP server, inline JavaScript, pytest.

**Spec:** `docs/superpowers/specs/2026-12-23-missed-dart-picture-design.md`

## Global Constraints

- No schema change. No new keys in the scorer window. `labelkit.py`, `labelpage.py`, `dartlabels.py`, `playlabels.py` and `collect.py` are not modified. Nothing in `old/` is touched.
- Nothing raises into the camera loop; a failure of the round picture prints one line `round picture: disabled (<error>)` and stops it for the session. It never disables the record.
- The saved picture is the clean cropped frame, JPEG quality 92, nothing drawn on it.
- Files are replaced in one step (temporary file in the same folder, then `os.replace`).
- The page makes no external requests; every action has a button, no new letter keys.
- Never run the real scorer. Never read or write the main checkout (a live scorer runs there) except to execute its Python. Tests use `tmp_path`.
- Run Python only like this, from the worktree root: `PYTHONPATH=$PWD/src QT_QPA_PLATFORM=offscreen PYTHONDONTWRITEBYTECODE=1 <main checkout>/.venv/bin/python -m pytest <files> -q -p no:cacheprovider`. Never `uv run`, never `uv sync`.
- Commit with an explicit pathspec, never anything under `.superpowers/`. The repo is public: no host names, account names or personal paths in committed files. Every commit message ends with exactly this trailer and no other `Co-Authored-By` line: `Co-Authored-By: Claude & Lothrop (cycle.five@proton.me)`

## Review Focus

- The false dart of a full round is deleted while the board stays still: the next still picture must be accepted although fewer darts are found than before (Task 1).
- Darts pulled one by one with short pauses: no picture with a pulled dart missing replaces the good one (Task 1).
- The round's picture changes between the form being drawn and the save (Task 2).
- The form is open and being typed in while the page polls and redraws: text, tick and focus survive (Task 2).
- A dart added to an older round, or with the scorer not running (Task 2).

---

### Task 1: The scorer keeps a picture of each round

**Files:**
- Create: `src/dartscorer/roundpicture.py`, `test_roundpicture.py`
- Modify: `src/dartscorer/config.py`, `src/dartscorer/record.py` (one path function), `src/dartscorer/recorder.py`, `src/dartscorer/yolo_detector.py` (`DartTracker`), `src/dartscorer/scorer.py`
- Test: also `test_recorder.py`, `test_tipdata.py`, `test_scorer.py`

**Interfaces, produced:**
- `config`: `ROUND_PICTURE_STILL_SECONDS = 1.0`, `ROUND_PICTURE_WIDTH = 150`, `ROUND_PICTURE_LEVEL = 20`, `ROUND_PICTURE_POINTS = 20`
- `record.round_picture_path(frames_dir, session_id: int, round_id: int) -> Path`: `<frames_dir>/<session_id>/round_<round_id>.jpg`
- `SessionRecorder.save_round_picture(frame) -> bool`: False with no record, no session or no open round; True when written; an encode or disk error is raised to the caller and does not disable the recorder
- `DartTracker.visible(detections) -> int`: how many confirmed darts with a tip have a detection within `match_radius`, each detection used once (share the matching with `update` step 1, do not copy it)
- `DartTracker.placed -> int` (property): confirmed darts with a tip
- `roundpicture.RoundPicture(save, out=print, clock=time.monotonic)`, `save` being `save_round_picture`:
  - `dart_recorded(frame, seen: int)`: this frame becomes the round's picture at once
  - `frame(frame, seen: int, placed: int)`: called for every camera frame
  - `round_ended()`: forget everything
  - none of them raises

Rules for `frame`: with the round not started (no `dart_recorded` since the last `round_ended`) nothing is saved. A frame is still when it differs from the previous one by fewer than `ROUND_PICTURE_POINTS` points; a change, or a different picture size, restarts the wait. It is saved when still for `ROUND_PICTURE_STILL_SECONDS`, different from the kept picture by the same measure, `seen >= 1` and `seen >= min(kept seen, placed)`. After a save the kept picture and kept `seen` are this frame's. The measure: grey, `INTER_AREA` to `ROUND_PICTURE_WIDTH` wide keeping the shape, points whose absolute difference exceeds `ROUND_PICTURE_LEVEL` (mind uint8 wrap-around). The scorer reuses its frame buffers: keep only the small grey copies.

Wiring in `main()`: create it after the recorder; `register_dart` calls `dart_recorded(frame, detector.tracker.visible(detections of this loop turn))` after the record call and only when the record returned an id; the loop calls `frame(...)` once per turn after detection handling, on the clean frame, never `display`; `end_round` and `r` call `round_ended()`.

- [ ] **Step 1: Failing tests.** `test_roundpicture.py`, with a list-collecting `save`, a hand-turned clock and drawn synthetic frames (a grey board, darts as dark bars at least 40x10 px in a 600x570 picture):
  - `test_a_recorded_dart_is_saved_at_once`
  - `test_a_missed_dart_is_saved_once_still`: a new bar appears; nothing before 1.0 s, one save after, no further saves while nothing changes.
  - `test_noise_is_still_and_not_new`: random noise of plus or minus 6 levels per frame: no save.
  - `test_a_hand_that_hides_darts_is_not_saved`, `test_pulled_darts_are_not_saved` (seen 3, then 2, 1, 0, each still for 2 s)
  - `test_a_removed_dart_does_not_block_the_next_picture`: kept seen 3, then placed 2 and seen 2 with a new bar: saved.
  - `test_nothing_before_the_first_dart_or_after_the_round`
  - `test_a_failing_save_prints_one_line_and_stops`; `test_a_changed_picture_size_does_not_raise`
  - `test_the_frame_is_not_kept`: the caller overwrites its buffer in place after each call; results unchanged.

  `test_recorder.py`: path, content decodes to the frame's size, second save replaces, no temporary file left, False without an open round, an unwritable folder raises and a dart can still be recorded after. `test_tipdata.py`: `visible` with None tips, two darts near one box, an ignored place's box not counted. `test_scorer.py`, with `run_loop` (extend it so a test can choose the frames' pixels and set `ROUND_PICTURE_STILL_SECONDS` to 0): the file of a round exists after the round ended and shows a bar drawn after the last recorded dart; a full round pulled dart by dart keeps the full picture; nothing drawn on the window is in the file.
- [ ] **Step 2: See them fail. Step 3: Implement. Step 4: See them pass**, then the whole suite.
- [ ] **Step 5: Commit** `Scorer: keep one clear picture of each round`

---

### Task 2: History shows and attaches the picture; docs; 0.15.0

**Files:**
- Modify: `src/dartscorer/webapp.py`, `src/dartscorer/webpage.py`, `pyproject.toml`, `uv.lock` (the `dartscorer` version line only, by hand), `CLAUDE.md`, `README.md`
- Test: `test_webapp.py`

**Interfaces:**
- Consumes: `record.round_picture_path`, `Record.add_missed_dart(round_id, text, position=None, frame_path=None)`.
- Produces:
  - `GET /api/sessions/<id>`: each round gains `picture`: a string stamp of its picture file (`<mtime_ns>.<size>`), or `null`. A failure to look gives `null`, never an error.
  - `GET /api/version`: also changes when the picture of the newest round changes.
  - `GET /api/rounds/<id>/picture`: the JPEG, `no-store`; 404 for an unknown round or none. The stamp in the page's `src` is only to defeat caching.
  - `POST /api/rounds/<id>/darts`: optional `picture` (the stamp shown). With it: the dart must go last (`position` absent, null, or live count + 1), else 400 `a picture is saved only with a dart added last`; a stamp that is not the current one is 400 `the picture changed: look at the new one and add again`; no file is 400 `this round has no picture`. The file is opened once, stamped from that open handle, read, and written to `<frames_dir>/<session>/r<round number>_<ms>.jpg` (never over an existing file); the dart gets it as `frame_path` in the recorder's format. If adding the dart fails, the copy is removed. A bad segment or a full round leaves no file. Without `picture`: as today.

The add form (`buildAddBox` and its state): when the round has a picture and the chosen place is last (`last` or live count + 1), the picture is shown under the inputs at a readable size (at most the page column, about 480 px wide), with a ticked checkbox `save this picture with the dart`; for another place the picture is hidden and a line says `a picture is saved only with a dart added last`. The tick lives in `state.adding`, so redraws keep it, and the image must not flash or reload on a redraw with an unchanged stamp (cache the element or Image as `ensureFrame` does, one entry). After `the picture changed` the page refreshes, shows the new picture, and keeps the typed text. Rounds without a picture look as they do today.

- [ ] **Step 1: Failing tests** in `test_webapp.py`: the three routes and every refusal above, each refusal checking that neither a dart nor a file was added; the round's file changing after the add leaves the dart's frame bytes as they were; the added dart's `/api/darts/<id>/frame` is the picture; after the add `GET /api/rounds/<id>/labels` lists the picture with every live dart of the round in it; a picture of another round is never served; the version moves when the newest round's file is replaced; the page text holds the checkbox label and stays self-contained.
- [ ] **Step 2: See them fail. Step 3: Implement. Step 4: See them pass.**
- [ ] **Step 5: Look at it.** Seed a throwaway record in a scratch folder outside the repo with `scripts/seed_record.py`, put a `round_<id>.jpg` beside its frames, serve it with `webapp` on a free port, and check the form in headless Chromium over the DevTools protocol: the form with the picture, another place chosen, the picture changed while typing, the save, then the round's label layer showing the picture. Save the screenshots beside the report. Stop only the processes you started.
- [ ] **Step 6: Docs and version.** 0.15.0. `README.md`: two sentences where it describes the history page. `CLAUDE.md`: a section `## A picture for a missed dart (0.15.0)` after "Removing a false dart", with what the code cannot show: the path rule and why there is no schema change, the web server never commands the camera loop, why only the last place, why a copy, the four constants and what they were checked on, `RoundPicture` never raises; add the new module and test file to the layout and the test command.
- [ ] **Step 7: Whole suite, commit** `History: a missed dart is saved with the round's picture (0.15.0)`
