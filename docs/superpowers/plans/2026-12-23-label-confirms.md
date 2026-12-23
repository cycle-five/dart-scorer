# A Label Confirms the Dart Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Saving a label whose click lies in the recorded segment confirms the dart; when it lies elsewhere, History offers the clicked segment in one press.

**Architecture:** One pure function in `dartlabels.py` says which segment each unreviewed dart was clicked in. The save route uses it to confirm; the session route uses it to add a note to a dart.

**Tech Stack:** Python, SQLite, stdlib HTTP server, inline JavaScript, pytest.

**Spec:** `docs/superpowers/specs/2026-12-23-label-confirms-design.md`

## Global Constraints

- No schema change, no change to the label files' format. `scorer.py`, `labelkit.py`, `labelpage.py`, `collect.py` and `old/` are not modified.
- The record's own methods do the writing (`Record.confirm`, `Record.correct`).
- The page makes no external requests; the new action has a button, no new keys.
- Never run the real scorer. Never read or write the main checkout (a live scorer runs there) except to execute its Python. Tests use `tmp_path`.
- Run Python only like this, from the worktree root: `PYTHONPATH=$PWD/src QT_QPA_PLATFORM=offscreen PYTHONDONTWRITEBYTECODE=1 <main checkout>/.venv/bin/python -m pytest <files> -q -p no:cacheprovider`. Never `uv run`, never `uv sync`.
- Commit with an explicit pathspec, never anything under `.superpowers/`. The repo is public: no host names, account names or personal paths. Every commit message ends with exactly this trailer and no other `Co-Authored-By` line: `Co-Authored-By: Claude & Lothrop (cycle.five@proton.me)`

## Review Focus

- The dart is corrected or deleted in History between the click and the save.
- The record is locked or fails after the label was written: the save still answers with the round and the label stays.
- The same picture saved twice; a label cleared after it confirmed the dart.
- A session with many labelled rounds: the session route must not get slower per round than the label status already is.
- Miss, single bull and double bull, whose names the page must send back in a form `correct` accepts.

---

### Task 1: Confirm on save, and offer the clicked segment

**Files:**
- Modify: `src/dartscorer/dartlabels.py`, `src/dartscorer/webapp.py`, `src/dartscorer/webpage.py`, `pyproject.toml`, `uv.lock` (version line only, by hand), `CLAUDE.md`, `README.md`
- Test: `test_dartlabels.py`, `test_webapp.py`

**Interfaces, produced:**
- `dartlabels.click_segments(round_: dict, labels: dict, mapping, calibrated_at) -> dict[int, str]`: for every dart with status `unreviewed` whose label resolves, on its own first picture (`home_picture`), to a line written for that picture, `labelled`, with a tip that is `seen`: the segment under the click (`playlabels._segment_at`). Empty when `playlabels._is_calibrated` is False. A point that cannot be mapped is left out. `labels` is what `LabelStore.labels_for` gives. Never raises for a mapping failure.
- `POST /api/pictures/<dart id>/labels`: after the lines are written, each dart that this save labelled and whose `click_segments` entry equals the dart's current `segment` goes through `Record.confirm`. The dart is read again just before, so a dart changed meanwhile is left alone. Any failure here is swallowed after the label is saved, and the answer is the round view as always, computed after confirming.
- `GET /api/sessions/<id>`: a dart whose entry differs from its `segment` gains `click`: `{"segment": "S12", "name": "Single 12"}`. No key otherwise. Computed inside the same guarded step as the label status, from the same resolved labels, and dropped with it on failure.

The page: in the dart's row, where the state is shown, `label says Single 12` and a button `use it` that calls the existing correct route with `click.segment` and does not open the editor (stop the click as "restore" does). A failure shows in the row's error line as for other actions. Rows without `click` do not change.

- [ ] **Step 1: Failing tests.** `test_dartlabels.py`, `click_segments`: agree, differ, guessed tip, own line on a later picture only, cleared, excluded picture, each reviewed status, deleted, not calibrated, a mapping that raises. `test_webapp.py`: a matching save confirms the dart (status, `reviewed_at` set, segment and score unchanged) and moves `/api/version`; a differing save changes nothing in the record and the session gives `click`; `POST correct` with that segment makes it `corrected` and `click` goes; `confirm` makes `click` go; `D_BULL`, `S_BULL` and `MISS` go through `correct`; a guessed tip confirms nothing; a corrected, added or confirmed dart is untouched by a save; a record whose `confirm` raises `sqlite3.OperationalError` still answers 200 with the label in the file; saving twice; clearing afterwards leaves it confirmed; a session without a calibration behaves as before. The page text holds `label says` and `use it` and stays self-contained.
- [ ] **Step 2: See them fail. Step 3: Implement. Step 4: See them pass.**
- [ ] **Step 5: Look at it** in headless Chromium on a throwaway record outside the repo, on a free port: a row with the note, after "use it", after "right", and a dart confirmed by labelling it through the label layer. Screenshots beside the report. Stop only what you started.
- [ ] **Step 6: Docs and version.** 0.16.0. `README.md`: two sentences beside the history page. `CLAUDE.md`: in "Dart labels (0.12.0)" replace the sentence that labelling never writes the record by the new rule, and add a short section `## A label confirms the dart (0.16.0)` with the conditions and why each is there.
- [ ] **Step 7: Whole suite, commit** `Labels: a click in the recorded segment confirms the dart (0.16.0)`
