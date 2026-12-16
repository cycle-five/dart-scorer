# Dart Labels Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A label (tip and tail, each seen or guessed) belongs to a dart, is clicked once and inherited by later pictures of its round, and can be seen, added or edited wherever a round is shown: the History page and the Label page, through one shared label kit.

**Architecture:** A new pure module `dartlabels.py` owns the new append-only file `dart_labels.jsonl`, works out which darts each picture holds, resolves inherited labels, adapts old `play_labels.jsonl` lines, and derives dart and round status. The web server exposes one read and one write endpoint. `labelkit.py` holds one script + stylesheet that both pages mount. The tip dataset builder reads the same resolved labels through a read-only view of the record.

**Tech Stack:** Python stdlib (http.server, sqlite3, json), inline JavaScript with no dependencies, node for script unit tests, pytest, OpenCV in the builder only. `uv` only.

**Spec:** `docs/superpowers/specs/2026-12-16-dart-labels-design.md` — read it before any task; it defines the file format, the picture and inheritance rules and the status rules, which this plan does not repeat.

## Global Constraints

- Never run the scorer, the collector, `store` or `weights`. Never read or write anything under `data/`. Tests use `tmp_path`; a record for looking at pages is made with `uv run python scripts/seed_record.py --db <temporary path>` and served with `uv run dartboard --db <that path> --port <free port> --no-browser`.
- No schema change: `record.SCHEMA_VERSION` stays 2. The label kit and its endpoints never write the dart record.
- `play_labels.jsonl` is never written and never deleted by new code. `playlabels.py` keeps `read_labels`, `append_label`, `_pair`, `_segment_at`, `load_calibration`, `labels_path_for`; code this plan makes dead in it is removed in Task 6, not before.
- A model's tip is never sent to a page for a dart that has no saved label, and is never stored as a click.
- No external requests from any page: no web fonts, no CDN, no `http://` or `https://` URL other than the SVG namespace. No `setInterval` timer loops in the kit.
- Every action has a visible button. Keys are only: Enter, Backspace, Delete, Space, Escape, the arrow keys, PageUp, PageDown, and Shift as a click modifier. No letter or digit key.
- Save, exclude, clear and no-tail ignore key auto-repeat (`event.repeat`) and do nothing while the picture is loading or a save is in flight.
- The server binds loopback only, checks the Host header, takes POSTs as `application/json` only (existing `_read_object`).
- The GitHub repo is public: no host name, home-directory path or account name in any committed file.
- Old code in `old/` and `collect.py` is not touched.
- Commit with an explicit pathspec; never `git add` anything under `.superpowers/`. Every commit message ends with exactly `Co-Authored-By: Claude & Lothrop (cycle.five@proton.me)` and no other `Co-Authored-By` line.
- Tests: `QT_QPA_PLATFORM=offscreen uv run python -m pytest <files> -q`, run directly (never piped through `tail` or `head`). Known flake, not ours: `test_record.py::test_two_threads_open_a_part1_database_together` (issue #6); rerun once if it fires.

## Review Focus

- A dart knocked out of the board (`gone`) on picture 3: pictures 3 and later must not list it or ask for it; pictures 1–2 still do (Task 1 test).
- A dart added in History at position 1 with no frame, after darts 2 and 3 were labelled: it joins pictures 2 and 3, which become incomplete; round status drops to `partial` and those pictures leave the dataset until it is labelled (Tasks 1 and 6 tests).
- Old labels whose tips do not all pair (an extra tip, a dart with no model tip): never adapted, never lost; the dataset still uses the old picture as before (Tasks 1 and 6 tests).
- A held Enter or a double tap on the kit: at most one save per picture, and an empty phantom picture needs two separate presses (Task 4 node tests of the pure decision function; Task 4 manual check with a held key over the DevTools protocol or by reading).
- A picture whose frame file was replaced (dart `frame_path` changed): its lines are ignored everywhere (Task 1 test).

---

### Task 1: `dartlabels.py` — the file, pictures, resolution, old labels, status

**Files:**
- Create: `src/dartscorer/dartlabels.py`
- Modify: `src/dartscorer/config.py` (beside `RECORD_LABELS_NAME`): `DART_LABELS_NAME = "dart_labels.jsonl"`, `DART_LABELS_PATH = RECORD_DB_PATH.parent / DART_LABELS_NAME`, `LABEL_MAX_DARTS = 12`
- Test: `test_dartlabels.py`

**Interfaces:**
- Consumes: `playlabels.read_labels`, `playlabels._pair`, `playlabels.append_label`; a **round dict** as `Record.label_round` returns it: `{"id", "session_id", "number", "started_at", "session_started_at", "darts": [dart dicts in id order]}`, each dart with at least `id, position, status, frame_path, created_at, tip_x, tip_y, segment, name, model_segment, model_name, flag`.
- Produces (all pure unless noted):
  - `labels_path_for(db_path) -> Path`
  - `read(path) -> dict`: `{"darts": {(dart_id, picture): line}, "pictures": {picture: line}}`, newest line per key, `cleared` dropped, damaged or wrong-shaped lines skipped. A missing file gives two empty dicts. (Reads a file.)
  - `adapt_old(round_, old_labels) -> dict`: same shape as `read`, built from `playlabels.read_labels` output for this round only, by the spec's "Old labels" rule; adapted dart lines carry `"legacy": True`; adapted pictures get a `checked` picture line with `"legacy": True`.
  - `merge(new, adapted) -> dict`: same shape; a key present in `new` wins.
  - `pictures(round_) -> list[dict]`: `[{"picture": dart_id, "frame": frame_path, "phantom": bool, "position": int | None, "taken_at": float}]` for darts with a `frame_path`, in id order; `phantom` is true for a deleted dart.
  - `for_round(round_, labels) -> dict`: `labels` restricted to this round's darts and to lines whose `frame` equals the picture dart's current `frame_path`.
  - `resolve(round_, labels) -> dict[int, list[dict]]`: picture id -> the darts in it, in position order, each `{"dart_id", "from": picture id the label came from | None, "state": "labelled" | None, "tip": {...} | None, "tail": {...} | {"none": True} | None, "legacy": bool}`. Applies the containment rule, forward-only inheritance and `gone`.
  - `home_picture(round_, labels, dart_id) -> int | None`
  - `status(round_, labels) -> dict`: `{"round": "none" | "unlabelled" | "partial" | "labelled", "darts": {dart_id: "unlabelled" | "tip" | "labelled" | "excluded" | "no_picture"}, "labelled": int, "of": int}` (`of` = live darts with a home picture; `labelled` = those `labelled` or `excluded`).
  - `usable_pictures(round_, labels) -> tuple[list[dict], Counter]`: the pictures that pass the spec's "When a picture is training data" rule except the file checks (existence and size are the builder's): `[{"picture", "frame", "taken_at", "width", "height", "round_id", "tips": [{"x", "y", "seen", "segment", "dart_id"}]}]`, plus a Counter of skip reasons (`"excluded by hand"`, `"not looked at"`, `"dart not labelled"`, `"sizes differ"`). `width`/`height` come from the lines; a picture whose resolved lines disagree on size is skipped.

- [ ] **Step 1: Write the failing tests** in `test_dartlabels.py`. Build rounds with a small local helper (`_round(darts)` making dart dicts with the fields above; `_line(dart_id, picture, tip=(x, y, seen), tail=..., state="labelled")` making dart lines with `frame` equal to the picture dart's `frame_path`). Required tests, each asserting concrete values:
  - `test_read_keeps_newest_line_per_key_and_drops_cleared` (also: a torn last line, a line with `tip` outside the picture, a `labelled` line without `tip`, an unknown `kind` are all skipped; a missing file gives empty dicts).
  - `test_pictures_are_frame_darts_in_id_order_with_phantoms_marked`.
  - `test_resolve_inherits_forward_only`: darts 1, 2, 3 labelled on their own pictures → picture 3 lists three darts with `from` 1, 2, 3; a label for dart 1 keyed to picture 3 does not appear in pictures 1 or 2.
  - `test_resolve_reclick_on_a_later_picture_wins_from_there_on`.
  - `test_gone_removes_the_dart_from_that_picture_on`.
  - `test_phantom_picture_holds_live_darts_with_smaller_ids_only`.
  - `test_added_dart_without_a_frame_joins_later_pictures_by_position`: its home picture is the next live dart's picture; with no later picture its status is `no_picture` and `of` does not count it.
  - `test_lines_for_a_replaced_frame_are_ignored`.
  - `test_status_rolls_up`: none labelled → `unlabelled`; tip-only on one → that dart `tip`, round `partial`; all with tail placed or `{"none": True}` → `labelled`; a round with no pictures → `none`; an excluded home picture → that dart `excluded` and counted as done.
  - `test_adapt_old_pairs_every_tip_or_leaves_the_picture_alone`: three old tips near three model tips → three legacy dart lines `seen: True, tail: None` and a legacy `checked` picture; an old picture with one tip too many, and one whose dart has no model tip, produce nothing; an old `excluded` → excluded picture line.
  - `test_merge_lets_a_new_line_win_over_an_adapted_one`.
  - `test_usable_pictures`: complete round → three pictures with 1, 2, 3 tips; an unlabelled dart 2 → pictures 2 and 3 skipped as `"dart not labelled"`; a phantom picture is skipped as `"not looked at"` until it has a `checked` line, then usable with the live darts before it (zero tips allowed); excluded skipped; each tip carries `seen` and `segment`.

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_dartlabels.py -q`. Expected: all fail on import.
- [ ] **Step 3: Implement** `dartlabels.py` and the config names. No HTTP, no OpenCV, no board imports at module level.
- [ ] **Step 4: Run** the same command. Expected: all pass.
- [ ] **Step 5: Commit** `git commit -m "Dart labels: the file, pictures, inheritance, old labels and status" -- src/dartscorer/dartlabels.py src/dartscorer/config.py test_dartlabels.py`

---

### Task 2: Saving, the round view, the cache, the read-only record view

**Files:**
- Modify: `src/dartscorer/dartlabels.py`, `src/dartscorer/record.py`
- Test: `test_dartlabels.py`, `test_record.py`

**Interfaces:**
- Consumes: Task 1's functions.
- Produces:
  - `dartlabels.LabelError` (subclass of `record.RecordError`; the server answers 400).
  - `dartlabels.parse_save(round_, picture_id: int, body, labels) -> list[dict]`: validates the POST body of the spec's "The server" section and returns the lines to append (dart lines, then at most one picture line), without `timestamp`. Raises `record.NotFound` when `picture_id` is not a dart of the round with a `frame_path`; `LabelError` for: a non-object body; `width`/`height` not whole numbers 1..10000; more than `config.LABEL_MAX_DARTS` dart entries; a `dart_id` that is not in this picture by the containment rule (ignoring `gone`); a repeated `dart_id`; `state` not `labelled`/`gone`/`cleared`; `labelled` without a tip; a point that is not `[x, y, bool]` of finite numbers inside the picture; `tail` not such a point, `"none"` or `null`; `picture` not `checked`/`excluded`/`cleared`/`null`. A `labelled` dart line's `segment` is the dart's segment when its status is `confirmed`, `corrected` or `added`, else `None`.
  - `dartlabels.save(path, round_, picture_id, body, labels, now=time.time) -> int`: `parse_save`, stamp, append all lines in ONE write under the existing lock (add `playlabels.append_labels(path, entries: list[dict])` beside `append_label`, same torn-line guard), return the number of lines written.
  - `dartlabels.round_view(round_, labels, mapping=None, calibrated_at=None) -> dict`:
    ```
    {"id", "session_id", "number", "started_at", "calibrated": bool,
     "status": <status()>,
     "darts": [{"dart_id", "position", "name", "segment", "status", "flag", "home": picture | None}],   # live darts
     "pictures": [{"picture", "phantom", "position", "state": "checked" | "excluded" | None,
                   "old": bool,                       # an old label the adapter left alone
                   "darts": [<resolve() entries> + {"name", "own": bool,
                             "model": [x, y] | None,   # only when the dart has a label
                             "check": {"error_px", "error_mm", "click_segment", "agrees"} | None}]}]}
    ```
    `check` uses the tip against the dart's recorded model tip; millimetres and bed only when `calibrated` (same rule as `playlabels._is_calibrated`); never raises.
  - `dartlabels.LabelStore(path, old_path)`: `.labels_for(round_) -> dict` returns `for_round(round_, merge(read(path), adapt_old(round_, old)))`, re-reading each file only when its size or modification time changed; `.status_for(round_)`. Thread-safe (the server is threaded).
  - `record.read_label_rounds(path) -> list[dict]`: every round as `label_round` shapes it (with darts), oldest first, from a connection opened with `file:...?mode=ro` (as `store.py` does); creates nothing, writes nothing, raises `FileNotFoundError` when the file does not exist. Share the row shaping with `label_round`; do not duplicate the SQL column handling.
  - `Record.label_rounds(session_id: int | None = None) -> list[dict]`: the same list from an open `Record`, newest round first (the queue's order).

- [ ] **Step 1: Write the failing tests.** `test_dartlabels.py`: one test per `LabelError` reason above, each asserting nothing was written; `test_save_appends_all_lines_in_one_write` (three darts + `checked` → four lines, all with the same `timestamp`, file ends with a newline, a second save appends); `test_round_view_withholds_the_model_tip_until_the_dart_is_labelled`; `test_round_view_check_in_pixels_and_in_mm_when_calibrated` (use a fake mapping the way `test_playlabels.py` does); `test_round_view_marks_an_old_picture_the_adapter_left_alone`; `test_label_store_rereads_only_when_a_file_changes` (count reads by monkeypatching `dartlabels.read`); `test_gone_then_labelled_again_on_a_later_picture_brings_the_dart_back`. `test_record.py`: `test_read_label_rounds_is_read_only` (the database file's bytes and its directory listing are unchanged after the call; a missing path raises `FileNotFoundError` and creates nothing) and `test_label_rounds_newest_first_with_darts`.
- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_dartlabels.py test_record.py test_playlabels.py -q`. Expected: new tests fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same command. Expected: pass.
- [ ] **Step 5: Commit** `git commit -m "Dart labels: saving, the round view, a cache, a read-only record view" -- src/dartscorer/dartlabels.py src/dartscorer/playlabels.py src/dartscorer/record.py test_dartlabels.py test_record.py`

---

### Task 3: The server

**Files:**
- Modify: `src/dartscorer/webapp.py`, `src/dartscorer/dartlabels.py` (the queue)
- Test: `test_webapp.py`, `test_dartlabels.py`

**Interfaces:**
- Consumes: `dartlabels.LabelStore`, `save`, `round_view`, `status`; `Record.label_round`, `Record.label_rounds`.
- Produces:
  - `make_server(..., labels_path=None, dart_labels_path=None)`: the server holds one `LabelStore(dart_labels_path or dartlabels.labels_path_for(db_path), labels_path or playlabels.labels_path_for(db_path))`.
  - `GET /api/rounds/<id>/labels` → 200 `round_view`; 404 unknown round.
  - `POST /api/pictures/<dart id>/labels` → 200 `{"round": round_view}` after the save; 404 unknown dart or a dart with no frame; 400 with the `LabelError` text.
  - `GET /api/sessions/<id>`: each round gains `"label": {"round", "labelled", "of"}` and each dart `"label": <dart status>`.
  - `dartlabels.FILTERS = playlabels.FILTERS + ("unlabelled",)` and `dartlabels.queue(rounds: list[dict], store: LabelStore, filter_name) -> dict`: `{"filter", "rounds": [{"id", "session_id", "number", "pictures": int, "labelled": int, "of": int, "status"}], "counts": {"rounds", "darts", "labelled"}}`. A round is listed when it has at least one picture and a dart matching the filter (`playlabels.matches` for the old filters; `unlabelled` = round status is not `labelled`). `GET /api/label/rounds?filter=&session=` answers this.
  - The old `GET /api/label/rounds/<id>` and `POST /api/label/frames/<id>` routes stay for now (the old page still uses them until Task 5).
  - `/api/version` must change when either label file changes, so an open History page refreshes its chips: include the two files' sizes and modification times in whatever it hashes or returns today.

- [ ] **Step 1: Write the failing tests** in `test_webapp.py` using its existing `server` fixture style (a record in `tmp_path`, frames written there): round view of an unlabelled round; a save of one dart then the view shows it and `/api/sessions/<id>` shows `partial`; a save with a point outside the picture is 400 and the file is unchanged; an unknown dart is 404; a dart with no frame is 404; a POST with a non-JSON content type is refused as the other POSTs are; the queue with `filter=unlabelled` lists the round before, not after, it is fully labelled; `/api/version` changes after a save; the model tip is absent from the round view before the save and present after. `test_dartlabels.py`: `test_queue_counts_and_filters`.
- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_webapp.py test_dartlabels.py -q`. Expected: new tests fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the same plus `test_labelpage.py test_playlabels.py`. Expected: pass.
- [ ] **Step 5: Commit** `git commit -m "Server: dart label endpoints, label status on sessions, the new queue" -- src/dartscorer/webapp.py src/dartscorer/dartlabels.py test_webapp.py test_dartlabels.py`

---

### Task 4: The label kit

**Files:**
- Create: `src/dartscorer/labelkit.py`, `test_labelkit.py`
- Modify: `src/dartscorer/webapp.py` (a bare test page), `test_webapp.py`

**Interfaces:**
- Consumes: `GET /api/rounds/<id>/labels`, `POST /api/pictures/<id>/labels`, `GET /api/darts/<id>/frame` (existing picture route).
- Produces:
  - `labelkit.KIT_JS` (pure helpers, no DOM, runnable in node), `labelkit.KIT_UI_JS` (the component), `labelkit.KIT_SCRIPT = KIT_JS + KIT_UI_JS`, `labelkit.KIT_CSS` (every selector under `.lk-`).
  - In the page: `LabelKit.mount(container, {roundId, startDartId, editable, onSaved(roundView), onClose(), onNextRound(), onPrevRound()}) -> {destroy(), hasUnsaved()}`. `onNextRound`/`onPrevRound` may be absent; then their keys and buttons are not shown.
  - `GET /labelkit?round=<id>` on the server: a minimal page that mounts the kit full-window for that round (used to review the kit by itself; `&still=1` freezes nothing extra today but must be accepted).
  - Pure helpers in `KIT_JS`, each with node tests in `test_labelkit.py` (same `_node` / `_call` pattern as `test_labelpage.py`):
    - `toPicture(clientX, clientY, rect, natW, natH)` (moved from `labelpage.LABEL_JS`, same behaviour).
    - `draftFor(picture)` → the editable state for one picture from a round-view picture: `[{dart_id, own, from, tip, tail, state, dirty: false}]`.
    - `activeDart(draft)` → index of the first dart whose label here is unfinished (no tip, or tail undecided), own dart first when it is unfinished; -1 when none.
    - `placePoint(draft, index, x, y, seen)` → new draft: sets the tip if missing, else the tail; marks `dirty`; a click on an inherited dart that has not been "moved" changes nothing.
    - `setNoTail(draft, index)`, `markMoved(draft, index)`, `markGone(draft, index)`, `undo(history)`.
    - `saveBody(picture, draft, natW, natH, pictureState)` → the POST body: only dirty darts; `picture: "checked"` when the picture has no own dart (a phantom) or `pictureState` says so.
    - `enterAction(picture, draft, isLast, confirmedEmpty)` → `"save"`, `"next"`, `"confirm-empty"` or `"nothing"`: a picture with unsaved points saves; a phantom picture with zero darts needs `"confirm-empty"` first and saves only on the second, separate press; a clean picture moves on.
    - `keyAction(key)` → the one key map (`Enter: "act"`, `Backspace: "undo"`, `Delete: "exclude"`, `" ": "notail"`, arrows, `PageDown`/`PageUp`, `Escape: "close"`), and `ONCE_ACTIONS = ["act", "exclude", "clear", "notail"]`.
    - `statusWord(status)` → the on-page word for each dart and round status.

- [ ] **Step 1: Write the failing tests** in `test_labelkit.py`: the script parses in node; the kit text is self-contained (no `http://`/`https://` but the SVG namespace, no `@import`, no `setInterval`); every action in the key map has a button label in `KIT_UI_JS`; no letter or digit key in `keyAction` (assert `keyAction("x")`, `"g"`, `"1"` are null); and node tests for each pure helper above with concrete drafts, including: tip then tail then next dart; shift gives `seen: false`; an inherited dart is untouched until `markMoved`; `saveBody` leaves out clean darts; `enterAction` on an empty phantom returns `"confirm-empty"` then `"save"`; `activeDart` prefers the own dart.
- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_labelkit.py -q`. Expected: fail on import.
- [ ] **Step 3: Implement the helpers, then the component.** Reuse the Label page's canvas, zoom lens and mark-drawing code (`labelpage.LABEL_PAGE_JS`: `draw`, `drawLens`, `mark`, `paint`, `fit`, `pointerPic`) by moving it into the kit; do not keep two copies once Task 5 lands. Marks: tip a cross-hair, tail a ring, a line joining them; guessed points dashed; inherited white, this picture's unsaved blue, saved green, model amber. The on-page help line names the click convention ("where the steel point enters the board") and the tail point ("the back of the flight").
- [ ] **Step 4: Look at it.** Make a record with `scripts/seed_record.py --db <tmp>/kit.db`, serve it with `dartboard --db ... --port <free> --no-browser`, and take headless chromium screenshots of `/labelkit?round=<id>` at 1400x900 for: an unlabelled round; after saving a tip and a tail for dart 1 (POST with curl using `--form-string`-free JSON: `-H 'Content-Type: application/json' -d ...`); picture 3 with two inherited darts and one unsaved. Read the PNGs, fix what looks wrong, and list the files in the report. Stop the server you started (by its process id).
- [ ] **Step 5: Run** the whole suite. Expected: pass.
- [ ] **Step 6: Commit** `git commit -m "Label kit: one labelling component for any round" -- src/dartscorer/labelkit.py src/dartscorer/webapp.py test_labelkit.py test_webapp.py`

---

### Task 5: The pages

**Files:**
- Modify: `src/dartscorer/webpage.py` (History), `src/dartscorer/labelpage.py` (Label), `src/dartscorer/webapp.py`
- Test: `test_webapp.py`, `test_labelpage.py`, a new section in `test_labelkit.py` if helpers are added

**Interfaces:**
- Consumes: `LabelKit.mount`, `KIT_SCRIPT`, `KIT_CSS`; `label` on rounds and darts in `/api/sessions/<id>`; `/api/label/rounds`.
- Produces:
  - History: each round header shows a chip with the round's label status (`statusWord`), hidden when the status is `none`; each dart row a small mark for its status. Clicking the chip opens the kit in a full-window layer over the page (`editable: true`); Escape or Close removes it and refreshes the session. `?label=<round id>` in the History URL opens it on load (this is how stills are taken). While the layer is open the page's own key handling and its polling re-render are suspended.
  - Label page: keeps the tab bar, filter buttons (plus `Unlabelled`), session picker, progress line and round queue. The picture area is the kit, mounted for the current round with `onNextRound`/`onPrevRound` wired to the queue and `onSaved` updating the counts. Its old editor script and the old state for tips are deleted; `LABEL_JS` keeps only helpers still used by the page itself. `l` from History and the tab links are unchanged.
  - The old routes `GET /api/label/rounds/<id>` and `POST /api/label/frames/<id>` are removed from `webapp.py`, with their tests.

- [ ] **Step 1: Write the failing tests:** History page text contains the kit script and stylesheet once, and still passes the existing self-contained checks; the Label page contains the kit, the click convention sentence and the `Unlabelled` filter, has no `setInterval`, and every key in `keyAction` has a button; the removed routes answer 404; existing tests that asserted on removed helpers are deleted or rewritten against the kit's helpers (say which in the report).
- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_webapp.py test_labelpage.py test_labelkit.py -q`. Expected: new tests fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Look at it.** With a seeded record as in Task 4: screenshots of History (chips visible on several rounds), History with `?label=<round>` open, and the Label page on an unlabelled round and on a labelled one. Read them, fix, list them in the report. Stop the server you started.
- [ ] **Step 5: Run** the whole suite. Expected: pass.
- [ ] **Step 6: Commit** `git commit -m "History and Label pages: label any round through the label kit" -- src/dartscorer/webpage.py src/dartscorer/labelpage.py src/dartscorer/webapp.py test_webapp.py test_labelpage.py test_labelkit.py`

---

### Task 6: The tip dataset, the store, dead code

**Files:**
- Modify: `scripts/build_tip_dataset.py`, `src/dartscorer/config.py` (`STORE_INCLUDE` gains `"data/dart_labels.jsonl"`), `src/dartscorer/playlabels.py`
- Test: `test_build_tip_dataset.py`, `test_store.py` (only if it lists the include patterns), `test_playlabels.py`

**Interfaces:**
- Consumes: `record.read_label_rounds`, `dartlabels.read`, `adapt_old`, `merge`, `for_round`, `usable_pictures`.
- Produces:
  - `collect_play_frames(labels_path, dart_labels_path=None, db_path=None, guessed=True) -> ({stem: record}, Counter)`. With a readable record at `db_path`: for every round, resolved labels give the usable pictures (same file checks as today: inside the record directory, image exists, size equals the stored size, tips inside); each record is `{"w", "h", "darts": [{"tip_x", "tip_y", "segment", "guessed": bool}], "boxes": [], "image", "round"}`. Then every old `labelled` picture not already produced is added exactly as today. Without a record (`db_path` None or missing): today's behaviour, old file only. `guessed=False` skips a picture holding a guessed tip (`"guessed tip"`).
  - CLI: `--dart-labels PATH` (default `config.DART_LABELS_PATH`), `--db PATH` (default `config.RECORD_DB_PATH`), `--no-guessed`. `--no-play` drops all of it. The printed summary names how many play pictures came from dart labels and how many from old labels; `tips.json` `sources` gains `"guessed_tips": int`.
  - `playlabels.py`: remove what no code uses any more after Task 5 (the old `save`, `parse_save`, `round_view`, `queue`, `_frame_entry`, `_label_view`, `check` if the new check replaced it) together with their tests; keep what the Global Constraints list. Check each removal with a search before deleting.

- [ ] **Step 1: Write the failing tests** in `test_build_tip_dataset.py` (a record in `tmp_path` made with `Record`, pictures written with OpenCV, as the existing play tests do): dart labels for a three-dart round give three pictures with 1, 2 and 3 tips and the right stems; an old-file picture not covered by dart labels is still used; a picture covered by both is produced once, from the dart labels; an unlabelled middle dart drops pictures 2 and 3; `--no-guessed` drops only the picture with the guessed tip; a dart added in History at position 1 without a frame, after the labels were made, drops pictures 2 and 3 until it is labelled on picture 2; with no record file the old behaviour is unchanged; the record file's bytes are unchanged after a build.
- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_build_tip_dataset.py -q`. Expected: new tests fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the whole suite. Expected: pass.
- [ ] **Step 5: Commit** `git commit -m "Tip dataset: built from dart labels, old labels still used; store keeps the new file" -- scripts/build_tip_dataset.py src/dartscorer/config.py src/dartscorer/playlabels.py test_build_tip_dataset.py test_playlabels.py test_store.py` (drop paths that did not change).

---

### Task 7: Docs and version

**Files:**
- Modify: `pyproject.toml` and `uv.lock` (0.12.0), `CLAUDE.md`, `README.md`, `docs/ARCHITECTURE.md` if it describes labelling

- [ ] **Step 1:** `CLAUDE.md`: a section "Dart labels (0.12.0)" after "Forcing a missed dart (0.11.0)", in the style of its neighbours: the file and its two kinds of line; the picture, inheritance, `gone` and status rules in one bullet each; old labels are adapted when read and never written; the kit (`labelkit.py`, `LabelKit.mount`, `/labelkit?round=`), its keys and the no-letter-key rule; the endpoints; the builder's `--db`, `--dart-labels`, `--no-guessed` and that it opens the record read-only; that tails are stored and nothing trains on them yet; how to try it without the real record. Update "Labelling play frames (0.7.0)" where this change made it untrue (say "superseded by" rather than deleting history that still explains `play_labels.jsonl`). Add the new modules and test files to the layout list and the pytest command.
- [ ] **Step 2:** `README.md`: the labelling paragraph and key list, if present.
- [ ] **Step 3:** Version to 0.12.0; `uv lock`.
- [ ] **Step 4: Run** the whole suite. Expected: pass.
- [ ] **Step 5: Commit** `git commit -m "Dart labels: docs and version (0.12.0)" -- pyproject.toml uv.lock CLAUDE.md README.md docs/ARCHITECTURE.md` (drop paths that did not change).
