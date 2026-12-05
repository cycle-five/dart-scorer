# Labelling Play Frames Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A `/label` page where the owner clicks the true dart tips on frames saved during play, chosen by filter, and those clicks join the tip training dataset.

**Architecture:** A pure module (`playlabels.py`) owns the label file, the filters, the queue and the check of clicks against the record. `webapp.py` exposes it as four routes. A separate page (`labelpage.py`) does the clicking. `build_tip_dataset.py` reads the label file as a second source. The dart record is read, never written.

**Tech Stack:** Python 3 standard library HTTP server, SQLite (read only here), one inline HTML document with plain JavaScript, pytest, node for the page's pure helpers.

**Spec:** `docs/superpowers/specs/2026-12-01-label-play-frames-design.md`

## Global Constraints

- Never run `uv run scorer`, never open a camera, never read or write anything under `data/`. Tests and previews use `tmp_path` or the scratch directory.
- `uv` only. Run tests as `QT_QPA_PLATFORM=offscreen uv run python -m pytest <files> -q` with node on PATH (`export PATH=/home/lothrop/.nvm/versions/node/v24.22.1/bin:$PATH`).
- Nothing in this plan writes to the dart record or changes its schema (`SCHEMA_VERSION` stays 2).
- `webapp.py` imports the standard library and this package's light modules only. `playlabels.py` imports `board` and `classes_v2` inside the functions that need them, never at module level.
- A model guess is never stored as a click: `source` is always `"click"`, there is no accept-the-model action, and a frame's entry never carries `tip_x`/`tip_y`; the model's tip appears only inside `check`, which exists only for a frame with a saved `labelled` label.
- Label file: `<record directory>/play_labels.jsonl`, append-only, the newest line per `dart_id` wins, one `write` per save under a lock.
- Filters, exactly: `all`, `reviewed`, `wrong`, `unsure`, `unsure_right`, `unsure_wrong` (spec section 2).
- `config.LABEL_MATCH_MAX_FRAC = 0.06`, `config.LABEL_MAX_TIPS = 12`.
- The page makes no external requests (no web fonts, no CDN) and does not poll.
- Every commit ends with exactly `Co-Authored-By: Claude & Lothrop (cycle.five@proton.me)` and no other `Co-Authored-By` line. Commit with explicit paths. Never `git add` anything under `.superpowers/`. Do not push.
- Leave `old/` alone.

## Review Focus

1. Enter pressed on a frame before any click, when the record expects darts in it: a reasonable person expects no empty label to be saved by accident. (Task 3, `enterAction` returns `"confirm"`.)
2. The label file holds a torn or hand-mangled line: everything else still loads. (Task 1, `test_read_labels_skips_bad_lines`.)
3. A round where a dart was deleted and another added by hand: frames stay in capture order, the deleted dart's frame has no expected count, the added dart is listed as frameless. (Task 1, `test_round_view_with_deleted_and_added_darts`.)
4. An unlabelled frame's entry leaking the model's tip to the page. (Task 2, `test_round_never_carries_the_model_tip_outside_check`.)
5. A play picture whose real size no longer equals the size stored with its label: it is skipped, not written with shifted labels. (Task 4, `test_play_frame_with_changed_size_is_skipped`.)

---

### Task 1: The label store, filters, queue and check

**Files:**
- Create: `src/dartscorer/playlabels.py`
- Modify: `src/dartscorer/config.py` (after the `RECORD_` block near line 436)
- Modify: `src/dartscorer/record.py` (two read methods beside `dart_rows`)
- Test: `test_playlabels.py` (new, repo root), `test_record.py` (two tests)

**Interfaces:**
- Consumes: `record.flag_for(geo_agrees, geo_confidence)`, `record.RecordError`, `record.segment_name`, `Record._dart_dict`, `board.apply_homography`, `board.classify_dart`, `classes_v2.parse_class_name` (mirror how `yolo_detector.score_tip` turns a classification into a segment name; do not import `yolo_detector`).
- Produces:

```python
# config.py
RECORD_LABELS_NAME = "play_labels.jsonl"
RECORD_LABELS_PATH = RECORD_DB_PATH.parent / RECORD_LABELS_NAME
LABEL_MATCH_MAX_FRAC = 0.06   # of the picture width: a click pairs with a model tip this close
LABEL_MAX_TIPS = 12

# record.py, on Record
def label_rows(self, session_id: int | None = None) -> list[dict]:
    """Every dart, deleted ones included: id, round_id, session_id, round_number,
    status, position, geo_confidence, geo_agrees (bool or None), has_frame (bool).
    Ordered newest round first: s.id DESC, r.number DESC, d.id ASC."""
def label_round(self, round_id: int) -> dict | None:
    """{"id", "session_id", "number", "started_at", "session_started_at",
    "darts": [<_dart_dict rows, every status, ordered by id>]}, or None."""

# playlabels.py
FILTERS = ("all", "reviewed", "wrong", "unsure", "unsure_right", "unsure_wrong")
class LabelError(RecordError): ...            # the server answers 400
def labels_path_for(db_path) -> Path           # <db dir>/config.RECORD_LABELS_NAME
def read_labels(path) -> dict[int, dict]       # newest line per dart_id; "cleared" ones dropped; no file -> {}
def append_label(path, entry: dict) -> None    # creates the directory; one write; module-level lock
def matches(filter_name: str, dart: dict) -> bool
def queue(rows: list[dict], labels: dict[int, dict], filter_name: str) -> dict
def parse_save(body: dict) -> dict             # {"state", "tips": [(x, y), ...], "width", "height"}; raises LabelError
def check(frame_dart: dict, round_darts: list[dict], tips: list, width: int, mapping=None) -> dict
def round_view(round_: dict, labels: dict[int, dict], mapping=None, calibrated_at: float | None = None) -> dict
def save(path, round_: dict, dart_id: int, body: dict, mapping=None,
         calibrated_at: float | None = None, now=time.time) -> dict   # the saved frame's entry
def load_calibration() -> tuple[object | None, float | None]         # (mapping, file mtime); never raises
```

Shapes (all from the spec, sections 1 to 4):
- `queue` returns `{"filter", "rounds": [{"id", "session_id", "number", "frames", "done"}], "counts": {"rounds", "frames", "labelled", "excluded"}}`. A round is listed when any of its darts matches the filter and at least one dart has a frame. `frames` counts darts with a frame; `done` counts those whose label state is `labelled` or `excluded`. `counts` are totals over the listed rounds. Order follows `rows`. An unknown filter raises `LabelError`.
- `round_view` returns `{"id", "session_id", "number", "started_at", "calibrated", "frames": [...], "frameless": [...]}`. A frame entry: `{"dart_id", "position", "status", "segment", "name", "model_segment", "model_name", "flag", "expected", "label"}`; `expected` is the dart's `position` when its status is not `deleted`, else `None`; `label` is `None` or `{"state", "tips": [[x, y], ...], "timestamp", "check"}` with `check` `None` unless the state is `labelled`. `frameless`: `{"dart_id", "position", "name", "status"}` for darts with no frame and status not `deleted`. `calibrated` is true when `mapping` is not `None`, `calibrated_at` is not `None`, and `round_["session_started_at"] >= calibrated_at`; the mapping is used by `check` only then.
- `check` returns `{"calibrated": bool, "tips": int, "expected": int | None, "darts": [{"dart_id", "name", "segment", "model": [x, y], "click": [x, y] | None, "error_px", "error_mm", "click_segment", "agrees"}], "extra": [[x, y], ...]}`. Candidates are `round_darts` with a `tip_x`, status not `deleted`, and `id <= frame_dart["id"]`. Pairing is greedy nearest-first within `config.LABEL_MATCH_MAX_FRAC * width` (the method of `scripts/eval_tip.py::match_tips`). `error_mm`, `click_segment` and `agrees` are `None` without a mapping or without a pair; `error_mm` is the distance between the two points after `apply_homography`; `agrees` compares `click_segment` with the dart's current `segment`. A mapping failure makes the check uncalibrated, it does not raise.
- `save` validates with `parse_save`, finds the dart in `round_["darts"]` (`NotFound` when absent or when it has no `frame_path`), builds the file line of spec section 1 (`taken_at` is the dart's `created_at`; each tip's `segment` is the paired dart's `segment` when that dart's status is `confirmed` or `corrected`, else `None`; `excluded` and `cleared` store `"tips": []` and the sizes as `None`), appends it, and returns the frame entry as `round_view` would.
- `parse_save` rules: `state` in `labelled | excluded | cleared`; for `labelled`, `width` and `height` are ints in 1..10000 (a `bool` is not an int), `tips` is a list of at most `LABEL_MAX_TIPS` two-item lists of finite numbers with `0 <= x < width` and `0 <= y < height`.

- [ ] **Step 1: Write the failing tests**

`test_record.py`:

```python
def test_label_rows_newest_round_first_with_frame_flag(tmp_path):
    rec = Record(tmp_path / "r.db")
    s1 = rec.start_session("w.pt", "tip"); r1 = rec.start_round(s1)
    a = rec.add_scored_dart(r1, segment="S20", tip=(1, 2), yolo_confidence=.9, geo_confidence=1.0,
                            geo_agrees=True, frame_path="frames/1/a.jpg")
    r2 = rec.start_round(s1)
    b = rec.add_scored_dart(r2, segment="S5", tip=(3, 4), yolo_confidence=.9, geo_confidence=.2,
                            geo_agrees=False)
    rows = rec.label_rows()
    assert [r["id"] for r in rows] == [b["id"], a["id"]]
    assert rows[1]["has_frame"] is True and rows[0]["has_frame"] is False
    assert rows[0]["geo_agrees"] is False and rows[0]["round_number"] == 2
    assert rec.label_rows(session_id=s1 + 1) == []

def test_label_round_lists_every_dart_in_capture_order(tmp_path):
    # two scored darts, delete the first: both come back, ordered by id, with
    # "session_started_at", "tip_x" and "flag"; an unknown round is None
```

`test_playlabels.py` (helpers `dart(**kw)` and `round_of(*darts, started=100.0)` build the dicts `Record` returns):

```python
def test_read_labels_newest_wins_and_cleared_drops(tmp_path)      # three lines for dart 7: labelled, excluded -> excluded; then cleared -> absent
def test_read_labels_skips_bad_lines(tmp_path)                    # '{"dart_id": 1, "state": "labelled", "tips": []}\nnot json\n{"no": "id"}\n{"dart_id": 2, "sta' -> {1}
def test_read_labels_without_a_file_is_empty(tmp_path)
def test_append_label_creates_the_directory_and_one_line(tmp_path)

@pytest.mark.parametrize("name, status, geo, agrees, want", [
    ("all", "unreviewed", 1.0, True, True),
    ("reviewed", "unreviewed", 1.0, True, False), ("reviewed", "confirmed", 1.0, True, True),
    ("wrong", "confirmed", 0.1, True, False), ("wrong", "corrected", 1.0, True, True),
    ("wrong", "deleted", 1.0, True, True), ("wrong", "added", None, None, True),
    ("unsure", "unreviewed", 0.5, True, True), ("unsure", "unreviewed", 1.0, False, True),
    ("unsure", "unreviewed", 1.0, True, False), ("unsure", "added", None, None, False),
    ("unsure_right", "confirmed", 0.5, True, True), ("unsure_right", "corrected", 0.5, True, False),
    ("unsure_wrong", "corrected", 0.5, True, True), ("unsure_wrong", "deleted", 1.0, False, True),
    ("unsure_wrong", "confirmed", 0.5, True, False), ("unsure_wrong", "added", None, None, False),
])
def test_matches(name, status, geo, agrees, want)
def test_matches_unknown_filter_raises()

def test_queue_lists_whole_rounds_that_hold_a_match()
    # round 1: two framed darts, one corrected; round 2: one unreviewed framed dart;
    # round 3: one corrected dart with no frame. filter "wrong" -> rounds [1] only,
    # frames 2, done 0; with labels {first: labelled, second: excluded} -> done 2,
    # counts == {"rounds": 1, "frames": 2, "labelled": 1, "excluded": 1}

@pytest.mark.parametrize("body", [
    {}, {"state": "nope"}, {"state": "labelled", "tips": [], "width": 0, "height": 5},
    {"state": "labelled", "tips": [], "width": True, "height": 5},
    {"state": "labelled", "tips": [[1, 2, 3]], "width": 10, "height": 10},
    {"state": "labelled", "tips": [[10, 2]], "width": 10, "height": 10},
    {"state": "labelled", "tips": [[float("nan"), 2]], "width": 10, "height": 10},
    {"state": "labelled", "tips": [["1", 2]], "width": 10, "height": 10},
    {"state": "labelled", "tips": [[1, 1]] * 13, "width": 10, "height": 10},
    {"state": "labelled", "tips": "x", "width": 10, "height": 10},
])
def test_parse_save_rejects(body)
def test_parse_save_accepts_an_empty_labelled_frame_and_excluded()

def test_check_pairs_clicks_with_model_tips_nearest_first()
    # width 1000 (reach 60 px). darts id 1 tip (100, 100), id 2 tip (500, 500), id 3 (later) tip (900, 900),
    # id 4 deleted tip (300, 300). frame dart id 2. tips [(503, 504), (101, 100), (700, 700)]
    # -> darts [id 1: click [101, 100], error_px 1.0; id 2: click [503, 504], error_px 5.0], extra [[700, 700]],
    #    tips 3, expected 2, calibrated False, error_mm/click_segment/agrees None
def test_check_reports_a_dart_with_no_click_near_it()             # click None, error_px None
def test_check_with_a_mapping_gives_mm_and_the_bed()
    # BoardMapping(np.eye(3)): picture pixels are board millimetres. cx, cy = config.CANONICAL_CENTER.
    # dart segment "S20" model tip (cx, cy - 103); click (cx, cy - 100) -> click_segment "T20",
    # agrees False, error_mm == pytest.approx(3.0); a click at (cx, cy) -> "D_BULL"
def test_check_survives_a_mapping_that_raises()                   # mapping=object() -> calibrated False, no exception

def test_round_view_with_deleted_and_added_darts()
    # darts by id: 1 confirmed pos 1 framed; 2 deleted pos None framed; 3 added pos 2 no frame; 4 unreviewed pos 3 framed
    # frames dart_ids == [1, 2, 4]; expected == [1, None, 3]; frameless == [{"dart_id": 3, "position": 2, ...}]
    # no frame entry has "tip_x" or "tip_y"; every label is None
def test_round_view_calibrated_only_for_sessions_after_the_calibration()
    # session_started_at 100: calibrated_at 50 -> True, 150 -> False, None -> False, mapping None -> False

def test_save_writes_one_line_and_returns_the_entry(tmp_path)
    # labelled with two tips on dart 2's frame of a confirmed "S20"/unreviewed "S5" round ->
    # file has one line: source "click", state "labelled", frame == the dart's frame_path,
    # taken_at == created_at, width/height as sent, tips[0]["segment"] == "S20" (paired, confirmed),
    # tips[1]["segment"] is None (paired dart unreviewed); entry["label"]["check"]["tips"] == 2;
    # read_labels(path)[2]["state"] == "labelled"
def test_save_excluded_then_cleared(tmp_path)                     # entry label state "excluded", check None; after cleared, label None
def test_save_unknown_dart_or_frameless_dart_is_not_found(tmp_path)   # record.NotFound
def test_save_bad_body_writes_nothing(tmp_path)                   # LabelError and no file
def test_load_calibration_never_raises(monkeypatch)               # BOARD_HOMOGRAPHY_PATH -> a missing file: (None, None)
```

- [ ] **Step 2: Run them and see them fail**

Run: `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_playlabels.py test_record.py -q`
Expected: collection error (`No module named 'dartscorer.playlabels'`) and two `AttributeError` failures in `test_record.py`.

- [ ] **Step 3: Add the config values, the two `Record` methods and `playlabels.py`** to the interfaces above.

- [ ] **Step 4: Run the tests**

Run: `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_playlabels.py test_record.py -q`
Expected: all pass (if `test_two_threads_open_a_part1_database_together` fails with "database is locked", that is the known flake of issue #6: run again and say so in the report).

- [ ] **Step 5: Commit**

```bash
git add src/dartscorer/playlabels.py src/dartscorer/config.py src/dartscorer/record.py test_playlabels.py test_record.py
git commit -m "Play labels: the label file, filters, queue and click check"
```

---

### Task 2: The routes

**Files:**
- Modify: `src/dartscorer/webapp.py`
- Modify: `src/dartscorer/scorer.py:254` (the `start_in_thread` call)
- Test: `test_webapp.py`

**Interfaces:**
- Consumes: everything Task 1 produces; `Record.label_rows`, `Record.label_round`, `Record.session_exists`, `Record.get_dart`.
- Produces:

```python
def make_server(port=config.WEB_PORT, db_path=None, frames_dir=None, live=None,
                mapping=None, calibrated_at=None, labels_path=None) -> ThreadingHTTPServer
def start_in_thread(port=config.WEB_PORT, db_path=None, frames_dir=None, live=None,
                    mapping=None, calibrated_at=None)
# server.labels_path: labels_path, or playlabels.labels_path_for(server.db_path)
# server.mapping, server.calibrated_at
```

Routes (spec section 4):
- `GET /label` serves `labelpage.LABEL_PAGE` (Task 3). Until then serve a placeholder string defined in `webapp.py` with a `# replaced in Task 3` comment; Task 3 swaps the import in.
- `GET /api/label/rounds?filter=<name>&session=all|<id>`: both parameters required exactly once (400 otherwise, as `/api/stats` does); `session` must be `all` or digits (400); an unknown session id is 404; an unknown filter is 400.
- `GET /api/label/rounds/<id>`: `playlabels.round_view(...)`; unknown round 404.
- `POST /api/label/frames/<dart_id>`: body through the existing `_read_object`; unknown dart 404; `playlabels.save(...)`; answers `{"frame": entry}`.
- `main()` (the `dartboard` command) calls `playlabels.load_calibration()` and passes the result. The scorer passes `mapping=homography` and the mtime of `config.BOARD_HOMOGRAPHY_PATH` (or `None` if it cannot be read; never raise).

- [ ] **Step 1: Write the failing tests** in `test_webapp.py`, using the existing `server` fixture (one round: dart 1 `S9` with a frame, dart 2 `S9` flagged with no frame, dart 3 `S5` with no frame) and a second fixture `label_server` that adds frames to all three darts and a mapping where needed.

```python
def test_label_page_is_served(server)                       # 200, text/html
def test_label_rounds_lists_the_round(server)
    # filter=all&session=all -> rounds == [{"id": 1, "session_id": 1, "number": 1, "frames": 1, "done": 0}]
    # filter=unsure -> same round (dart 2 is flagged); filter=wrong -> []
@pytest.mark.parametrize("query", ["", "filter=all", "session=all", "filter=nope&session=all",
                                    "filter=all&session=x", "filter=all&filter=all&session=all"])
def test_label_rounds_bad_query_is_400(server, query)
def test_label_rounds_unknown_session_is_404(server)        # session=99
def test_label_round_detail_and_404(server)                 # frames dart_ids == [1]; frameless ids == [2, 3]; /rounds/99 -> 404
def test_round_never_carries_the_model_tip_outside_check(server)
    # GET the round: no "tip_x"/"tip_y" anywhere in the JSON text; label is None.
    # POST labelled tips [[2, 2]] width 8 height 8 -> frame.label.check.darts[0]["model"] == [10.0, 20.0]
    # GET again: the model tip appears only under "check"
def test_label_save_roundtrip_and_file(server)
    # POST labelled -> 200; the file <tmp>/play_labels.jsonl has one line with source "click";
    # rounds now report done 1; POST cleared -> label None, done 0; POST excluded -> state "excluded"
@pytest.mark.parametrize("body", [{"state": "nope"}, {"state": "labelled", "tips": [[9, 9]], "width": 8, "height": 8},
                                   {"state": "labelled", "tips": [], "width": 8}])
def test_label_save_bad_body_is_400(server, body)
def test_label_save_unknown_or_frameless_dart_is_404(server) # dart 99, dart 2
def test_label_save_needs_json(server)                       # text/plain -> 415
def test_label_routes_check_the_host(server)                 # a foreign Host on GET rounds and on POST -> 403
def test_label_does_not_touch_the_record(server)             # PRAGMA user_version and the darts rows are identical before and after a save
```

- [ ] **Step 2: Run them and see them fail**

Run: `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_webapp.py -q -k label`
Expected: failures with 404s.

- [ ] **Step 3: Add the routes and the wiring.**

- [ ] **Step 4: Run the tests**

Run: `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_webapp.py test_playlabels.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/dartscorer/webapp.py src/dartscorer/scorer.py test_webapp.py
git commit -m "Play labels: routes for the queue, a round and saving a frame"
```

---

### Task 3: The label page

**Files:**
- Create: `src/dartscorer/labelpage.py`
- Modify: `src/dartscorer/webapp.py` (serve `LABEL_PAGE`)
- Modify: `src/dartscorer/webpage.py` (Label tab, `l` key, `?session=&round=` on load, hint line)
- Test: `test_labelpage.py` (new), `test_webapp.py` (two tests)

**Interfaces:**
- Consumes: the four routes of Task 2 and `GET /api/darts/<id>/frame`, `GET /api/sessions`.
- Produces: `labelpage.LABEL_JS` (pure helpers, no DOM access, runnable in node), `labelpage.LABEL_SCRIPT`, `labelpage.LABEL_PAGE` (`<title>Label</title>`). Follow `overlaypage.py` for how a page is assembled from named strings and `test_overlaypage.py` for running helpers in node.

Pure helpers in `LABEL_JS`:

```js
toPicture(clientX, clientY, rect, natW, natH)  // -> [x, y] to 2 decimals, or null outside the picture
nearestTip(tips, x, y, reach)                  // -> index of the nearest tip within reach (picture px), or -1
startTips(frames, i)                           // -> {tips, carried}: the frame's own labelled tips (carried false),
                                               //    else the tips of the nearest earlier frame whose label state is
                                               //    "labelled" (carried true), else {tips: [], carried: false}
needsSave(frame, tips)                         // no label; or labelled and the tips differ; or excluded and tips.length > 0
enterAction(frame, tips, isLast, confirmed)    // "confirm" | "save" | "next-frame" | "next-round"
rowNotes(label)                                // -> [{kind: "ok" | "warn", text}] for a frame's row
```

`enterAction`: when `needsSave`, it is `"confirm"` if `frame.expected !== null && tips.length < frame.expected && !confirmed`, else `"save"`; when nothing needs saving, `"next-round"` if `isLast` else `"next-frame"`. After a save the page moves to the next frame unless it was the round's last frame, where it stays.

`rowNotes` for a labelled frame: one `ok` note with the largest error ("3 tips · worst 2.1 mm" when calibrated, in px otherwise); a `warn` per dart whose click lands in another bed ("click is in S1, the record says S20"), per dart with no click near it ("no click near dart 2 (S5)"), and when `check.expected !== null && check.tips !== check.expected` ("3 tips, the record expects 2"). Excluded: one `ok` note "skipped". No label: `[]`.

Page behaviour: spec section 5, all of it (layout, clicking, lens, carry forward, saving, after saving, keys, frame list, states). Details the spec leaves open are yours; these are fixed:
- Queue request on load and on a filter, session or "to do only" change; round request on moving to a round. No polling.
- The model's tips are drawn only from `label.check`.
- A carried tip and a tip clicked now look different; a saved frame's tips look different from unsaved ones.
- Keys are ignored while a form control has focus and when Ctrl, Meta or Alt is held (as `webpage.py` does).
- A failed save keeps the tips on screen and shows the error.
- The palette and font are the history page's (`--bg`, `--panel`, `--line`, `--fg`, `--dim`, `--amber`, `--green`, `--red`, `--blue`, the monospace stack); this page may be wider than 60rem.

History page (`webpage.py`): a third tab "Label" that goes to `/label`; key `l` does the same; loaded as `/?session=<id>&round=<number>` it opens that round (reuse `openRound` once the sessions have loaded, then drop the query from the address); the hint line names `l label`.

- [ ] **Step 1: Write the failing tests**

`test_labelpage.py` (node helper as in `test_overlaypage.py`, skipped without node):

```python
def test_page_is_self_contained()        # LABEL_SCRIPT in LABEL_PAGE; "<title>Label</title>"; no "http://" or "https://" other than the SVG namespace; no "setInterval"
def test_page_names_the_click_convention()   # "where the steel point enters the board" in LABEL_PAGE
def test_to_picture_scales_and_rounds()
    # rect {left: 10, top: 20, width: 1264, height: 1114}, natural 632x557:
    # (10, 20) -> [0, 0]; (642, 577) -> [316, 278.5]; (11, 20) -> [0.5, 0]; (9, 20) -> null; (1274, 20) -> null
def test_nearest_tip()                    # [[10, 10], [50, 50]]: (12, 11, 5) -> 0; (30, 30, 5) -> -1; (49, 49, 5) -> 1; [] -> -1
def test_start_tips_prefers_own_label_then_carries_forward()
    # frames [labelled [[1, 1]], no label, excluded, no label]: i=0 -> own, carried false;
    # i=1 -> [[1, 1]] carried true; i=3 -> [[1, 1]] carried true (the excluded one is passed over);
    # frames [no label] i=0 -> {tips: [], carried: false}; the returned tips are a copy
def test_needs_save()
    # no label, [] -> true; labelled [[1, 1]] vs [[1, 1]] -> false; vs [[1, 2]] -> true; vs [] -> true;
    # excluded vs [] -> false; excluded vs [[1, 1]] -> true
def test_enter_action()
    # unlabelled, expected 2, tips 1, not confirmed -> "confirm"; confirmed -> "save";
    # unlabelled, expected 2, tips 2 -> "save"; unlabelled, expected null, tips 0 -> "save";
    # unlabelled, expected 1, tips 3 -> "save"; labelled and unchanged, not last -> "next-frame"; last -> "next-round"
def test_row_notes()
    # calibrated check, two paired darts error_mm 0.8 and 2.1, agrees true -> [{ok, "2 tips · worst 2.1 mm"}]
    # uncalibrated, error_px 3.2 -> text ends "worst 3.2 px"
    # agrees false -> a warn naming both beds; click None -> a warn naming the dart;
    # tips 3 expected 2 -> a warn "3 tips, the record expects 2"; excluded -> [{ok, "skipped"}]; null -> []
```

`test_webapp.py`:

```python
def test_label_page_is_the_real_page(server)       # GET /label contains "<title>Label</title>"
def test_history_page_links_to_label(server)       # GET / contains "/label" and "l label"
```

- [ ] **Step 2: Run them and see them fail**

Run: `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_labelpage.py test_webapp.py -q`
Expected: collection error for `dartscorer.labelpage`.

- [ ] **Step 3: Write `labelpage.py`, serve it, and change the history page.**

- [ ] **Step 4: Run the tests**

Run: `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_labelpage.py test_webapp.py test_playlabels.py -q`
Expected: all pass.

- [ ] **Step 5: Look at it in a real browser.** The controller's dispatch names a ready-made throwaway record built from copies of real frames and how to serve it. Drive headless Chromium over the DevTools protocol (not `--screenshot`, which fires at the load event), move the pointer over a dart, click its tip, save, and take screenshots of: the page on an unlabelled frame with the lens over a dart; a frame opened with carried tips; a saved frame showing the check; the "nothing matches" state. Look at each screenshot yourself and fix what reads badly before reporting. Stop the server by its PID.

- [ ] **Step 6: Commit**

```bash
git add src/dartscorer/labelpage.py src/dartscorer/webapp.py src/dartscorer/webpage.py test_labelpage.py test_webapp.py
git commit -m "Play labels: the label page"
```

---

### Task 4: Play labels in the tip dataset

**Files:**
- Modify: `src/dartscorer/tipdata.py` (`_STEM_RE`, new `play_stem`)
- Modify: `scripts/build_tip_dataset.py`
- Modify: `scripts/eval_tip.py`
- Test: `test_tipdata.py`, `test_build_tip_dataset.py` (new; load the scripts with `importlib` as `test_backfill.py` does)

**Interfaces:**
- Consumes: the label file lines of spec section 1 through `playlabels.read_labels(path)`.
- Produces:

```python
# tipdata.py
def play_stem(taken_at: float, width: int, height: int) -> str
    # "YYYYMMDD_HHMMSS_mmm_play_WxH", local time, the layout of config.training_frame_stem;
    # parse_stem and stem_day accept it

# scripts/build_tip_dataset.py
def collect_play_frames(labels_path) -> tuple[dict, Counter]
    # {stem: {"w", "h", "darts": [{"tip_x", "tip_y", "segment"}], "boxes": [], "image": Path, "round": int}}
    # image = labels_path.parent / line["frame"]. Skip reasons, counted: "excluded by hand",
    # "image missing", "size changed" (the picture's real size differs from the stored one),
    # "tip outside image", "duplicate stem".
def round_groups(frames: dict) -> dict
    # stem -> group id: collected frames through tipdata.group_rounds as today, play frames by
    # their "round", in ids no collected group uses
# main(): --no-play, --labels PATH (default config.RECORD_LABELS_PATH); play frames join when the
# file exists; the report prints how many play frames were used and their skips; the early
# "No frames" exit happens only when both sources are empty.
# write_dataset links each picture under its own suffix.

# scripts/eval_tip.py
def image_paths(img_dir) -> dict[str, Path]     # stem -> picture, .png or .jpg
```

`eval_tip.py`: a dart whose `segment` is `None` counts for found, false detections, tip error and "model agrees with human click", and is left out of the three label-accuracy counts and of "End to end"; those lines use the number of found (respectively all) darts with a known segment as denominator, and the output says how many darts had no labelled segment when there are any.

- [ ] **Step 1: Write the failing tests**

`test_tipdata.py`:

```python
def test_play_stem_parses_back()
    # s = tipdata.play_stem(1796082569.069, 632, 557); "_play_632x557" in s;
    # tipdata.parse_stem(s) == (pytest.approx(1796082569.069, abs=1e-3), 632, 557); tipdata.stem_day(s) == s[:8]
```

`test_build_tip_dataset.py` (a helper writes an 8x6 JPEG under `tmp_path/frames/1/` and label lines to `tmp_path/play_labels.jsonl`):

```python
def test_play_frames_are_collected(tmp_path)
    # one labelled line, tips [{"x": 2, "y": 3, "segment": "S20"}, {"x": 5, "y": 1, "segment": None}], round_id 9
    # -> one frame: w 8, h 6, darts [{"tip_x": 2, "tip_y": 3, "segment": "S20"}, {..., "segment": None}],
    #    boxes [], round 9, image suffix ".jpg"; skipped is empty
def test_newest_line_wins_and_excluded_is_counted(tmp_path)       # labelled then excluded -> no frame, skipped["excluded by hand"] == 1
def test_play_frame_with_changed_size_is_skipped(tmp_path)        # stored 16x12 for the 8x6 picture -> skipped["size changed"] == 1
def test_play_frame_missing_picture_or_tip_outside(tmp_path)      # "image missing", "tip outside image"
def test_round_groups_keep_play_rounds_apart_from_collected(tmp_path)
    # two collected stems 1 s apart with accumulating points (one group), two play frames of round 9,
    # one play frame of round 10 -> three distinct group ids, the two round-9 stems share one
def test_write_dataset_links_a_play_picture_under_its_suffix(tmp_path)
    # write_dataset(out, frames, {"train": [stem], "val": [], "test": []}, "tipbox") ->
    # out/train/images/<stem>.jpg exists, out/train/labels/<stem>.txt has two lines,
    # tips.json frames[stem]["darts"][1]["segment"] is None
def test_pose_format_works_without_boxes(tmp_path)                # label_lines(rec, "pose") gives one line per dart
def test_eval_image_paths_reads_both_suffixes(tmp_path)           # a.png and b.jpg -> {"a": .../a.png, "b": .../b.jpg}
```

- [ ] **Step 2: Run them and see them fail**

Run: `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_tipdata.py test_build_tip_dataset.py -q`
Expected: `AttributeError` for `play_stem`, `collect_play_frames`, `round_groups`, `image_paths`.

- [ ] **Step 3: Make the changes** to the interfaces above. `main()` of each script must still run unchanged when there is no label file.

- [ ] **Step 4: Run the tests**

Run: `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_tipdata.py test_build_tip_dataset.py -q`
Expected: all pass.

- [ ] **Step 5: Commit**

```bash
git add src/dartscorer/tipdata.py scripts/build_tip_dataset.py scripts/eval_tip.py test_tipdata.py test_build_tip_dataset.py
git commit -m "Play labels: clicked play frames join the tip dataset"
```

---

### Task 5: Documentation and version

**Files:**
- Modify: `README.md` (a "Labelling play frames" subsection under "Training", and the project structure list)
- Modify: `CLAUDE.md` (a "Labelling play frames (0.7.0)" section after the stream overlay section; `playlabels.py` and `labelpage.py` in the layout; the two new test files in the layout and in the test command)
- Modify: `pyproject.toml` (`version = "0.7.0"`), `uv.lock` (run `uv lock`)

- [ ] **Step 1: Write the README subsection.** It says: play saves a frame per scored dart but only clicked tips are training data; open the Label tab (`uv run dartboard`, or the page the scorer serves); what each of the six filters picks, in the owner's terms; the click convention; the keys; that a whole round is offered because every tip in a picture must be clicked; where the labels go (`data/play_labels.jsonl`, append-only, safe to delete to start over) and that `build_tip_dataset.py` picks them up (`--no-play` to leave them out); that the check's millimetres and beds appear only for sessions since the last calibration.

- [ ] **Step 2: Write the CLAUDE.md section** as terse rules in the style of its neighbours: the label file and its states; per-frame bare points; the model's tip is withheld by the server until a frame is labelled; the record is never written; "unsure" is `flag_for`; play labels join the dataset by default; never read or write `data/` to try it (use `seed_record.py --db <a temporary path>` and `dartboard --db`).

- [ ] **Step 3: Bump the version and lock.**

Run: `uv lock && git diff --stat`
Expected: `pyproject.toml` and `uv.lock` change by the version only.

- [ ] **Step 4: Run the whole suite**

Run: `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_board.py test_tipdata.py test_boardfit.py test_record.py test_webapp.py test_recorder.py test_seed_record.py test_stats.py test_backfill.py test_boardfx.py test_preview_fx.py test_live.py test_overlaypage.py test_preview_overlay.py test_playlabels.py test_labelpage.py test_build_tip_dataset.py -q`
Expected: all pass (the issue #6 flake aside; report the exact counts).

- [ ] **Step 5: Commit**

```bash
git add README.md CLAUDE.md pyproject.toml uv.lock
git commit -m "Play labels: documentation, version 0.7.0"
```
