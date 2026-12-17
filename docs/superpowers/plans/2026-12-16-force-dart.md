# Force a Dart Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `SPACE` in the scorer window records a dart the scorer missed: from the model's best low-confidence box, or typed by the owner when the model offers nothing.

**Architecture:** The detector gains one extra low-confidence look (`force_dart`) and the tracker a way to take a dart as confirmed at once (`force`). The record's existing "added dart" path gains a picture. The scorer's key loop wires them together and stops a forced-only round from ending itself.

**Tech Stack:** Python, ultralytics, OpenCV, SQLite, pytest. `uv` only.

**Spec:** `docs/superpowers/specs/2026-12-16-force-dart-design.md`

## Global Constraints

- No schema change. `record.SCHEMA_VERSION` stays 2.
- Nothing raises into the camera loop: recorder methods go through `_guard`; `force_dart` catches its own errors and returns `None`.
- Never run the scorer, never read or write anything under `data/`. Tests use `tmp_path`.
- Do not touch `collect.py` or anything in `old/`.
- A guess is never stored as a click: nothing writes `play_labels.jsonl` or `annotations.jsonl`.
- `config.FORCE_DART_CONF = 0.02`.
- Commit with an explicit pathspec. Every commit message ends with exactly this trailer and no other `Co-Authored-By` line: `Co-Authored-By: Claude & Lothrop (cycle.five@proton.me)`
- Tests: `QT_QPA_PLATFORM=offscreen uv run python -m pytest <files> -q`.

## Review Focus

- `SPACE` pressed when the round already holds three darts, or while a correction is being typed: nothing is recorded, one printed line (Task 3).
- `SPACE` on a board whose only low-confidence box is a dart already scored: it must go to the typed prompt, not score that dart twice (Task 1 `pick_forced` test).
- A typed dart has no tip: every place that reads `dart["tip"]` of a confirmed dart (tracker matching, both debug drawings, the non-debug markers in `scorer.py`, `log_detection`) must skip it (Tasks 1 and 3).
- First dart of a round forced, then nothing thrown for a while: the round must stay open (Task 3 `ends_on_empty` tests).
- ESC at the typed prompt after `SPACE`: nothing recorded, tracker count unchanged (Task 3: the tracker is only told after a valid ENTER).

---

### Task 1: Detector and tracker

**Files:**
- Modify: `src/dartscorer/config.py` (beside `SCORER_MATCH_RADIUS_PX`)
- Modify: `src/dartscorer/yolo_detector.py`
- Test: `test_tipdata.py`

**Interfaces:**
- Produces:
  - `config.FORCE_DART_CONF = 0.02`
  - `pick_forced(detections: list[dict], confirmed: Iterable[dict], match_radius: float) -> dict | None` (module function): the detection with the highest `yolo_confidence` whose `tip` is farther than `match_radius` from every confirmed dart that has a tip; `None` when there is none.
  - `DartTracker.force(det: dict) -> dict | None`: `None` when `count >= max_darts`. Otherwise sets `det["ordinal"] = count + 1` and `det["forced"] = True`, stores it in `confirmed`, drops any candidate within `confirm_radius` of its tip, returns `det`. `det["tip"]` may be `None` (a typed dart).
  - `DartTracker.has_seen_dart -> bool` (property): true when any confirmed dart lacks `forced`.
  - `YOLODartDetector.force_dart(frame) -> dict | None`: tip model only (`None` for the segment model). One `predict` at `config.FORCE_DART_CONF`, same detection dicts and the same `is_edge_artifact` filter as `process_frame`, then `pick_forced` against `tracker.confirmed.values()` with `tracker.match_radius`, then `tracker.force`. Any exception returns `None`.

- [ ] **Step 1: Write the failing tests** in `test_tipdata.py` (reuse its existing tracker helper and detection-dict style):

```python
def test_pick_forced_takes_strongest_box_that_is_not_a_scored_dart():
    from dartscorer.yolo_detector import pick_forced
    scored = [{"tip": (100, 100)}, {"tip": None}]
    dets = [{"tip": (104, 100), "yolo_confidence": 0.20},   # the scored dart again
            {"tip": (300, 200), "yolo_confidence": 0.05},
            {"tip": (400, 250), "yolo_confidence": 0.11}]
    assert pick_forced(dets, scored, 12)["tip"] == (400, 250)
    assert pick_forced(dets[:1], scored, 12) is None
    assert pick_forced([], scored, 12) is None

def test_force_confirms_at_once_and_is_not_reported_again():
    t = _tracker()            # the file's existing helper (confirm_frames=4)
    d = t.force({"tip": (50, 60), "tip_f": (50.0, 60.0)})
    assert d["ordinal"] == 1 and d["forced"] is True and t.count == 1
    for _ in range(6):
        assert t.update([{"tip": (51, 60)}]) == []

def test_force_refuses_a_fourth_dart_and_takes_a_dart_with_no_tip():
    t = _tracker()
    assert t.force({"tip": None})["ordinal"] == 1
    assert t.force({"tip": (10, 10)})["ordinal"] == 2
    assert t.force({"tip": (90, 90)})["ordinal"] == 3
    assert t.force({"tip": (200, 200)}) is None
    assert t.update([{"tip": (300, 300)}]) == []      # no crash on the tip-less dart
    assert t.confirmed_for({"tip": (10, 11)})["ordinal"] == 2

def test_has_seen_dart_is_false_until_the_model_finds_one():
    t = _tracker()
    assert not t.has_seen_dart
    t.force({"tip": None})
    assert not t.has_seen_dart
    for _ in range(4):
        t.update([{"tip": (70, 70)}])
    assert t.count == 2 and t.has_seen_dart

def test_force_drops_the_unsettled_candidate_it_replaces():
    t = _tracker()
    t.update([{"tip": (70, 70)}])
    t.force({"tip": (71, 70)})
    for _ in range(6):
        assert t.update([{"tip": (70, 70)}]) == []
    assert t.count == 1
```

Use the real name of the helper at `test_tipdata.py:381`.

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_tipdata.py -q`. Expected: the five new tests fail (ImportError / AttributeError).

- [ ] **Step 3: Implement.** In `DartTracker`, `confirmed_for` and step 1 of `update` skip confirmed darts whose `tip` is `None`. In `YOLODartDetector`, move the tip-model body of `process_frame` into `_tip_detections(self, frame, conf) -> list[dict]` and call it from both `process_frame` (with `self.conf`) and `force_dart`. `_draw_tip_model` skips a confirmed dart with no tip. Add `FORCE_DART_CONF` with a one-line comment.

- [ ] **Step 4: Run** the same command. Expected: all of `test_tipdata.py` passes.

- [ ] **Step 5: Commit** `git commit -m "Detector: force_dart and DartTracker.force" -- src/dartscorer/config.py src/dartscorer/yolo_detector.py test_tipdata.py`

---

### Task 2: Record and recorder

**Files:**
- Modify: `src/dartscorer/record.py` (`add_missed_dart`)
- Modify: `src/dartscorer/recorder.py`
- Test: `test_record.py`, `test_recorder.py`

**Interfaces:**
- Produces:
  - `Record.add_missed_dart(round_id, text, position=None, frame_path: str | None = None) -> dict`: stores `frame_path` on the new row. Existing callers unchanged.
  - `SessionRecorder.dart_typed(text: str, frame) -> int | None`: through `_guard`. Starts the round if none is open (same as `dart_scored`), saves the frame with `_save_frame`, calls `add_missed_dart(self._round_id, text, frame_path=...)`, sets `self.last_dart_id`, returns the id. A refusal (bad segment, full round) prints one `record: ...` line, returns `None` and leaves `last_dart_id` as it was. Validate the segment before starting a round or saving a frame, so a refusal leaves no empty round and no stray picture.

- [ ] **Step 1: Write the failing tests.**

`test_record.py`:

```python
def test_add_missed_dart_keeps_its_frame(tmp_path):
    rec = Record(tmp_path / "r.db")
    rid = rec.start_round(rec.start_session("w.pt", "tip"))
    d = rec.add_missed_dart(rid, "t20", frame_path="frames/s1/r1_1.jpg")
    assert d["frame_path"] == "frames/s1/r1_1.jpg"
    assert d["status"] == "added" and d["tip_x"] is None and d["model_segment"] is None
    assert rec.add_missed_dart(rid, "s1")["frame_path"] is None
```

`test_recorder.py` (uses the file's `make`, `peek`, `det`, `FRAME`):

```python
def test_dart_typed_records_an_added_dart_with_its_frame(tmp_path):
    rec, out = make(tmp_path)
    rec.start("w.pt", "tip")
    rec.dart_scored(det("S9"), FRAME)
    did = rec.dart_typed("t20", FRAME)
    assert did is not None and rec.last_dart_id == did and out == []
    darts = rec.current_round_darts()
    assert [d["segment"] for d in darts] == ["S9", "T20"]
    assert darts[1]["status"] == "added" and darts[1]["tip_x"] is None
    assert (tmp_path / darts[1]["frame_path"]).exists()

def test_dart_typed_starts_the_round_when_it_is_the_first_dart(tmp_path):
    rec, out = make(tmp_path)
    rec.start("w.pt", "tip")
    assert rec.dart_typed("m", FRAME) is not None
    assert [d["segment"] for d in rec.current_round_darts()] == ["MISS"]

def test_dart_typed_refusal_prints_one_line_and_changes_nothing(tmp_path):
    rec, out = make(tmp_path)
    rec.start("w.pt", "tip")
    first = rec.dart_scored(det("S9"), FRAME)
    assert rec.dart_typed("zz", FRAME) is None
    assert len(out) == 1 and out[0].startswith("record: ")
    assert rec.last_dart_id == first
    assert len(rec.current_round_darts()) == 1
    assert rec.dart_typed("d16", FRAME) is not None     # still working

def test_dart_typed_refused_as_first_dart_opens_no_round(tmp_path):
    rec, out = make(tmp_path)
    rec.start("w.pt", "tip")
    assert rec.dart_typed("zz", FRAME) is None
    assert rec.current_round_darts() == []
    assert not list((tmp_path / "frames").rglob("*.jpg"))

def test_dart_typed_is_silent_when_the_record_is_disabled(tmp_path):
    rec, out = make(tmp_path)
    assert rec.dart_typed("t20", FRAME) is None          # never started
```

Check the stored `MISS` spelling and where frame paths are relative to against the existing tests in the same file, and match them.

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_record.py test_recorder.py -q`. Expected: the new tests fail.

- [ ] **Step 3: Implement** the two changes.

- [ ] **Step 4: Run** the same command plus `test_webapp.py`. Expected: all pass (ignore the known flake `test_two_threads_open_a_part1_database_together`, issue #6; rerun once if it fires).

- [ ] **Step 5: Commit** `git commit -m "Record: an added dart can keep its picture; recorder.dart_typed" -- src/dartscorer/record.py src/dartscorer/recorder.py test_record.py test_recorder.py`

---

### Task 3: Scorer key, round-end rule, docs, version

> Note: the round of forced or typed darts is ended by hand with `p` (it waits for an empty board), not `r`; see the design doc.

**Files:**
- Modify: `src/dartscorer/scorer.py`
- Create: `test_scorer.py`
- Modify: `pyproject.toml` (version `0.11.0`), `CLAUDE.md`, `README.md` if it lists scorer keys

**Interfaces:**
- Consumes: `detector.force_dart(frame)`, `detector.tracker.force(det)`, `detector.tracker.has_seen_dart`, `recorder.dart_typed(text, frame)`, `recorder.dart_scored(det, frame)` (Tasks 1 and 2).
- Produces (module functions in `scorer.py`, so they can be tested without a camera):
  - `ends_on_empty(dart_count: int, has_seen_dart: bool) -> bool`: `dart_count > 0 and has_seen_dart`.
  - `typed_det(text: str) -> dict | None`: `None` when `apply_correction` refuses; otherwise a detection dict with `tip: None`, `yolo_confidence: 0.0`, `confidence: 0.0`, `geo_agrees: True`, `classification: None`, `yolo_class: "typed"`, plus `segment`, `score`, `label` from `apply_correction`.
  - `force_refusal(state_is_waiting: bool, dart_count: int, typing: bool) -> str | None`: the reason `SPACE` does nothing, or `None` when it may go ahead. Three reasons: typing a correction, round already holds three darts, darts are waiting to be pulled.

- [ ] **Step 1: Write the failing tests** in `test_scorer.py` (set `QT_QPA_PLATFORM` to `offscreen` before importing, as `test_recorder.py` does):

```python
def test_ends_on_empty_only_when_the_model_found_a_dart():
    assert not scorer.ends_on_empty(0, False)
    assert not scorer.ends_on_empty(2, False)     # forced darts only
    assert scorer.ends_on_empty(1, True)

def test_typed_det_has_no_tip_and_the_typed_segment():
    d = scorer.typed_det("t20")
    assert d["segment"] == "T20" and d["score"] == 60 and d["tip"] is None
    assert d["yolo_confidence"] == 0.0
    assert scorer.typed_det("m")["score"] == 0
    assert scorer.typed_det("zz") is None

def test_force_refusal_reasons():
    assert scorer.force_refusal(True, 0, False) is None
    assert scorer.force_refusal(True, 2, False) is None
    assert scorer.force_refusal(True, 3, False)
    assert scorer.force_refusal(False, 3, False)
    assert scorer.force_refusal(True, 1, True)

def test_log_detection_takes_a_dart_with_no_tip(tmp_path, monkeypatch):
    monkeypatch.setattr(scorer.config, "LOG_FILE", tmp_path / "log.csv")
    d = scorer.typed_det("d16")
    d["ordinal"] = 1
    scorer.log_detection(d)
    assert "D16" in (tmp_path / "log.csv").read_text()
```

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_scorer.py -q`. Expected: fail.

- [ ] **Step 3: Implement the three functions** and make `log_detection` write empty tip cells when `det["tip"]` is `None`.

- [ ] **Step 4: Wire the loop** in `main()`:

  - Pull the body of `for det in new_darts:` (console line, review, game score, `recorder.dart_scored`, `fx_dirty`, `log_detection`) into a local helper so a forced dart with a box goes through the same code; a forced dart's console line and `last_score_label` carry the word `forced`.
  - `SPACE` (key 32), outside typing mode: `force_refusal(...)`; on a reason, print it. Otherwise `det = detector.force_dart(frame)`. With a det: the helper above. Without: keep `frame.copy()` as the pending picture, set `typing = ""` and a flag that this typing is a new dart, not a correction.
  - Typing mode, ENTER, new-dart flag set: `det = typed_det(typing)`; invalid keeps the prompt open with the existing "is not a segment" line. Valid: `detector.tracker.force(det)`, console line, `game.add_score`, `recorder.dart_typed(typing, pending_frame)`, `log_detection`, `fx_dirty = True`, and `review = {"det": det, "index": ..., "status": "typed"}` so `y`/`n` do not offer themselves on a dart the owner just typed. ESC clears the flag and the pending picture and records nothing.
  - The typing branch must still work when `review is None` (first dart of the session typed). The on-screen hint for a new dart reads `missed dart: {typing}_   ENTER=record ESC=cancel`.
  - Both empty-frame branches (WAITING with darts, WAITING_FOR_REMOVAL) count empty frames only when `ends_on_empty(detector.round_dart_count, detector.tracker.has_seen_dart)`.
  - After a forced dart brings the count to 3 the existing `>= 3` check moves to WAITING_FOR_REMOVAL on the next frame; leave that as is.
  - Status line: when the round has darts and `not has_seen_dart`, append ` | r = darts pulled`.
  - Non-debug marker loop (`for ordinal, dart in detector.confirmed_darts.items()`): skip a dart with no tip.
  - Start-up key help, wherever the scorer prints its keys: add `SPACE = record a dart the scorer missed`.

- [ ] **Step 5: Run the whole suite** with the command in `CLAUDE.md` "Key commands", adding `test_scorer.py`. Expected: all pass (issue #6 flake aside).

- [ ] **Step 6: Docs and version.** `pyproject.toml` to `0.11.0` (run `uv lock` if the lock file records the version). `CLAUDE.md`: a short section "Forcing a missed dart (0.11.0)" stating the key, the two paths, that a forced dart's mark is `yolo_confidence` below `YOLO_DEFAULT_CONF`, that a typed one is `added` with a frame and no tip, and the round-end rule; add `test_scorer.py` to the layout list and the pytest command. `README.md`: the key, where scorer keys are listed, if they are.

- [ ] **Step 7: Commit** `git commit -m "Scorer: SPACE records a dart the scorer missed (0.11.0)" -- src/dartscorer/scorer.py test_scorer.py pyproject.toml uv.lock CLAUDE.md README.md` (drop paths that did not change).
