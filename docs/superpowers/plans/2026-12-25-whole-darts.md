# Whole darts in the scorer: implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `uv run scorer --darts PATH` scores with two models: a whole-dart model says which darts are there, the tip model says where the point is.

**Architecture:** A new pure module turns the two models' answers into one list of detections. `DartTracker` learns tails and a longer wait for a dart whose tip nobody can see. The detector holds the optional second model; the scorer only gains the option.

**Tech Stack:** Python, ultralytics YOLO (detect and pose), OpenCV, pytest.

**Spec:** `docs/superpowers/specs/2026-12-25-whole-darts-design.md`

## Global constraints

- Without `--darts` nothing changes: every existing test stays as it is and passes. The one exception is a test helper that must accept a new optional argument.
- Constants, in `config.py`, with these values: `WHOLE_CONF = 0.25`, `WHOLE_NMS_IOU = 0.95`, `WHOLE_SAME_TAIL_PX = 12.0`, `WHOLE_TWIN_TIP_PX = 8.0`, `WHOLE_TWIN_TAIL_PX = 25.0`, `WHOLE_PAIR_PX = 15.0`, `WHOLE_LONE_TIP_CONF = 0.6`, `WHOLE_LONE_APART_PX = 12.0`, `WHOLE_HIDDEN_FRAMES = 30`, `WHOLE_GUESS_PX = 30.0`.
- Nothing raises into the camera loop. A failure of the second model while running prints exactly one line and the tip model goes on alone.
- No new record column, no schema change, no new file format.
- Version 0.20.0. The repo is public: no real path, host or name in committed files.
- Tests need no model, camera, GPU or `data/`. Never run the scorer; drive `scorer.main()` through `run_loop` in `test_scorer.py`.
- Test command: `PYTHONPATH=$PWD/src TZ=UTC QT_QPA_PLATFORM=offscreen PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest <files> -q -p no:cacheprovider`
- Commits use an explicit pathspec and end with the one trailer line `Co-Authored-By: Claude & Lothrop (cycle.five@proton.me)`.
- Plain English in docstrings, comments and printed lines; short; no em dashes.

## Review focus

1. The same dart seen with its tip in one picture and without it in the next: one dart, never two.
2. A dart scored from a guess, whose real tip then shows 20 px away when the covering dart is pulled: not scored again.
3. Two darts in line, tail of one near the tip of the other: two darts.
4. The next dart nudges a scored covered dart, so that its tail and its guess both move a little at a time: still the same dart.
5. The second model fails in the middle of a round: scored darts stay, nothing is scored twice, one line.

---

### Task 1: One list from two models

**Files:** Create `src/dartscorer/wholedarts.py`, `test_wholedarts.py`. Modify `src/dartscorer/config.py`.

**Interfaces (produces):**

```python
class WholeDart(NamedTuple):
    tip: tuple[float, float]
    tail: tuple[float, float]
    conf: float
    bbox: tuple[float, float, float, float]

class Found(NamedTuple):
    tip: tuple[float, float]      # the tip model's point, or the whole-dart model's guess
    tail: tuple[float, float] | None
    conf: float                   # the tip's confidence when there is a tip, else the whole dart's
    bbox: tuple[float, float, float, float]   # the tip's box when there is a tip, else the dart's
    hidden: bool                  # no tip was seen: `tip` is a guess

def is_whole_dart_model(model) -> bool      # task "pose", one class "dart", two keypoints
def read(result) -> list[WholeDart]         # one ultralytics result; keypoint 0 tip, 1 tail
def one_each(darts: list[WholeDart]) -> list[WholeDart]
def combine(tips, darts, lone_conf=config.WHOLE_LONE_TIP_CONF) -> list[Found]
```

`tips` is what `yolo_detector.tips_from_result` returns: `(x, y, conf, bbox)`.

- [ ] **Step 1: Failing tests**, by hand-made points, one behaviour each:
  - `read`: two darts; no boxes; `keypoints` None; a result with boxes but an empty keypoint row leaves that one out.
  - `one_each`: strongest first; tails 11 px apart are one, 13 px are two; tips 7 and tails 24 px apart are one; tips 7 and tails 26 px are two; tips 9 and tails 20 px are two.
  - `combine`: a tip 14 px from the tip end pairs, 16 px does not; two tips and two darts pair nearest first, one to one (both orders of input); a dart without a tip is `hidden` with its own point; a lone tip at 0.6 counts, at 0.59 does not; a lone tip at 0.9 but 11 px from a point in the list does not, 13 px does; darts in line (tail of one 5 px from the tip of the other) stay two; no darts at all: only the sure tips; no tips at all: all hidden; `lone_conf=0.2` lets a weak lone tip in.
  - `is_whole_dart_model`: a stand-in object for each of: right, detect task, 62 classes, one keypoint; an object with nothing on it gives False, not an error.
- [ ] **Step 2: Run, see them fail.**
- [ ] **Step 3: Implement.** Pure functions; no import of ultralytics, OpenCV or the detector.
- [ ] **Step 4: Run, see them pass. Commit** `Whole darts: one list from two models`.

### Task 2: The tracker knows tails and waits for hidden tips

**Files:** Modify `src/dartscorer/yolo_detector.py` (`DartTracker` only). Create `test_darttracker_tails.py`.

**Interfaces:** Detection dicts may carry `"tail": (x, y)` and `"hidden": True`; both may be missing, as today. A confirmed dart keeps `"tail"` (or None) and has `"hidden"` (bool).

Rules:

- **Same dart.** Between a scored or removed dart and a detection the distance is the smaller of tip to tip and, when both have one, tail to tail; within `match_radius` they are the same. Where one of the two is `hidden` and one of them has no tail, tip to tip within `WHOLE_GUESS_PX` is enough. `confirmed_for`, `ignores`, `_claim` and `visible` all use this one measure, nearest first as today.
- **The tail follows.** Each time a scored or removed dart claims a detection with a tail, it takes over that tail.
- **Waiting.** A candidate goes on when the detection's tip is within `confirm_radius` of the candidate's, or their tails are. It remembers the tips that were seen and the guesses apart. The first seen tip replaces a guess as the candidate's place.
- **Confirming.** With `confirm_frames` seen tips (6): an ordinary dart, from the mean of the seen tips. Else after `WHOLE_HIDDEN_FRAMES` pictures in a row: `hidden`, from the mean of the seen tips if there are any, else of the guesses. After `score_fn`, a hidden dart's `confidence` is set to 0.0.
- `force` clears candidates that are the same dart by tip or tail.

- [ ] **Step 1: Failing tests:** each line of Review focus 1 to 4 as a sequence of pictures; a hidden dart is not scored at 29 pictures and is at 30; hidden for 10, then its tip for 6: scored at the sixth, from the seen tips only, not hidden; a gap of one picture starts the wait again; a removed hidden dart is not scored again while its guess wanders 10 px and its tail holds; a dart scored with no tail and then seen as a hidden one 20 px away is one dart; two real darts whose tips are 13 px apart, with tails 40 px apart, are two; `visible` counts a hidden scored dart whose tip is now seen elsewhere; confidence is 0.0 even when `score_fn` returns 0.9.
- [ ] **Step 2: Run, see them fail.**
- [ ] **Step 3: Implement.** Detections with neither key must take the same path with the same results as before.
- [ ] **Step 4: Run these and `test_scorer.py`, `test_tipdata.py`, `test_recorder.py` unchanged. Commit** `Tracker: a dart is known by its tail, a hidden tip waits`.

### Task 3: The detector asks both models

**Files:** Modify `src/dartscorer/yolo_detector.py` (`YOLODartDetector`, `_draw_tip_model`). Create `test_two_models.py`.

**Interfaces:** `YOLODartDetector(..., whole_weights=None)`; attributes `whole_weights: Path | None`, `whole_model` (None when not asked for, or after a failure).

- Loading: `whole_weights` missing on disk raises `FileNotFoundError` naming the path; a file that is not a whole-dart model, or a main model that is not the tip model, raises `ValueError` with one plain sentence. Nothing is loaded when it is None.
- Each picture: tips as today (edge phantoms dropped first), whole darts at `WHOLE_CONF` with `iou=WHOLE_NMS_IOU`, `one_each`, `combine`. A `hidden` one that `is_edge_artifact` (its own box, its own point's classification) is dropped. Detection dicts are today's, plus `tail` and `hidden`; a hidden one's `confidence` is 0.0.
- Failure while running: one line `whole darts: disabled (...); the tip model goes on alone`, `whole_model` becomes None, and the same picture is still answered from the tips.
- `force_dart`: with the second model, `combine(..., lone_conf=FORCE_DART_CONF)` on tips looked for at `FORCE_DART_CONF`; what is already scored or removed (by the tracker's own measure or by `pick_forced`'s radius) is out; the strongest dart with a tail wins, else the strongest lone tip.
- Debug picture: a thin line from tip to tail for every dart that has a tail; a hidden scored dart is drawn in the unsure colour; `settling...` as now.

- [ ] **Step 1: Failing tests** with stand-in models whose `predict` returns made-up results (monkeypatch `ultralytics.YOLO`): the loading errors; both models asked with the right confidence and iou; the dicts; the edge rule (cut off and beyond the rim out, cut off on the board in, beyond the rim but not cut off in); the failure, then ten more pictures with no further line; `force_dart`'s three choices; the debug drawing runs with a hidden dart and changes the picture.
- [ ] **Step 2: Run, see them fail. Step 3: Implement. Step 4: Run, with all `test_*.py`. Commit** `Detector: an optional second model for whole darts`.

### Task 4: `--darts`, the loop, the documents

**Files:** Modify `src/dartscorer/scorer.py`, `test_scorer.py` (helper: an optional way to run the loop on the real detector class with two stand-in models), `CLAUDE.md`, `README.md`, `pyproject.toml`, `uv.lock`. Create `test_scorer_whole_darts.py`.

- `--darts PATH`: "Path to a whole-dart model that decides which darts are there". A loading error prints `ERROR: ...` and exits 1 before the camera is opened. Prints `Whole darts: PATH`. The session's `model` is `TIP + WHOLE`; `model_kind` stays `tip`.
- The on-screen and printed marker of a hidden dart is the present `[?]`, and the printed line adds `tip hidden, place guessed`.

- [ ] **Step 1: Failing tests** through `run_loop`: a covered third dart is scored after 30 pictures, stored with `geo_confidence` 0.0 and `needs_review`; a tip that comes and goes gives one dart; two darts in line; a scored covered dart nudged by the next one; `x` on a hidden dart, which then stays gone; the second model failing half way (one line, the round goes on); the round ends when both see nothing, not when only the tip model does; the session's `model`; both loading errors; without `--darts` no second model is made.
- [ ] **Step 2: Run, see them fail. Step 3: Implement.**
- [ ] **Step 4: Documents.** `CLAUDE.md`: a section "Whole darts (0.20.0)" with the rules, the constants, what `hidden` means in the record, how the tracker knows a dart, that the model is not built, trained or published by any command yet; the module in the layout; the test files in the test command. `README.md`: the option in Live Scoring. Version 0.20.0 in both files.
- [ ] **Step 5: All `test_*.py`. Commit** `Scorer: --darts scores whole darts`.

### After the tasks (the controller, not an implementer)

- Whole-branch review.
- The real models over the saved pictures of sessions 66 to 69 and 71 through `YOLODartDetector`: the table in the spec must come out again.
- With the owner's yes and the scorer closed: train one whole-dart model on all usable pictures but session 71.
