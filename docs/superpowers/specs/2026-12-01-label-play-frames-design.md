# Labelling play frames: design

Date: 2026-12-01. Target version: 0.7.0.

## What was asked

The owner asked whether normal play captures data usable for refining the tip
model. It captures a clean frame, the model's tip and the review status of
every scored dart, but none of it is training data: the tip dataset is built
only from clicked tips, and the play record holds the model's own guesses.

The owner then asked for a tool to "go back through the play data" and click
the tips, with filters: "just failure frames, or low confidence frames", "ones
that were low confidence and then told it was right", "ones that were low
confidence and told it was wrong", "basically anything with a human correction
already those are probably pretty valuable", and "it could also just go
through all the data without clicks not filtered at all". They chose a view in
the history page over an OpenCV window, and gave the go-ahead to build it
through to completion.

## What exists

- `collect label` steps through unlabelled captures in `data/v3/` and wants a
  typed segment per dart. It does not read the play record.
- `find_mislabels.py --browse` and `label_analyzer.py` browse the old 62-class
  training set.
- The history page lists play darts with frames, status and the unsure flags,
  and can confirm, correct, delete, restore and add a dart. No clicking.
- `build_tip_dataset.py` reads `data/v3/annotations.jsonl` (`source: click`
  only), needs a PNG and a 62-class label file per frame, and names frames
  `YYYYMMDD_HHMMSS_mmm_raw_WxH`.

## Goals

- Click the true tip of every dart in a saved play frame, from a browser.
- Choose what to go through by filter, newest first.
- Clicked play frames become tip training data with no further steps.
- After a frame is saved, show how far the model's tip was from the click.

## Non-goals

- Retraining, or measuring a new model: `train --tip` and `eval_tip.py` stay
  the tools for that.
- Editing the record from the label page. A link opens the round in History.
- Labelling frames the scorer never saved (a missed last dart has no frame).
- A filter on the detector's own confidence (`yolo_confidence`). "Unsure"
  means the flags the history page already shows.

## Anti-goals

- A model guess must never be stored as a click. There is no "accept the
  model's tip" action, and the model's tip for a dart is sent to the page only
  inside the check of a saved frame that shows that dart, which means a person
  has already clicked it there.
- Nothing here may write to the dart record or change its schema.
- A labelling failure must never reach the camera loop.

## Approaches

1. **A page beside the history page, labels in a file (chosen).** A new page
   at `/label`, reached from a third tab, served by the same server. Labels go
   in an append-only JSONL file beside the record, one line per saved frame,
   in the spirit of the collector's `annotations.jsonl`. The record is not
   touched, the file can be read, diffed or thrown away, and the dataset
   builder reads it without opening the database.
2. **A third view inside the history page's script.** The owner's words. The
   history page rebuilds its whole document on every render and polls once a
   second, which would fight an image with a zoom lens under the pointer. A
   separate page behind the same tab strip looks the same to the owner.
3. **Labels in the record (a new table, schema version 3).** Queries would be
   simpler, but it puts a migration on the owner's irreplaceable play history
   for data that is not about scoring, and the migration path has an open
   flake (issue #6).
4. **An OpenCV window.** Offered and declined by the owner.

## 1. Labels are per frame

A saved frame shows every dart on the board at that moment, and a training
frame needs every tip in it. So the stored fact is "this frame has these
tips", a list of points, with no dart identity. This also covers the cases the
record does not know about: a dart the model missed can simply be clicked, and
a dart that fell out is simply not clicked.

A frame is identified by the dart whose frame it is (`darts.frame_path`).

File: `<record directory>/play_labels.jsonl` (`data/play_labels.jsonl` for the
real record, beside the database for `dartboard --db`). Append-only; the
newest line for a `dart_id` wins. One line:

```json
{"dart_id": 812, "round_id": 301, "session_id": 14,
 "frame": "frames/14/r7_1796082569069.jpg", "taken_at": 1796082569.07,
 "width": 632, "height": 557, "state": "labelled",
 "tips": [{"x": 301.4, "y": 220.9, "segment": "S20"}, {"x": 188.0, "y": 402.5, "segment": null}],
 "source": "click", "timestamp": 1796090000.1}
```

- `state`: `labelled` (tips may be empty: a frame with no darts in it),
  `excluded` (cannot be labelled: a hand in shot, a dart half out) or
  `cleared` (back to unlabelled).
- `width`, `height`: the picture's natural size as the page saw it.
- `taken_at`: the dart's `created_at`.
- `segment`: filled by the server at save time (section 3); `null` when
  unknown.
- `source` is always `click`.

## 2. What to go through

A filter picks darts; the queue is the rounds holding at least one picked
dart, newest first (session, then round number, descending), leaving out
rounds with no saved frame. Every frame of a queued round is offered, because
tips carry forward through a round.

| Filter | Owner's words | A dart matches when |
|---|---|---|
| `all` | "all the data ... not filtered at all" | always |
| `reviewed` | "anything with a human correction already" | status is not `unreviewed` |
| `wrong` | "failure frames" | status is `corrected`, `deleted` or `added` |
| `unsure` | "low confidence frames" | it has a flag (`record.flag_for`) |
| `unsure_right` | "low confidence and then told it was right" | flag and status `confirmed` |
| `unsure_wrong` | "low confidence and told it was wrong" | flag and status `corrected` or `deleted` |

Scope: every session, or one session. The page can hide rounds that are
already done (every frame labelled or excluded); that is on by default.

## 3. The check after saving

When a frame is saved as `labelled`, the server compares the clicks with the
record's darts that should be in the picture: darts of the same round with a
model tip, not deleted, with an id no greater than the frame's dart. Clicks
and model tips are paired nearest-first, within
`config.LABEL_MATCH_MAX_FRAC` (0.06) of the picture width.

For each such dart the check gives the model's tip, the paired click (or
none), the distance in pixels, and, when the calibration applies, the distance
in millimetres on the board, the segment the click lands in, and whether that
agrees with the record's current segment. Clicks paired with no dart are
listed as extra. It also gives the number of tips and the number the record
expects in the picture: the dart's position for a live dart, unknown for a
deleted one.

The calibration applies when a board mapping is loaded and the session started
after the calibration file was last written (the rule the board-position
backfill uses). Otherwise the millimetre and segment parts are absent.

A stored tip's `segment` is the paired dart's current segment when that dart's
status is `confirmed` or `corrected`, else `null`.

The check never blocks a save. It is computed on request and never stored,
apart from `segment`.

## 4. Routes

All behind the existing Host check, JSON in and out, loopback only.

- `GET /label`: the page.
- `GET /api/label/rounds?filter=<name>&session=all|<id>`:
  `{"filter", "rounds": [{"id", "session_id", "number", "frames", "done"}],
  "counts": {"rounds", "frames", "labelled", "excluded"}}`. Unknown filter or
  session value: 400. Unknown session id: 404.
- `GET /api/label/rounds/<id>`: one round:
  `{"id", "session_id", "number", "started_at", "calibrated",
  "frames": [...], "frameless": [...]}`. A frame entry carries the dart's
  `dart_id`, `position`, `status`, `segment`, `name`, `model_segment`,
  `model_name`, `flag`, `expected`, and `label`: `null`, or
  `{"state", "tips": [[x, y], ...], "timestamp", "check"}`. It does not carry
  `tip_x`/`tip_y`: the model's tip appears only inside `check`. Frames are in
  capture order (dart id). `frameless` lists live darts with no frame
  (`dart_id`, `position`, `name`, `status`). Unknown round: 404.
- `POST /api/label/frames/<dart_id>` with
  `{"state": "labelled", "tips": [[x, y], ...], "width": W, "height": H}`,
  `{"state": "excluded"}` or `{"state": "cleared"}`. Answers `{"frame": <the
  frame entry>}`. 404 for an unknown dart or a dart with no frame. 400 for a
  bad state, more than 12 tips, a tip that is not two finite numbers inside
  the picture, or a missing or absurd size.
- The frame picture is the existing `GET /api/darts/<id>/frame`.

## 5. The page

A separate document (`labelpage.py`) in the history page's palette and type,
with the same tab strip: History and Stats link back to `/` and `/#stats`,
Label is this page. The history page gains the Label tab (and `l`), and opens
a given round when loaded as `/?session=<id>&round=<number>`.

Layout: a bar with the filter chips, the session picker, the "to do only"
toggle and progress ("round 12 of 340 · 31 frames labelled · 4 skipped");
below it the picture, as large as fits up to twice its natural size, with the
zoom lens and the round's frame list beside it.

- **Clicking.** A click adds a tip at the pointer, in picture pixels to two
  decimals. A right-click removes the nearest tip within reach. `z` removes
  the last one added.
- **Zoom lens.** A fixed panel showing the picture around the pointer at six
  times, with a crosshair and any tips in view. The click convention is
  printed under it: where the steel point enters the board, not the end of
  the barrel.
- **Carry forward.** A frame with no label opens with the tips of the nearest
  earlier labelled frame of its round, drawn differently from tips clicked
  now. Nothing is saved until the owner saves.
- **Saving.** Enter or Space saves the frame if it is unlabelled or changed,
  then moves to the next frame. After the last frame of a round it stays, so
  the check is readable; Enter again goes to the next round. A frame with no
  tips, or with fewer than the record expects, asks once and saves on a
  second Enter. A held key does not repeat a save, a skip or a clear, and
  nothing is saved while the picture is still loading.
- **After saving.** The model's tips are drawn in amber with a line to the
  paired click, and the frame's row reads the result: distance, and a warning
  when the click lands in a different bed than the record says, when a dart
  has no click near it, or when the count differs from what the record
  expects.
- **Other keys.** `x` exclude and move on, `u` clear the label, arrows or
  `j`/`k` next and previous frame, `n`/`p` next and previous round, `o` open
  the round in History, `h` History, `s` Stats.
- The frame list shows each frame's dart (position, name, status, what the
  model called it when that differs, the flag), its label state, and the
  frameless darts as a note ("added by hand, no frame of its own: click it in
  the later frames").
- States: loading, nothing matches the filter, everything in the filter is
  done, the frame file is missing (it can only be excluded), the server cannot
  be reached, a save failed (the tips stay on screen).
- No polling. No external requests.

## 6. Into the tip dataset

`build_tip_dataset.py` reads the play labels as a second source, by default,
when the file exists (`--no-play` leaves them out, `--labels PATH` points
elsewhere).

- A frame is used when its newest line is `labelled`, the picture exists, its
  real size equals the stored `width` and `height`, and every tip is inside
  it. Skips are counted by reason, as for the collected frames.
- Stems are `YYYYMMDD_HHMMSS_mmm_play_WxH` from `taken_at`; `tipdata` accepts
  `play` beside `raw` and `undistort`, so the day holdout and `eval_tip.py
  --from` work unchanged.
- Rounds come from `round_id`, exactly; they are not guessed from timing.
- The picture is linked under its own suffix (play frames are JPEG).
- `eval_tip.py` reads either suffix. A dart whose `segment` is `null` still
  counts for found, false detections and tip error, but is left out of the
  scoring-accuracy lines, whose denominators become the darts with a known
  segment.

## Constraints

- Standard library only in `webapp.py`; the board mapping is handed to the
  server (`make_server(..., mapping=None, calibrated_at=None,
  labels_path=None)`). The scorer passes its own; `dartboard` loads it, and
  runs without the calibrated parts if that fails.
- The label file is written with one append per save, under a lock.
- Never run the scorer, open a camera, or read or write under `data/` to
  build or look at this. Tests and previews use temporary directories.
- `uv` only. No web fonts, no CDN.

## Testing

- Pure Python: reading and reducing the label file, the six filters, the
  queue, validation, the check with and without a calibration.
- Routes: the happy paths, every 400 and 404 above, the Host check, and that
  a round's frames never carry the model's tip outside `check`.
- Page: its pure helpers run in node (pointer to picture pixels, carry
  forward, nearest tip, what Enter does next), plus self-containment.
- Dataset: play frames join the build, skips by reason, exact round groups,
  the `play` stem, and the evaluation with unknown segments.
- Looked at in a real browser on a throwaway record made from copies of real
  frames, including a click, a save and the check.

## Designer's calls (not the owner's words)

- A separate page rather than a view in the history page's script.
- Labels in a file, not in the record.
- Labels per frame as bare points.
- "Unsure" is the existing flags; the detector's confidence is not a filter.
- The model's tip is withheld by the server, not only hidden by the page.
- Newest first.
- Play labels join the dataset build by default.

## Left to the builder

- The lens and marker drawing, exact sizes and wording.
- How the page keeps its place in the queue across a filter change.
- The names of private helpers.

## After the build (2026-12-01)

Checked by running it:

- A label saved through the route comes out of the dataset builder, `tips.json`
  and the evaluation's counting with every tip and segment intact.
- The record's schema version and rows are identical before and after saves.
- The page was driven in headless Chromium on a throwaway record made from
  copies of real frames: clicking, the lens, carry forward, saving, the check,
  a failed save, moving on while a save is in flight, two quick filter
  changes, a held Enter.
- The final review found that a held Enter labelled every frame left in the
  queue, most of them empty. The page now ignores a repeating key for save,
  skip and clear, and asks before saving a frame with no tips.

Known gaps, left as they are:

- A stored tip's `segment` is fixed when the frame is saved. A correction made
  in History afterwards is not reflected until the frame is saved again. Only
  the evaluation's label-accuracy lines read it.
- A check on a later frame of a round carries the model's tips for the earlier
  darts even when their own frames are unlabelled. Those darts were clicked in
  the later frame first, and the page draws a check only on its own frame.
- Reading the label file costs about 0.2 s per request at 30,000 labelled
  frames, in the scorer's process. A cache keyed on the file's size and
  modification time would remove it.
- The evaluation's counting with unknown segments has no test of its own; it
  sits inside `main()`, which needs a model.
- The evaluation judges play frames from every session against the current
  calibration; `--from` keeps it to sessions since the last one.
- A frame the scorer never saved cannot be labelled, so a missed last dart of
  a round stays out of the training data.
- "Unsure" does not look at the detector's own confidence.
- Nobody has used the page on the real record yet.
