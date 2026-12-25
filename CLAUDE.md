# Dartscorer — AI Context

## What this is

A personal dart scoring system. A webcam watches a dartboard, a YOLO model finds each dart tip, and the board homography turns the tip into a score. An older 62-class model that predicts the segment directly is kept as a fallback.

## Current state (April 2026)

- **All tooling is built** — calibration, data collection, training, inference, scoring
- **Data collection is in progress** — the user is actively collecting YOLO training data
- **YOLO model training in progress** — need ~50+ labeled frames for *each class* (the rarer ones around still around 20.)
- **Audio dart classifier is trained** (100% F1 on 145 samples) but video trigger is preferred
- **Board homography works** — rotation bug fixed, calibrated in cropped space, good segment guesses.
- **Collection UI is streamlined** — throw 3, click 3 tips, pull darts, repeat

## Two models (November 2026)

- **Tip model** (preferred): 1 class, "dart". Trained on small boxes centred on the exact tip clicks in `data/v3/annotations.jsonl`; geometry does the scoring. Dataset in `data/tip/`, weights in `runs/tip/darttip/`. Survives camera moves — only the homography needs recalibrating.
- **Segment model** (fallback): 62 classes. Measured on frames from after its training and a moved camera it scored ~73% end to end, because it learns "this spot = D16" for one camera position.
- Weights are named in `config.py` (`TIP_WEIGHTS_PATH`, `SEGMENT_WEIGHTS_PATH`). Never select weights by file time.
- Validation numbers only count if the split is by round: a dart appears in every later frame of its round. `tipdata.group_rounds` does this for both datasets.
- **In `annotations.jsonl` only clicked tips are training data** (play frames may also carry automatic labels, in the train split only: see "Automatic labels"). Every record there carries `source`: `click` (a person clicked every tip) or `model` (an accepted prediction, which stores the model's box centre, not the tip). `build_tip_dataset.py` uses `click` only. Records from before November 2026 have no `source` and are excluded: a tip model trained on them (kept in `runs/tip/darttip_mixed_labels`) predicted two spots per dart and scored ~67% end to end.
- Click convention: where the steel point enters the board, not the end of the barrel. The collector shows a zoom inset for this.
- `collect` is click-only by default; `--assist` re-enables model pre-labelling.
- The scorer ignores a tip-model box that is cut off by the picture's edge and lies beyond the board's rim (`yolo_detector.is_edge_artifact`, `BOARD_RIM_RADIUS_MM`, `EDGE_BOX_MARGIN_PX`): where the crop cuts through the rim the model sees a dart on an empty board, and the scorer recorded one-miss rounds. Confidence does not separate these from real darts, and padding the picture moves the phantom and weakens real darts; do not try either again. A cut-off box on the board (top of the number ring) is a real dart and is kept. `eval_tip.py` does not apply this.

## The dart record (November 2026)

- `data/dartscorer.db` (SQLite, WAL) is the source of truth for scored darts. The scorer only writes to it; the history page (`dartboard`) edits it. `model_segment` is the model's original call and is never overwritten; corrections go in separate columns.
- `data/verified.jsonl` is retired; `y`/`n` in the scorer now edit the record.
- Frames for the history page live in `data/frames/`. A dart with no frame shows "no frame".
- The server binds loopback only, checks the Host header, and takes POSTs as `application/json` only. A record or web failure must never raise into the camera loop.
- The board effects are drawn from the record's current round: read every `config.FX_REFRESH_SECONDS` (and right after a dart, `y` or a correction). The same read, the scorer's only one, also drives the dart tracker (see "Removing a false dart"). The effects are drawn on the display copy, never on the frame saved to the record.
- `BoardFX` never raises: on its first internal failure it prints one `board effects: disabled (...)` line and becomes a no-op; a failed record read prints one `record: ...` line and does not stop writing.
- Statistics (`stats.py`, `GET /api/stats?scope=all|session:<id>|day:YYYY-MM-DD`, the page's Stats view) are computed per request from the record and never stored.
- Schema version is `PRAGMA user_version`; migrations live in `record.py`. Board positions (`board_x_mm`, `board_y_mm`) are millimetres from the board centre, y down. `uv run python scripts/backfill_board_positions.py [--dry-run] [--db PATH]` fills them for darts recorded before 0.4.0 (only sessions started after the calibration file was last written). Never run it bare in tests: its default target is the real record.
- Demo data: `scripts/seed_record.py` writes `data/demo/demo.db` (refuses the real record). Try it with `seed_record.py --live` plus `dartboard --db data/demo/demo.db --port 8799`.

## The stream overlay (0.6.0)

- `uv run scorer` also serves the live page (which it opens) and the overlay: `/overlay` (board page), `/overlay/score` (scoreboard), plus `/overlay/stream.mjpg`, `/overlay/ping.gif`, `/api/overlay/events` and `/api/overlay/geometry`. `--no-web` turns it off with the live and history pages. `uv run dartboard` serves the pages without a hub; stream, events and geometry answer 503.
- `LiveHub` (`live.py`) never raises into the camera loop: on its first internal failure it prints one `overlay: disabled (...)` line and becomes a no-op. It JPEG-encodes the picture only while a stream viewer is connected.
- The published picture is the clean cropped frame, taken right after the crop; nothing is drawn on it and the saved frame is the same one.
- The state is a full snapshot every time, never a delta; the pages diff consecutive snapshots to decide what to animate. A changed `build` makes a page reload itself.
- The lights follow the record: the scorer reads the round once per refresh and gives the same list to `BoardFX` and to the hub. `--no-fx` drops only the OpenCV effects.
- Framed by one of our own pages, the board page closes its state and picture connections while its tab is hidden (0.17.0, see "The live page").
- Every page animation is a seekable CSS animation, because `still=<ms>` screenshots (the page treats the first state as just happened and freezes at that many ms) are how the look is reviewed. No hand-rolled timer loops.
- No external requests: no web fonts, no CDN. Fonts are Fira Sans Compressed/Condensed with local fallbacks.
- The board page cuts the picture a little inside the board's rim (geometry `edge` and `feather`, an SVG mask built in the page's set-up step) so the wall in the corners is transparent; `mask=off` turns it off. The cut and soft edge are `OVERLAY_BOARD_EDGE_MM` and `OVERLAY_EDGE_FEATHER_MM` in `config.py`; the lights are not masked.
- The board page shows the board head on (0.13.0): the geometry carries `flat` (`size`, and `matrix`, a row-major 3x3 from picture pixels to a square `size` wide centred on the bull, 20 up, reaching `OVERLAY_BOARD_EDGE_MM` plus the feather; `live._flat` fits it to the whole mapping with `cv2.findHomography`). The page sets it as one `matrix3d` on `#plane`, which holds the picture and the three light layers at the picture's own pixel size, so picture and lights are warped together and stay aligned; the scale to the window is folded into the matrix in `fitPlane` (at set-up and on `resize`). The landing ring, the points and the round total are outside the plane (`#decor`, `#totals`) and drawn upright, placed through `toView`. `flat=off`, or a geometry with no `flat`, shows the picture as the camera sees it. Known limits: darts stand out of the board's face and look stretched; one matrix cannot undo the lens term, so rings are up to about 2 mm off round (the lights still sit on the picture); where the board runs out of the camera's picture the disc has a straight cut. Nothing changes in the scorer's picture, the saved frame or the stream.
- The board page shows the whole picture, as large as its window allows and centred (`--ar`, set in the set-up step). The picture's shape changes with every new crop and the browser source's does not: a page laid out to the window's width alone cut the bottom off after a re-crop (0.10.3).
- `obs/board.html` and `obs/scoreboard.html` are the files for OBS's "Local file" option: a transparent shell that probes `/overlay/ping.gif` once a second, frames the real page once, and stops probing. The port is `const PORT` at the top. They pass their own query string on, but "Local file" in OBS takes a path, so a parameter needs the file given as a `file:///...?total=off` URL (untick "Local file"). Not yet tried inside OBS; the fallback is the plain URL plus "Refresh browser when scene becomes active".
- `scripts/preview_overlay.py` serves the real pages from a real hub with no camera and never the real record. To arrange the OBS scene: `uv run python scripts/preview_overlay.py --port 8766 --loop` with the scorer stopped.
- Never run the scorer or touch `data/` to look at the overlay; use the preview with a copy of a frame.

## Labelling play frames (0.7.0)

Superseded by "Dart labels (0.12.0)" below. What still holds from 0.7.0:

- `play_labels.jsonl` (`<record directory>/play_labels.jsonl`, `config.RECORD_LABELS_NAME`) is the old per-picture label file: a list of bare tip points per frame, no dart identity, states `labelled` / `excluded` / `cleared`, newest line per `dart_id` wins. **Nothing writes it any more**; `playlabels.py` keeps only `read_labels`, `append_labels`, `matches` and the filter names, `_pair`, `_segment_at`, `_is_calibrated`, `load_calibration`, `labels_path_for`. It is never deleted.
- `read_labels` skips a `labelled` line without a string `frame`, a numeric `taken_at` and an integer `round_id`.
- The filters `all`, `reviewed`, `wrong`, `unsure`, `unsure_right`, `unsure_wrong` come from here (`record.flag_for`; "unsure" is the existing flags, not `yolo_confidence`); 0.12.0 adds `unlabelled`.
- The Label page's old per-frame editor, its `keyAction`, its letter keys, the `l`-to-`h`/`s`/`o` keys on that page, and the routes `GET /api/label/rounds/<id>` and `POST /api/label/frames/<id>` are gone. `l` on the History page still opens the Label page.
- Spec: `docs/superpowers/specs/2026-12-01-label-play-frames-design.md` (history).

## Dart labels (0.12.0)

- A label is an attribute of a dart: a tip and a tail, each `seen` (clicked on the real point) or guessed (hidden, placed from the shaft). The tail point is the centre of the flight's rear end. The file is `<record directory>/dart_labels.jsonl` (`config.DART_LABELS_NAME`; `dartboard --db` puts it beside that database; `make_server(..., dart_labels_path=)`). Append-only, one write per save under a lock (`playlabels.append_labels`), newest line per key wins, damaged lines skipped. Deleting the file starts over.
- Two kinds of line. A dart line, key `(dart_id, picture)`: `kind: "dart"`, `dart_id`, `picture`, `round_id`, `session_id`, `frame`, `taken_at`, `width`, `height`, `state` (`labelled`, `gone`, `cleared`), `tip` `{x,y,seen}` (required for `labelled`), `tail` `{x,y,seen}` or `{"none": true}` or `null` (not decided), `segment`, `source`, `timestamp`. A picture line, key `picture`: `kind: "picture"`, `state` `checked` (the owner looked: the darts listed are all the darts in it), `excluded` (do not train on it) or `cleared`. `picture` is the id of the dart whose saved `frame_path` the points were clicked on. Coordinates are picture pixels inside the picture.
- A line whose `frame` differs from that dart's current `frame_path` is ignored (a re-recorded picture drops its lines).
- Containment: for the picture of dart P, a dart D is in it when D is not `deleted`, not `gone` as of this picture, and D is at or before P by position (P live) or has a lower id (P deleted, a phantom). A dart's home picture is the first picture that contains it; a dart with no picture (added in History with no frame) cannot be labelled and is left out of every count.
- Inheritance runs forward only: D in picture P takes its newest non-`cleared` line from P or the nearest earlier picture that contains D; a label clicked on a later picture never applies to an earlier one. A dart that a later dart knocked is clicked again on the later picture ("Moved").
- `gone` removes the dart from the picture its line is keyed to and every later one. Bringing it back is a `cleared` line on that same picture (the round view lists `gone` per picture with `since`, and the kit's "Bring back" posts to `since`).
- Status, per request, never stored: a dart is `unlabelled`, `tip` (tip, tail not decided), `labelled` (tip and a tail placed or `none`), `excluded` (home picture excluded) or `no_picture`; a round is `none` (no dart with a picture), `unlabelled`, `partial` or `labelled` (every dart `labelled` or `excluded`). Old labels therefore show as `tip` and their rounds as `partial`.
- A picture is training data (`dartlabels.usable_pictures`) when it is not excluded, exists at the stored size, every dart in it resolves to a tip inside it, and the owner looked at it: its own dart has a line keyed to this picture, or it has a `checked` picture line. A phantom has no dart of its own, so only a `checked` picture line counts as looking at it (a labelled line for the deleted dart does not); that is how an empty picture becomes a negative example. A deleted dart that has a `labelled` line keyed to a picture was a visible dart: that picture and every later picture of the round are not training data (reason `a deleted dart was labelled here`), `checked` or not, until that line is cleared.
- `play_labels.jsonl` is adapted on read (`dartlabels.adapt_old`) and never written: when every old tip pairs with a dart in the picture (nearest recorded model tip, `playlabels._pair`) and the count equals the number of darts, each pair is a dart line with `seen: true`, `tail: null`, `legacy: true` and the picture counts as checked. A line in `dart_labels.jsonl` always wins over an adapted one, key by key (one new line for a dart on a picture leaves the other darts' adapted lines there), and a `cleared` key hides its adapted line. **The server and the builder resolve labels through the same function**, `dartlabels.labels_for_round(round_, new, old)` = `for_round(round_, merge(new, adapt_old(round_, old)))`; never write a second resolution (a test runs old-only, new-only, mixed, cleared, gone and moved rounds through both). The builder keeps `_covered` only to keep the old-file fallback off a picture the new file speaks about. A picture that does not adapt stays an old picture: the builder still uses it exactly as before, and the kit shows it as an old label.
- Labelling writes the record in one way only: saving a label can confirm a dart (see "A label confirms the dart"). It never changes a segment or a score. The labels read the record through `record.read_label_rounds(path)` (SQLite `mode=ro`, or `immutable=1` when no `-wal`/`-shm` exists, because a plain `mode=ro` open of a WAL database creates them) and `Record.label_rounds`; both share one transaction. A scorer starting mid-read can make it raise `sqlite3.Error`; callers say "stop the scorer or try again". No schema change; `SCHEMA_VERSION` stays 2.
- The model's tip is withheld by the server until the dart has a saved label (`model` is `null`, no `tip_x`/`tip_y`), and after that appears only as `model` and in `check`, and only in a picture where the dart resolves to a `labelled` entry. (This is about the labelling view; History's own frame drawing still shows the model's tip, as it always has.) `gone` is refused (400) on a dart's own home picture; the kit does not offer it there. There is no "accept the model's tip" action; a guess must never be stored as a click. `check` is computed per request: pixels always, millimetres and beds only when a board mapping is loaded and the session started after the calibration file was last written. It never blocks a save. A stored `segment` is fixed when the line is saved; a tip stored without one can still get the record's segment when pictures are collected for training (see "A label confirms the dart").
- The kit, `labelkit.py`: `LabelKit.mount(container, options)` draws one round (picture strip, zoom lens, dart list, marks) and returns `{destroy, hasUnsaved, close, leave, roundChanged, placeAt, lensAt}`. Options: `roundId`, `startDartId`, `editable`, `onSaved`, `onClose`, `onNextRound`, `onPrevRound`, `canNextRound`, `canPrevRound`, `onReady`, and (0.17.0) `lastLabel` (the main button's words on the last picture) and `onDone()` (called once after the last picture is saved or skipped, or on Enter there with nothing to save, except within 400 ms of that picture opening, so a double tap does not finish the round; never together with `onNextRound`); a missing callback removes its button and key. `roundChanged()` is what a host calls after it edits the round: it reads it again, keeps the unsaved points of darts still in the open picture (`carryDraft`), empties undo, asks and posts nothing, and waits for a load or save in flight (an Enter pressed meanwhile is held until it is in). A `leave(go)` asked for while a save is in flight waits for it, then asks or goes (and then `onDone` is not called). Shift+click, like any click on the picture, takes the focus out of a field of the host. Only one kit is live: `mount` destroys the previous one. All kit CSS is under `.lk-` and uses no ids; the host gives the container a size of its own. The kit adds a capturing `keydown` listener on `document`, removed by `destroy`. `KIT_JS` (pure helpers, tested in node), `KIT_UI_JS`, `KIT_SCRIPT`, `KIT_CSS` and `KIT_PAGE` are exported; no external requests, no `setInterval`.
- The bare page `/labelkit?round=<id>` holds the test hooks, and only there (not in the kit): `still=<ms>` (title becomes `ready` that long after the first draw), `demo=<json [[x,y,seen],...]>` (placed unsaved, never posted), `pointer=x,y`, `dart=<id>`, `view=1` (not editable). Look at the kit with these on a seeded record, never the real one.
- Clicking: the active dart is the first dart in the picture whose label here is unfinished (a row click, or "Moved"/"Redo", picks another); first click its tip, second its tail. Shift+click, or the "Hidden (guess)" button for the next click, places a guessed point. Right-click removes a point. "No tail" decides the tail as none, only for the dart waiting for its tail (a tip, no tail decided); with no such dart it does nothing and says so, and it never replaces a placed tail. "Moved" (on an inherited dart) and "Redo" (on an own one) clear its points here; "Gone" and "Bring back" as above. "Skip picture" writes the picture `excluded`; "Clear picture" clears this picture's own lines. A picture with no dart of its own saves `checked`; one with no darts at all needs two deliberate Enters. Nothing is written until "Save and next"; leaving with unsaved points asks through the kit's own bar (no `window.confirm`).
- Keys: Enter save, Backspace undo, Delete skip picture, Space no tail, arrows picture, PageDown/PageUp round, Escape close, Shift as a click modifier. No letter or digit key (the owner's browser runs Vimium, which takes them; `x` closes the tab). Every action has a button, and keys and buttons both go through `run(action)`; `keyAction` and `ONCE_ACTIONS` are in `labelkit.py`. Holding a key must never label anything: auto-repeat of save, skip, clear and no-tail (`ONCE_ACTIONS`) is ignored, and those actions do nothing while the picture is loading or a save is in flight. Round and picture navigation are ignored while a save is in flight. A 400 from a save (the round changed under the kit, for example a dart deleted in History) reloads the round view and says so; the unsaved points of darts still in the picture are kept, unless that would send the very body that was refused, and then they are dropped. Skip and Clear refusals keep nothing. A network failure keeps its retry.
- Where it is mounted. The live page, over the board (see "The live page"). History (`webpage.py`): each round header has a chip (`not labelled`, `partly labelled n/m`, `labelled n/m`, none when the round has no pictures) and each dart row a small mark; the chip opens the kit in a fixed layer outside `#root`, with `root.inert = true`, History's own redraw and keys suspended, and focus returned to the chip on close; `/?label=<round id>` opens it at once. Label page (`labelpage.py`): tab, filter chips, session picker, "To do" (jumps to the first listed round not `labelled`), "Open in History", a round queue, and the kit; the page itself adds no key listener, and host navigation goes through `kit.leave(go)`. The overlay pages are not rounds to click on.
- Endpoints (loopback, Host check, JSON POSTs only, as before). `GET /api/rounds/<id>/labels` is the round as the kit shows it (pictures, the darts in each with resolved points and where each came from, `gone`, statuses, `check`, `model`). `POST /api/pictures/<dart id>/labels` is one save for one picture: `{"width","height","darts":[{"dart_id","state","tip":[x,y,seen],"tail":[x,y,seen]|"none"|null}],"picture":"checked"|"excluded"|"cleared"|null}`; every line is validated before any is written, lines go in one write, and it answers `{"round": <round view>}`; 400 with nothing written on a bad body. `GET /api/label/rounds?filter=&session=` lists the queue (`pictures`, `labelled`, `of`, `status` per round; `counts` of rounds, darts, labelled); the new filter `unlabelled` is every round not `labelled`. `GET /api/sessions/<id>` gains `label` on each round and dart (dropped, not an error, if computing it fails). `GET /api/version` is now a string that also changes with the size and modification time of both label files. Removed: `GET /api/label/rounds/<id>` and `POST /api/label/frames/<id>`. `LabelStore` re-reads a label file only when its size or modification time changes, and indexes the new file's lines by dart id at each re-read, so one round's labels (and the queue, which asks for every round) cost the round's own lines, not rounds times lines (queue(all) at 10,000 rounds: 22.4 s before, 0.4 s after). Keep new code on `labels_for` rather than merging the whole file per round.
- The tip dataset: `build_tip_dataset.py` resolves dart labels against the record (`--db`, default the real record, read only; `--dart-labels PATH`, default beside `--db`; `--no-guessed` leaves out pictures holding a guessed tip, and the default uses them). `tips.json` `sources.guessed_tips` counts guessed tips in the train split and each dart record from dart labels carries `guessed`. A picture the new file does not cover but `play_labels.jsonl` labels is used from the old file as before; a new line (dart, picture or cleared key) for a picture beats the old label. `--no-play` never opens the record, and `--labels PATH` still names the old file. A record that cannot be read exits 1 ("stop the scorer, or try again").
- `STORE_INCLUDE` holds `data/dart_labels.jsonl` (and still `data/play_labels.jsonl`). The builder records `dart_labels.jsonl` in `sources.labels` when it used the record, so a dataset built from dart labels needs that file in the snapshot before `weights publish` verifies.
- Tails are stored and shown; nothing reads them for training yet (no keypoint dataset, no model, no scorer change).
- Never read or write the real record under `data/` to try it. Make one with `scripts/seed_record.py --db <a temporary path>` and open it with `uv run dartboard --db <that path> --no-browser`; the kit alone is at `/labelkit?round=<id>`.
- Spec: `docs/superpowers/specs/2026-12-16-dart-labels-design.md`.

## The picture check (0.8.0)

- The scorer compares its live picture with what the board calibration was made on and shows an amber band at the bottom of its window when they differ. `w` dismisses what is showing until restart; `--no-picture-check` turns it off. The band is drawn on the display copy only, never on the saved frame or the overlay picture.
- `conditions.py` is pure: `measure(image, mapping)` gives brightness, contrast, colour strength and sharpness inside the board, plus how far the rings sit from the calibration; `compare` turns a measurement and a baseline into problems. Kinds, worst first: `crop`, `size`, `moved`, `light`, `colour`, `focus`. Tolerances are the `PICTURE_*` constants in `config.py`.
- The baseline lives in `board_homography.npz` (`baseline_*` keys), written by every calibration save. A calibration from before 0.8.0 has none: only `crop` (from the lens centre, unrotated crops) and `moved` run, and the scorer says so once at start-up. Recalibrating turns the rest on.
- `crop` or `size` hides everything else. When `light` fires, `moved` goes by the ring error alone, not the count of ring points.
- `PictureCheck` (`picturecheck.py`) never raises into the camera loop: on its first internal failure it prints one `picture check: disabled (...)` line and becomes a no-op. One measurement takes about 130 ms, so in the scorer it runs on a worker thread on a copy of the frame, every `PICTURE_CHECK_SECONDS`.
- A problem shows after `PICTURE_CHECK_STRIKES` consecutive bad measurements (so a hand in front of the board raises nothing) and clears after as many clean ones; `crop` and `size` show at once.
- Nothing is stored in the record. Every measure can be recomputed from a saved frame; `scripts/analyze_conditions.py` does that to compare training pictures with play frames. The numbers are not model inputs.
- Calibration refuses a board with darts in it (a dart across the double ring breaks the band it looks for); the refusal says so. `calibrate --crop` keeps a differing old crop as `crop_roi.<timestamp>.npz`.
- Spec: `docs/superpowers/specs/2026-12-02-picture-check-design.md`.

## The snapshot store (0.9.0)

- `uv run store` copies the data to remotes: a folder, an SSH host (system `rsync`) or an S3 bucket (`boto3`). Remotes are append-only. No code path deletes or overwrites `objects/...` or `snapshots/...`; only `probe/check` is rewritten.
- Layout on a remote: `objects/<first two hex>/<sha256>` and `snapshots/<name>.json`. A manifest is written last, so a listed snapshot is complete. Names are `YYYYMMDD-HHMMSS` (UTC) plus an optional `-label`.
- A snapshot holds what `STORE_INCLUDE` selects and leaves out `STORE_EXCLUDE` (both in `config.py`): the pictures, labels, clicks, play frames, audio, calibration files and the two weights files, not what is rebuilt (`data/tip`, train/val splits, caches) or `data/demo`.
- The dart record is copied with SQLite's backup API from a read-only connection and stored as `data/dartscorer.db`. The live file is never copied and the record is never written. `pull` skips the record unless it is named with `--only data/dartscorer.db`, and then refuses while `-wal` or `-shm` exist beside it.
- Pictures and sound settle: one modified in the last `STORE_SETTLE_SECONDS` waits for the next snapshot, and one that changed during the push, vanished or cannot be read is left out of the manifest (exit 1). Every file is copied to a temporary directory first (pictures and sound in batches of about `STORE_BATCH_BYTES`), and the copy is hashed and sent, so no object on a remote differs from its key.
- `pull` never deletes a local file and never overwrites a differing one without `--force`, which keeps the old file as `<name>.<timestamp>`.
- `store.toml` (remotes) and `.store-index.json` (hash cache) are gitignored. `store.toml` holds no secrets: ssh uses `~/.ssh/config`, s3 uses an AWS profile.
- Nothing in the scorer, collector or label page imports the store.
- Never run `store` against the real data to try it, and never in tests: tests use `tmp_path` and fake backends. `main()` takes `root`, `remotes_path` and `index_path` for this.
- Docs: `docs/store.md`. Spec: `docs/superpowers/specs/2026-12-05-storage-and-weights-design.md`.

## Published weights (0.10.0)

- `uv run weights` publishes the tip model to one public Hugging Face model repo as versions `tip-vN`, and pulls, lists and identifies them. Only the tip model is published (`weights.models()`); the repo holds `tip/best.pt`, `versions.json` and a generated `README.md` card. `config.HF_REPO_ID` names it (`cyclefive/dart-tip`); when it is empty, commands that need the hub exit 2.
- A publish is public and a tag cannot be fully taken back. Never run `weights publish`, `pull`, `which` or `scrub` for real, and never in tests: tests use `FakeHub` and `tmp_path`. `huggingface_hub` is imported only inside `HFHub`; the scorer never imports it.
- A claim is checked, not trusted. `publish` refuses unless the evaluation (`eval_tip.py --json`, `runs/tip/darttip/eval.json`) is on the test split, for these exact weights and newer than them, and, unless `--unverified`, `trained_on.json` names these weights and the named snapshot's manifest holds every recorded label file with exactly the recorded hash. Both files also record the SHA-256 of `data/tip/tips.json` (`dataset_sha256`): verified mode needs them equal, unverified mode compares them when both exist. The order is push, build, train, evaluate, publish. `--unverified` skips only the snapshot and training-record checks and records `"verified": false`.
- `train --tip` writes `trained_on.json` beside the run, from the `tips.json` it read when training STARTED; `labels` and `frames` are `null` when the sources are unknown (resumed run, old `tips.json`, dataset rebuilt during training), and that is refused as unverifiable. `sources.frames` counts the train split only; `sources.include_unverified` marks a dataset built with `--include-unverified`, and the card then stars the count.
- Privacy: the checkpoint ultralytics saves carries the absolute `data` and `project` paths and `git` metadata (so the owner's home path and login). `publish` refuses, before any hub call, a file whose bytes contain the home directory, the project directory or `/<login>/` (`weights.private_strings`, injectable for tests; no flag skips it, `--unverified` included). `uv run weights scrub tip` (`weights.scrub_checkpoint`) rewrites the checkpoint, checks the new bytes, keeps the old file as `best.<timestamp>.pt` (which still leaks and stays local) and removes the stale `weights.json`; `train --tip` scrubs before `write_trained_on` and deletes the pre-scrub copy it just made. Today's model needs `uv run weights scrub tip`, a fresh `eval_tip.py --json`, then `publish tip --unverified`.
- The weights are copied to a temporary file first; the hashed bytes are the uploaded bytes. `publish` reads `versions.json` at the head commit, commits with that commit as parent (a moved head or a pre-existing tag refuses before anything is written), and only repairs a missing tag when the head holds these weights (it downloads `tip/best.pt` at the head and hashes it).
- A publish that committed but did not tag leaves `versions.json` ahead of the tags; running the same command again tags it. Never tag before the commit. When the head is no longer that commit the repair refuses and the tag is made by hand on the commit titled `Publish <tag>` (docs/weights.md). Before the first publish the owner should run the read-only `uv run weights list` against the new repo to prove the login.
- `pull` downloads beside the destination, checks the hash from `versions.json`, then replaces; a differing old file is kept as `best.<timestamp>.pt`. A bad download changes nothing; a `weights.json` write failure after the replace is reported as a warning, not a failure.
- `weights.json` beside the weights (`{"format", "tag", "sha256", "snapshot", "manifest_sha256", "verified"}`) is written by `pull` and `publish`. The scorer's only use is `weights.describe_local`: the tag when the file's hash matches, else `unpublished weights`; it never raises and never touches the network. The scorer prints `Weights version: ...` for the tip model only.
- The card says licence `agpl-3.0`, links `config.PROJECT_URL`, and holds no picture, path, host or user name. A `--note` is printed on it as typed (`|` and line breaks flattened); an unverified version shows `unchecked` as its snapshot.
- The GitHub repo is public: `docs/weights.md` uses a made-up name (`your-name/dart-tip`) in its set-up steps; the only real id in committed files is `HF_REPO_ID` and the README link to it. No token or other account detail anywhere.
- Docs: `docs/weights.md`. Spec: `docs/superpowers/specs/2026-12-05-storage-and-weights-design.md` (Part 2).

## Forcing a missed dart (0.11.0)

- `SPACE` in the scorer window (WAITING state, fewer than three darts, not typing) records a dart the scorer missed. Otherwise it prints why not (`scorer.force_refusal`). The collector's `SPACE` is unchanged.
- Path 1, the model offers a box: `YOLODartDetector.force_dart(frame)` runs one look at `FORCE_DART_CONF` (0.2 since 0.12.1; at 0.02 both darts forced from a box below 0.15 were ghosts on another dart's barrel, so a weak box now opens the typed prompt), drops edge artifacts and boxes within one tip box (`TIP_BOX_FRAC` of the picture's width) of a scored dart, and `DartTracker.force` confirms the best at once (`forced: True`). It then goes through `register_dart` in `main()` like any dart, with the word `forced` on screen and console. In the record it is an ordinary `unreviewed` dart; its mark is a `yolo_confidence` that is often below `YOLO_DEFAULT_CONF`; there is no certain mark (an unsettled candidate above it can be forced, and `--conf` can be set below it). No new column. `y`/`n` work on it.
- Path 2, the model offers nothing: the typing prompt opens (`missed dart: _`). ENTER with a valid segment calls `tracker.force` (a confirmed dart with `tip: None`) and `SessionRecorder.dart_typed`, which records it as `added` with the picture taken at `SPACE` and no tip or model segment. ESC records nothing. If the model filled the round meanwhile, nothing is recorded.
- Every reader of a confirmed dart's `tip` must skip `None` (tracker matching, both debug drawings, the marker loop, `log_detection`).
- Round end: empty frames end a round only when it holds a dart the model found itself (`scorer.ends_on_empty`, `DartTracker.has_seen_dart`). A round of forced or typed darts is ended with `p` (darts pulled): it waits for the board to look empty (`EMPTY_FRAME_REMOVAL_THRESHOLD` empty frames) and then closes the round, so darts the model can still see are never scored again (except a removed one's box, see "Removing a false dart"). It never touches the game, which `r` would reset. The status line says so. SPACE ignores a press within `FORCE_DART_COOLDOWN_S` of the last press, accepted or not, so a held key fires once.
- A typed dart is reviewable: `y`/`n` work on it, and a typed correction replaces its segment (`recorder.correct_last`).
- Nothing is written to `play_labels.jsonl` or `annotations.jsonl`: a guess is never a click.

## Removing a false dart (0.14.0)

- `x` in the scorer window then a dart's number (`1` to `3`; a round can hold four after a race with History) removes that dart from the round; ESC cancels, every other key does nothing.
- The scorer follows the record's current round: `DartTracker.follow` takes the live darts `current_round_darts` returns as the truth, so deleting, restoring, adding or correcting a dart of the round in History reaches the running scorer. A dart with no `det["dart_id"]` (record off, or a refused write) is never dropped by it. An ended round is not followed. If `follow` raises, one line is printed and following stops for the session; `x` still works.
- A removed dart's place is ignored until the round ends: one box within `SCORER_MATCH_RADIUS_PX` of it is neither scored nor drawn as settling, and `SPACE` takes no box within one tip box of it. A box belongs to that place only if it is nearer to it than to every scored dart's tip (`ignores`). A round ends after `EMPTY_FRAME_REMOVAL_THRESHOLD` frames with no box at all, or after `IGNORED_BOX_REMOVAL_FRAMES` (about 3 s) in which the only boxes are on ignored places, since such a box may be a dart still in the board; any other box restarts both counts. A ghost that stays may be scored again as dart 1 of the next round. A full or pulled round also ends when a removed dart was one the model found (`removed_seen_dart`), so a round typed again in History still ends. A round emptied this way is still open; after `p` it ends once the board looks empty.
- 301/501: a round's darts are always the tail of the game history, so every change is `GameTracker.replace_round(count before, the round's points now)`.
- Known limit: a dart added in History has no tip, so if the model later finds that same dart while a slot is free, it is counted again. `x` removes it.
- `run_loop` in `test_scorer.py` drives the real `scorer.main()` with a fake camera, detector and keys and a temporary record: test the camera loop that way, never with the real scorer.
- Spec: `docs/superpowers/specs/2026-12-23-remove-dart-design.md`.

## A picture for a missed dart (0.15.0)

- The scorer keeps one JPEG per round, `<frames dir>/<session id>/round_<round id>.jpg` (`record.round_picture_path`), replaced in one step. The path comes from the ids alone, so there is no schema change and nothing about it is in the record. A dart added in History gets it; the scorer window and its `SPACE` are unchanged.
- The web server never commands the camera loop: it only reads the file, so adding a missed dart works after the darts are pulled, for an older round and with the scorer not running. `GET /api/sessions/<id>` gives each round's `picture` stamp (mtime and size) or `null`, `GET /api/rounds/<id>/picture` serves the file, `/api/version` also moves when the newest round's picture does, and `POST /api/rounds/<id>/darts` takes the stamp the form showed as `picture`. A changed stamp refuses the save: a picture the owner has not seen is never saved.
- A picture must ask for every dart it shows, and a dart's picture asks for the darts at or before its place. So the picture is offered only for `last`, and on save, when the round's picture is byte for byte a live dart's own frame (the first by place), the missed dart was up when that dart was scored: it is added at that dart's place with no picture of its own (`webapp._add_with_picture`). This rests on `recorder._save_frame` and `save_round_picture` encoding a frame the same way; a test holds them equal. A dart added at an earlier place is labelled on the later darts' pictures. Not detectable: first missed, second found, third missed, both added at `last`; the form's line under the picture is the only guard. When the matched picture belongs to a false dart that is deleted only after the missed dart was added, the missed dart is on no picture (unless a later dart's shows it) and cannot be labelled: delete the false dart first, or delete the added dart and add it again.
- Otherwise the dart gets a copy under a name of its own (`r<round number>_<ms>.jpg`), never the round's file: the scorer may replace that file later, and a picture a dart or a label uses must not change.
- `config`: `ROUND_PICTURE_STILL_SECONDS` (1.0) is how long the board must be unchanged; `ROUND_PICTURE_WIDTH` (150), `ROUND_PICTURE_LEVEL` (20) and `ROUND_PICTURE_POINTS` (20) say what "changed" means: in grey at that width, that many points differing by more than that level. The change limit was checked on the three pictures of one real round (0 points between two pictures 2 s apart with no new dart, about 240 when a dart landed). The one second, and hands or people in the picture, are untried; the form shows the picture before it is saved.
- `RoundPicture` (`roundpicture.py`) never raises into the camera loop: on its first failure it prints one `round picture: disabled (...)` line and stops for the session; the record keeps working.
- Spec: `docs/superpowers/specs/2026-12-23-missed-dart-picture-design.md`.

## A label confirms the dart (0.16.0)

- `POST /api/pictures/<dart id>/labels` confirms (`Record.confirm`) each dart it labelled whose click lies in the segment the record holds, as "right" in History would. Which segment a dart was clicked in is `dartlabels.click_segments`; `GET /api/sessions/<id>` gives a dart `click` (`segment`, `name`) when it differs, and History shows "label says ..." with "use it", which is the ordinary correct route. A click beside a wire can fall on the wrong side, so a difference changes nothing by itself.
- Conditions, and why: the dart is `unreviewed` (a review by a person is never touched); the tip is `seen` (a guess for a hidden tip proves nothing); it was clicked on the dart's own first picture (a later dart may have knocked it from where it scored); that picture is not excluded; a calibration is loaded and the session started after it was last written (otherwise the click cannot be turned into a segment).
- Only the darts in the save are confirmed, so labels saved before 0.16.0 confirm nothing until they are saved again (History may still offer their segment). Clearing or changing a label never takes a confirmation back.
- History counts and lists a dart with `click` as needing review (`webpage.REVIEW_JS`, `needs_review || click`); the number is made from the loaded session, the server's `needs_review` numbers are still flagged darts only.
- Near a wire a click and the scorer can agree on the wrong side (they share the calibration), so a confirmation by label is weaker than one by eye.
- Labels are now usually saved before the review, so their lines hold no `segment`. `dartlabels.usable_pictures` decides it: for a tip from a line on the dart's own first picture, a `confirmed`, `corrected` or `added` dart gives the record's current segment (it beats a stored one, which may predate a correction), else the line's stored one; a tip from any other picture has none, because the dart may have been knocked, except an old (`legacy`) label, which keeps its own. No label file is changed.
- `eval_tip.py`: a click-confirmed dart flatters both figures. The ceiling ("human click -> segment == label") is right by construction when scored with the same calibration, because the label is the click's own segment. End to end ("model tip -> segment == label") is flattered too: darts where the click and the scorer agreed get a label by themselves, darts where they differ only once reviewed in History. Clear the "label says" notes before evaluating or publishing.
- The standalone `dartboard` re-reads the calibration when the file's modification time changes (`make_server(calibration_path=)`); the scorer's server keeps the mapping its darts were scored with.
- The dart is read again just before confirming. A record that fails there never fails the save: the label is already written.
- Spec: `docs/superpowers/specs/2026-12-23-label-confirms-design.md`.

## The live page (0.17.0)

- `/live` (`livepage.py`) is one page for a session of play: the board, the round being thrown, fixing, adding and labelling, and the session's earlier rounds. `uv run scorer` opens it; History stays at `/`, `uv run dartboard` still opens History, and every page has a "Live" tab.
- The board is `/overlay` in a frame, so there is one copy of the lights, the straightening and the animations. The frame is never moved or given a new `src` (that would reload it); the label kit lies over it and the frame is `inert` meanwhile.
- So that numbers appear with the lights, the board page hands each state to a page that frames it (`postMessage`, same origin only; the OBS shell files get nothing). The state is only a signal to read, the word "pulled" and the warnings. Every number comes from the record.
- A browser gives one server six connections and the frame holds two (picture and state), so the page opens no lasting one of its own. Framed by one of our pages, the board page lets both go while its tab is hidden (without telling the page around it that anything stopped). OBS is not touched. Three such pages or board tabs all visible at once would still use up the six.
- One read at a time. A redraw leaves a part alone when what it shows has not changed (`sync`), so focus, typed text, a half-made click and the scroll position survive a dart. Form objects are numbered, so a form closed and reopened is rebuilt.
- A form belongs to its round: when a new round takes the top, the old one is in the list with its forms open.
- A round exists only once the scorer has recorded a dart. A missed first dart has nothing to be added to until the next one is recorded (or use `SPACE` in the scorer window); a round in which every dart was missed cannot be entered.
- A new session (the scorer restarted) is followed at once unless the kit holds unsaved points or a form has something in it; then a line says so, with "go to it". A changed scorer build reloads the page once nothing is unsaved and no form is open.
- `POST /api/live/dismiss-warning` is the first thing the web server can tell the running scorer. It only dismisses the picture warning (as `w` does); it never touches scoring, and answers 503 without a scorer.
- Labelling: `lastLabel` and `onDone` bring the board back after the last picture. The page calls `roundChanged()` only after its own edits of the kit's round, never for a dart the scorer records.
- No keys of its own beyond Enter and Escape in fields. An Enter outside a field within 500 ms of one in a field at the side is swallowed before the kit sees it (a `window` capture listener): a double tap there would otherwise save the open picture half clicked.
- While the kit is open the warning bar keeps the state it had when the kit opened, because a bar coming or going moves the picture under the pointer; "dismiss" still acts at once. A round with no pictures has a disabled row ("fix" still works).
- The shared forms: `roundforms.py` holds the controls for one dart and the add form, used by History and this page (`ROUND_JS` pure, `FORMS_JS` `RoundForms(host)`, `FORMS_CSS`). `addPlan`, `toReview` and `reviewCount` live there; `shortSegment` follows `live.short_label`. History's editor has a "correct" button.
- To see it, never with the scorer or `data/`: `uv run python scripts/preview_live.py --port 8799` (a throwaway record, a drawn board, the real recorder, hub and server).
- Spec: `docs/superpowers/specs/2026-12-23-live-page-design.md`.

## Automatic labels (0.18.0, 0.19.0)

`uv run autolabel` labels play pictures: the tip model proposes, Claude checks. The owner's rule: about half the pictures labelled and a tenth flagged is plenty; certainty over coverage.

- Files beside the record, append-only, newest line wins, damaged lines skipped, both in `STORE_INCLUDE`. `auto_labels.jsonl` (`config.AUTO_LABELS_NAME`): one line per picture (`source: "auto"`, `state` `labelled`, `no_darts` or `open`, `tips` with `x`, `y`, `covered`, `by`), written only by the command (`--test` writes none). `auto_answers.jsonl` (`AUTO_ANSWERS_NAME`): every paid answer, written as it arrives; never delete it. It is looked up by frame, place (1.5 px), model and `TIP_VERSION`/`COUNT_VERSION`. A lock (`AUTO_LOCK_NAME`) stops two runs paying twice.
- Precedence. A person's word on a picture always wins: any line of theirs for it, excluded and cleared included, or a usable picture through inherited labels (`spoken_for`). A line must also hold every tip a person's word puts on its picture, within `AUTO_SAME_DART_PX`, and a picture with a dart marked gone is left open (`person_says`, `agrees`). The record can withhold a label and never make one (`record_doubts`). A label is checked against the record again each time it is used (`stands`), and a line whose `frame` is no longer the dart's picture is ignored (`current`). The record, `dart_labels.jsonl` and `play_labels.jsonl` are only read.
- A run does the rounds that have a picture neither spoken for nor standing as `labelled` or `no_darts`; `open` ones are decided again each time. After a rule change, delete `auto_labels.jsonl` to decide every picture again (with the same weights it reuses the stored answers; `CHECK_VERSION` is only recorded).
- The flow. Propose at `AUTO_PROPOSE_CONF` (0.2); proposals of several weights within `AUTO_SAME_PROPOSAL_PX` (7) are one; over a round, within `AUTO_SAME_SPOT_PX` (3.5) is one spot, asked about once. A click takes the nearest proposal within `AUTO_SAME_DART_PX` (6). `AUTO_FIRST_MODEL` (Haiku) looks: a visible tip within `AUTO_AGREE_PX` (3) settles it and the tip model's point is stored; a "no" with model confidence below `AUTO_SURE_CONF` (0.6) drops it; else `AUTO_SECOND_MODEL` (Sonnet) looks, same rules; a spot still not settled leaves the picture open (`hidden` if either said the tip cannot be seen). A settled tip is carried into the round's later pictures and marked `covered` when the patch `AUTO_COVERED_HALF_PX` (7) around it differs by more than `AUTO_COVERED_DIFF` (22); an unsettled spot within `AUTO_COVERED_DROP_PX` (20) of a covered tip is dropped. One dart seen as two spots is counted once within `AUTO_SAME_DART_PX`; two that cannot be told apart within `config.SCORER_MATCH_RADIUS_PX` (12) make the picture `unsure`. Then the record: not as many tips as darts, or a recorded tip with none within 12 px, is `record`; two tips that close which it does not both back are `unsure`. A round that does not hold `record.MAX_ROUND_DARTS` (3) live darts gives no label at all, and neither does a picture that a hand-added dart (no point) is placed after (`short`: the scorer missed a dart there, or something else was going on, and a hidden one would go unnoticed). So once the missed dart is added, the pictures from its place on are decided again and earlier ones stay left out; such a picture is still counted, and `short` alone is never for the owner. A picture with nothing open is then counted (Haiku). A picture still waiting for an answer gets no line.
- Money: `AUTO_LIMIT_USD` (5) per run unless `--limit`; a question starts only if its worst case and that of those in flight fit (`AUTO_PARALLEL`, 12). Prices are in `AUTO_PRICES`.
- No model may place a hidden tip: measured median errors 19.5, 10.1 and 7.7 px for Haiku, Sonnet and Opus. Carrying forward covers darts hidden later; a dart hidden from the start is the owner's.
- Sonnet, not Opus, is the second look: it settled more of what Haiku left (57 of 97 against 50) at $0.0073 a question against $0.0124.
- The count question alone is weak (it missed 4 of 5 extra rings), so it must never be the only guard.
- A change to a rule, question or model is judged with `autolabel --test N` (paid, the owner's to run). Tests and helpers never construct `ClaudeClient` and never run the command for real: use a fake client and `tmp_path`. `anthropic` is imported only inside `ClaudeClient`, and neither the scorer nor the server imports `autocheck`.
- "Worth a look" (`needs_you`, `/label?filter=needs_you`): only `record` (the record disagrees and nothing else is wrong, or it now contradicts a finished line) and `hidden`, newest round first whatever the reason (`record` does not count where the round as a whole is right: `_right_as_a_round`), at most `AUTO_LIST_MAX` (30) plus `more`; worked out per request. `GET /api/label/rounds` gives `counts.needs_you` under every filter.
- Training: `build_tip_dataset.py` splits the owner's frames first, then adds automatic pictures to `train` only, never from a round in `val` or `test` or from the `--holdout-from` day on. `--auto-labels PATH`, `--no-auto`, `--no-covered` (`--no-play` leaves them out too). `tips.json` then holds `sources.frames.auto`, `sources.covered_tips` and the file's hash, and the model card's column is `click / play / auto`. Automatic labels never enter `val` or `test`.
- Owner's page: `docs/autolabel.md`. Spec (rules were added after it; the code wins): `docs/superpowers/specs/2026-12-24-automatic-labels-design.md`.

## Whole darts (0.20.0)

- `uv run scorer --darts PATH` runs a second model beside the tip model. It finds whole darts, tip to tail, and decides which darts are there, also one whose tip is covered; the tip model says where a tip is, because its point is more exact. Off unless given; without it nothing changes. `--weights` still names the tip model. No command builds, trains or publishes the whole-dart model yet (a pose model, one class `dart`, keypoints tip and tail).
- A file that is missing or is not such a model, or a main model that is not the tip model, stops the scorer before the camera opens (`ERROR: ...`): it was asked for by name. A failure while running prints one `whole darts: disabled (...)` line and the tip model goes on alone; so does a failure of the tracker while the second model is in use (the scored darts stay).
- Joining the answers (`wholedarts.py`, pure): whole darts from `WHOLE_CONF` (0.25, `iou` `WHOLE_NMS_IOU` 0.95). One dart once: tails within `WHOLE_SAME_TAIL_PX` (12), or tips within `WHOLE_TWIN_TIP_PX` (8) and tails within `WHOLE_TWIN_TAIL_PX` (25); the surest stays. A tip belongs to the whole dart whose tip end is nearest, within `WHOLE_PAIR_PX` (15), one to one. A whole dart with no tip is `hidden`: its point is a guess. A tip with no whole dart counts when it is `WHOLE_LONE_TIP_CONF` (0.6) sure and more than `WHOLE_LONE_APART_PX` (12) from every dart; within `WHOLE_GUESS_PX` (30) of a hidden dart's guess such a sure tip is taken for that dart's tip, because a false dart is worse than a missed one, but not when it is within 12 px of a tip already paired (a second box on that dart). A hidden dart cut off by the picture's edge beyond the rim is dropped, as for tips.
- No dart too many: where two darts lie close, the whole-dart model can see a third across them. A sure tip that found no dart also takes a hidden one whose guess is within `WHOLE_JOIN_PX` (60) of the tip and whose tail could be its own (`WHOLE_LENGTH_PX` 60 to 195 away, within `WHOLE_LEAN_WITHIN_DEG` 40 of `WHOLE_LEAN_DEG` 36 degrees below level to the right; nearest to `WHOLE_USUAL_LENGTH_PX` 118 first). A guess still within `WHOLE_GHOST_PX` (20) of another dart's tip is then dropped, and the tracker takes a hidden dart that close to a scored or removed dart's tip for that dart.
- A weaker lone tip (more than 12 px from every dart) is kept as `weak`: it is never a new dart, never part of one and draws no "settling...", but a scored or removed dart may be the one it shows and the board is not empty while it is there. Dropping it ended rounds early and scored the same dart twice. `SPACE` asks with its own low floor, so nothing is weak there.
- Holding still: 6 pictures, as before. A hidden dart needs `WHOLE_HIDDEN_FRAMES` (30, about a second), so a tip lost for a moment is not guessed at. While waiting, a dart with a tail may be missing from `WHOLE_MISSED_FRAMES` (2) pictures and its tail may move `WHOLE_STILL_TAIL_PX` (8); if its tip turns up, it goes on as an ordinary dart.
- A scored or removed (`x`) dart is known by its tail as well as its tip, within the match radius, so a covered dart whose guess moves is not scored twice; the tail follows a nudged dart. Where there is no tail to go by and either side is hidden, `WHOLE_GUESS_PX` is the same dart.
- In the record a hidden dart has `geo_confidence` 0, which already means unsure everywhere (amber, "needs review"). No new column, and the tail is not stored. The session's `model` is `TIP + WHOLE` (both paths); `model_kind` stays `tip`. The scorer prints `tip hidden, place guessed`.
- `SPACE` takes a whole dart that is not scored yet before a lone tip. A picture is empty when neither model reports a dart, a weak tip included.
- Known limits: a covered dart added in History during its one-second wait is counted again when the wait ends. After the second model fails, tips it held off as weak can be scored, as without `--darts`. A weak false tip that stays on an empty board keeps the round from ending. Two tips within 12 px of each other: the second dart can be missed when the tip model often loses one of them (in simulation about 1 in 45 when it misses 1 picture in 10). A covered dart whose tip lies within `WHOLE_GHOST_PX` of another's is never scored.
- Test the loop with `run_loop(..., models=StandIns(tips, darts))`: the real detector on two stand-in models.
- Spec: `docs/superpowers/specs/2026-12-25-whole-darts-design.md`.

## Project layout

```
src/dartscorer/     Core package (installed via uv)
  config.py         All paths, constants, thresholds
  board.py          Board geometry, scoring math, BoardMapping
  boardfit.py       Calibration refinement from ring colour edges
  classes_v2.py     62-class definitions (segment-only, no ordinals)
  tipdata.py        Round grouping, leak-free splits, tip label lines
  calibrate.py      Camera lens + board homography calibration
  collect.py        Training data collection workflow
  train.py          YOLO training wrapper
  scorer.py         Live scoring (YOLO + geometry)
  yolo_detector.py  YOLO inference + dart tracking
  wholedarts.py     Reads the whole-dart model and joins it with the tip model (pure)
  audio_trigger.py  ML audio dart impact detection
  window_manager.py Sticky OpenCV window sizes
  record.py         SQLite dart record: schema, queries, edits, undo
  recorder.py       Scorer-side writer; swallows its own errors
  roundpicture.py   RoundPicture: keeps the one picture of each round that best shows its darts
  webapp.py         Stdlib HTTP server + JSON API (`dartboard`)
  webpage.py        The history page (History + Stats views), one inline HTML document
  stats.py          Pure statistics over the record (no HTTP, no OpenCV)
  boardfx.py        Board effects: lights the cell each dart landed in, flashes the round total
  live.py           LiveHub: newest clean picture, state snapshot and cell geometry for the overlay
  overlaypage.py    The two overlay pages (board, scoreboard) and their shared script and stylesheet
  dartlabels.py     Dart labels (dart_labels.jsonl): read, resolve, status, save, round view, queue, usable pictures
  labelkit.py       The label kit: one script and stylesheet for labelling a round (Live, History and Label pages, /labelkit)
  livepage.py       The live page (/live): board frame, current round, fixing, labelling, earlier rounds
  roundforms.py     The controls for a dart and the add form, shared by History and the live page
  autolabels.py     Automatic labels (auto_labels.jsonl): the file, who has spoken, the rules, the "Worth a look" list
  autocheck.py      Asking Claude: crops, questions, client, stored answers, the spending limit
  autolabelcli.py   `uv run autolabel`: proposals, the run, the output, the sample sheet
  autolabeltest.py  `--test`: which clicked rounds it measures on, and the score
  playlabels.py     Old play_labels.jsonl: read only, filter names, point pairing, calibration loading
  labelpage.py      The Label page (/label): filters, session picker, round queue, hosts the kit
  conditions.py     Picture measures (light, colour, focus, ring fit), the calibration baseline, and their comparison
  picturecheck.py   PictureCheck: the scorer's warning band when the picture no longer matches the calibration
  storebackends.py  Snapshot store remotes: folder, ssh (rsync) and s3 (boto3) backends, and the remotes file loader
  store.py          Snapshot store: file selection, hash index, push, pull, verify, copy, check
  storecli.py       `uv run store`: argument parsing, output lines and exit codes
  weights.py        Published weights: training record, versions, model card, publish/pull/which, HFHub
  weightscli.py     `uv run weights`: argument parsing, output lines and exit codes

scripts/            Ad-hoc utilities (run with uv run python scripts/...)
  analyze_data.py        Training data distribution heatmap
  analyze_resolution.py  Image quality analysis
  compare_homography.py  Homography vs label comparison
  find_mislabels.py      Model-vs-label disagreement finder
  preview_fx.py          Render the board effects on a saved frame (no camera, no database)
  preview_overlay.py     Serve the overlay pages with no camera; --scene, --loop, --shots, --frame/--calibration
  preview_live.py        Play the live page with no camera (throwaway record); Stage for scripts and tests
  generate_dataset_yaml.py  Regenerate YOLO dataset.yaml
  label_analyzer.py      Web-based label debugger (port 8765)
  split_dataset.py       Round-grouped train/val split for the 62-class data
  build_tip_dataset.py   Build data/tip/ from the tip clicks and labels (--db, --dart-labels, --no-guessed)
  eval_tip.py            Tip model accuracy on held-out frames
  analyze_conditions.py  Lighting, colour and sharpness of training pictures against play frames (reads only)
  seed_record.py         Fill a demo record (never the real one); --live, --force
  backfill_board_positions.py  Fill board positions for pre-0.4.0 darts; --dry-run, --db

obs/                Local files for OBS browser sources (board.html, scoreboard.html)
store.example.toml  Example remotes file; copy to store.toml (gitignored)
docs/               Documentation (ARCHITECTURE.md, V2_PLAN.md, prompt.md, store.md, weights.md)
old/                Legacy/migration code (v1 classes, converters, classical CV)
test_board.py       Unit tests (root level)
test_tipdata.py     Unit tests for splits, tip labels, detector helpers
test_boardfit.py, test_record.py, test_webapp.py, test_recorder.py, test_seed_record.py, test_stats.py, test_backfill.py, test_boardfx.py, test_preview_fx.py, test_live.py, test_overlaypage.py, test_preview_overlay.py, test_playlabels.py, test_dartlabels.py, test_labelkit.py, test_labelpage.py, test_build_tip_dataset.py, test_conditions.py, test_picturecheck.py, test_analyze_conditions.py, test_storebackends.py, test_store.py, test_storecli.py, test_weights.py, test_weightscli.py, test_eval_tip.py, test_scorer.py, test_roundpicture.py, test_livepage.py, test_roundforms.py, test_preview_live.py, test_autolabels.py, test_autocheck.py, test_autolabelcli.py
```

## Key commands

```bash
uv run calibrate --crop                                     # Set crop region
uv run calibrate --auto                                     # Board calibration, no clicks (EMPTY board, 20 at top)
uv run calibrate --board                                    # Fallback: 21-click calibration (then auto-refined)
uv run collect collect --trigger video                       # Full collection
uv run collect capture --trigger video                       # Capture-only
uv run collect label                                        # Label previously captured frames
uv run python scripts/build_tip_dataset.py                  # Build tip dataset from clicked and automatically labelled frames
uv run autolabel [--dry-run] [--limit USD] [--test N]       # Label play pictures with Claude (paid: owner only, scorer closed)
uv run train --tip --epochs 100                             # Train the tip model
uv run python scripts/eval_tip.py                           # Honest accuracy on held-out frames
uv run train --epochs 100                                   # Train the 62-class segment model
uv run train --eval                                         # Evaluate
uv run scorer                                               # Live scoring (detection details on, --no-debug or `d` hides them; serves and opens the live page, plus history and the stream overlay; --no-web, --no-browser, --port 8766; --no-fx drops the board effects; --no-picture-check drops the picture warning)
uv run python scripts/preview_live.py --port 8799           # Live page with no camera, a throwaway record
uv run python scripts/preview_overlay.py --port 8766 --loop # Overlay with no camera (scorer stopped); --scene NAME holds one state
uv run store check [NAME ...]                               # Try remotes (needs store.toml); never against the real data in tests
uv run store push [--to NAME ...] [--label L] [--note N]    # Snapshot data/ and the weights to the remotes
uv run store list|status [--on NAME]                        # Snapshots on a remote; what a push would send
uv run store pull latest [--from NAME] [--only GLOB ...] [--into DIR] [--force]   # Restore; the record only with --only data/dartscorer.db
uv run store verify [--on NAME] [--deep] [SNAPSHOT]         # Objects present and right
uv run store copy SNAPSHOT --from A --to B                  # Resync one remote from another
uv run python scripts/eval_tip.py --json runs/tip/darttip/eval.json   # Evaluate and write the result publish needs (--calibration PATH scores older frames with the calibration in use then; --calibration by-time picks it per frame from the dated board_homography.<replaced at>.npz files)
uv run weights list|which                                   # Published versions; which one the local weights are (needs HF_REPO_ID)
uv run weights pull TAG                                     # Fetch a version's weights (never for real in tests)
uv run weights publish tip --snapshot NAME [--note N]       # Publish the tip model (public: owner only; --unverified for old weights)
uv run dartboard [--db PATH] [--port N] [--no-browser]      # Browse/edit the dart record without the scorer
uv run python scripts/compare_homography.py --browse        # Compare homography vs labels
uv run python scripts/generate_dataset_yaml.py              # Regenerate dataset.yaml
uv run python -m pytest test_board.py test_tipdata.py test_boardfit.py test_record.py test_webapp.py test_recorder.py test_seed_record.py test_stats.py test_backfill.py test_boardfx.py test_preview_fx.py test_live.py test_overlaypage.py test_preview_overlay.py test_playlabels.py test_dartlabels.py test_labelkit.py test_labelpage.py test_build_tip_dataset.py test_conditions.py test_picturecheck.py test_analyze_conditions.py test_storebackends.py test_store.py test_storecli.py test_weights.py test_weightscli.py test_eval_tip.py test_scorer.py test_roundpicture.py test_livepage.py test_roundforms.py test_preview_live.py test_autolabels.py test_autocheck.py test_autolabelcli.py test_wholedarts.py test_darttracker_tails.py test_two_models.py test_scorer_whole_darts.py test_flag_defaults.py test_weights_scrub.py -v   # Run unit tests (QT_QPA_PLATFORM=offscreen if headless)
```

## Important conventions

- Uses `uv` exclusively (no pip, no conda)
- Package installed from `src/dartscorer/` via pyproject.toml entry points
- `QT_QPA_PLATFORM=xcb` must be set before importing cv2
- eMeet C950 mic must be unmuted in PipeWire before audio features work
- `sounddevice` playback is broken (PipeWire routing) — use `paplay` via subprocess
- Cameras are ephemeral: three are usually present (eMeet C950 = dartboard, Logitech C922 = Discord, OBS Virtual Camera) and `/dev/videoN` numbers reshuffle. The dartboard camera is found by name (`config.CAMERA_NAME`); never hard-code a device path. `DARTSCORER_CAMERA=/dev/videoN` overrides for one run
- All data lives under `data/` which is gitignored
- Board homography MUST be calibrated with same undistort setting as collection and scorer. Since 0.19.1 all three leave the lens alone unless `--undistort` is given; `--no-undistort` is still accepted
- Board calibration is a `board.BoardMapping` (homography + one lens term), loaded with `board.load_board_mapping()`. Never load `["homography"]` from the npz directly or invert it by hand; use `apply_homography` / `image_from_board`, which accept either form
- Preferred calibration is `calibrate --auto`: rings give position/tilt/lens, the black/cream sectors give rotation. No clicks, no checkerboard. It needs an empty board with 20 within ~17° of straight up, and refuses otherwise
- `calibrate --lens` (checkerboard) and `data/lens_params.npz` are legacy: nothing reads the file without `--undistort`, and the board fit estimates the lens term itself
- In the click fallback, the 21 clicks only seed the calibration. `boardfit.py` then fits it to the red/green ring edges of the empty board (ring error 1.7 mm -> 0.4 mm). `calibrate --board` does this automatically; `--refine` redoes it without clicking
- The calibration is in CROPPED-frame pixels. Tips never get a crop offset added
- When classes change, run `scripts/generate_dataset_yaml.py` to update dataset.yaml

## Architecture decisions to respect

- 62 classes (segment-only, no ordinal encoding) — MISS handled by geometry, not YOLO
- Board homography used for annotation guessing + geometry confidence check
- Homography rotation fix: canonical destinations use sector MIDPOINTS (i*18°), not boundary wires (i*18°-9°), because users click sector centers even when told to click wires
- Legacy code in `old/` — don't modify or build on it
- collect.py has an explicit UIState enum: WARMUP → LISTENING → SETTLING → COLLECTING → ANNOTATING → REVIEW → PULL_DARTS
- Only LISTENING state checks triggers — all other states ignore them
