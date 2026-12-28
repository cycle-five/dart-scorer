# Dartscorer

Automatic dart scoring system using a single USB webcam (~$20) and YOLO object detection. A camera watches a dartboard, a 63-class YOLO model classifies where each dart lands, and the system scores the game in real time. Board geometry provides a confidence check via homography.

Built as a personal project with the potential to serve local dart leagues.

## How It Works

```
Camera Frame → Crop → YOLO (63-class) → Segment + Score
                                ↓
                        Geometry Check (homography → polar → wire distance)
                                ↓
                        Confidence: YOLO + geometry agree? → display
```

Each board segment is its own YOLO class — 20 sectors x 3 rings (single/double/triple) + bulls + miss = 63 classes. The model directly predicts the segment from the dart's visual appearance and board position. No ordinal prediction — dart order comes from frame sequence.

## Hardware

- **Camera**: Any USB webcam (~$20). Developed with eMeet C950 at 1024x576 MJPG
- **Board**: Standard WDF dartboard (e.g. Viper Razorback)
- **GPU**: NVIDIA GPU recommended for training (RTX 3080 trains in ~17 min)
- **Optional**: Side camera at oblique angle for improved detection (future)

## Quick Start

```bash
# Install dependencies (uses uv, not pip)
uv sync

# 1. Set crop region (dartboard area only)
uv run python calibrate.py --crop

# 2. Calibrate board homography (for annotation guessing + confidence checks)
uv run python calibrate.py --board

# 3. Collect training data (throw darts, click tips, labels auto-guessed)
uv run python collect.py collect --trigger video

# 4. Train the model
uv run python train.py --epochs 100

# 5. Score!
uv run python scorer.py
```

## Calibration

```bash
# Lens distortion (optional — only used with --undistort)
uv run python calibrate.py --lens

# Crop to dartboard region (required)
uv run python calibrate.py --crop

# Board homography (21-point click calibration)
# Without lens undistortion, like collection and scorer (--undistort on all three changes that)
uv run python calibrate.py --board

# Audio trigger training (optional — alternative to video trigger)
uv run python audio_trigger.py --record     # collect dart/noise samples
uv run python audio_trigger.py --train      # train classifier
uv run python audio_trigger.py --test       # verify live
```

## Data Collection

```bash
# Full collection: capture + annotate (recommended)
uv run python collect.py collect --trigger video

# Capture only (label later)
uv run python collect.py capture --trigger video

# Label previously captured frames
uv run python collect.py label
```

### Trigger modes
- **video** (recommended): Frame differencing detects dart arrival
- **audio**: ML classifier on microphone detects impact sound
- **manual**: SPACE key only

### Collection workflow
1. Throw dart → auto-capture → settle delay
2. Frame freezes → click dart tip → segment auto-guessed from homography
3. Accept guess or type correction (e.g. `t20`, `s5`, `dbull`) + ENTER
4. Auto-advances to next frame; after 3 darts → review screen
5. Pull darts → auto-detects board is clear → next round

### Controls (annotation)
| Key | Action |
|-----|--------|
| Click | Mark dart tip |
| ENTER | Accept guess / save |
| ESC | Discard entire batch (deletes saved files) |
| B | Mark dart as bounced out (skip frame) |
| Z | Undo last annotation |
| X | Edit mode (in review): select dart 1/2/3, then type new label or click to reposition tip |
| +/- | Adjust trigger sensitivity |
| Q | Quit |

### Control panel
The control panel displays:
- Trigger waveform and thresholds
- Current state and dart count
- Files saved this batch (with full paths)
- **3 classes most in need of training data** (updates live)

### Filenames
Frames use timestamp-based naming to prevent overwrites:
```
20260325_143052_123_raw_674x569.png
YYYYMMDD_HHMMSS_fff_{undistort|raw}_{W}x{H}.ext
```

## Training

```bash
# Train from scratch (pretrained YOLOv8n backbone)
uv run python train.py --epochs 100

# Fine-tune from current best model
uv run python train.py --weights best --epochs 100

# Focus on specific underperforming classes
uv run python train.py --focus D3,D11,T10 --weights best --patience 50

# Auto-focus on the 10 weakest classes
uv run python train.py --auto-focus 10 --weights best --patience 50

# Balanced pre-training (equal representation per class)
uv run python train.py --balanced

# Evaluate current model
uv run python train.py --eval

# Resume interrupted training
uv run python train.py --resume
```

### Snapshots
```bash
uv run python train.py --snapshot "before-doubles-push"
uv run python train.py --list-snapshots
uv run python train.py --restore "before-doubles-push"
```

### Training targets
- **Minimum**: ~20 examples per class (model learns the class exists)
- **Functional**: ~50 per class (reasonable detection)
- **Solid**: ~100+ per class (good generalization)

### Labelling play frames

Normal play saves a picture for every scored dart, but those pictures are not training data until they are labelled, by you or by [`autolabel`](docs/autolabel.md). You can click the true tip, and the back of the flight (the tail), of each dart on those pictures, so they can be used to train the tip model. A label belongs to a dart, not to a picture: you click it once, on the picture where it landed, and the later pictures of the round carry it forward.

You can label from three places, and all use the same labelling part:

- **Live page.** "Label this round", or click a round under "Earlier rounds". The last picture's "Save, back to the live board" returns to the board.

- **History.** Each round has a chip beside its name ("not labelled", "partly labelled 1/3", "labelled 3/3") and each dart a small mark. Click the chip to open that round's pictures over the page; Escape or Close returns. `/?label=<round id>` opens it directly.
- **Label page.** `uv run scorer` serves it on the same port as the history page, and so does `uv run dartboard`. It is the tab "Label"; from the history page, press `l`. A column of rounds sits beside the pictures. The chips at the top choose what to go through (newest first):

  | Chip | Shows rounds with at least one dart that is |
  |------|---------------------------------------------|
  | Everything | any dart |
  | Reviewed | one you have confirmed, corrected, deleted or added |
  | Model was wrong | one you corrected, deleted or added |
  | Unsure | one the history page flags as unsure |
  | Unsure, was right | flagged unsure, and you confirmed it |
  | Unsure, was wrong | flagged unsure, and you corrected or deleted it |
  | Unlabelled | a round that is not yet fully labelled |
  | Covered tips | one whose tip was hidden, so the scorer guessed its place, and that still needs a label or a look at its score (the row says which; "Open in History" is where you correct a score) |
  | Worth a look | not by dart: the rounds `autolabel` could not settle and that are worth your time (see below) |

  The session picker limits the list to one session. "To do" jumps to the first round in the list that is not fully labelled. "Open in History" opens the round on the history page.

To label a round:

1. Click the tip of the first dart: where the steel point enters the board, not the end of the barrel. The lens beside the picture shows the area under the pointer at five times.
2. Click its tail: the centre of the back end of the flight. If you cannot see the point (a dart hidden behind another dart's flight), Shift+click, or press "Hidden (guess)" first, and place it where it must be; it is stored as guessed. If a tail cannot be placed at all (out of the picture), press "No tail".
3. The next dart in the picture becomes the active one; click its row to jump to another. Darts from earlier pictures of the round are drawn in white and carry their labels forward. If a later dart knocked one, press "Moved" on it and click it again on this picture. "Gone" says it is no longer on the board from this picture on, and "Bring back" undoes that. "Redo" takes your points off a dart you just clicked.
4. "Save and next" (Enter) saves the picture's changes and goes to the next picture, then the next round. After saving, the model's tip is drawn in amber with a line to your click, and a note says how far off it was and warns when your click lands in a different bed than the record says. In this labelling view the model's tip is not shown for a dart until you have saved a label for it (History's own frame drawing still shows the model's tip, as it always has). A picture with no darts of its own (a phantom) saves as "checked" when it is right; an empty picture needs a second deliberate Enter, and then counts as an example of an empty board. "Skip picture" leaves a picture out of training (hand in shot, dart half out).
5. If the picture shows a dart that is not in the list, the scorer missed it. Press "Another dart here" and type where it is (`miss`, `s20`, `t20`, ...): it is added to the round just before the picture's own dart, and you label it straight away. Without this the picture would count as finished and teach the model that the dart is not there.

| Key | Action |
|-----|--------|
| Click | Place the tip, then the tail, of the active dart |
| Shift+click | Place a guessed (hidden) point |
| Right-click | Remove the nearest point |
| Enter | Save and go on |
| Space | No tail for the active dart |
| Backspace | Undo the last point |
| Delete | Skip the picture |
| Arrow keys | Previous or next picture |
| PageDown / PageUp | Next or previous round |
| Escape | Close (on History) |

Every action also has a button. The keys are all ones that keyboard-navigation extensions such as Vimium leave alone (they take the letter keys before the page sees them, and `x` closes the tab); there is no letter-key shortcut. Holding a key does nothing: Enter, Delete and Space act once per press. Nothing is written until you save, and leaving a picture with unsaved points asks first.

The check shows pixels always. It shows millimetres and beds only for sessions that started after the board calibration was last written, because earlier sessions were recorded against a different calibration.

Labels are written to `data/dart_labels.jsonl`, beside the record (beside the database when you run `dartboard --db`). The file is append-only and the newest line wins. Delete it to start over. Saving a label never changes a segment or a score; it can confirm a dart (below). Labels from the older Label page (`data/play_labels.jsonl`) are still read and still used, but nothing writes that file any more; those darts show as "tip only" until you add their tails. A round labelled with the old page asks for each dart's tail on each of its pictures (a tail added on one picture is not carried to the next), so an old round of three darts asks for six tails. Tails are stored but no model uses them yet.

`uv run python scripts/build_tip_dataset.py` includes the labelled play frames by default. It reads the dart record (read only; `--db PATH` names a different one) to know which darts are in each picture, and the label file beside it (`--dart-labels PATH`). `--no-guessed` leaves out pictures that hold a guessed tip. `--no-play` leaves out all play frames, and `--labels PATH` reads a different old label file.

`scripts/eval_tip.py` judges play frames from every session against the current calibration, so use `--from YYYYMMDD` to keep to sessions recorded since the last calibration. For frames from before the camera moved, `--calibration data/board_homography.<timestamp>.npz` scores with the calibration that was in use then (`calibrate` keeps each replaced file under the time it was replaced). `--calibration by-time` does that per frame, for a test split that spans several camera positions; the scoring header lists how many frames each file scored.

`scripts/eval_tip.py --json PATH` also writes the result as JSON; publishing a version needs that file (see [docs/weights.md](docs/weights.md)).

`uv run autolabel` labels the play pictures nobody has labelled: the tip model proposes each tip and Claude checks it.
It needs a Claude account (sign in with `ant auth login`), and it asks before spending, with a limit of $5 a run.
The dart record and your own labels are not changed.
Rounds where the scorer and autolabel disagree, or a tip is hidden, are listed on the Label page under "Worth a look".
`build_tip_dataset.py` then adds the automatic pictures to the training set only (`--no-auto` leaves them out). See [docs/autolabel.md](docs/autolabel.md).
Checking sends pictures of your board (crops and the whole cropped picture, and whoever's hand is in them) to Anthropic; no file name, score or session goes with them.

## Live Scoring

```bash
# Raw detection (no game tracking); --no-debug hides the detection details
uv run python scorer.py

# 501 game
uv run python scorer.py --game 501

# 301 game with custom confidence
uv run python scorer.py --game 301 --conf 0.3

# A second model that finds whole darts, tip to tail
uv run scorer --darts PATH
```

With `--darts PATH` a whole-dart model decides which darts are there, so a dart whose tip is covered by another dart's flight can be scored too, after about a second. Its place is then a guess: it shows as unsure (amber on the live page, "needs review" on the history page), so look at it once. The tip model still says where a visible tip is. No command trains such a model yet, and without `--darts` nothing changes.

If the scorer misses a dart, press `SPACE` in the scorer window. It looks again at a very low confidence and records the strongest box that is not a dart already scored. If it finds nothing, type the segment (`t20`, `d16`, `s5`, `sb`, `db`, `m`) and press ENTER, or ESC to cancel; the dart is saved as an added dart with its picture and no tip. A round made only of such darts does not end by itself: press `p` when you pull the darts: the round ends once the board looks empty (`r` would also reset a game). A held or double-tapped SPACE records only one dart. `y` and `n` work on a typed dart.

If the scorer records a dart that is not there, press `x` and then its number (`1`, `2` or `3`) while the darts are still in the board; ESC cancels. The dart is deleted from the record, its place is ignored until the round ends, and the scorer looks for the real one, which `SPACE` can also record. Deleting, restoring, adding or correcting a dart of the current round on the history page does the same to the running scorer.

`uv run scorer` opens the live page (`/live`, default port 8766, `--no-web` to disable, `--no-browser` to not open it): one page for a whole session of play. It shows the board with its lights, the round being thrown in large type, and the session's earlier rounds. Click a dart to correct it, confirm it or mark it "not a dart"; "Missed a dart" adds one; "Label this round" puts the labelling tool in the board's place. The picture warning appears on it, with "dismiss". A new round never closes what you are typing: it moves down the list with its round. It has no keys beyond Enter and Escape in its fields.

Every scored dart is saved to a local record. The history page (the "History" tab) is where you review, correct, delete and add darts of any session; `uv run dartboard` opens it without the scorer, and serves the live page too (no live picture). A Stats view (press `s`; `h` returns to History) shows averages, where darts land and scorer accuracy for this session, today or all time.

Saving a label whose tip you clicked on the real point, in the segment the scorer recorded, confirms that dart if nobody has reviewed it yet (only on the dart's own first picture, and only for sessions started after the board calibration was last written). When the click lies in another segment the dart's row says "label says Single 12", with a "use it" button that corrects it.

The scorer keeps one picture of each round, so "+ add a missed dart" on the history page shows it, while the darts are up or after you have pulled them, and saves it with the dart; that dart can then be labelled like any other. Untick "this picture shows the dart" when the dart is not in it. A dart thrown before one the scorer did find should be added at its place, not `last`, so that it is asked for when you label the later dart's picture; the page does this by itself when the round's picture is the one that later dart was scored from. It cannot when the first dart was missed, the second found and the third missed: choose place 1 for the first.

The live window lights up the board cell each dart landed in and flashes the round's total when the third dart lands or the darts are pulled; `--no-fx` turns this off. `uv run python scripts/preview_fx.py --frame IMG --calibration NPZ --out DIR` renders it on a saved frame.

### Picture check

The scorer compares its live picture with what the board calibration was made on. When they differ for about 15 seconds, an amber band at the bottom of the window says what is wrong and how to fix it:

| Warning | Meaning |
|---------|---------|
| The crop has changed | `calibrate --crop` was run after the board calibration |
| The picture is WxH | The picture is not the size the calibration saw |
| The board has moved | The rings are no longer where the calibration says (a bumped camera) |
| Darker / brighter | The light differs from calibration by more than a quarter |
| Washed out | The ring colours are much weaker than at calibration |
| Blurrier | The picture is much less sharp than at calibration |

`W` hides the warnings showing until the scorer restarts; a warning also clears by itself when the picture recovers. `--no-picture-check` turns the check off. The band is never drawn on saved frames or the stream overlay.

The lighting, colour and focus checks need a calibration made with this version: with the board empty, run `uv run calibrate --auto`. The tolerances are the `PICTURE_*` values in `config.py`.

Calibrating also measures where your board's number wires really are, and scores follow them; it prints a `Number wires:` line. If they cannot be measured, or the calibration was made before 0.22.0, they are taken to be evenly spaced.

### Scoring display
- Green: YOLO and geometry agree (high confidence)
- Yellow: Geometry uncertain (near wire)
- Red: YOLO and geometry disagree
- `[!geo]` / `[?]` / `[~]` markers indicate confidence level

### Controls (scoring)
| Key | Action |
|-----|--------|
| Q | Quit |
| R | Reset game |
| D | Toggle debug overlay |
| W | Dismiss a picture warning (until restart) |

## Streaming with OBS

`uv run scorer` also serves three pages for an OBS browser source (loopback only, no outside requests, no web fonts):

- **Board** (`/overlay`): your board as the camera sees it, straightened. It is a still picture of the empty board, taken while nothing is on it, with the light on it and your real darts cut out and laid on top. So the light is under the dart, and hands are not seen. Until the scorer has seen the empty board (it was started with darts up), you see the live picture with the lights over it. `under=off` always shows that. A landing dart sends a ring of light out of the bed, the bed settles to a steady glow, and its points pop beside the tip. The round total is drawn as glowing wire outlines. Lights follow the dart record, so correcting a dart with `n` or on the History page fixes the stream.
- **Neon board** (`/overlay/neon`): a drawn board, with nothing from the camera. Each dart flies in at its real place and angle, in the two main colours of its flight, and its bed lights up. After the third dart the total shows in the middle. A dart you typed in has no place, so only its bed lights. Without `--darts` the angle of a dart is a guess that is right about four times in five, and darts close together can look like a bundle. A flight that points out past the board's edge is cut off.
- **Scoreboard** (`/overlay/score`): a transparent page with a plate showing the three dart slots, the round total, the session's three-dart average and the last round's total.

The scorer prints the board, scoreboard and neon board URLs at start and, once it knows the picture size, `overlay: picture WxH, OBS browser source size 2Wx2H`. The live picture is sent only while a page is watching. `--no-web` turns the overlay off along with the live and history pages.

Add each page as a Browser source with **Local file** pointing at the matching file in `obs/`:

| Source | Local file | Size |
|--------|-----------|------|
| Board | `obs/board.html` | the size the scorer prints (twice the picture size) |
| Neon board | `obs/neon.html` | a square, for example 900x900 |
| Scoreboard | `obs/scoreboard.html` | about 1200x360 |

Tick "Use custom frame rate" and set 60 on each. Put each board in its own scene to switch between the two looks. The scorer window is now only the operator's view and is no longer captured.

Why local files and not the URL: a source pointed straight at `http://127.0.0.1:8766/overlay` shows nothing for ever if OBS starts before the scorer, because the page itself never loaded. The files in `obs/` always load; each one waits for the scorer, then frames the real page, which reconnects by itself from then on. The port is `const PORT = 8766;` at the top of each file; change it there if you run the scorer with `--port`.

**The `obs/` files have not been tried inside OBS by anyone yet** (a `file://` page framing a loopback page). If OBS refuses, add the plain URL as the Browser source instead and tick "Refresh browser when scene becomes active".

Chromium allows six connections to one host. A board source holds up to two (the events, and the live picture while it shows that), and a neon board or scoreboard source holds one. OBS browser sources most likely share that allowance, so add each page once and reuse it in other scenes with "Add Existing" instead of creating new sources. If a source stays blank or the average stops updating after you add more, check that first. Whether the sources really share the allowance has not been confirmed in OBS.

The camera board's picture is cut a little inside the board's rim, so the wall in the corners is transparent; `mask=off` turns that off, and the cut and its soft edge are `OVERLAY_BOARD_EDGE_MM` and `OVERLAY_EDGE_FEATHER_MM` in `config.py`.

The board pages take URL parameters, which go on the page's URL: `http://127.0.0.1:8766/overlay?total=off`. OBS's "Local file" option takes a plain path, so it cannot carry a parameter. To use one with the shell file, untick "Local file" and enter the file as a URL, `file:///full/path/to/obs/board.html?total=off`; the shell passes its query string on to the page. This has not been tried inside OBS either.

- `total=off`: no round total on the board (the scoreboard carries it); both boards

The rest are for the camera board (`/overlay`) only:

- `under=off`: the live picture with the lights over it, hands and all
- `points=off`: no per-dart points pop
- `video=off`: lights only, transparent, for a native capture underneath
- `mask=off`: show the whole picture instead of cutting it to the board
- `flat=off`: show the board at the camera's angle instead of straightened to head on (the straightened page is square)

To arrange the scene without throwing darts, stop the scorer and run the preview on the port the files look at:

```bash
uv run python scripts/preview_overlay.py --port 8766 --loop
```

It plays scripted rounds on a drawn board with drawn darts, with no camera, and never touches the real record. It serves all three pages. `--scene NAME` holds one state (default `three`; also `empty`, `one`, `ton`, `high`, `max`, `spread`, `miss`, `short`, `inline`, `dark`, `typed`), `--frame IMG --calibration NPZ` use a saved frame instead of the drawn board (no darts are drawn on it), and `--shots DIR` writes screenshots of the planned moments.

## Backing up the data

`data/` and `runs/` are not in git. The snapshot store copies them to a folder, an SSH host, an S3 bucket, or any mix of the three. A snapshot is a named list of files and hashes, and you can pull it back onto this or another machine. Remotes only grow; nothing is deleted from them.

```bash
cp store.example.toml store.toml       # then edit it
uv run store check                     # try each remote
uv run store push --label tip-v2       # send a snapshot
uv run store pull latest               # restore onto a new machine
```

Setting up each kind of remote, every command, and a nightly timer are in [docs/store.md](docs/store.md).

## Models

The tip model's weights are published as numbered versions on Hugging Face at [cyclefive/dart-tip](https://huggingface.co/cyclefive/dart-tip) (`HF_REPO_ID` in `config.py`). Each version is tied to the snapshot holding the labels it was trained on, and the scorer prints which version it is running.

```bash
uv run weights list                    # published versions
uv run weights pull tip-v2             # fetch one onto this machine
uv run weights which                   # which version the local weights are
uv run weights publish tip --snapshot NAME   # publish (public, so read docs/weights.md first)
uv run weights scrub tip               # remove this machine's paths from the local weights
```

The order is push, build, train, evaluate on the test split, publish. `publish` refuses a weights file that carries this machine's paths (home directory, project directory, login name); `uv run weights scrub tip` removes them. Today's model needs `weights scrub tip`, a fresh `eval_tip.py --json`, then `publish tip --unverified`; run the read-only `uv run weights list` against the new repo first to prove the login.

Set-up, the order that makes a verifiable version, and what each refusal means are in [docs/weights.md](docs/weights.md).

## Analysis Tools

```bash
# Class distribution heatmap
uv run python analyze_data.py
uv run python analyze_data.py --save

# Resolution quality, bbox calibration, confidence model analysis
uv run python analyze_resolution.py
uv run python analyze_resolution.py --sharpness
uv run python analyze_resolution.py --confidence

# Compare homography predictions vs labels
uv run python compare_homography.py --browse
uv run python compare_homography.py --report

# Lighting, colour and sharpness of the training pictures against play frames
uv run python scripts/analyze_conditions.py

# Label browser (web UI)
uv run python label_analyzer.py
# Opens http://localhost:8765
```

## Data Migration

```bash
# Convert old v1 data (189-class) to v3 (63-class)
uv run python convert_v1_to_v3.py                   # dry run
uv run python convert_v1_to_v3.py --convert --skip-bad-frames

# Migrate all data to new directory structure
uv run python migrate_data.py              # dry run
uv run python migrate_data.py --migrate

# Regenerate dataset.yaml after changes
uv run python generate_dataset_yaml.py
```

## Project Structure

```
dartscorer/
├── config.py                 # Central configuration (paths, constants, geometry)
├── classes_v2.py             # 63-class definitions (segments only, no ordinals)
├── board.py                  # Board geometry, scoring, confidence model (arc-length)
│
├── collect.py                # Data collection UI (video/audio/manual triggers)
├── train.py                  # YOLO training (standard, balanced, focused)
├── scorer.py                 # Live scoring with game tracking (301/501)
├── yolo_detector.py          # YOLO inference + geometry confidence check
├── calibrate.py              # Lens, crop, and board homography calibration
│
├── analyze_data.py           # Class distribution analysis + heatmap
├── analyze_resolution.py     # Resolution quality and confidence model validation
├── compare_homography.py     # Homography accuracy comparison
├── label_analyzer.py         # Web-based label browser (localhost:8765)
│
├── audio_trigger.py          # ML audio dart classifier (MFCC + RandomForest)
├── window_manager.py         # Persistent OpenCV window sizes
│
├── dartlabels.py             # Dart labels (tip and tail per dart): file, resolve, status, save, queue
├── labelkit.py               # The labelling part used by History and the Label page
├── playlabels.py             # Old play_labels.jsonl (read only) and point pairing
├── labelpage.py              # The Label page (/label): filters, round queue, hosts the kit
│
├── convert_v1_to_v3.py       # V1 (189-class) → V3 (63-class) label conversion
├── convert_v1_data.py        # V1 → V2 conversion (historical)
├── migrate_data.py           # Migrate data to timestamp-based directory structure
├── generate_dataset_yaml.py  # Regenerate YOLO dataset config
│
├── detector.py               # Legacy classical CV detector (reference only)
├── optimize.py               # Legacy parameter optimizer (reference only)
├── classes.py                # Legacy 189-class definitions (reference only)
│
└── data/
    ├── v3/                   # Active training dataset
    │   ├── images/           # YYYYMMDD_HHMMSS_fff_raw_WxH.png
    │   ├── labels/           # Matching YOLO label files
    │   ├── dataset.yaml      # YOLO dataset config
    │   └── annotations.jsonl # Collection metadata
    ├── audio/
    │   ├── samples/          # Audio clips (.npy)
    │   └── dart_classifier.pkl → .joblib
    ├── dart_labels.jsonl     # Clicked tips and tails per dart (append-only)
    ├── play_labels.jsonl     # Older clicked tips on play frames (no longer written)
    ├── lens_params.npz       # Camera intrinsics
    ├── board_homography.npz  # Perspective transform
    └── crop_roi.npz          # Crop region
```

## Architecture History

| Version | Classes | Approach | Status |
|---------|---------|----------|--------|
| V1 | 189 (3 ordinals x 63 segments) | Direct YOLO classification | Ordinal confusion, stuck classes |
| V2 | 1 ("dart") | YOLO detection + geometry classification | Overcomplicated, bbox issues |
| **V3** | **63 (segments only)** | **Direct YOLO classification + geometry confidence** | **Active** |

The key insight: V1's model could classify segments well — the only problem was fragmenting data across 3 ordinals. V3 collapses ordinals (determined by frame order), giving 3x more data per class.

## Configuration

All tunable constants live in `config.py`:
- Camera settings (device, resolution)
- Board geometry (WDF standard dimensions in mm)
- Classification confidence (arc-length wire proximity model)
- YOLO defaults (confidence, IoU thresholds)
- Video trigger parameters
- Bounding box expansion fractions (resolution-relative)
- File paths (dataset, calibration, logs)

## Licence

Copyright (C) 2026 Cycle Five.

This program is free software: you can redistribute it and/or modify it under the terms of the GNU Affero General Public License as published by the Free Software Foundation, either version 3 of the License, or (at your option) any later version. It comes with no warranty. The full text is in [LICENSE](LICENSE).

The models are trained with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics), which is AGPL-3.0; trained weights are published under the same licence.
