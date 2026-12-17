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
uv run python calibrate.py --board --no-undistort

# 3. Collect training data (throw darts, click tips, labels auto-guessed)
uv run python collect.py collect --trigger video --no-undistort

# 4. Train the model
uv run python train.py --epochs 100

# 5. Score!
uv run python scorer.py --debug
```

## Calibration

```bash
# Lens distortion (optional — skip if using --no-undistort everywhere)
uv run python calibrate.py --lens

# Crop to dartboard region (required)
uv run python calibrate.py --crop

# Board homography (21-point click calibration)
# MUST match undistort setting used in collection
uv run python calibrate.py --board --no-undistort

# Audio trigger training (optional — alternative to video trigger)
uv run python audio_trigger.py --record     # collect dart/noise samples
uv run python audio_trigger.py --train      # train classifier
uv run python audio_trigger.py --test       # verify live
```

## Data Collection

```bash
# Full collection: capture + annotate (recommended)
uv run python collect.py collect --trigger video --no-undistort

# Capture only (label later)
uv run python collect.py capture --trigger video --no-undistort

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

Normal play saves a picture for every scored dart, but those pictures are not training data yet: only tips you clicked yourself are. The Label page lets you click the true tips on play frames so they can be used to train the tip model.

1. Open the page. `uv run scorer` serves it on the same port as the history page, and so does `uv run dartboard`. It is the third tab, "Label"; from the history page, press `l`.
2. Pick what to go through with the chips at the top. Newest rounds come first.

   | Chip | Shows rounds with at least one dart that is |
   |------|---------------------------------------------|
   | Everything | any dart |
   | Reviewed | one you have confirmed, corrected, deleted or added |
   | Model was wrong | one you corrected, deleted or added |
   | Unsure | one the history page flags as unsure |
   | Unsure, was right | flagged unsure, and you confirmed it |
   | Unsure, was wrong | flagged unsure, and you corrected or deleted it |

   The session picker limits the list to one session. "To do only" hides rounds where every frame is already labelled or skipped; it is on by default.
3. Click the tip of every dart in the picture: where the steel point enters the board, not the end of the barrel. The lens beside the picture shows the area under the pointer at six times. You are shown the whole round, not one dart, because every tip in a picture has to be clicked, including darts thrown earlier in the round. A frame you have not labelled starts with the tips from the nearest earlier labelled frame of the round; nothing is saved until you save.
4. Save with Enter or Space (a frame with no tips at all asks for a second Enter; holding a key does nothing). After saving, the model's tips are drawn in amber with a line to your click, and the frame's row says how far off it was, and warns when your click lands in a different bed than the record says, when a dart has no click near it, or when the number of tips differs from what the record expects. The model's tip is not shown for a frame until you have saved it. After the last frame of a round the page stays so you can read the check; press Enter again for the next round.

| Key | Action |
|-----|--------|
| Click | Add a tip |
| Right-click | Remove the nearest tip |
| Z or Backspace | Remove the tip you added most recently on this frame (does nothing when only carried or saved tips remain) |
| Enter / Space | Save the frame and go on |
| X or Delete | Skip the frame (hand in shot, dart half out) and go on; after a round's last frame it goes to the next round |
| U | Clear the frame's label |
| J, K or the arrow keys | Next or previous frame |
| N / P, or PageDown / PageUp | Next or previous round |
| O | Open this round in History |
| H / S | History / Stats |

Every action also has a button under the zoom lens. If your browser has a keyboard-navigation extension such as Vimium, it takes the letter keys before the page sees them (X closes the tab). Use the buttons or Delete, Backspace, the arrows and PageDown / PageUp, or add the scorer's address (`http://127.0.0.1:8766/*`) to the extension's excluded pages; that also frees the history page's keys.

The check shows pixels always. It shows millimetres and beds only for sessions that started after the board calibration was last written, because earlier sessions were recorded against a different calibration.

Labels are written to `data/play_labels.jsonl`, beside the record (beside the database when you run `dartboard --db`). The file is append-only and the newest line for a frame wins. Delete it to start over. The label page never changes the dart record.

`uv run python scripts/build_tip_dataset.py` includes the clicked play frames by default when the file exists. `--no-play` leaves them out, and `--labels PATH` reads a different file.

`scripts/eval_tip.py` judges play frames from every session against the current calibration, so use `--from YYYYMMDD` to keep to sessions recorded since the last calibration. For frames from before the camera moved, `--calibration data/board_homography.<timestamp>.npz` scores with the calibration that was in use then (`calibrate` keeps each replaced file under the time it was replaced). `--calibration by-time` does that per frame, for a test split that spans several camera positions; the scoring header lists how many frames each file scored.

`scripts/eval_tip.py --json PATH` also writes the result as JSON; publishing a version needs that file (see [docs/weights.md](docs/weights.md)).

## Live Scoring

```bash
# Raw detection (no game tracking)
uv run python scorer.py --debug

# 501 game
uv run python scorer.py --game 501

# 301 game with custom confidence
uv run python scorer.py --game 301 --conf 0.3
```

If the scorer misses a dart, press `SPACE` in the scorer window. It looks again at a very low confidence and records the strongest box that is not a dart already scored. If it finds nothing, type the segment (`t20`, `d16`, `s5`, `sb`, `db`, `m`) and press ENTER, or ESC to cancel; the dart is saved as an added dart with its picture and no tip. A round made only of such darts does not end by itself: press `p` when you pull the darts: the round ends once the board looks empty (`r` would also reset a game). A held or double-tapped SPACE records only one dart. `y` and `n` work on a typed dart.

Every scored dart is saved to a local record. `uv run scorer` serves a history page (default port 8766, `--no-web` to disable) where you can review, correct, delete and add darts; `uv run dartboard` serves the same page without the scorer. A Stats view (press `s`; `h` returns to History) shows averages, where darts land and scorer accuracy for this session, today or all time.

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

The lighting, colour and focus checks need a calibration made with this version: with the board empty, run `uv run calibrate --auto --no-undistort`. The tolerances are the `PICTURE_*` values in `config.py`.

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

`uv run scorer` also serves two pages for an OBS browser source (loopback only, no outside requests, no web fonts):

- **Board** (`/overlay`): the clean camera picture (no debug boxes, no HUD text) with lights drawn over it. A landing dart sends a ring of light out of the bed, the bed settles to a steady glow, and its points pop beside the tip. The round total is drawn as glowing wire outlines. Lights follow the dart record, so correcting a dart with `n` or on the History page fixes the stream.
- **Scoreboard** (`/overlay/score`): a transparent page with a plate showing the three dart slots, the round total, the session's three-dart average and the last round's total.

The scorer prints both URLs at start and, once it knows the picture size, `overlay: picture WxH, OBS browser source size 2Wx2H`. It publishes the picture only while a page is watching, so the overlay costs nothing when OBS is not showing it. `--no-web` turns the overlay off along with the history page.

Add each page as a Browser source with **Local file** pointing at the matching file in `obs/`:

| Source | Local file | Size |
|--------|-----------|------|
| Board | `obs/board.html` | the size the scorer prints (twice the picture size) |
| Scoreboard | `obs/scoreboard.html` | about 1200x360 |

Tick "Use custom frame rate" and set 60 on both. The scorer window is now only the operator's view and is no longer captured.

Why local files and not the URL: a source pointed straight at `http://127.0.0.1:8766/overlay` shows nothing for ever if OBS starts before the scorer, because the page itself never loaded. The files in `obs/` always load; each one waits for the scorer, then frames the real page, which reconnects by itself from then on. The port is `const PORT = 8766;` at the top of each file; change it there if you run the scorer with `--port`.

**The `obs/` files have not been tried inside OBS by anyone yet** (a `file://` page framing a loopback page). If OBS refuses, add the plain URL as the Browser source instead and tick "Refresh browser when scene becomes active".

Chromium allows six connections to one host. Each board source holds two (the picture and the events) and each scoreboard source holds one. OBS browser sources most likely share that allowance, so add each page once and reuse it in other scenes with "Add Existing" instead of creating new sources. If a source stays blank or the average stops updating after you add more, check that first. Whether the sources really share the allowance has not been confirmed in OBS.

The picture is cut a little inside the board's rim, so the wall in the corners is transparent; `mask=off` turns that off, and the cut and its soft edge are `OVERLAY_BOARD_EDGE_MM` and `OVERLAY_EDGE_FEATHER_MM` in `config.py`.

The board page takes URL parameters, which go on the page's URL: `http://127.0.0.1:8766/overlay?total=off`. OBS's "Local file" option takes a plain path, so it cannot carry a parameter. To use one with the shell file, untick "Local file" and enter the file as a URL, `file:///full/path/to/obs/board.html?total=off`; the shell passes its query string on to the page. This has not been tried inside OBS either.

- `total=off`: no round total on the board (the scoreboard carries it)
- `points=off`: no per-dart points pop
- `video=off`: lights only, transparent, for a native capture underneath
- `mask=off`: show the whole picture instead of cutting it to the board

To arrange the scene without throwing darts, stop the scorer and run the preview on the port the files look at:

```bash
uv run python scripts/preview_overlay.py --port 8766 --loop
```

It plays scripted rounds on a drawn board with no camera and never touches the real record. `--scene NAME` holds one state (default `three`; also `empty`, `one`, `ton`, `high`, `max`, `spread`, `miss`, `short`), `--frame IMG --calibration NPZ` use a saved frame instead of the drawn board, and `--shots DIR` writes screenshots of the planned moments.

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
├── playlabels.py             # Play-frame label file, filters, queue, check after saving
├── labelpage.py              # The Label page (/label) for clicking tips on play frames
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
    ├── play_labels.jsonl     # Clicked tips on play frames (append-only)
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
