# Dart labels: tips, tails, and labelling wherever a round is shown — design

Date: 2026-12-16. Size: a project. Ships as 0.12.0, on top of 0.11.0 (`force-dart`).

## Why

The owner labels while using the scorer, every time. Today that means a
separate page whose labels are bare tip points per picture, with no record of
which dart a point is. Two things are wanted:

1. **Tails.** Start collecting the dart's tail as well as its tip, to ease
   towards a keypoint model later without changing the model or scorer now.
2. **Labelling as a part, not a page.** In the owner's words: "Labeled is an
   attribute of a dart, and should be able to trickle up to a round as
   unlabeled, labeled, partially labeled, and anywhere a round of darts is,
   it would be really cool to be able to click and either see the labels
   (maybe edit; the ability yes, it's up to the UI if it's exposed), or add
   the labels if they aren't there."

## What the owner decided

- A label belongs to a dart. It is clicked once, on the picture where the dart
  landed, and later pictures of the round inherit it. A dart that a later dart
  knocked is clicked again on the later picture.
- A tail is stored as seen (clicked on the real point), guessed (hidden, placed
  from the shaft) or none (outside the picture, or cannot tell).
- A tip gets the same seen / guessed mark: a tip hidden under another dart's
  flight is clicked as guessed.
- The tail point is the very back of the dart: the centre of the flight's rear end.
- Nothing is ripped out yet: the collector, `annotations.jsonl` and the old
  `play_labels.jsonl` stay.

Everything else in this document is the builder's call, marked where it matters.

## Goals

- One labelling part ("the label kit") used by the History page and the Label page.
- Per dart: tip and tail, each seen or guessed; tail may be none.
- Each dart shows as unlabelled, tip only, or labelled; each round as
  unlabelled, partly labelled or labelled.
- Everything labelled so far stays valid and stays in training.
- The tip dataset is built from the new labels as well as the old.

## Not in this change

- No keypoint (pose) dataset, no training change, no scorer change. Tails are
  collected and stored; nothing reads them for training yet.
- No labelling inside the scorer's OpenCV window. "Scoring page" means the
  pages the scorer serves.
- The collector is untouched.
- No schema change to the record (issue #6 still open). Labels stay in a file.

## Must never happen

- A model's guess stored as a click. The model's tip is still withheld until
  the dart has a saved label; there is still no "accept the model's tip".
- The label kit writing to the dart record. It writes only the label file.
- A held key labelling anything. Points are made by clicks only; a key only
  saves, undoes or moves.
- An old label lost or silently changed. `play_labels.jsonl` is never written
  again and never deleted.
- A letter key as the only way to do something (the owner's browser runs Vimium).

## Approaches

1. **Per-dart lines, resolved when read (chosen).** A new append-only file
   holds one line per (dart, picture). What a picture shows is worked out when
   read: each dart in it takes its newest label from that picture or the
   nearest earlier one. Status falls out of the same data. Old per-picture
   labels are read through an adapter as tip-only dart labels.
2. Extend the old per-picture lines with a dart id and a tail on each point.
   Smallest change to the builder, but "labelled" stays a fact about a
   picture: a dart clicked once would still be stored again in every later
   picture, and a round's state would have to be guessed back from pictures.
   This is the model the owner asked to leave.
3. Columns in the dart record. The truest reading of "an attribute of a dart",
   but it needs a schema migration while the two-thread open flake (issue #6)
   is unfixed, and it would make the label kit a writer of the record.

## The data

### The file

`<record directory>/dart_labels.jsonl` (`config.DART_LABELS_NAME`), append-only,
one JSON object per line, one append per save under a lock (the existing
`playlabels.append_label`). The newest line per key wins. Two kinds of line.

A **dart line**, key `(dart_id, picture)`:

```json
{"kind": "dart", "dart_id": 3412, "picture": 3412, "round_id": 1200,
 "session_id": 40, "frame": "frames/40/r6_1797460358894.jpg",
 "taken_at": 1797460358.9, "width": 593, "height": 570,
 "state": "labelled",
 "tip": {"x": 361.28, "y": 325.22, "seen": false},
 "tail": {"x": 402.5, "y": 371.0, "seen": true},
 "segment": "S13", "source": "click", "timestamp": 1797460460.9}
```

- `picture` is the id of the dart whose saved frame the points were clicked on.
- `state`: `labelled`, `gone` (the dart is no longer in the board from this
  picture on; no points) or `cleared` (this line's key is forgotten).
- `tip` is required for `labelled`. `seen: false` means guessed.
- `tail` is `{"x","y","seen"}`, or `{"none": true}` (decided: no tail can be
  placed), or `null` (not decided yet).
- `segment` is the dart's segment when its status is `confirmed`, `corrected`
  or `added`, else `null`, fixed when saved (as today).
- Coordinates are picture pixels, rounded to 2 places, inside the picture.

A **picture line**, key `picture`:

```json
{"kind": "picture", "picture": 3408, "round_id": 1199, "session_id": 40,
 "frame": "frames/40/r5_1797460204448.jpg", "taken_at": 1797460204.4,
 "width": 593, "height": 570, "state": "checked", "timestamp": 1797460500.0}
```

- `state`: `checked` (the owner looked: the darts listed for this picture are
  all the darts in it), `excluded` (do not train on this picture) or `cleared`.

A line whose `frame` differs from the frame dart's current `frame_path` is
ignored, as today. Damaged lines are skipped.

### Which darts are in a picture

Pictures are the saved frames of the round's darts, in dart id order. For the
picture of dart P, a dart D is in it when D is not `deleted`, D is not `gone`
as of this picture, and:

- P is live (not deleted): `D.position <= P.position`;
- P is deleted: `D.id < P.id`.

A dart's **home picture** is the first picture that contains it. A dart with no
picture at all (added in History as the last dart, with no frame) cannot be
labelled and is left out of every count.

### What a picture shows (resolution)

For dart D in picture P: the newest non-cleared dart line with key `(D, Q)`
where Q is P or the nearest earlier picture of the round that has one. A
`gone` line removes D from P and every later picture. Inheritance runs forward
only: a label clicked on a later picture never applies to an earlier one.

### Old labels

`play_labels.jsonl` is read as before and never written. For each old
`labelled` picture, its tips are paired with the darts in that picture by
nearest recorded model tip (the existing `_pair` and reach). When every tip
pairs and the count equals the number of darts in the picture, each pair
becomes a dart line `(D, P)` with `tip.seen = true`, `tail = null`,
`"legacy": true`, and the picture counts as checked. An old `excluded` picture
becomes an excluded picture line. Anything else (a tip that does not pair, a
count that differs) is left as an old picture: the tip dataset still uses it
exactly as today, and the kit shows it as "old label". A line in
`dart_labels.jsonl` always wins over an adapted one.

### Status

- Dart, from its label in its home picture: `unlabelled` (none), `tip`
  (tip, tail not decided), `labelled` (tip, and tail placed or none),
  `gone` never applies at home. A dart whose home picture is `excluded`
  counts as `excluded`.
- Round, over its live darts that have a home picture: `labelled` when every
  one is `labelled` or `excluded`; `unlabelled` when every one is
  `unlabelled`; otherwise `partial`. No such darts: `none`.
- Old labels therefore show as `tip` and their rounds as `partial`: the tails
  are missing, which is true.

Status is computed per request and never stored. The server keeps the parsed
label files in memory, keyed by each file's size and modification time.

### When a picture is training data

A picture is usable when it is not excluded, exists at the stored size, every
dart in it resolves to a tip inside the picture, and the owner has looked at
it: its own dart has a line keyed to this picture, or it has a `checked`
picture line. A deleted dart's picture (a phantom) has no dart of its own, so
it needs `checked`; that is how an empty picture becomes a negative example.

## The label kit

`src/dartscorer/labelkit.py` holds the script and stylesheet as strings, the
way `labelpage.py` does. Pure helpers are a separate string, tested in node.

`LabelKit.mount(container, options)` draws one round:

- a strip of the round's pictures (1, 2, 3…, phantoms marked), the current one large;
- the zoom lens that follows the pointer (kept from the Label page);
- the darts in this picture as a list: name, status, and for inherited ones "from picture N";
- marks on the picture: tip as a cross-hair, tail as a ring, a line between
  them; guessed points dashed; inherited ones in white, this picture's in
  blue, saved in green, the model's tip in amber (only once the dart has a label).

Options: `roundId`, `startDartId`, `editable` (false gives view only),
`onSaved(roundView)`, `onClose()`.

### Clicking

- The **active dart** is the first dart in this picture, in position order,
  whose label here is unfinished; clicking a row makes another one active.
- First click places the active dart's tip, second its tail, then the next
  dart becomes active.
- **Shift+click** places a guessed point. A "hidden (guess)" toggle button
  does the same for the next click.
- **No tail** (button; `Space`) decides the active dart's tail as none.
- **Undo** (button; `Backspace`) takes back the last point placed.
- Right-click on a point removes it.
- **Moved** (button) on an inherited dart clears its points in this picture so
  it can be clicked again here; **Gone** (button) says it is no longer in the board.
- **Save** (button; `Enter`) writes this picture's changed dart lines and goes
  to the next picture; on the last picture, to the next round when the page
  gives one. On a picture with no dart of its own, Save writes `checked`; with
  no darts in it at all it takes two deliberate Enters, as today.
- **Exclude picture** (button; `Delete`), **Clear** (button) for this picture's own lines.
- Arrow keys move between pictures; `PageDown`/`PageUp` between rounds, when the page gives them.
- Save, exclude, clear and no-tail ignore key auto-repeat and do nothing while
  the picture is loading or a save is in flight (the existing `ONCE_ACTIONS` rule).
- Nothing is written until Save. Leaving a picture with unsaved points asks first.

### After saving

The check from the Label page stays: for each dart with a model tip, the
distance from the clicked tip in pixels, and in millimetres with the bed when
a board mapping is loaded and the session started after the calibration file
was last written. It never blocks a save.

## Where it appears

- **History page.** Each round row gets a label chip (`unlabelled`, `partly`,
  `labelled`, or nothing when the round has no pictures) and each dart row a
  small mark. Clicking the chip opens the kit for that round over the page
  (Escape or Close returns). Editable.
- **Label page.** Keeps its tab, filters, session picker and queue. Its
  picture editor is replaced by the kit. Queue counts become darts labelled
  out of darts with pictures; the "to do" button skips rounds that are
  `labelled`. A filter `unlabelled` (rounds not fully labelled) is added.
- The overlay pages are not rounds of darts to click on and are unchanged.

## The server

- `GET /api/rounds/<id>/labels`: the round as the kit shows it: pictures, the
  darts in each with resolved points and where each came from, statuses, the
  check for labelled darts, old-label markers. A dart's model tip appears only
  once the dart has a label.
- `POST /api/pictures/<dart id>/labels`: one save for one picture:
  `{"width", "height", "darts": [{"dart_id", "state", "tip": [x, y, seen] | null,
  "tail": [x, y, seen] | "none" | null}], "picture": "checked" | "excluded" | "cleared" | null}`.
  Every line is validated before any is written; lines are appended in one
  write. Answers the round view.
- `GET /api/sessions/<id>` gains `label` on each round and each dart (History).
- `GET /api/label/rounds` keeps its shape with the new counts and filter.
- The old `GET /api/label/rounds/<id>` and `POST /api/label/frames/<id>` go
  away with the old editor.
- All of it keeps the existing rules: loopback, Host check, JSON POSTs only.

## The tip dataset

`build_tip_dataset.py` gains the new labels as its play source:

- It reads the record read-only (`--db`, default the real record; a new
  `record.read_label_rounds(path)` opens with SQLite `mode=ro` and never
  writes) to know which darts each picture holds, then resolves labels as above.
- A usable picture yields one box per tip, as today. Stems, sizes and round
  grouping are unchanged (`..._play_WxH`, rounds from `round_id`).
- `--no-guessed` leaves out pictures that hold a guessed tip. Default: guessed
  tips are used. `tips.json` counts them.
- A picture the new labels do not cover but the old file labels is used from
  the old file exactly as today. `--no-play` still drops all play pictures.
- `eval_tip.py` is unchanged: it reads the built dataset.
- The snapshot store includes `data/dart_labels.jsonl`.

## Left to the builder

- Module split inside the new code, names of private helpers.
- The exact look, within: dark page like its neighbours, no web fonts, no CDN,
  every action a visible button.
- Wording of on-page text.

## Risks the builder should keep in view

- The kit is new script with little test cover beyond its pure helpers. Stills
  rendered from a seeded record (never the real one) are how its look is checked.
- Reading both label files on every request; hence the in-memory cache.
- A re-recorded picture (a dart whose `frame_path` changed) must drop its
  lines, as the old rule did.
