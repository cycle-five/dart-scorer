# The live page: design

Date: 2026-12-23. Size: a project. Ships as 0.17.0. Approved by the owner
2026-12-23. The owner has tried a clickable mock-up of it
on their own screen ("they work, and the sizing is great").

## Why

The scorer, History and the labeller are three separate things, and that is not
how the owner plays. They throw from a couple of steps behind the desk chair,
glance at the screen to see that all three darts were recorded where they landed,
pull the darts, and then at the desk sometimes label the round, above all when a
dart was wrong or missed. They do everything in History and the labeller, hardly
look at the scorer window, and keep several pages open to do it.

Two things are lost that way: the warning that the camera moved or the light
changed appears only in the scorer window, and the label of the round just thrown
is a page and a search away.

## Goals

- One page for a whole session of play: the live board, the current round in type
  that reads from where the darts are thrown, fixing a dart, adding a missed one,
  labelling, and the session's earlier rounds.
- A throw is never held up by what the owner is doing on the page, and what the
  owner is doing is never disturbed by a throw.
- The picture warning is seen and can be dismissed on the page.

## Not in this change

- Running the scorer without its window. It comes next, with its own short
  design; it needs "darts pulled" and the 301/501 controls on the page first.
- Games on the page (issue #7), and the 301/501 remaining score.
- Changes to History, Stats and the Label page beyond a new tab and moved shared
  script. They stay for old sessions and for working through a backlog.
- The stream overlay as OBS shows it. The scorer's detection. The record's
  schema and the label files.
- Phones and touch.

## What would make it a failure

- Having to go back to History or the Label page during normal play.
- Clicks or typed text lost because a dart landed.
- A number on the page that differs from the one in the record.

## The page

`/live`, served by the scorer's web server like the other pages. Sizes are for a
1920x1080 screen with the browser's own bars, as in the mock-up.

```
┌ Live  History  Stats  Label ───────────── 23 darts · average 41.2 ┐
├ ! The camera has moved ... Calibrate again ...          [dismiss] ┤  only when needed
├──────────────────────────────────────────────┬────────────────────┤
│                                              │ Round 8            │
│                                              │ 1  20              │
│                                              │ 2  5               │
│          live board, lights on               │ 3  –               │
│                                              │ total          25  │
│                                              │ [Missed a dart]    │
│                                              │ [Label this round] │
│                                              ├────────────────────┤
│                                              │ Earlier rounds     │
│                                              │ 7  T1 1 MISS  4  ● │
│                                              │ 6  20 5 20   45  ○ │
└──────────────────────────────────────────────┴────────────────────┘
```

**The board.** The head-on picture with lights, landing rings, points and the
round total, exactly as the overlay's board page draws it, as large as fits.

**The current round.** It is the newest round of the scorer's session. It stays
after the darts are pulled, with the words "pulled, waiting for your next throw",
until the next dart starts a new one.

- Three large rows. A dart shows its short name (20, T20, D16, 25, BULL, MISS). A
  place with no dart shows a dim dash, so a missed dart is visible from the
  throwing line.
- A dart the scorer is unsure of (`needs_review`) is amber with the word
  "unsure". A dart whose label disagrees says "label says 5". A reviewed dart has
  a green tick, a labelled one the word "labelled".
- The round's total, larger still.
- A round that holds four darts (possible after a race with an edit) shows all
  four in smaller rows.

**Fixing a dart.** Clicking a row opens its controls under it: a field for the
right segment with "correct", "right", "not a dart", and "use 5" when the label
disagrees. A dart marked "not a dart" leaves the rows and stays as a small struck
line with "restore". While the darts are up this frees its place and the scorer
looks again, as since 0.14.0.

**A missed dart.** The button opens the add form in the side panel: the round's
picture, "this picture shows the dart", the segment, the place, add, cancel. It
follows the same rules as in History (0.15.0) by using the same code. It adds to
the round on screen, also after that round was pulled, which is when the owner is
often back at the desk; the form then says "to round 8, already pulled". It is
greyed out when the round is full.

A round exists only once the scorer has recorded a dart. If the first dart of a
round is missed there is nothing to add it to yet: the page still shows the round
before. The owner adds it at place 1 once the next dart is recorded, or uses
`SPACE` in the scorer window. A round in which every dart was missed cannot be
entered here. Creating a round from the page needs the scorer to take it over,
which belongs to the next step, the scorer without its window.

**An open form belongs to its round.** If a new round starts while a correction or
the add form is open, the new round takes the top of the panel at once, and the
old one moves to the top of "Earlier rounds" with its form still open, its text
and the keyboard focus kept.

**Labelling.** "Label this round" replaces the board with the label kit for that
round: its pictures, lens, dart list and buttons, unchanged. The side panel stays
in place and in use.

- After the round's last picture is saved or skipped the live board comes back by itself.
  "Close" and Escape bring it back too; with unsaved points the kit asks first.
- A dart that lands meanwhile is scored and appears at the side. Nothing in the
  kit moves. If it belongs to the round being labelled, its picture joins the
  strip at the next save, as the kit works today.
- Fixing, removing or adding a dart at the side in the round that is in the kit
  updates the kit at once. Unsaved points stay for every dart that is still in the
  picture; only a removed dart's points go. Seeing a false dart while labelling
  and removing it at the side is a normal case, not an error.
- When a new round starts, the kit stays on the round it was opened for, and its
  title says which one that is.
- The button is green while the round has something left to label, and reads
  "Label again" when it has not. Labels confirm darts as since 0.16.0, and the
  rows show it at once.

**Earlier rounds** of the same session, newest first: number, darts, total, label
status in words and colour, and above them how many are left to label. Clicking a
row opens that round in the kit (a round with no pictures cannot be opened). The row of the round in the kit is marked. To
correct a dart of an earlier round, the row has a small "fix" button that opens
the same controls as above for that round, in the list; "Missed a dart" is there
too. The list scrolls by itself and keeps its place when the page is redrawn.

**The warning.** The text and the advice of each problem the picture check shows
(at most three), in an amber bar over the board. While the kit is open the bar
stays as it was when the kit opened, so the picture does not move under the
pointer; "Dismiss" still acts at once. "Dismiss" does what `w` does in
the scorer window: gone until the scorer restarts, in both places.

**Without the scorer.** If it stops, the page says so in the board's place, keeps
the rounds it has, and picks up by itself when the scorer is back. A restarted
scorer starts a new session, and the page moves to it, unless the kit holds
unsaved points or a form with something in it is open: then it says "the scorer started a new session"
and moves once those are saved or closed. The old rounds are in History. With `uv run dartboard`, which has no camera,
the page shows the newest session's rounds and can fix and label them.

**Opening.** `uv run scorer` opens this page instead of History; `--no-browser`
as before. `uv run dartboard` still opens History. All pages get the "Live" tab.

**Keys.** None of its own beyond Enter and Escape in its fields; every action has
a button (the owner's browser takes letter keys). The kit's keys work while it is
open, except when the focus is in a field at the side.

## How it is built

**Approaches.** The owner left this to me.

1. **A new page made of the parts that exist (picked).** The overlay's board page
   in a frame of its own, the label kit mounted in the page, and the record's
   existing routes for the rounds and every edit.
2. Grow the History page. One page less, but it is already 1200 lines around a
   list of a whole session, and its redraw is suspended while the kit is open,
   which is the opposite of what this page needs.
3. Draw the board anew in the page. No frame, but a second copy of the lights,
   the straightening and the animations to keep in step with the stream's.

**Data.** The rounds come from `GET /api/sessions/<id>` for the server's default
session, read again when `/api/version` moves (once a second, as History does).
So that numbers appear with the lights and not up to a second later, the overlay's
board page tells the page that frames it, same origin only, each time its state
arrives, and hands that state on. The page then reads the rounds at once. The
state also says whether the darts were pulled. The numbers shown are always the
record's; the state is only used as a signal, for "pulled", and for the warning.

**Connections.** The browser allows six to one server. The frame holds two (picture
and state); the page opens no lasting one of its own. Two live pages at once must
still work.

**The warning.** The camera loop hands the picture check's problems to the live
hub, which adds them to the state. `POST /api/live/dismiss-warning` calls the
picture check's own `dismiss`, which is already safe from another thread. This is
the first thing the web server can tell the running scorer; it touches only the
warning, never the scoring. Without a scorer it answers 503. The stream pages
ignore the new field: a warning never appears on the stream.

**Shared script.** The rules for adding a dart (`addPlan` and the picture's
loading), for what needs review, for a dart's controls and for the words of a
label's status must exist once and serve both History and this page. How that
script is cut up is left to the builder. History's behaviour does not change.

**The kit** gets two additions: an option for what the button on the last picture
is called and what happens after that save, and a way for its host to say "this
round changed", on which it reads the round again and keeps the unsaved points of
darts that are still there. A page that uses neither has the kit as it is today.

## Constraints

- The project's rules in `CLAUDE.md`: loopback only, Host check, JSON POSTs, no
  external requests, nothing raises into the camera loop, one kit at a time.
- Redraws keep focus, typed text, an open form's tick and place, and scroll
  position, and never reload an unchanged picture.
- New work in the camera loop stays under a millisecond a frame. Encoding the
  picture for the page is not counted: it is the same single encoding the OBS
  overlay already causes (about 1 ms on a real frame), done once however many watch.
- Never a second rule for which darts are in a picture, or for a label's status:
  both come from the server.

## Left to the builder

File layout, names, the exact styling (the mock-up's look, the existing pages'
colours), how the page behaves below about 1100 pixels wide (the side panel under
the board is fine), and whether the frame's stream pauses while the kit covers it or the tab is hidden.

## Checking it

Tests as for the other pages: the page's decisions as pure script run in node,
the routes against a throwaway record, the hub with the new field. Then the real
page in headless Chromium against a made-up record and
`scripts/preview_overlay.py`'s hub, no camera: a dart landing while the kit holds
unsaved points, while a correction is being typed, and while the add form is open;
a round pulled and a new one started during labelling; the warning shown and
dismissed; the server stopped and started again; two live pages open. The owner's
own session is the last check.
