# A missed dart keeps its picture: design

Date: 2026-12-23. Size: a small change. Ships as 0.15.0. Approved by the
owner 2026-12-23.

## Why

The owner throws three darts standing a couple of steps behind the desk chair,
glances at the screen, pulls the darts, and labels at the desk, mostly when a
dart was wrong or missed. They do this in History and the labeller, not in the
scorer window. The one thing they still need that window for is `SPACE`: a dart
added in History has no picture, so it cannot be labelled, and the darts the
model misses are the ones most worth labelling. `SPACE` also only works while the
darts are up.

## Goals

- "+ add a missed dart" in History saves the dart with a picture that shows it,
  while the darts are up and after they are pulled.
- The owner sees that picture before saving it.
- The dart can then be labelled from the round's label button like any other.

## Not in this change

- The live page (board picture, large current round, labelling in place). It is
  the next step and has its own design.
- Finding the missed dart's tip by model. `SPACE` keeps its second look. It takes
  a box at 0.2 against 0.25 in normal play, so for a missed dart the usual end is
  typing the segment, which is what History already asks for.
- The scorer window, its keys, the schema and the label files.

## Approaches

1. **The scorer keeps one picture per round as a file, and History attaches it
   (picked).** Works after the round has ended, for any
   later round too, and with `uv run dartboard` when the scorer is not running.
   The web server never has to give orders to the camera loop.
2. History asks the running scorer to do what `SPACE` does. Includes the model's
   second look, but works only while the darts are up: the case that hurts most,
   being back at the desk, stays unsolved.
3. Click the missed dart on the picture, and let the board calibration give the
   segment. One action instead of typing and then labelling. Better, but it
   belongs with the live page, and it needs approach 1's picture first.

## How it behaves

**Which picture is kept.** The one that best shows every dart of the round:

- When a dart is recorded, its own picture is the round's picture.
- After that, whenever the picture has been still for one second and looks
  different from the one kept, it replaces it, provided at least one recorded
  dart is found in it, and at least as many as in the one it replaces. A hand in
  front, or darts already pulled, fail that test. Darts removed since do not
  count against the new picture.
  The count for the one kept is the most found in it: a later frame that looks
  the same may find a dart its own frame missed.
- Still, and different, are measured the same way: both pictures in grey at 150
  pixels wide, and the number of points that changed by more than 20 levels; 20
  points or more is a change. The limits are constants in `config.py`.
- It is the clean cropped frame, as for every saved picture.

**Where.** `data/frames/<session>/round_<round id>.jpg`, replaced in one step each
time. No schema change. About 100 kB a round. Snapshots already cover the folder.

**In History.** The add form of a round that has such a picture shows it, with
"this picture shows the dart" ticked. Untick it when the dart is not in it. If
the round's picture changed after the form showed it, the save is refused, the
new one is shown, and the owner presses add again.

**A picture must ask for every dart it shows.** The labeller's picture of a dart
holds the darts at or before its place in the round. So on save:

- If the round's picture is byte for byte the own picture of a live dart of the
  round (the first such, by place), the missed dart was already up when that dart
  was scored. It is added at that dart's place, which moves that dart one later,
  with no picture of its own: that dart's picture asks for it. This also covers a
  second missed dart: its picture is the copy the first one got.
- Otherwise it is added last and the round's picture is copied to a name of its
  own, so a later change to the round's picture never moves under a label.

**Another place.** The picture is offered only for `last`. A dart added at an
earlier place is labelled on the pictures of the darts after it. With `last` the
form says to choose the place of a dart thrown before one that was scored.

One case the code cannot see: the first dart missed, the second found, the third
missed, and both added at `last`. The round's picture is then newer than the
second dart's own, so nothing matches, and the second dart's picture shows the
first dart without asking for it. Adding the first at its place avoids it.

**When there is no picture** (rounds from before this version, a full disk) the
form works as today.

## Must never happen

- Keeping the picture raises into the camera loop or slows it noticeably. On its
  first failure it prints one line and stops for the session.
- A picture that a dart already uses is changed.
- A dart is saved with a picture of another round.

## Not known yet

- Whether one second fits the real pace. The change limit was checked on the
  three pictures of one real round: 0 points between two pictures 2 s apart with
  no new dart, about 240 when a dart landed. There is no recorded video, so hands
  and people in the picture are untried. The form shows the picture before it is
  saved, so a bad choice is seen.
- A missed dart that hides another dart's tip: the newer picture then shows fewer
  recorded darts and is not taken. The form shows the older one; untick it.
- If the missed dart is pulled first and the board is then still for a second
  before the next is pulled, the picture lacks it.

## Pictures that show a dart they do not ask for

The labeller asks on a dart's picture for every dart at or before its place, so a
missed dart added at its true place is asked for on the later darts' pictures and
can be labelled there. A missed dart added after a dart that was scored later is
not asked for on that dart's picture; if it is visible there, that picture teaches
the model that nothing is there. "Skip picture" in the labeller keeps it out of
the training data.
