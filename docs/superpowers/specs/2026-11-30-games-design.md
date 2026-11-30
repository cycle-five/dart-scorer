# Games — design proposal

Date: 2026-11-30
Status: **rules approved by the owner 2026-11-30** (answers below). The
written design still needs the owner's read before planning.
Depends on: part 1 (the dart record), part 2 (statistics), and the board
effects (`2026-11-30-board-effects-design.md`), which are built first.

This is part 3 of 3.

## The owner's answers

1. **X01:** double in **and** double out, standard bust. Start score chosen
   when the game starts (301, 501, or any multiple of 100 plus 1). Before a
   player has hit their opening double, darts score nothing.
2. **Cricket:** "the basic thing": 15 to 20 and bull, three marks closes a
   number, points on numbers you have closed and your opponent has not, most
   points with everything closed wins. Solo: how many rounds to close
   everything.
3. **Around the world:** the basic thing: 1 through 20 in order, then outer
   bull to finish; any ring of the right number counts; no skipping ahead.
4. **Remote opponent:** the basic thing: X01 takes one typed number per
   round (and darts used on a checkout); cricket and around the world take
   their darts typed in shorthand (`t20 s19 m`).
5. **Where to look:** on the board itself. The owner asked for an overlay in
   the board window that lights up what was hit. That is its own small
   design, built first: `2026-11-30-board-effects-design.md`. Games add to
   it: a line of game state ("121 left", whose turn) and a dim outline of
   what to aim at where the game defines a target.
6. **Audience:** not now. `GET /api/game` stays in the design so an overlay
   or anything else can read the state later.
7. **Match length:** one game at a time with "play again". No legs or sets.

## Intent and why

The owner asked to "drop into a game of X01 or cricket, or around the world
(single player mode by default but can do a two player mode for both they
are here with me and will throw alternating turns, and one for they are
somewhere else and we're playing online and I will enter in their scores
after each round I play)". They also want to say what they are aiming at,
so hit rates mean something; a game is what supplies the target.

Free throwing stays the default. A game is something you drop into from the
page and drop back out of, without restarting the scorer.

## Goals

1. Three games: X01, cricket, around the world.
2. Three ways to play each: alone; two players in the room taking turns at
   the same board; against a remote opponent whose rounds are typed in.
3. Start, abandon and replay a game from the page, mid-session.
4. The game always agrees with the record: correcting, deleting or adding a
   dart in the history view changes the game's score, busts and winner to
   match, with no separate "fix the game" step.
5. Every dart thrown in a game has a known target where the game defines
   one, and statistics gain a per-game view with hit rates against it.
6. Game state is available at one address as JSON, so an overlay can show
   it later.

## Non-goals

- The OBS overlay itself, animations, sounds.
- More than two players, teams, handicaps, legs and sets.
- Any networking with the remote opponent. Their scores are typed by the
  owner; nothing is sent anywhere.
- Checkout advice ("T20 T19 D12") beyond showing what is left. Could come
  later; it is a table lookup.
- Player accounts. Players are a name typed when the game starts; names
  used before are offered again.

## Anti-goals

- **A game that disagrees with the history list.** If the list shows the
  round as 45, the game counted 45.
- **A wrong detection ending a game for good.** A mis-scored "checkout"
  must be undoable by correcting the dart.
- **The game making the scorer fragile.** A game problem never stops darts
  being scored and recorded.
- **Losing the turn order after an edit.** Deleting a phantom dart or a
  whole round must not silently hand the other player's rounds to you.

## Approaches considered

**A. Game state computed by replaying the record (proposed).** The record
stores only facts: which game a round belongs to, whose turn it was, and
what a remote player was entered as having thrown. A pure engine replays
those turns under the game's rules and returns the state. Corrections flow
through because there is nothing stored to go stale, the same way
statistics work.

**B. Game state stored and updated as darts land.** Simple to display.
Rejected: every history edit would need to undo and redo game logic, which
is exactly where busts and checkouts go wrong; and it breaks goal 4.

**C. The game lives in the page (browser) only.** No server code. Rejected:
nothing survives a reload, statistics cannot see it, and an overlay could
not read it.

## Design

### What is stored

New tables (through a numbered migration, like part 2's):

- `games`: id, kind (`x01`, `cricket`, `around_the_world`), settings (JSON:
  start score, double-out, and so on), started_at, ended_at, how it ended
  (`won`, `abandoned`, or still running).
- `game_players`: id, game_id, seat (1 or 2), name, kind (`local` or
  `remote`).
- `turns`: id, game_id, player_id, number (order within the game), and
  either a `round_id` (a round thrown at this board) or typed values for a
  remote player's round.

Only one game can be running at a time.

### How rounds become turns

When a game is running and the scorer records the first dart of a new
round, the **record itself** attaches that round to the game as the next
turn of whichever local player is up. The scorer still only writes; it does
not need to know a game exists.

Turn order: seat 1, seat 2, seat 1 … With a remote opponent, the page asks
for their round after each of the owner's; until it is entered, the game
shows "waiting for <name>'s round" and the owner's next round is held as
the following turn, so throwing ahead never corrupts the order.

Because each turn is a stored row pointing at a round, deleting a dart
changes that turn's score but never moves a round to the other player.
Turns can be removed or reassigned on the game view (for "that was a
warm-up throw, not my turn").

### The engine (`games.py`)

Pure functions, no database, no HTTP: given the kind, settings, players and
the ordered turns (each a list of darts), return the state:

- X01: remaining per player, whether each player is in yet (double in),
  busts, who is to throw, the winner and the dart that won it. Darts after the winning dart in the same round are
  ignored.
- Cricket: marks per number per player, points, who is to throw, winner.
- Around the world: each player's current target, darts taken, winner.

For every dart it also returns the **target** the rules implied at that
moment (around the world: the current number; cricket: the open numbers;
X01: nothing, except a checkout attempt when a finish is possible), which
is what statistics use.

A game is "won" as soon as replay says so, and stays open to correction
until the owner starts another game or presses "done". If a correction
un-wins it, play simply continues.

### The page

A **Game** view beside History and Stats:

- No game running: three big buttons (X01, Cricket, Around the world), then
  a short form: settings, opponent (none / in the room / remote), names.
- Game running: the state, large; whose turn; the last few turns; for a
  remote opponent, the entry box when it is their turn; "abandon" and, when
  won, "play again".
- History view marks rounds that belong to a game.

Keyboard: the remote entry box takes focus automatically when it is their
turn.

### The scorer

- The old `--game 301/501` countdown and `GameTracker` are removed.
- The board effects already read the current round from the record. Games
  extend that read with a one-line game summary and the current target, to
  draw in the board window. Guarded like every other record call; a failure
  just leaves the line blank.

### Statistics

- A fourth scope, **this game**, and a per-player filter.
- Per-game numbers: X01 average and darts to finish, checkout attempts and
  hits; cricket marks per round; around the world darts per target and hit
  rate.
- All-time: games played and won per kind, best X01 leg (fewest darts).

### Address for an overlay

`GET /api/game` returns the running game's state as JSON (or "none"). Read
only, same local-only rules as the rest.

## Testing

- Engine: table-driven tests per game, including double in (darts before the opening
  double score nothing), busts, double-out edge cases (1 left, finishing on
  a single), the winning dart mid-round,
  cricket overflow marks and points, around-the-world finish.
- Replay after edits: correct, delete and add darts in a game's rounds and
  check the state, including un-winning a game.
- Turn order: local alternation, remote entry held and released, throwing
  ahead, removing a turn.
- Migration from a part-2 database.
- The page by hand in a browser with the demo seeder playing a game.

## Housekeeping

Own branch and PR; version 0.4.0 → 0.5.0. This part is the largest of the
three and may be split into two PRs: engine + X01 first, then cricket and
around the world.

## Calls made by the designer (not decided by the owner)

- Game state is replayed from the record, never stored.
- One running game at a time; two players at most.
- Turns are stored rows pointing at rounds; the record assigns them.
- A won game stays correctable until dismissed.
- The old `--game` countdown is removed.
