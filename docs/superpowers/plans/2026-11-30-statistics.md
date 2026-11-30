# Statistics Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the dart record into numbers at three scopes (this session, today, all time) on a Stats view of the existing history page, always computed from the current value of every dart.

**Architecture:** `stats.py` is a pure function from a list of dart rows to one JSON-ready dict; `record.py` supplies the rows for a scope and gains a versioned schema with board-position columns; `webapp.py` exposes `GET /api/stats`; `webpage.py` gains a Stats view drawn with hand-written SVG. Nothing is cached or stored.

**Tech Stack:** Python 3.13 stdlib (`sqlite3`, `http.server`), hand-written SVG/JS in the single page, pytest.

**Spec:** `docs/superpowers/specs/2026-11-30-statistics-design.md` — read it first. Part 1's spec (`2026-11-29-dart-record-history-editor-design.md`) defines the record this builds on.

## Global Constraints

- **No new dependencies.** `uv` only. Do not touch `old/`. Never read or write anything under `data/` in tests or while working (the owner's real record and a possibly running scorer live there); tests use `tmp_path`.
- Do not run `uv run scorer` (it opens the owner's camera).
- Package code in `src/dartscorer/`; tests are root-level `test_*.py`, run with `QT_QPA_PLATFORM=offscreen uv run python -m pytest <files> -q`.
- Every number uses `segment` (the current truth), never `model_segment`, and ignores `deleted` darts — except the scorer-accuracy panel, which is about the model.
- Nothing is cached: every stats request recomputes from the record.
- `stats.py` imports no HTTP and no OpenCV. `record.py` imports no OpenCV and no calibration code.
- The page stays one HTML document: inline CSS/JS, no CDN, no library, all dynamic text via `textContent`, SVG built with `createElementNS`. The string `innerHTML` must not appear.
- The server still binds `127.0.0.1` only; `/api/stats` is read-only (GET).
- A database written by part 1 must open and keep all its data.
- Full suite stays green (172 tests before this plan): `test_board.py test_tipdata.py test_boardfit.py test_record.py test_webapp.py test_recorder.py test_seed_record.py`, plus the new `test_stats.py`.
- Every commit message ends with exactly this trailer and no other `Co-Authored-By` line:
  `Co-Authored-By: Claude & Lothrop (cycle.five@proton.me)`

## Review Focus

1. **Empty and tiny scopes** (no darts, one dart, a session of only deleted darts, a day with nothing): every number is present, no division by zero, averages are `None` not `NaN`. → Task 2 tests.
2. **A part-1 database** (no board columns, `user_version` 0, real data): opens, migrates once, loses nothing, and a second process opening it at the same moment does not fail. → Task 1 tests.
3. **Rounds that are not three darts** (short, over-full, all deleted): counted where the spec says and nowhere else. → Task 2 tests.
4. **Bad scope strings** (`""`, `session:abc`, `session:`, `day:2026-13-40`, `day:yesterday`, `all:1`, a missing parameter, a repeated parameter): 400 with a message; an unknown session id: 404. → Task 3 tests.
5. **A dart with no usable calibration** (mapping is None, or the mapping raises): the dart is still recorded, with a null board position. → Task 3 tests.

---

### Task 1: Record — versioned schema, board position, scoped rows

**Files:**
- Modify: `src/dartscorer/record.py`
- Test: `test_record.py` (append)

**Interfaces — Produces:**

```python
SCHEMA_VERSION = 2          # stored in PRAGMA user_version

class Record:
    # add_scored_dart gains one keyword, default None; stored in board_x_mm / board_y_mm
    def add_scored_dart(self, round_id, *, segment, tip, yolo_confidence, geo_confidence,
                        geo_agrees, frame_path=None, board=None) -> dict
    def set_board_position(self, dart_id: int, board) -> None      # (x_mm, y_mm); NotFound if unknown; bumps version
    def dart_rows(self, *, session_id: int | None = None,
                  start: float | None = None, end: float | None = None) -> list[dict]
    def session_exists(self, session_id: int) -> bool
```

Schema versions: a database with `user_version` 0 that has no `sessions` table is new; one that has it is a part-1 database (version 1). Version 2 adds `board_x_mm REAL` and `board_y_mm REAL` to `darts`. Board position is millimetres from the board centre, x to the right, y **down** (20 is at negative y).

Opening: read `PRAGMA user_version` first. If it equals `SCHEMA_VERSION`, do **no writes** (no schema script, no `INSERT OR IGNORE`). Otherwise take `BEGIN IMMEDIATE`, re-read the version inside the transaction (another process may have just migrated), create or migrate, set `user_version`, commit. `journal_mode=WAL` and `foreign_keys=ON` are still set on every connection. A database whose `user_version` is greater than `SCHEMA_VERSION` raises `RecordError("record was written by a newer version of dartscorer")`.

`dart_rows` returns every dart in scope, **including deleted ones**, as plain dicts with exactly these keys: `id, session_id, session_started_at, model, model_kind, round_id, round_number, round_started_at, position, created_at, segment, score, status, model_segment, geo_confidence, geo_agrees (bool or None), board_x_mm, board_y_mm`. Filters combine with AND: `session_id` matches the session; `start <= round_started_at < end`. Order: `session_id, round_number, position IS NULL, position, id` (live darts in throwing order, then that round's deleted darts). One SQL query.

`list_sessions` / `_session_row`: the three counts (`darts`, `rounds`, `needs_review`) come from SQL, one grouped query for the whole list, not one query per session. `needs_review` in SQL is `status = 'unreviewed' AND geo_confidence IS NOT NULL AND (geo_agrees = 0 OR geo_confidence < config.GEO_CONF_HIGH)` — the same darts `flag_for` flags. Results must be identical to before.

The dart dict from `get_dart` / `get_session` now also carries `board_x_mm` and `board_y_mm` (they are columns).

- [ ] **Step 1: Append failing tests.** Helper `make_v1_db(path)`: build a part-1 database with raw `sqlite3` using the exact part-1 schema (copy the `_SCHEMA` text as it is in `record.py` today into the test as `V1_SCHEMA`), one session, one round, two darts, `user_version` left at 0.

```python
def test_new_database_is_at_current_schema_version(tmp_path)        # PRAGMA user_version == SCHEMA_VERSION; darts has board_x_mm
def test_part1_database_migrates_and_keeps_data(tmp_path)           # make_v1_db; Record(p); 2 darts still there with same segments; board_x_mm is None; user_version == 2
def test_opening_current_database_does_not_write(tmp_path)          # Record(p).close(); note PRAGMA data_version from a second raw connection; open Record(p) again; data_version unchanged
def test_two_threads_open_a_part1_database_together(tmp_path)       # make_v1_db; two threads each Record(p) behind a Barrier; no exception; user_version == 2
def test_newer_database_is_refused(tmp_path)                        # raw: PRAGMA user_version = 99 on a migrated db -> Record(p) raises RecordError
def test_scored_dart_stores_board_position(tmp_path)                # board=(-12.5, -103.0) -> get_dart has board_x_mm -12.5, board_y_mm -103.0; default None
def test_set_board_position(tmp_path)                               # sets both, bumps version; unknown id raises NotFound
def test_dart_rows_shape_order_and_deleted(tmp_path)                # 2 rounds; delete one dart; keys exactly as listed; order as specified; deleted row present with position None
def test_dart_rows_filters(tmp_path)                                # by session_id; by start/end on round_started_at (set round times with raw SQL); both together
def test_session_exists(tmp_path)
def test_list_sessions_counts_match_get_session(tmp_path)           # mixed statuses and flags incl. a deleted flagged dart and an all-deleted round: darts/rounds/needs_review equal the values computed from get_session()
def test_list_sessions_uses_one_query_per_call(tmp_path)            # 5 sessions; wrap the connection with set_trace_callback collecting SELECTs during list_sessions(); len(selects) <= 2
```

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_record.py -q` — new tests fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_record.py test_webapp.py test_recorder.py test_seed_record.py -q` — all pass.
- [ ] **Step 5: Commit** `Record: versioned schema, board position columns, scoped dart rows`.

---

### Task 2: `stats.py` — the numbers

**Files:**
- Create: `src/dartscorer/stats.py`
- Test: `test_stats.py`

**Interfaces — Consumes:** `Record.dart_rows(...)` row dicts (Task 1), `record.flag_for`, `record.segment_name`.

**Produces:**

```python
MAX_POSITIONS = 3000
MIN_DARTS_FOR_BEST_SESSION = 30

class ScopeError(ValueError): ...            # str(e) is shown to the owner

def parse_scope(text: str) -> dict           # {"kind": "session", "id": 3} | {"kind": "day", "day": "2026-11-30"} | {"kind": "all"}
def scope_filter(scope: dict) -> dict        # kwargs for Record.dart_rows: {"session_id": 3} | {"start": t0, "end": t1} | {}
def summarize(rows: list[dict], scope: dict) -> dict     # pure; rows as returned by dart_rows
def compute(record, scope_text: str) -> dict             # parse -> rows -> summarize; raises ScopeError, or record.NotFound for an unknown session
def ring_of(segment: str) -> str             # "single" | "double" | "triple" | "outer_bull" | "bull" | "miss"
def number_of(segment: str) -> int | None    # 1..20, 25 for either bull, None for MISS
```

`parse_scope` accepts exactly `all`, `session:<positive int>`, `day:YYYY-MM-DD` (a real calendar date). Anything else raises `ScopeError("unknown scope '<text>' (use all, session:<id> or day:YYYY-MM-DD)")`. Day bounds are local midnight to the next local midnight (`datetime` + `time.mktime`, so DST days are right).

Definitions (the spec's "Which darts count" and "The numbers" are authoritative; these pin the details):

- **live** = status is not `deleted`. A **full round** has exactly 3 live darts; **short** has 1–2; **over-full** has more than 3. Rounds with 0 live darts do not exist for any number.
- Dart-based numbers (volume, average, rings, numbers, top segments, same-number streak, positions) use all live darts in scope, including those in short and over-full rounds.
- Round-based numbers (bands, best round, round streaks) use **full rounds only**, in chronological order (`session_id`, `round_number`). Skipped rounds neither extend nor break a streak.
- Chronological dart order is the row order from `dart_rows` restricted to live darts.

`summarize` returns exactly this shape (every key always present):

```python
{
  "scope": scope,                                       # as parsed
  "volume": {"darts": int, "rounds": int, "sessions": int, "seconds": float},
        # rounds = rounds with >=1 live dart; sessions = sessions with >=1 live dart;
        # seconds = sum over sessions of (max - min created_at of its live darts in scope)
  "scoring": {
      "points": int,
      "three_dart_average": float | None,               # points / darts * 3, rounded to 1 dp; None when darts == 0
      "best_round": None | {"total": int, "segments": [str, str, str], "round_id": int,
                            "round_number": int, "session_id": int, "started_at": float},
                                                        # highest full-round total; earliest wins ties
      "bands": {"180": int, "140": int, "100": int, "60": int, "under_60": int},
                                                        # full rounds: ==180, 140-179, 100-139, 60-99, <60
  },
  "rings": {"single": int, "double": int, "triple": int, "outer_bull": int, "bull": int, "miss": int},
  "numbers": {"1": int, ..., "20": int},                # live darts by sector; bulls and misses not counted here
  "top_segments": [{"segment": str, "name": str, "count": int}, ...],   # up to 10; count desc, then segment name asc
  "streaks": {
      "rounds_60":  {"best": int, "current": int},      # consecutive full rounds with total >= 60
      "rounds_100": {"best": int, "current": int},
      "same_number": {"best": int, "best_number": int | None, "current": int, "current_number": int | None},
                                                        # consecutive live darts with the same number_of(); a miss resets to 0
  },
  "caveats": {
      "unreviewed_flagged": int,                        # live, status unreviewed, flag_for(...) is not None
      "overfull_rounds": [{"round_id": int, "round_number": int, "session_id": int, "darts": int}, ...],
  },
  "positions": [[x_mm, y_mm, segment], ...],            # live darts with a board position; the MAX_POSITIONS most recent, oldest first; rounded to 1 dp
  "accuracy": {
      "scored": int,                                    # darts with model_segment not None, any status
      "reviewed": int,                                  # of those, status confirmed or corrected
      "confirmed": int, "corrected": int,
      "deleted": int,                                   # model-scored darts now deleted (phantoms)
      "added": int,                                     # live darts with status added (missed by the camera)
      "by_flag": {"none": {"reviewed": int, "confirmed": int}, "?": {...}, "~": {...}, "!geo": {...}},
      "by_model": [{"model": str, "model_kind": str, "reviewed": int, "confirmed": int}, ...],   # model asc
      "top_corrections": [{"from": str, "to": str, "count": int}, ...],   # up to 5; corrected darts, model_segment -> segment
  },
  "sessions": [{"id": int, "started_at": float, "darts": int, "three_dart_average": float,
                "triple_share": float, "miss_share": float}, ...],
                                                        # one per session with >=1 live dart, oldest first; shares are 0..1 rounded to 3 dp
  "bests": {"round": <same as scoring.best_round>,
            "session_average": None | {"session_id": int, "started_at": float, "average": float, "darts": int}},
                                                        # highest three_dart_average among sessions with >= MIN_DARTS_FOR_BEST_SESSION live darts
}
```

`compute` for a `session` scope raises `record.NotFound` when `record.session_exists(id)` is false; an existing session with no darts returns the all-zero shape.

- [ ] **Step 1: Write failing tests in `test_stats.py`.** Build rows with a small helper `row(session=1, rnd=1, pos=1, seg="S20", status="unreviewed", model="same", geo=1.0, agrees=True, board=None, t=1000.0)` returning a `dart_rows`-shaped dict (`model="same"` means `model_segment == seg`; pass `None` for an added dart or another segment for a corrected one) — most tests need no database.

```python
def test_parse_scope_accepts_the_three_forms()        # "all"; "session:3" -> id 3; "day:2026-11-30"
def test_parse_scope_refuses_everything_else()        # "", "session:abc", "session:", "session:0", "session:-1", "day:2026-13-40", "day:yesterday", "all:1", "ALL", " all"
def test_scope_filter_day_is_local_midnight_to_midnight()   # end - start == 86400 on an ordinary day; start == mktime of local midnight
def test_empty_scope_has_every_key_and_no_nan()       # summarize([], {"kind": "all"}): darts 0, three_dart_average None, best_round None, bands all 0, numbers has 20 keys all 0, positions [], sessions [], json.dumps(result, allow_nan=False) works
def test_single_dart()                                # T20: points 60, average 180.0, rounds 1, no best_round, bands all 0
def test_average_points_and_rings()                   # T20 S20 S5 | D16 S_BULL D_BULL | MISS (short): points 192, darts 7, average 82.3, rings triple 1 single 2 double 1 outer_bull 1 bull 1 miss 1
def test_numbers_and_top_segments()                   # counts by sector; bulls/miss absent from numbers; ties ordered by segment name
def test_bands_use_full_rounds_only()                 # rounds totalling 180, 140, 139, 100, 60, 59, plus a short round of 60 -> {"180":1,"140":1,"100":2,"60":1,"under_60":1}
def test_best_round_is_highest_full_round_earliest_on_tie()
def test_round_streaks_skip_short_and_overfull_rounds()   # full 60, short 5, full 100, over-full, full 20, full 61 -> rounds_60 best 2 current 1; rounds_100 best 1 current 0
def test_same_number_streak()                         # S20 T20 D20 S5 S_BULL D_BULL MISS S1 -> best 3 (20); current 1 (1); a trailing MISS gives current 0, current_number None
def test_deleted_darts_count_nowhere_but_accuracy()   # a deleted T20 changes no number except accuracy.deleted and accuracy.scored
def test_corrected_dart_uses_segment_not_model_segment()   # model S9, segment S12 -> points 12, numbers["12"] 1, numbers["9"] 0
def test_overfull_round_is_listed_and_its_darts_still_count()   # 4 live darts: caveats.overfull_rounds has it with darts 4; volume.darts includes them; no band counted
def test_unreviewed_flagged_caveat()                  # geo 0.2 unreviewed counts; same dart confirmed does not; agrees False counts
def test_positions_are_capped_to_most_recent_and_rounded(monkeypatch)   # MAX_POSITIONS patched to 3; 5 darts with boards -> last 3, oldest first; darts without a board skipped
def test_accuracy_panel()                             # 4 confirmed, 2 corrected (S5->S20 twice), 1 unreviewed, 1 deleted model dart, 1 added: scored 8, reviewed 6, confirmed 4, corrected 2, deleted 1, added 1, top_corrections [{"from":"S5","to":"S20","count":2}]
def test_accuracy_by_flag_and_by_model()
def test_volume_seconds_and_sessions()                # two sessions, darts at t=0,60 and t=1000,1090 -> seconds 150.0, sessions 2
def test_sessions_series_and_best_session_average(monkeypatch)   # MIN_DARTS_FOR_BEST_SESSION patched to 3; a 2-dart session with a higher average is not the best
def test_compute_against_a_real_record(tmp_path)      # seed via Record: session, 2 rounds, a correction and a delete; compute(rec, "all")["scoring"]["points"] == sum of get_session round totals; compute(rec, "session:1") equal volume; compute(rec, "session:99") raises NotFound; compute(rec, "nope") raises ScopeError
def test_result_is_json_serialisable(tmp_path)        # json.dumps(compute(...), allow_nan=False)
```

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_stats.py -q` — fails on import.
- [ ] **Step 3: Implement `stats.py`.** One pass to group live rows by session and round, then small functions per block of the result.
- [ ] **Step 4: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_stats.py test_record.py -q` — all pass.
- [ ] **Step 5: Commit** `Add statistics computed from the dart record`.

---

### Task 3: Endpoint, board positions from the scorer, backfill

**Files:**
- Modify: `src/dartscorer/webapp.py`, `src/dartscorer/recorder.py`, `src/dartscorer/scorer.py`, `scripts/seed_record.py`
- Create: `scripts/backfill_board_positions.py`
- Test: `test_webapp.py`, `test_recorder.py` (append), `test_backfill.py` (new)

**Interfaces — Consumes:** `stats.compute`, `stats.ScopeError` (Task 2); `Record.add_scored_dart(board=...)`, `Record.set_board_position`, `Record.dart_rows` (Task 1); `board.apply_homography(point, mapping)` which returns canonical board coordinates where 1 unit = 1 mm and the centre is `config.CANONICAL_CENTER`.

**Produces:**

```python
# webapp.py
GET /api/stats?scope=<text>      # 200 stats dict; 400 {"error": ...} for ScopeError, a missing or repeated scope parameter; 404 for an unknown session

# recorder.py
def board_position(tip, mapping) -> tuple[float, float] | None
    # (x_mm, y_mm) from the board centre, y down; None when mapping is None or anything raises
class SessionRecorder:
    def __init__(self, db_path=None, frames_dir=None, out=print, mapping=None)

# scripts/backfill_board_positions.py
def backfill(record, mapping, calibrated_at: float) -> tuple[int, int]     # (filled, skipped)
def main(argv=None) -> int       # [--db PATH] [--dry-run]; default db is config.RECORD_DB_PATH
```

- The handler must split the path from the query string (`urllib.parse.urlsplit` / `parse_qs`); existing routes keep matching on the path alone and must ignore any query string.
- `SessionRecorder.dart_scored` passes `board=board_position(tip, self._mapping)` to `add_scored_dart`, using the same tip it stores.
- `scorer.py`: construct `SessionRecorder(mapping=homography)` (the variable already loaded by `load_board_mapping()`; it may be None). No other scorer change.
- `backfill`: for every dart with `tip_x` not null and `board_x_mm` null **in sessions whose `started_at >= calibrated_at`**, compute `board_position` and `set_board_position`; darts in older sessions are counted as skipped. `main` loads the mapping with `board.load_board_mapping()`, uses the mtime of `config.BOARD_HOMOGRAPHY_PATH` as `calibrated_at`, prints `filled N, skipped M (sessions older than the calibration)`, returns 1 with a message when there is no calibration. `--dry-run` reports the counts without writing. It needs the darts' `tip_x`/`tip_y`: add them to what it reads with its own small query through a new `Record.darts_missing_board() -> list[dict]` (`id, tip_x, tip_y, session_started_at`) rather than widening `dart_rows`.
- `scripts/seed_record.py`: seeded scored darts get a plausible `board=` position consistent with their segment (use `board.py`'s geometry or a simple polar placement: sector angle from `config.SECTOR_ORDER`, 18° per sector, 20 at the top; radius 103 mm for triples, 166 for doubles, 60 or 135 for singles, 10 for outer bull, 3 for bull, 185 for a miss), with a little random scatter, so the board picture has something to show. Leave a few without.

- [ ] **Step 1: Append failing tests.**

```python
# test_webapp.py (the existing fixture seeds one session: S9, S9, S5)
def test_stats_all_and_session(server)            # /api/stats?scope=all -> 200, volume.darts 3, scoring.points 23; scope=session:1 same
def test_stats_day_scope(server)                  # today's local date -> darts 3; day:2000-01-01 -> darts 0, three_dart_average null
def test_stats_bad_scope_is_400(server)           # scope=nope, scope=session:abc, scope=day:2026-13-40, no scope parameter, scope given twice, empty scope
def test_stats_unknown_session_is_404(server)     # scope=session:99
def test_stats_follows_a_correction(server)       # POST correct dart 2 to t20 -> scope=all points 74
def test_existing_routes_ignore_query_strings(server)   # /api/version?x=1 -> 200; /api/sessions/1?x=1 -> 200
def test_stats_rejects_foreign_host(server)       # Host: evil.example -> 403

# test_recorder.py
def test_board_position_from_mapping()            # an identity-like mapping (np.eye(3)): tip (170+10, 170-103) -> (10.0, -103.0)
def test_board_position_none_without_mapping_or_on_error()   # mapping None -> None; mapping object whose use raises -> None
def test_dart_scored_stores_board_position(tmp_path)         # SessionRecorder(mapping=np.eye(3)); stored board_x_mm/board_y_mm match
def test_dart_recorded_with_null_board_when_mapping_missing(tmp_path)

# test_backfill.py (load the script with importlib, like test_seed_record.py)
def test_backfill_fills_only_sessions_after_calibration(tmp_path)   # two sessions (started_at set by raw SQL to 100 and 300), calibrated_at 200, mapping np.eye(3): returns (n_new, n_old); old darts still null
def test_backfill_skips_added_darts_and_already_filled(tmp_path)
def test_backfill_is_idempotent(tmp_path)         # second run returns (0, same skipped)
```

- [ ] **Step 2: Run** the three test files — new tests fail.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** the full suite: `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_board.py test_tipdata.py test_boardfit.py test_record.py test_webapp.py test_recorder.py test_seed_record.py test_stats.py test_backfill.py -q` — all pass. `uv run scorer --help` still works.
- [ ] **Step 5: Commit** `Stats endpoint; scorer stores board positions; backfill script`.

---

### Task 4: The Stats view

**Files:**
- Modify: `src/dartscorer/webpage.py`
- Test: `test_webapp.py` (append)

**Interfaces — Consumes:** `GET /api/stats?scope=...` and the exact result shape in Task 2's Interfaces block.

Read the spec's "What the owner sees" sketch; it is the target. Decisions fixed here:

- Two view tabs at the top left of the header: `History` and `Stats`. The current view is kept in `location.hash` (`#stats`), so a reload stays on it. `h` and `s` switch views when no input, button or select is focused.
- In the Stats view the existing session picker stays, and a scope switch sits beside it: `This session` · `Today` · `All time`. `This session` uses the picker's session (`session:<id>`); `Today` sends `day:<the browser's local date>`; the scope choice is remembered in `state`, default `This session`. The picker is disabled (greyed) for the other two scopes.
- Order on the page, top to bottom: headline line (darts · rounds · time, and for `All time` also sessions), scoring block (3-dart average large, best round with its three segments, the five bands), where-they-land block (ring counts with share of darts, top segments), streaks, the caveat line, the board picture, then (All time and Today only) the trend chart, then personal bests (All time only), then the scorer-accuracy panel last and visually quieter.
- Caveat line, amber, only when non-zero: `! N flagged darts not reviewed yet — numbers may shift` with a `review them` control that switches to History with the needs-review filter on (session scope only); and `M rounds need sorting out (more than 3 darts)`.
- Board picture: an inline SVG, viewBox `-190 -190 380 380` (millimetres, y down). Draw circles at radii 170, 162, 107, 99, 15.9, 6.35; twenty wire lines from radius 15.9 to 170 at angles `9° + 18°·k`; the numbers of `SECTOR_ORDER` (20 at top, clockwise: 20 1 18 4 13 6 10 15 2 17 3 19 7 16 8 11 14 9 12 5) at radius 182. One small translucent dot per entry of `positions`. Under it: `N of M darts shown` when some darts have no position, and nothing when all do.
- Trend chart: inline SVG polyline of `sessions[].three_dart_average` in order, with a dot per session, y axis from 0 to a round number above the maximum, the first and last session dates as x labels. Not drawn with fewer than 2 sessions (show `not enough sessions yet`).
- Ring shares and band counts are plain text rows with a proportional bar (a `<div>` with a width), no chart library.
- Time on the board is shown as `41 min` or `2 h 05 min`.
- Empty scope: the single line `no darts in this scope yet`.
- Accuracy panel: `scorer: X of Y reviewed darts were right (Z%)`, rows per flag and per model, `missed by the camera: A`, `phantoms removed: D`, and the top corrections as `Single 5 → Single 20 ×2`. When `reviewed` is 0: `no reviewed darts yet — confirm or correct some in History`.
- History view: the header's count line becomes `N darts · M rounds · avg X.X` (three-dart average of the shown session, computed in the page from the loaded session: live points ÷ live darts × 3; omitted when there are no darts).
- Live update: the existing version poll also refetches the stats when the Stats view is showing; stats are fetched on entering the view and on any scope or session change. The refresh must go through the same single-flight `refresh()` path as the history data. Keep `window.scrollY` across a stats re-render.
- A failed stats fetch (4xx/5xx/network) shows its message in red in place of the numbers; it must not break the History view.

- [ ] **Step 1: Append failing test:**

```python
def test_page_has_stats_view_and_stays_self_contained(server)
    # body contains "/api/stats", "createElementNS", "All time"; still none of: 'src="http', 'href="http', "//cdn", "@import", "innerHTML"
```

- [ ] **Step 2: Run** — fails.
- [ ] **Step 3: Implement the view.** Extract the page's script and run `node --check` on it.
- [ ] **Step 4: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_webapp.py -q` — passes.
- [ ] **Step 5: Commit** `Add the Stats view to the history page`.

(The controller exercises the view in a real browser after this task.)

---

### Task 5: Housekeeping

**Files:**
- Modify: `pyproject.toml` (version `0.4.0`), `uv.lock` (via `uv sync`), `CLAUDE.md`, `README.md`

- [ ] **Step 1:** Bump to `0.4.0`; `uv sync`.
- [ ] **Step 2:** `CLAUDE.md`: add `stats.py` and `scripts/backfill_board_positions.py` to the layout; add `test_stats.py test_backfill.py` to the test command; extend "The dart record" section, tersely: statistics are computed on request from the record and never stored; the schema version is `PRAGMA user_version` with migrations in `record.py`; board positions are millimetres from the centre, y down; `uv run python scripts/backfill_board_positions.py` fills positions for darts recorded before 0.4.0. `README.md`: one sentence on the Stats view next to the history-page paragraph.
- [ ] **Step 3:** Run the full suite (command in Task 3 Step 4) — all pass.
- [ ] **Step 4: Commit** `Bump to 0.4.0; document statistics`.
- [ ] **Step 5 (controller):** seed a demo database with `--live`, serve it with `uv run dartboard --db ... --port 8799`, and check in a browser: each scope, the board picture, the trend chart, the caveat's `review them` jump, live update while on Stats, the empty scope, and that History still works.
