# Dart Record, Web Page and History Editor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Every dart the scorer scores is saved to a SQLite record, and a local web page lets the owner confirm, correct, delete, restore and add darts at any time, with the camera on or off.

**Architecture:** `record.py` owns a SQLite file (WAL) and all rules about darts. `recorder.py` is the scorer's write-only, never-raises wrapper around it (plus frame saving). `webapp.py` is a stdlib HTTP server exposing the record as JSON and serving one HTML page held in `webpage.py`. The scorer starts the server in a daemon thread; `uv run dartboard` starts it alone.

**Tech Stack:** Python 3.13, stdlib `sqlite3`, `http.server`, `json`, `threading`, `webbrowser`; OpenCV only for the JPEG write; pytest.

**Spec:** `docs/superpowers/specs/2026-11-29-dart-record-history-editor-design.md` — read it first; it holds the status table, the rules and the page sketch. This plan fixes names and signatures.

## Global Constraints

- **No new dependencies.** `uv` only. Do not touch `old/`.
- Package code in `src/dartscorer/`; tests are root-level `test_*.py`, run with `QT_QPA_PLATFORM=offscreen uv run python -m pytest <files> -v`.
- The server binds `127.0.0.1` only.
- One `sqlite3` connection per thread, never shared. Every connection: `PRAGMA journal_mode=WAL`, `PRAGMA foreign_keys=ON`, `timeout=5.0`.
- Table and column names in the spec are a contract for later work; use them verbatim.
- Timestamps are epoch seconds (`time.time()`, REAL).
- The model's original call (`model_segment`) is never modified after insert.
- A record or web failure must never raise into the scorer's camera loop.
- The page is one HTML document, inline CSS/JS, no CDN, no framework, works offline.
- Existing suite stays green: `test_board.py test_tipdata.py test_boardfit.py` (94 tests).
- Every commit message ends with exactly this trailer and no other `Co-Authored-By` line:
  `Co-Authored-By: Claude & Lothrop (cycle.five@proton.me)`

## Review Focus

1. **Two writers at once** (scorer inserts while the page edits): neither loses its write nor raises "database is locked". → Task 1 test `test_two_connections_interleave_writes`.
2. **Malformed POST bodies** (not JSON, a JSON list, missing `segment`, non-integer id in the path): a 4xx with `{"error": ...}`, never a 500 or a traceback. → Task 3 tests.
3. **Another website POSTing to the local server** from the owner's browser: refused. POSTs without `Content-Type: application/json` get 415. → Task 3 test.
4. **Sloppy segment text** (`"  T20 "`, `"s25"`, `"t0"`, `""`, `"S_BULL"`, `"d16"`): full names and shorthand both accepted, out-of-range refused with a message. → Task 2 test.
5. **Frame gone or path escaping** (`frame_path` of `../crop_roi.npz`, file deleted from disk): 404, and the dart still lists. → Task 3 tests.

---

### Task 1: The record — schema, sessions, rounds, scored darts, reads

**Files:**
- Create: `src/dartscorer/record.py`
- Modify: `src/dartscorer/config.py` (add after `LOG_FILE`)
- Test: `test_record.py`

**Interfaces — Produces:**

```python
# config.py
RECORD_DB_PATH = PROJECT_ROOT / "data" / "dartscorer.db"
RECORD_FRAMES_DIR = PROJECT_ROOT / "data" / "frames"
WEB_PORT = 8766

# record.py  (no cv2, no HTTP)
MAX_ROUND_DARTS = 3
class RecordError(Exception): ...      # a refusal; str(e) is shown to the owner
class NotFound(RecordError): ...       # unknown session/round/dart id

def segment_name(segment: str) -> str  # "S9" -> "Single 9", "MISS" -> "Miss"
def segment_score(segment: str) -> int # "MISS" -> 0
def flag_for(geo_agrees, geo_confidence) -> str | None   # "!geo" | "?" | "~" | None

class Record:
    def __init__(self, path=None)              # default config.RECORD_DB_PATH; mkdir parent; create schema if absent
    def close(self) -> None
    def version(self) -> int
    def close_stale_sessions(self) -> int      # returns how many were closed
    def start_session(self, model: str, model_kind: str) -> int
    def end_session(self, session_id: int) -> None
    def start_round(self, session_id: int) -> int      # number = last number in session + 1
    def add_scored_dart(self, round_id: int, *, segment: str, tip, yolo_confidence: float,
                        geo_confidence: float, geo_agrees: bool, frame_path: str | None = None) -> dict
    def get_dart(self, dart_id: int) -> dict | None
    def list_sessions(self) -> list[dict]
    def default_session_id(self) -> int | None
    def get_session(self, session_id: int) -> dict | None
```

Shapes (plain dicts, JSON-serialisable):
- **dart**: every `darts` column, plus `prev_status`, `prev_position`, plus derived `name`, `model_name` (None when `model_segment` is None), `flag`, `needs_review` (`flag is not None and status == "unreviewed"`).
- **session row** (`list_sessions`, newest first): `id, started_at, ended_at, model, model_kind, darts, rounds, needs_review` — counts exclude deleted darts.
- **session** (`get_session`): the session row fields plus `rounds`: newest first, each `{id, number, started_at, total, darts}`; `darts` = live darts in `position` order, then deleted darts in `prev_position` order; `total` sums live scores.

Schema notes: `darts` gets two columns beyond the spec, `prev_status` and `prev_position` (both NULL unless deleted) — that is how restore remembers. A deleted dart has `position` NULL. `meta` holds one row; every write method bumps `version` in the same transaction as its change (`start_session`, `end_session`, `start_round` included). Index `darts(round_id)` and `rounds(session_id)`.

`flag_for`: `"!geo"` when `geo_agrees` is false; else `"?"` when `geo_confidence < config.GEO_CONF_MODERATE`; else `"~"` when `< config.GEO_CONF_HIGH`; else None. None when `geo_confidence` is None.

`segment_name` / `segment_score` use `classes_v2.parse_class_name` (name is its `label` up to `" → "`); `MISS` is special-cased.

`close_stale_sessions`: every session with `ended_at` NULL gets `ended_at` = `created_at` of its last dart, or its own `started_at` if it has none.

`default_session_id`: the newest session with `ended_at` NULL, else the newest session, else None.

`add_scored_dart`: `position` = live count + 1 (never refused by the three-dart limit), `status="unreviewed"`, `model_segment = segment`, `tip` is an `(x, y)` pair stored as floats. Unknown `round_id` raises `NotFound`.

- [ ] **Step 1: Write failing tests in `test_record.py`** (use `tmp_path / "r.db"`; helper `scored(rec, rid, seg="S9", geo=1.0, agrees=True)`):

```python
def test_schema_created_and_version_starts_at_zero(tmp_path)
    # Record(p).version() == 0; reopening the same file keeps data
def test_session_round_dart_roundtrip(tmp_path)
    # start_session("w.pt","tip") -> start_round -> add_scored_dart(segment="T20", tip=(101.5, 88.25),
    #   yolo_confidence=0.88, geo_confidence=1.0, geo_agrees=True, frame_path="frames/1/a.jpg")
    # dart: position 1, status "unreviewed", segment == model_segment == "T20", score 60,
    #   name "Triple 20", tip_x 101.5, flag None, needs_review False
def test_positions_count_up_and_fourth_scored_dart_is_accepted(tmp_path)   # positions 1,2,3,4
def test_round_numbers_are_per_session(tmp_path)                            # second session's first round is number 1
def test_every_write_bumps_version(tmp_path)                                # strictly increases after each of the 4 write methods
def test_flags(tmp_path)
    # flag_for(False, 1.0) == "!geo"; flag_for(True, 0.08) == "?"; flag_for(True, 0.5) == "~";
    # flag_for(True, 0.9) is None; flag_for(None, None) is None; a "?" unreviewed dart has needs_review True
def test_get_session_orders_rounds_newest_first_with_totals(tmp_path)       # two rounds: S9+S5 then T20 -> rounds[0].total 60, rounds[1].total 14
def test_list_sessions_counts_and_newest_first(tmp_path)
def test_default_session_prefers_open_session(tmp_path)                     # older open session beats newer ended one; None on empty db
def test_close_stale_sessions_uses_last_dart_time(tmp_path)                 # and started_at when no darts; returns count
def test_unknown_ids(tmp_path)                                              # get_dart(99) is None, get_session(99) is None, add_scored_dart(99, ...) raises NotFound
def test_two_connections_interleave_writes(tmp_path)
    # a = Record(p); b = Record(p); alternate 20 add_scored_dart calls between a and b on one round,
    # from two threads started together; no exception; get_session shows 40 darts with positions 1..40 unique
def test_segment_helpers()   # segment_name("S_BULL"), segment_name("MISS") == "Miss", segment_score("D16") == 32, segment_score("MISS") == 0
```

- [ ] **Step 2: Run** `uv run python -m pytest test_record.py -v` — expect failure on import.
- [ ] **Step 3: Add the three config constants and implement `record.py`** to the interface above. Position assignment must be inside the insert's transaction (`BEGIN IMMEDIATE`) so two connections cannot hand out the same position.
- [ ] **Step 4: Run** `uv run python -m pytest test_record.py -v` — all pass.
- [ ] **Step 5: Commit** `Add the dart record: SQLite sessions, rounds and scored darts`.

---

### Task 2: The record — owner edits

**Files:**
- Modify: `src/dartscorer/record.py`
- Test: `test_record.py` (append)

**Interfaces — Consumes:** Task 1's `Record`, `RecordError`, `NotFound`, `MAX_ROUND_DARTS`.

**Produces** (each returns the updated dart dict, bumps `version`, raises `NotFound` for an unknown id and `RecordError` for a refusal):

```python
def parse_segment(text: str) -> str      # module function; raises RecordError
class Record:
    def confirm(self, dart_id: int) -> dict
    def correct(self, dart_id: int, text: str) -> dict
    def delete(self, dart_id: int) -> dict
    def restore(self, dart_id: int) -> dict
    def add_missed_dart(self, round_id: int, text: str, position: int | None = None) -> dict
```

`parse_segment`: strip; accept an exact segment name case-insensitively (`S1..S20, D1..D20, T1..T20, S_BULL, D_BULL, MISS`), else `classes_v2.segment_shorthand`; anything else raises `RecordError("'<text>' is not a segment (try t20, d16, s5, sb, db, m)")`. Sector must be 1–20 — check it here even if `segment_shorthand` lets it through.

Rules (the spec's status table and "Rules" list are authoritative):

| call | on status | result |
|---|---|---|
| `confirm` | unreviewed, confirmed | `confirmed`, `reviewed_at` set |
| `confirm` | added | unchanged, `reviewed_at` set |
| `confirm` | corrected | refused: `"already corrected to <name>; correct it again to change it"` |
| `confirm` | deleted | refused: `"dart is deleted; restore it first"` |
| `correct` | deleted | refused (same message) |
| `correct` | added | `segment`/`score` change, stays `added` |
| `correct` | other | `segment == model_segment` → `confirmed`, else `corrected`; `reviewed_at` set |
| `delete` | deleted | refused: `"dart is already deleted"` |
| `delete` | other | `prev_status`/`prev_position` saved, `status="deleted"`, `position=NULL`, live darts renumbered 1..n |
| `restore` | not deleted | refused: `"dart is not deleted"` |
| `restore` | round has ≥ 3 live | refused: `"round is full (3 darts); delete one first"` |
| `restore` | otherwise | status = `prev_status`; inserted at `min(prev_position, live + 1)`, later darts shift down; `prev_*` cleared |
| `add_missed_dart` | round has ≥ 3 live | refused (same "round is full" message) |
| `add_missed_dart` | position not in 1..live+1 | refused: `"position must be 1 to <live+1>"` |
| `add_missed_dart` | otherwise | `status="added"`, `model_segment`, tip, confidences, `geo_agrees`, `frame_path` all NULL; `reviewed_at` set; default position last; later darts shift down |

- [ ] **Step 1: Append failing tests:**

```python
def test_parse_segment_accepts_names_and_shorthand()
    # "  T20 "->"T20", "d16"->"D16", "sb"->"S_BULL", "S_BULL"->"S_BULL", "db"->"D_BULL", "m"->"MISS", "miss"->"MISS"
def test_parse_segment_refuses_nonsense()         # "", "s25", "t0", "x5", "20", "tt" each raise RecordError
def test_confirm_marks_confirmed(tmp_path)
def test_correct_changes_segment_and_keeps_model_call(tmp_path)   # S9 -> "s12": segment S12, score 12, model_segment S9, status corrected
def test_correct_to_model_segment_is_a_confirm(tmp_path)          # also: corrected S9->S12 then "s9" -> confirmed
def test_confirm_refused_on_corrected(tmp_path)
def test_delete_is_soft_and_renumbers(tmp_path)   # delete dart 2 of 3: positions 1,2 remain; total excludes it; row still in get_session after the live darts
def test_restore_returns_to_old_position_and_status(tmp_path)     # confirmed dart at pos 2 deleted then restored: pos 2, confirmed, others 1 and 3
def test_restore_refused_into_full_round(tmp_path)                # delete 1 of 3, add one, restore -> RecordError
def test_edits_refused_on_deleted(tmp_path)       # confirm, correct, delete each raise
def test_add_missed_dart_default_last_and_at_position(tmp_path)   # add at position 1 shifts the others to 2 and 3
def test_add_refused_when_full_or_bad_position(tmp_path)          # position 0 and live+2 refused
def test_correct_added_dart_stays_added(tmp_path)
def test_scored_dart_accepted_into_round_filled_by_adds(tmp_path) # 3 added darts then add_scored_dart -> position 4
def test_edits_bump_version_and_unknown_ids_raise_notfound(tmp_path)
def test_refused_edit_changes_nothing(tmp_path)   # version and row identical before/after a refusal
```

- [ ] **Step 2: Run** — new tests fail with AttributeError.
- [ ] **Step 3: Implement** the five methods and `parse_segment`. Each method is one `BEGIN IMMEDIATE` transaction; a refusal rolls back.
- [ ] **Step 4: Run** `uv run python -m pytest test_record.py -v` — all pass.
- [ ] **Step 5: Commit** `Record: confirm, correct, delete, restore and add darts`.

---

### Task 3: The JSON API server

**Files:**
- Create: `src/dartscorer/webapp.py`, `src/dartscorer/webpage.py`
- Modify: `pyproject.toml` (`[project.scripts]`: `dartboard = "dartscorer.webapp:main"`)
- Test: `test_webapp.py`

**Interfaces — Consumes:** `Record`, `RecordError`, `NotFound` (Tasks 1–2); `config.RECORD_DB_PATH`, `RECORD_FRAMES_DIR`, `WEB_PORT`.

**Produces:**

```python
# webpage.py
PAGE = "<!doctype html>..."      # this task: a minimal placeholder document; Task 4 writes the real one

# webapp.py
def make_server(port: int = config.WEB_PORT, db_path=None, frames_dir=None) -> ThreadingHTTPServer
    # binds ("127.0.0.1", port); port 0 = ephemeral; raises OSError if taken
def start_in_thread(port: int = config.WEB_PORT, db_path=None, frames_dir=None) -> ThreadingHTTPServer | None
    # daemon thread running serve_forever; returns None (and prints nothing) if the port is taken
def page_url(port: int) -> str     # "http://127.0.0.1:<port>/"
def main() -> None                  # `uv run dartboard [--port N] [--no-browser]`; prints the URL, opens the tab, serves until Ctrl-C
```

Routes (all JSON responses are `application/json; charset=utf-8`; errors are `{"error": "<message>"}`):

| method & path | success | notes |
|---|---|---|
| `GET /` | 200, `webpage.PAGE`, `text/html; charset=utf-8` | |
| `GET /api/version` | `{"version": n}` | |
| `GET /api/sessions` | `{"sessions": [...], "default": id-or-null}` | |
| `GET /api/sessions/<id>` | the `get_session` dict | 404 if unknown |
| `GET /api/darts/<id>/frame` | 200 `image/jpeg` | 404 if dart unknown, no `frame_path`, file missing, or path outside `frames_dir` |
| `POST /api/darts/<id>/confirm` | `{"dart": {...}}` | |
| `POST /api/darts/<id>/correct` | `{"dart": {...}}` | body `{"segment": "t20"}` |
| `POST /api/darts/<id>/delete` | `{"dart": {...}}` | |
| `POST /api/darts/<id>/restore` | `{"dart": {...}}` | |
| `POST /api/rounds/<id>/darts` | `{"dart": {...}}` | body `{"segment": "t20", "position": 2}`; position optional |

Status codes: `RecordError` → 400; `NotFound`, unknown path, non-integer id → 404; POST without `Content-Type: application/json` → 415; body that is not a JSON object, or a missing/non-string `segment`, or a non-integer `position` → 400. Any other exception → 500 with `{"error": "internal error"}` and the traceback to stderr. An empty body is allowed for confirm/delete/restore.

Frame lookup: `frame_path` is stored relative to `frames_dir.parent`. Resolve it and serve only if the resolved path is inside the resolved `frames_dir`. Never take a path from the request.

Each request opens its own `Record(db_path)` and closes it. Override `log_message` to stay silent (the scorer's terminal is the owner's score display). Send `Cache-Control: no-store` on API responses.

- [ ] **Step 1: Write failing tests in `test_webapp.py`.** Fixture `server(tmp_path)`: seeds a db via `Record` (one session, one round of S9/S9(geo 0.08)/S5, one real small JPEG at `tmp_path/"frames"/"1"/"a.jpg"` set on dart 1, written with `cv2.imwrite` of a zeros array), `make_server(0, db, tmp_path/"frames")`, serves in a thread, yields base URL, shuts down. Helpers `get(url)` and `post(url, body=None, ctype="application/json")` return `(status, parsed-or-bytes)` using `urllib` and catching `HTTPError`.

```python
def test_page_is_served(server)                 # 200, content-type starts text/html
def test_version_and_sessions(server)           # default == 1; sessions[0]["needs_review"] == 1
def test_session_detail_and_404(server)         # rounds[0]["total"] == 23; /api/sessions/99 -> 404; /api/sessions/abc -> 404
def test_confirm_correct_delete_restore_roundtrip(server)   # correct dart 2 with {"segment":"s12"} -> status corrected, name "Single 12"
def test_add_missed_dart_and_full_round_is_400(server)      # delete one, add {"segment":"t20","position":1} -> 200; add again -> 400 with "full" in error
def test_bad_segment_is_400_with_message(server)            # {"segment":"s25"}
def test_malformed_bodies_are_400(server)       # b"not json", b"[1]", b"{}" on correct, {"segment": 5}, {"segment":"t20","position":"x"}
def test_post_without_json_content_type_is_415(server)      # ctype="text/plain"; and the dart is unchanged
def test_unknown_dart_and_unknown_route_are_404(server)
def test_frame_served(server)                   # 200, image/jpeg, body starts b"\xff\xd8"
def test_frame_missing_file_or_no_path_is_404(server)       # delete the file -> 404; dart 2 (no path) -> 404; session still lists
def test_frame_path_cannot_escape_frames_dir(server, tmp_path)
    # write tmp_path/"secret.txt"; set a dart's frame_path to "../secret.txt" and to "frames/../secret.txt" with raw SQL -> 404 both
def test_port_in_use(server)                    # make_server(<same port>) raises OSError; start_in_thread(<same port>) is None
def test_binds_loopback_only(server)            # server.server_address[0] == "127.0.0.1"  (expose the server object from the fixture)
```

- [ ] **Step 2: Run** `uv run python -m pytest test_webapp.py -v` — fails on import.
- [ ] **Step 3: Implement** `webapp.py`, the placeholder `webpage.PAGE`, and the `dartboard` entry point; run `uv sync` so the entry point exists.
- [ ] **Step 4: Run** `uv run python -m pytest test_webapp.py test_record.py -v` — all pass. Run `uv run dartboard --no-browser --port 8799` for two seconds and confirm it prints `http://127.0.0.1:8799/`.
- [ ] **Step 5: Commit** `Add the local web server for the dart record`.

---

### Task 4: The page

**Files:**
- Modify: `src/dartscorer/webpage.py` (replace the placeholder `PAGE`)
- Create: `scripts/seed_record.py`
- Test: `test_webapp.py` (append one test)

**Interfaces — Consumes:** Task 3's routes and the dart/session shapes from Task 1.

The spec's "What the owner sees" sketch and "Behaviour" list are the requirements; read them. Decisions fixed here:

- Dark background, monospace, base font ≥ 18px, max width ~60rem. Colours: flagged-unreviewed rows amber, confirmed green tick, corrected shows `Single 12 (was Single 9)`, added shows `+ added`, deleted is struck through and dim with a `restore` control.
- Header: session picker (`<select>`, newest first, label like `Sat 29 Nov, 22:51` plus `· live` when `ended_at` is null), `N darts · M rounds`, and a `needs review: K` toggle button that filters to rounds/darts with `needs_review`.
- Row: `position  name  score  yolo NN%  geo NN%  [flag]  state`. Added darts show `—` for the two percentages.
- Clicking a row (or Enter on the selected row) opens the editor in place: text input (placeholder `t20 d16 s5 sb db m`), `right` button, `not a dart` button, and a `<canvas>` showing `GET /api/darts/<id>/frame` with a ring drawn at `tip_x, tip_y` (canvas sized to the image's natural size, CSS-scaled to fit); when the image fails to load, the text `no frame`.
- Keys when no input is focused: `j`/`↓` and `k`/`↑` move the selection across darts in display order, `Enter` opens the editor, `y` confirms the selected dart, `x` deletes it, `u` restores it. In the editor: `Enter` applies the correction, `Esc` closes.
- `+ add a missed dart` under each round with fewer than 3 live darts: text input plus a position `<select>` (`last`, `1`..`n+1`).
- Errors from a 4xx are shown in red next to the row that caused them and cleared on the next successful action on that row.
- Live update: poll `/api/version` every 1000 ms; on change refetch the session list and the shown session, then re-render. Re-render must preserve: the selected dart id, the open editor's dart id and typed text and focus, an open add-box's round id and text, and `window.scrollY`. When the session picker is on the default session and a newer default appears (a new scorer run started), follow it; if the owner picked another session by hand, stay.
- All dynamic text goes into the DOM with `textContent` (never `innerHTML` with data).
- No external requests of any kind.

`scripts/seed_record.py [--db PATH] [--live]`: writes a demo database (default `data/demo.db`, never the real one) with two sessions — one ended with 6 rounds covering every status and every flag, and one open. With `--live`, after seeding it keeps appending one scored dart every 2 seconds to the open session (new round every 3 darts) until Ctrl-C. This is what the page is exercised against.

- [ ] **Step 1: Append failing test** to `test_webapp.py`:

```python
def test_page_is_self_contained(server)
    # body contains "/api/version"; contains no "http://" or "https://" other than inside comments? -> assert
    # neither 'src="http' nor 'href="http' nor "//cdn" nor "@import" appears; and "innerHTML" does not appear
```

- [ ] **Step 2: Run** — fails against the placeholder.
- [ ] **Step 3: Write `PAGE` and `scripts/seed_record.py`.**
- [ ] **Step 4: Run** `uv run python -m pytest test_webapp.py -v` — passes. Run `uv run python scripts/seed_record.py --db /tmp/claude-seed.db` (any scratch path) and confirm it exits 0 and `Record(path).list_sessions()` shows two sessions.
- [ ] **Step 5: Commit** `Add the history editor page`.

(The controller exercises the page in a real browser after this task; see Task 6.)

---

### Task 5: Scorer writes to the record

**Files:**
- Create: `src/dartscorer/recorder.py`
- Modify: `src/dartscorer/scorer.py`, `src/dartscorer/config.py` (remove `VERIFIED_LOG`, `VERIFIED_FRAMES_DIR` and their comment)
- Test: `test_recorder.py`

**Interfaces — Consumes:** `Record`, `RecordError` (Tasks 1–2); `webapp.start_in_thread`, `webapp.page_url` (Task 3).

**Produces:**

```python
# recorder.py
class SessionRecorder:
    """The scorer's write-only view of the record. No method ever raises."""
    def __init__(self, db_path=None, frames_dir=None, out=print)
    session_id: int | None
    last_dart_id: int | None
    def start(self, model: str, model_kind: str) -> int | None   # closes stale sessions, then starts one
    def dart_scored(self, det: dict, frame) -> int | None        # lazily starts the round; saves the frame; returns dart id
    def round_over(self) -> None                                 # next dart starts a new round; last_dart_id is kept
    def confirm_last(self) -> bool
    def correct_last(self, text: str) -> bool
    def end(self) -> None                                        # sets ended_at; safe to call twice
```

Behaviour:
- `det` is a scorer detection: `segment`, `yolo_confidence`, `confidence` (the geo confidence), optional `geo_agrees` (default True), `tip_f` (preferred) or `tip`.
- Frame: `frames_dir/<session id>/r<round number>_<epoch ms>.jpg`, `cv2.imwrite(..., [cv2.IMWRITE_JPEG_QUALITY, 92])`; stored `frame_path` is relative to `frames_dir.parent` with forward slashes. If the write fails or returns False, record the dart with `frame_path=None`. `frame` may be None (no frame saved).
- A `RecordError` (refusal) prints `record: <message>` through `out` and returns False/None; the recorder stays usable.
- Any other exception (sqlite, OS) prints **one** line `record: disabled (<error>) — scoring continues` and every later call is a silent no-op.
- `confirm_last` / `correct_last` with no `last_dart_id` return False silently.

Scorer wiring (`scorer.py`):
- New flags: `--no-web`, `--no-browser`, `--port` (default `config.WEB_PORT`).
- After the detector is built: `recorder = SessionRecorder(); recorder.start(str(detector.weights), "tip" if detector.tip_model else "segment")`.
- Unless `--no-web`: `server = webapp.start_in_thread(args.port)`; print `History: <url>` when it started, or `History: <url> (already being served)` when it returned None; unless `--no-browser`, `webbrowser.open(url)` in both cases. Wrap this block so any exception prints one line and scoring continues.
- In `for det in new_darts`: `recorder.dart_scored(det, frame)` — `frame` here is still the clean cropped frame (`display` is the copy that gets drawn on).
- In both removal branches and in the `r` handler, next to `detector.reset()`: `recorder.round_over()`.
- `y`: replace the `log_verdict(...)` call with `recorder.confirm_last()`. `n` + Enter: replace with `recorder.correct_last(typing)` (call it with the typed text before `typing` is cleared). Everything on screen and in `GameTracker` stays as it is, whatever the recorder returns.
- `finally`: `recorder.end()`.
- Delete `log_verdict` and its now-unused imports. Leave `log_detection` / `detections.csv` alone.

- [ ] **Step 1: Write failing tests in `test_recorder.py`** (fake det helper `det(seg="S9", tip=(100.4, 50.6), yolo=0.9, geo=1.0)`; `frame = np.zeros((40, 60, 3), np.uint8)`; collect `out` lines in a list):

```python
def test_start_closes_stale_session_and_opens_new(tmp_path)
def test_three_darts_make_one_round_then_round_over_starts_another(tmp_path)   # rounds numbered 1 and 2; no empty round rows after round_over with no darts
def test_dart_fields_and_frame_saved(tmp_path)
    # tip_x == 100.4 (uses tip_f when present, else tip); frame file exists under frames/<sid>/; frame_path relative, starts "frames/"
def test_frame_none_or_unwritable_still_records_dart(tmp_path)   # frames_dir pointed at an existing *file* -> dart stored, frame_path None, recorder still enabled
def test_confirm_last_and_correct_last(tmp_path)                 # correct_last("s12") -> record shows corrected, model_segment S9
def test_refusal_prints_one_line_and_keeps_working(tmp_path)     # correct_last("zz") -> False, out has one "record: " line; next dart_scored works
def test_confirm_last_refused_after_page_corrected_it(tmp_path)  # a second Record corrects the dart; confirm_last() False and prints
def test_last_dart_survives_round_over(tmp_path)                 # y after the darts are pulled still confirms
def test_database_failure_disables_quietly(tmp_path)             # db_path inside a directory that is a file -> start() None, exactly one out line; dart_scored/confirm_last/end are silent no-ops
def test_end_sets_ended_at_and_is_idempotent(tmp_path)
def test_scorer_no_longer_has_log_verdict()                      # not hasattr(dartscorer.scorer, "log_verdict"); not hasattr(config, "VERIFIED_LOG")
```

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_recorder.py -v` — fails on import.
- [ ] **Step 3: Implement `recorder.py`, wire the scorer, remove the verified-log code and config.**
- [ ] **Step 4: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_record.py test_webapp.py test_recorder.py test_board.py test_tipdata.py test_boardfit.py -v` — all pass. Run `uv run scorer --help` and confirm the three new flags are listed. `grep -rn "VERIFIED_\|log_verdict" src scripts` returns nothing.
- [ ] **Step 5: Commit** `Scorer: write every dart to the record; y/n edit the record`.

---

### Task 6: Housekeeping and hand verification

**Files:**
- Modify: `pyproject.toml` (version `0.3.0`), `uv.lock` (via `uv sync`), `CLAUDE.md`

- [ ] **Step 1:** Bump the version to `0.3.0`; run `uv sync`.
- [ ] **Step 2:** Update `CLAUDE.md`: add `record.py`, `recorder.py`, `webapp.py`, `webpage.py` to the layout with one line each; add `scripts/seed_record.py`; add `uv run dartboard` and the scorer's `--no-web/--no-browser/--port` to Key commands; add the new test files to the test command; add conventions: the record (`data/dartscorer.db`) is the source of truth for scored darts, the scorer only writes to it, `model_segment` is never overwritten, `data/verified.jsonl` is retired, the server binds loopback only.
- [ ] **Step 3:** Run the full suite (command in Task 5 Step 4) — all pass.
- [ ] **Step 4: Commit** `Bump to 0.3.0; document the record and the history page`.
- [ ] **Step 5 (controller, not a subagent):** `uv run python scripts/seed_record.py --db data/demo.db --live` in the background, serve it on a spare port, and in a real browser check: list renders like the spec sketch; edit, confirm, delete, restore, add (including a full-round refusal message); needs-review filter; frame with tip ring and the "no frame" case; a typed-but-unsent correction and the scroll position survive a live update; keyboard-only correction. Fix what fails before the final review.
