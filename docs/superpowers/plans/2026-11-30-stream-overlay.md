# Stream Overlay Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Two OBS browser-source pages served by the scorer: the clean board picture with vector lights on it, and a separate scoreboard.

**Architecture:** The scorer's camera loop feeds a thread-safe `LiveHub` (newest JPEG, newest state snapshot, cell geometry). The existing stdlib web server streams the picture as MJPEG and the state as server-sent events. Two inline HTML pages compare successive snapshots to decide what to animate, using only seekable CSS animations.

**Tech Stack:** Python 3.13 standard library, OpenCV (JPEG encode only), numpy, pytest; in the browser: SVG, CSS animations, `EventSource`. No new dependencies.

**Spec:** `docs/superpowers/specs/2026-11-30-stream-overlay-design.md` — read it first; this plan does not repeat it.

## Global Constraints

- `uv` only. Run tests with `QT_QPA_PLATFORM=offscreen uv run python -m pytest <files> -q`.
- **Never run `uv run scorer`, never open a camera, never read or write anything under `data/`.** Tests use `tmp_path`.
- Standard-library web server; no new dependencies; loopback only; every route goes through the existing Host check.
- Nothing in the overlay may raise into, block or slow the camera loop. `LiveHub`'s scorer-side methods swallow every exception.
- No request to anything but the scorer: no web fonts, no CDN. The only `http://` text allowed in a page is the SVG namespace.
- Geometry only through `BoardMapping.to_image_many` (accept a 3x3 array via `board.as_mapping`). Never add a crop offset.
- `os.environ.setdefault("QT_QPA_PLATFORM", "xcb")` before any `import cv2` in package code (`"offscreen"` in tests).
- Every animation in a page is a CSS animation or a Web Animation, so `document.getAnimations()` can pause and seek all of them. No `setInterval`/`requestAnimationFrame` drawing loops.
- Commit trailer, exactly, and no other `Co-Authored-By`: `Co-Authored-By: Claude & Lothrop (cycle.five@proton.me)`
- Never `git add` anything under `.superpowers/`. Never commit frames or calibration files.
- Leave the scorer window, `boardfx.py`, `webpage.py` and `old/` alone.

## Review Focus

1. **A page connects mid-round or reconnects** (OBS scene switch, scorer restart): the darts already in show as steady lights; no landing ring and no total is replayed. → Task 5, `diffState` tests.
2. **A viewer goes away** (source hidden, OBS closed): its handler thread ends and the hub stops encoding JPEGs. → Task 2, `test_stream_viewer_leaves`.
3. **A dart with no tip and no board position** (added by hand on the History page): the state carries `tip: null` and both single halves; the page lights the bed with no ring and no points pop. → Task 1 `test_dart_without_position`, Task 5 `diffState` passes the dart through and the renderer requirement.
4. **The record read fails, or every dart of the round is deleted:** a `None` read changes nothing; an emptied round turns the lights off without showing a "pulled" total. → Task 1 `test_none_round_is_ignored`, `test_emptied_round_is_not_ended`; Task 5 `diffState` test.
5. **No calibration:** geometry has no cells and the pages show the picture alone without a script error. → Task 1 `test_geometry_without_mapping`; Task 5 renderer requirement (a cell key with no outline is skipped).

## File Structure

| File | Responsibility |
| --- | --- |
| `src/dartscorer/live.py` (new) | `LiveHub`; pure `round_state`, `build_geometry`, `short_label`, `cell_key` |
| `src/dartscorer/overlaypage.py` (new) | `BOARD_PAGE`, `SCORE_PAGE` and their script text |
| `src/dartscorer/webapp.py` | six new routes; `live=` on `make_server` / `start_in_thread` |
| `src/dartscorer/scorer.py` | create the hub, feed it, print the URLs |
| `src/dartscorer/config.py` | three `OVERLAY_*` constants |
| `scripts/preview_overlay.py` (new) | pages from a real hub, no camera; scenes, loop, stills |
| `obs/board.html`, `obs/scoreboard.html` (new) | local shell files for OBS |
| `test_live.py`, `test_overlaypage.py`, `test_preview_overlay.py` (new), `test_webapp.py` | tests |

Order: 1 → 2 → 3 and 4 (disjoint files; may run together) → 5 → 6 → 7.

---

### Task 1: The live hub

**Files:**
- Create: `src/dartscorer/live.py`, `test_live.py`
- Modify: `src/dartscorer/config.py` (after the "Round-total flash" block, before "Video trigger")

**Interfaces:**
- Consumes: `boardfx.cells_for(segment, board_xy)`, `boardfx.cell_polygon_mm(ring, number, step_deg)`, `boardfx.tier_for(total)`, `boardfx.RING_BOUNDS_MM`, `stats.ring_of(segment)`, `record.is_segment`, `board.as_mapping`, `config.CANONICAL_CENTER`, `config.SECTOR_ORDER`.
- Produces:

```python
# config.py
OVERLAY_JPEG_QUALITY = 85
OVERLAY_HEARTBEAT_SECONDS = 10.0
OVERLAY_ARC_STEP_DEG = 1.5

# live.py
def short_label(segment: str) -> str          # T20, D16, "5", BULL, "25", MISS
def cell_key(ring: str, number: int | None) -> str   # "triple:20", "bull", "outer_bull"
def round_state(darts: list[dict]) -> dict    # {"darts": [...], "total": int, "tier": str}
def build_geometry(mapping, width: int, height: int) -> dict

class LiveHub:
    def __init__(self, mapping=None, out=print, build: str | None = None): ...
    enabled: bool                    # False after the first internal failure
    closed: bool
    viewers: int                     # connected picture viewers
    # scorer side — never raise
    def frame(self, frame) -> None
    def set_session(self, session_id) -> None
    def set_round(self, darts) -> None
    def round_ended(self, flash: bool = True) -> None
    def close(self) -> None
    # reader side
    def viewer(self)                 # context manager: counts a picture viewer
    def wait_frame(self, after: int, timeout: float) -> tuple[int, bytes | None]
    def wait_state(self, after: int, timeout: float) -> tuple[int, bytes]
    def geometry(self) -> dict | None   # None until the first frame
```

Decisions the tests rely on:

- A dart in `round_state` is `{"id", "segment", "label", "score", "ring", "cells", "tip", "miss"}`. `score` is `int(d.get("score") or 0)`; `ring` is `stats.ring_of`; `cells` is `cells_for(...)` mapped through `cell_key`; `tip` is `[x, y]` rounded to 1 dp, or `None` if either is missing or not finite; a dart whose segment fails `is_segment` is left out.
- `build_geometry` returns `{"width", "height", "centre", "px_per_mm", "cells"}`. With `mapping=None`: `centre` and `px_per_mm` are `None`, `cells` is `{}`. Each cell is an SVG path string of `M x y L x y ... Z` with 2 decimals, in picture pixels. `outer_bull` is **two closed subpaths** (outer circle, then inner circle) for `fill-rule: evenodd`. A cell with any non-finite point is left out.
- The state is `{"build", "seq", "session_id", "round", "ended", "last_total"}`, encoded as one line of compact JSON (no newline). It exists from construction with `seq == 1`, an empty round (`total` 0, `tier` `"low"`), `ended` `None`, `last_total` `None`. `seq` rises by one for each published change; calls that change nothing publish nothing.
- `build` defaults to `f"{importlib.metadata.version('dartscorer')}+{int(time.time())}"`.
- `set_round(None)` does nothing. `set_round([...])` with darts sets the round and clears `ended`. `set_round([])` empties the round and leaves `ended` as it is.
- `round_ended(flash)` with darts in the round: `ended = {"how": "pulled" if flash else "reset", "total", "tier", "darts": n}`, the round empties, and if `flash` then `last_total = total`. With no darts in the round it changes nothing.
- `frame(frame)`: on the first frame, or when the size changes, builds the geometry and prints `overlay: picture {w}x{h}, OBS browser source size {2w}x{2h}` through `out`; a geometry failure leaves a picture-only geometry (empty `cells`) rather than disabling the hub. Encodes a JPEG at `config.OVERLAY_JPEG_QUALITY` only when `viewers > 0`. Frame sequence starts at 0 with `None`.
- `wait_frame` / `wait_state` return as soon as the sequence differs from `after`, the hub is closed, or the timeout passes, giving the current sequence and payload.
- Any exception inside a scorer-side method prints `overlay: disabled (<error>)` once, sets `enabled = False`, and every later scorer-side call is a no-op.

- [ ] **Step 1: Write the failing tests** in `test_live.py`. Helpers: `_dart(id, segment, score, xy=(0.0, -100.0), tip=(50.0, 60.0))` returning a dict with `id`, `segment`, `score`, `board_x_mm`, `board_y_mm`, `tip_x`, `tip_y`; `_state(hub)` returning `json.loads(hub.wait_state(0, 0)[1])`.

```python
def test_short_labels():
    assert [short_label(s) for s in ("T20", "D16", "S5", "D_BULL", "S_BULL", "MISS")] == \
        ["T20", "D16", "5", "BULL", "25", "MISS"]

def test_round_state_fields():
    s = round_state([_dart(7, "T20", 60, xy=(0.0, -103.0), tip=(301.23, 140.77))])
    assert s == {"darts": [{"id": 7, "segment": "T20", "label": "T20", "score": 60,
                            "ring": "triple", "cells": ["triple:20"],
                            "tip": [301.2, 140.8], "miss": False}],
                 "total": 60, "tier": "good"}

def test_round_state_total_and_tier():
    s = round_state([_dart(1, "T20", 60), _dart(2, "T20", 60), _dart(3, "T20", 60)])
    assert (s["total"], s["tier"]) == (180, "max")
    assert round_state([]) == {"darts": [], "total": 0, "tier": "low"}

def test_dart_without_position():            # Review Focus 3
    d = {"id": 1, "segment": "S20", "score": 20, "board_x_mm": None, "board_y_mm": None,
         "tip_x": None, "tip_y": None}
    out = round_state([d])["darts"][0]
    assert out["tip"] is None
    assert out["cells"] == ["inner_single:20", "outer_single:20"]

def test_bulls_and_miss():
    darts = round_state([_dart(1, "D_BULL", 50), _dart(2, "S_BULL", 25), _dart(3, "MISS", 0)])["darts"]
    assert [d["cells"] for d in darts] == [["bull"], ["outer_bull"], []]
    assert [d["miss"] for d in darts] == [False, False, True]
    assert [d["ring"] for d in darts] == ["bull", "outer_bull", "miss"]

def test_bad_segment_is_left_out():
    assert round_state([_dart(1, "X99", 0)])["darts"] == []

def test_geometry_has_every_cell():
    g = build_geometry(np.eye(3), 340, 340)
    assert (g["width"], g["height"]) == (340, 340)
    assert len(g["cells"]) == 82
    assert g["centre"] == pytest.approx(list(config.CANONICAL_CENTER))
    assert g["px_per_mm"] == pytest.approx(1.0)
    assert g["cells"]["triple:20"].startswith("M") and g["cells"]["triple:20"].endswith("Z")
    assert g["cells"]["outer_bull"].count("M") == 2 and g["cells"]["bull"].count("M") == 1

def test_geometry_without_mapping():         # Review Focus 5
    assert build_geometry(None, 64, 48) == {"width": 64, "height": 48, "centre": None,
                                            "px_per_mm": None, "cells": {}}

def test_initial_state():
    hub = LiveHub(build="b1")
    assert _state(hub) == {"build": "b1", "seq": 1, "session_id": None,
                           "round": {"darts": [], "total": 0, "tier": "low"},
                           "ended": None, "last_total": None}
    assert b"\n" not in hub.wait_state(0, 0)[1]

def test_set_round_publishes_only_changes():
    hub = LiveHub()
    hub.set_round([_dart(1, "T20", 60)])
    assert _state(hub)["seq"] == 2
    hub.set_round([_dart(1, "T20", 60)])
    assert _state(hub)["seq"] == 2
    hub.set_round([_dart(1, "S20", 20)])     # a correction
    assert _state(hub)["seq"] == 3 and _state(hub)["round"]["total"] == 20

def test_none_round_is_ignored():            # Review Focus 4
    hub = LiveHub()
    hub.set_round([_dart(1, "T20", 60)])
    hub.set_round(None)
    assert len(_state(hub)["round"]["darts"]) == 1 and _state(hub)["seq"] == 2

def test_round_pulled():
    hub = LiveHub()
    hub.set_round([_dart(1, "T20", 60), _dart(2, "S5", 5)])
    hub.round_ended()
    s = _state(hub)
    assert s["round"]["darts"] == []
    assert s["ended"] == {"how": "pulled", "total": 65, "tier": "good", "darts": 2}
    assert s["last_total"] == 65
    hub.set_round([])                        # the scorer keeps reading an empty round
    assert _state(hub)["ended"]["how"] == "pulled" and _state(hub)["seq"] == s["seq"]
    hub.set_round([_dart(3, "S1", 1)])
    assert _state(hub)["ended"] is None and _state(hub)["last_total"] == 65

def test_round_reset_keeps_last_total():
    hub = LiveHub()
    hub.set_round([_dart(1, "T20", 60)]); hub.round_ended()
    hub.set_round([_dart(2, "S5", 5)]); hub.round_ended(flash=False)
    s = _state(hub)
    assert s["ended"]["how"] == "reset" and s["last_total"] == 60

def test_round_ended_with_no_darts_changes_nothing():
    hub = LiveHub(); seq = _state(hub)["seq"]
    hub.round_ended()
    assert _state(hub)["seq"] == seq and _state(hub)["ended"] is None

def test_emptied_round_is_not_ended():       # Review Focus 4
    hub = LiveHub()
    hub.set_round([_dart(1, "T20", 60)])
    hub.set_round([])
    s = _state(hub)
    assert s["round"]["darts"] == [] and s["ended"] is None and s["last_total"] is None

def test_set_session():
    hub = LiveHub(); hub.set_session(4)
    assert _state(hub)["session_id"] == 4

def test_frames_encoded_only_for_viewers():
    hub = LiveHub(out=lambda *_: None)
    hub.frame(np.zeros((40, 60, 3), np.uint8))
    assert hub.wait_frame(0, 0) == (0, None)
    assert hub.geometry()["width"] == 60
    with hub.viewer():
        assert hub.viewers == 1
        hub.frame(np.zeros((40, 60, 3), np.uint8))
        seq, jpeg = hub.wait_frame(0, 0)
        assert seq == 1 and jpeg[:2] == b"\xff\xd8"
    assert hub.viewers == 0

def test_first_frame_prints_the_obs_size():
    lines = []
    hub = LiveHub(out=lines.append)
    hub.frame(np.zeros((557, 632, 3), np.uint8)); hub.frame(np.zeros((557, 632, 3), np.uint8))
    assert lines == ["overlay: picture 632x557, OBS browser source size 1264x1114"]

def test_geometry_none_before_first_frame():
    assert LiveHub().geometry() is None

def test_wait_state_wakes_on_change():
    hub = LiveHub()
    threading.Timer(0.05, lambda: hub.set_session(9)).start()
    seq, data = hub.wait_state(1, 2.0)
    assert seq == 2 and json.loads(data)["session_id"] == 9

def test_wait_times_out_with_the_current_state():
    hub = LiveHub(); t = time.monotonic()
    assert hub.wait_state(1, 0.05)[0] == 1 and time.monotonic() - t < 1.0

def test_close_wakes_waiters():
    hub = LiveHub()
    threading.Timer(0.05, hub.close).start()
    t = time.monotonic(); hub.wait_state(1, 5.0)
    assert hub.closed and time.monotonic() - t < 2.0

def test_never_raises_and_disables_once():
    lines = []
    hub = LiveHub(out=lines.append)
    hub.set_round([{"no": "id"}]); hub.set_round([{"no": "id"}]); hub.frame("not a frame")
    assert hub.enabled is False
    assert len(lines) == 1 and lines[0].startswith("overlay: disabled (")

def test_bad_mapping_keeps_the_picture():
    hub = LiveHub(mapping="nonsense", out=lambda *_: None)
    hub.frame(np.zeros((40, 60, 3), np.uint8))
    assert hub.enabled and hub.geometry()["cells"] == {}
```

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_live.py -q` — expect collection to fail on `ModuleNotFoundError: dartscorer.live`.
- [ ] **Step 3: Add the three `OVERLAY_*` constants to `config.py`** under a `# Stream overlay (browser-source pages served by the scorer)` banner in the file's existing banner style.
- [ ] **Step 4: Implement `live.py`** to the Interfaces block. One `threading.Condition` guards frame, state, viewers and `closed`. Module docstring states the no-raise rule.
- [ ] **Step 5: Run** the same command — expect all pass. Then the full suite (command in `CLAUDE.md`) — expect no failures.
- [ ] **Step 6: Commit** `git add src/dartscorer/live.py src/dartscorer/config.py test_live.py` — message `Overlay: the live hub (picture, state, geometry)`.

---

### Task 2: Web routes

**Files:**
- Create: `src/dartscorer/overlaypage.py`
- Modify: `src/dartscorer/webapp.py`, `test_webapp.py`

**Interfaces:**
- Consumes: Task 1's `LiveHub` reader side, `config.OVERLAY_HEARTBEAT_SECONDS`.
- Produces:

```python
# overlaypage.py — placeholders in this task; Tasks 5 and 6 replace the bodies
BOARD_PAGE: str     # a minimal valid HTML document containing "board"
SCORE_PAGE: str     # a minimal valid HTML document containing "scoreboard"

# webapp.py
def make_server(port=config.WEB_PORT, db_path=None, frames_dir=None, live=None) -> ThreadingHTTPServer
def start_in_thread(port=config.WEB_PORT, db_path=None, frames_dir=None, live=None)
# server.live is the hub or None
```

Routes (all under the existing `_dispatch`, so the Host check applies):

| Route | Response |
| --- | --- |
| `GET /overlay` | `BOARD_PAGE`, `text/html; charset=utf-8` |
| `GET /overlay/score` | `SCORE_PAGE`, same type |
| `GET /overlay/ping.gif` | a 1x1 transparent GIF (`GIF89a…`), `image/gif`, `no-store` |
| `GET /api/overlay/geometry` | 200 JSON; 503 `{"error": "overlay not running"}` with no hub; 503 `{"error": "no picture yet"}` before the first frame |
| `GET /api/overlay/events` | 503 as above with no hub; else `text/event-stream; charset=utf-8`, `no-store`: first `retry: 1000\n\n`, then the current state at once and each new one as `event: state\ndata: <json>\n\n`; when `config.OVERLAY_HEARTBEAT_SECONDS` pass with no change, `: keep\n\n` |
| `GET /overlay/stream.mjpg` | 503 as above with no hub; else `multipart/x-mixed-replace; boundary=frame`, `no-store` |

Read `config.OVERLAY_HEARTBEAT_SECONDS` at request time (tests patch it). Both streaming handlers end when `live.closed`, set `close_connection = True`, and treat any `OSError` on write as the client leaving: return without a traceback and without trying to send a 500. The MJPEG handler holds `live.viewer()` for its whole life, sets `TCP_NODELAY`, writes `--frame\r\n` once, then per frame `Content-Type: image/jpeg\r\nContent-Length: N\r\n\r\n<jpeg>\r\n--frame\r\n` in a single write, and polls `wait_frame` with a 1 s timeout.

- [ ] **Step 1: Write the failing tests** in `test_webapp.py`. Add a `live_server` fixture like `server` but with `hub = LiveHub(out=lambda *_: None, build="t")` passed as `live=`, yielding the hub too, and calling `hub.close()` before `httpd.shutdown()`. Add a helper `_open(base, path, host=None)` that opens a raw `http.client.HTTPConnection`, sends the GET and returns `(conn, response)` so a test can read a stream incrementally with `response.fp.readline()`.

```python
def test_overlay_pages_served_without_a_hub(server):
    for path, word in (("/overlay", "board"), ("/overlay/score", "scoreboard")):
        status, headers, body = _do(urllib.request.Request(server.base + path))
        assert status == 200 and headers["Content-Type"] == "text/html; charset=utf-8"
        assert word in body.decode()

def test_ping_gif(server):
    status, headers, body = _do(urllib.request.Request(server.base + "/overlay/ping.gif"))
    assert status == 200 and headers["Content-Type"] == "image/gif"
    assert body.startswith(b"GIF89a") and headers["Cache-Control"] == "no-store"

def test_overlay_api_is_503_without_a_hub(server):
    for path in ("/api/overlay/events", "/api/overlay/geometry", "/overlay/stream.mjpg"):
        assert get(server.base + path) == (503, {"error": "overlay not running"})

def test_geometry_waits_for_a_picture(live_server):
    assert get(live_server.base + "/api/overlay/geometry") == (503, {"error": "no picture yet"})
    live_server.hub.frame(np.zeros((40, 60, 3), np.uint8))
    status, g = get(live_server.base + "/api/overlay/geometry")
    assert status == 200 and (g["width"], g["height"]) == (60, 40)

def test_events_send_the_state_then_changes(live_server):
    # read lines until "event: state"; the next line is "data: {...}" with seq 1 and build "t";
    # then hub.set_session(5); read on to the next data line: session_id == 5, seq == 2.
    # The response Content-Type is "text/event-stream; charset=utf-8".

def test_events_heartbeat(live_server, monkeypatch):
    monkeypatch.setattr(config, "OVERLAY_HEARTBEAT_SECONDS", 0.05)
    # after the first state, a line equal to b": keep\n" arrives within 2 s

def test_events_end_when_the_hub_closes(live_server):
    # open events, read the first state, hub.close(); the stream reaches EOF within 2 s

def test_events_check_the_host(live_server):
    status, data = _raw(live_server, "GET", "/api/overlay/events", {"Host": "evil.example"})
    assert status == 403

def test_stream_sends_jpeg_parts(live_server):
    # open /overlay/stream.mjpg; a helper thread calls hub.frame(...) every 20 ms;
    # Content-Type == "multipart/x-mixed-replace; boundary=frame"; reading 4 kB finds
    # b"--frame\r\n", b"Content-Type: image/jpeg\r\n" and the JPEG start b"\xff\xd8"

def test_stream_viewer_leaves(live_server):      # Review Focus 2
    # open the stream, feed frames until hub.viewers == 1, close the connection,
    # keep feeding frames: hub.viewers returns to 0 within 3 s
```

  Write the four commented tests out in full; the comments above are their exact assertions.

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_webapp.py -q` — expect the new tests to fail (`live` is an unexpected keyword / 404s).
- [ ] **Step 3: Create `overlaypage.py`** with the two placeholder pages.
- [ ] **Step 4: Implement the routes and the `live=` parameter in `webapp.py`.**
- [ ] **Step 5: Run** the same command — expect all pass, old tests included. Then the full suite.
- [ ] **Step 6: Commit** `git add src/dartscorer/webapp.py src/dartscorer/overlaypage.py test_webapp.py` — message `Overlay: picture stream, state events and geometry routes`.

---

### Task 3: Scorer wiring

**Files:**
- Modify: `src/dartscorer/scorer.py`

**Interfaces:**
- Consumes: `LiveHub(mapping)`, `.frame`, `.set_session`, `.set_round`, `.round_ended`, `.close`; `webapp.start_in_thread(port, live=...)`.
- Produces: nothing other tasks use.

The camera loop has no test harness; this task is checked by reading and by the commands in Step 3. Make exactly these changes and no others:

- [ ] **Step 1: Edit `scorer.py`.**
  1. Next to `fx = None`: `live = None`; when `not args.no_web`, `live = LiveHub(homography)` (import inside the branch, as `BoardFX` is).
  2. After `recorder.start(...)`: `if live is not None: live.set_session(recorder.session_id)`.
  3. `webapp.start_in_thread(args.port, live=live)`. After the `History:` line, when the server started, print `Overlay: {url}overlay   scoreboard: {url}overlay/score`. If the server did not start (`server is None`), close the hub and set `live = None`.
  4. In the loop, immediately after `frame = apply_crop(...)` and before `display = frame.copy()`: `if live is not None: live.frame(frame)`.
  5. The refresh block: run when `fx is not None or live is not None`; read `recorder.current_round_darts()` once into a local and pass that same list to `fx.set_round` and `live.set_round`, each behind its own `is not None`.
  6. At each of the three `fx.round_ended(...)` sites add the matching `live.round_ended(...)` call with the same `flash` value, behind `if live is not None`.
  7. In `finally`: `if live is not None: live.close()`.
  8. Update the module docstring's usage list with `--no-web` now also meaning no overlay, and the `--no-web` help text: `Do not serve the history page or the stream overlay (the record is still written)`.
- [ ] **Step 2: Check the frame handed to the hub is the clean one:** `live.frame(frame)` sits before any drawing, and nothing in the loop draws on `frame` (only on `display`). Say so in the report, with the line numbers.
- [ ] **Step 3: Run** `QT_QPA_PLATFORM=offscreen uv run python -c "import dartscorer.scorer"` (no output), `uv run scorer --help` (prints usage, exits 0, opens no camera), then the full suite — expect no failures.
- [ ] **Step 4: Commit** `git add src/dartscorer/scorer.py` — message `Scorer: feed the stream overlay`.

---

### Task 4: Preview script

**Files:**
- Create: `scripts/preview_overlay.py`, `test_preview_overlay.py`

**Interfaces:**
- Consumes: `LiveHub`, `webapp.make_server(port, db_path, frames_dir, live=)`, `record.Record`, `scripts/preview_fx.py`'s `build_darts(shorthands, mapping)` (import it by putting the script's own directory on `sys.path`), `board.load_board_mapping(path)`, `board.BoardMapping`.
- Produces (Tasks 5 and 6 run these):

```python
SCENES: dict[str, dict]   # name -> {"darts": [shorthand, ...], "end": None | "pulled" | "reset"}
def draw_board(width=632, height=557) -> tuple[np.ndarray, BoardMapping]
def apply_scene(hub, name: str, mapping, segments: list[str] | None = None) -> None
def start(frame, mapping, port: int, workdir: Path) -> tuple[ThreadingHTTPServer, LiveHub]
def shot_plan() -> list[tuple[str, str, str, tuple[int, int] | None]]   # (file stem, scene, url path, window size or None)
def take_shots(base_url: str, hub, mapping, picture_size, out_dir: Path, wait_ms: int = 3000) -> list[Path]
def main(argv=None) -> None
```

Command line:

```
uv run python scripts/preview_overlay.py [--frame F --calibration C] [--port 8799]
    [--scene NAME | --loop] [--segments t20,s5,d16] [--shots DIR] [--shot-wait MS]
```

Decisions:

- `SCENES` is exactly: `empty` `[]`; `one` `["t20"]`; `three` `["t20","s20","s5"]`; `ton` `["t20","s20","s20"]`; `high` `["t20","t20","s20"]`; `max` `["t20","t20","t20"]`; `spread` `["d16","s11","db"]`; `miss` `["s1","m","sb"]`; `short` `["s19","t19"]` with `"end": "pulled"`; all others `"end": None`. `--segments` defines an extra scene named `custom`.
- `draw_board` paints a plain dartboard (black/cream singles, red/green doubles and triples, green outer bull, red bull, dark surround) by filling `cell_polygon_mm` outlines through a mapping that puts the board centre mid-frame at about 1.4 px per mm. It exists so the script runs with no files; it is not for judging the look.
- `--frame` requires `--calibration` (and the reverse); both are plain paths the caller gives. The script never defaults to anything under `data/`.
- `start` creates a throwaway record at `workdir / "preview.db"` (four full rounds of ordinary darts through the `Record` API, so the scoreboard has an average), serves with `make_server(port, db_path, workdir / "frames", live=hub)`, calls `hub.set_session(...)`, and starts a daemon thread that calls `hub.frame(frame)` ten times a second. `main` uses a `tempfile.TemporaryDirectory()` as `workdir`.
- `apply_scene` calls `hub.round_ended(flash=False)` first (so scenes do not bleed into each other), then `hub.set_round(build_darts(...))`, then `hub.round_ended(flash=True/False)` when the scene's `end` says so.
- Default (no `--loop`, no `--shots`): hold `--scene` (default `three`) and print the two page URLs. `--loop`: forever, for each scene in order: darts one at a time 1.5 s apart, hold 4 s, pull, wait 2 s.
- `shot_plan`: board page (`/overlay?still=<ms>`, window = twice the picture size, passed as `None` here and filled in by `take_shots`) for `one` at 60, 180, 600 and 2000 ms; `spread`, `three`, `ton`, `high`, `max` and `short` at 350, 900 and 2400 ms; `miss` at 900. Scoreboard (`/overlay/score?still=<ms>`, window 1200x360) for `empty` at 0; `one`, `three`, `max` at 300 and 1500; `short` at 1500. When a `custom` scene exists, add it to the board list at 180, 900 and 2400 ms. File stems look like `board-three-0900` and `score-max-0300` and are unique.
- `take_shots` finds a browser with `shutil.which` over `chromium`, `google-chrome-stable`, `chromium-browser`, `google-chrome` (raises `SystemExit` with a plain message if none), and for each planned shot applies the scene and runs: `<browser> --headless=new --disable-gpu --hide-scrollbars --window-size=W,H --default-background-color=<rgba hex> --timeout=<wait_ms> --screenshot=<png> <url>`. Background `00000000` for the board page, `2b2420ff` for the scoreboard (so a transparent page can be judged). These flags are known to work here with a page that holds an MJPEG stream open.

- [ ] **Step 1: Write the failing tests** in `test_preview_overlay.py` (load the script by path, as `test_preview_fx.py` does).

```python
def test_scenes_are_the_planned_set():
    assert set(mod.SCENES) == {"empty", "one", "three", "ton", "high", "max", "spread", "miss", "short"}
    assert mod.SCENES["short"] == {"darts": ["s19", "t19"], "end": "pulled"}

def test_draw_board_matches_its_mapping():
    frame, mapping = mod.draw_board(632, 557)
    assert frame.shape == (557, 632, 3)
    cx, cy = mapping.to_image(config.CANONICAL_CENTER)
    assert abs(cx - 316) < 2 and abs(cy - 278.5) < 2
    assert frame[int(cy), int(cx)].tolist() != frame[5, 5].tolist()   # bull is not the surround

def test_serves_pages_state_and_geometry(tmp_path):
    frame, mapping = mod.draw_board()
    httpd, hub = mod.start(frame, mapping, 0, tmp_path)
    try:
        base = f"http://127.0.0.1:{httpd.server_address[1]}"
        assert httpd.db_path == tmp_path / "preview.db" and httpd.db_path != config.RECORD_DB_PATH
        assert urllib.request.urlopen(base + "/overlay").status == 200
        mod.apply_scene(hub, "three", mapping)
        state = json.loads(hub.wait_state(0, 0)[1])
        assert [d["label"] for d in state["round"]["darts"]] == ["T20", "20", "5"]
        assert state["round"]["total"] == 85 and state["session_id"] is not None
        deadline = time.monotonic() + 3                      # geometry needs the first fed frame
        while hub.geometry() is None and time.monotonic() < deadline:
            time.sleep(0.02)
        assert len(hub.geometry()["cells"]) == 82
        stats = json.load(urllib.request.urlopen(f"{base}/api/stats?scope=session:{state['session_id']}"))
        assert stats["scoring"]["three_dart_average"] is not None
    finally:
        hub.close(); httpd.shutdown(); httpd.server_close()

def test_short_scene_is_pulled(tmp_path):
    frame, mapping = mod.draw_board()
    hub = LiveHub(mapping, out=lambda *_: None)
    mod.apply_scene(hub, "short", mapping)
    s = json.loads(hub.wait_state(0, 0)[1])
    assert s["round"]["darts"] == [] and s["ended"]["how"] == "pulled" and s["ended"]["darts"] == 2

def test_scenes_do_not_bleed(tmp_path):
    frame, mapping = mod.draw_board()
    hub = LiveHub(mapping, out=lambda *_: None)
    mod.apply_scene(hub, "max", mapping); mod.apply_scene(hub, "one", mapping)
    assert json.loads(hub.wait_state(0, 0)[1])["round"]["total"] == 60

def test_custom_segments(tmp_path):
    frame, mapping = mod.draw_board()
    hub = LiveHub(mapping, out=lambda *_: None)
    mod.apply_scene(hub, "custom", mapping, segments=["d3", "s16"])
    assert [d["label"] for d in json.loads(hub.wait_state(0, 0)[1])["round"]["darts"]] == ["D3", "16"]

def test_shot_plan():
    plan = mod.shot_plan()
    stems = [p[0] for p in plan]
    assert len(stems) == len(set(stems)) and all(p[1] in mod.SCENES for p in plan)
    assert ("board-three-0900", "three", "/overlay?still=900", None) in plan
    assert ("score-max-0300", "max", "/overlay/score?still=300", (1200, 360)) in plan

def test_frame_and_calibration_go_together():
    with pytest.raises(SystemExit):
        mod.main(["--frame", "x.jpg"])
```

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_preview_overlay.py -q` — expect failure (no script).
- [ ] **Step 3: Implement the script** to the Interfaces block and decisions. Module docstring gives the usage lines above.
- [ ] **Step 4: Run** the same command — expect all pass. Then the full suite.
- [ ] **Step 5: Try it for real:** `uv run python scripts/preview_overlay.py --port 8799 --shots <scratch>/shots-placeholder --shot-wait 2000`. Expect one PNG per planned shot (the pages are still placeholders, so the pictures are nearly empty; what matters is that every file is written and the script exits by itself). Report the count.
- [ ] **Step 6: Commit** `git add scripts/preview_overlay.py test_preview_overlay.py` — message `Overlay: preview script with scenes, a loop and stills`.

---

### Task 5: The board page

**Files:**
- Modify: `src/dartscorer/overlaypage.py`
- Create: `test_overlaypage.py`

**Interfaces:**
- Consumes: the routes of Task 2, the state and geometry of Task 1, `scripts/preview_overlay.py --shots`.
- Produces (Task 6 builds on these):

```python
COMMON_JS: str      # shared script: params, connect(), diffState()
BOARD_SCRIPT: str   # COMMON_JS + the board page's own script (what node checks)
BOARD_PAGE: str     # the full document, script inlined
```

```js
// COMMON_JS
const PARAMS = new URLSearchParams(location.search);
const STILL = PARAMS.has("still") ? Number(PARAMS.get("still")) : null;
function connect(onState, onDown) { /* EventSource on /api/overlay/events */ }
function diffState(prev, next, opts) { /* pure; returns a list of actions */ }
function freezeAt(ms) { /* pause and seek every animation in the document */ }
```

`diffState(prev, next, {first, still})` — `prev` is the last state applied (`null` for none), `first` is true for the first state after a (re)connect, `still` is true in still mode. It returns actions in this order: per-dart actions in dart order, then `clear`, then `total`.

| Action | When |
| --- | --- |
| `{kind: "land", dart}` | a dart id not in `prev`; or every dart when `first && still` |
| `{kind: "steady", dart}` | every dart when `first && !still` |
| `{kind: "move", dart}` | same id as before but different `cells` or `label` |
| `{kind: "gone", id}` | an id in `prev` that is not in `next`, when `next` still has darts or `next.ended` is null |
| `{kind: "clear", how}` | `prev` had darts, `next` has none and `next.ended` is set; `how` is `next.ended.how` |
| `{kind: "total", value, tier, small}` | see below |

`total` is emitted when:
- `next` has 3 or more darts and (`prev` had fewer than 3, or `prev`'s total differs), with `small: false` — but never when `first && !still`;
- a `clear` with `how == "pulled"` whose `next.ended.darts` is 1 or 2, with `value`/`tier` from `next.ended` and `small: true`;
- `first && still`, no darts, and `next.ended` is `pulled` with 1 or 2 darts: `small: true` (so a still of the `short` scene shows its total).

A reset never emits `total`. When `first && !still` and there are no darts, the result is `[]`.

`connect`: opens an `EventSource`; on each `state` event parses it and, if its `build` differs from the first one seen, calls `location.reload()`, else calls `onState(state, first)`; on error closes the source, calls `onDown()` and tries again after 1000 ms with a new `EventSource` (do not rely on the built-in retry: a 503 ends it for good).

Renderer requirements (the look is in the spec's "The look" section — follow it):

- Page background transparent; **no `color-scheme` declaration** (it would make the frame opaque inside the OBS shell file). The stage is `100vw` wide with the picture's aspect ratio; the `<img>` and the `<svg>` (viewBox = picture size) fill it.
- On connect: fetch `/api/overlay/geometry` (retry each second on 503), then set the `<img>` to `/overlay/stream.mjpg?c=<timestamp>`. On `onDown`: remove every light and number and hide the picture, leaving a fully transparent page. With `video=off` the `<img>` is never shown.
- A lit cell's level is the number of darts in the round whose `cells` include it, capped at 3; levels 2 and 3 are visibly brighter.
- A cell key with no outline in the geometry is skipped without an error (Review Focus 5). A dart with `tip: null` lights its cells with no ring and no points pop (Review Focus 3).
- `land`: ring from the tip, bed flash then settle, points pop by the tip (`points=off` drops the pop; a miss shows "miss" instead of a number and lights nothing). `steady`: the settled light only. `move`: the old cells fade, the new ones settle, no ring. `gone`: that dart's light fades. `clear`: everything fades over the clear time. `total`: the wire-outline number, counting up from 0, sized and coloured by `tier`, smaller when `small`; `total=off` drops it. Only tier `max` is filled.
- The count-up is a CSS animation of a registered integer custom property (`@property`) shown through a counter, so it is seekable.
- In still mode, after the first state has been applied and two animation frames have passed, call `freezeAt(STILL)` and set `document.documentElement.dataset.frozen = "1"`.
- Colour and timing values are CSS custom properties in one block at the top of the stylesheet, starting from the spec's tables.

- [ ] **Step 1: Write the failing tests** in `test_overlaypage.py`.

```python
NODE = shutil.which("node")

def _node(script: str) -> str:
    r = subprocess.run([NODE, "-e", script], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    return r.stdout

def test_board_page_names_the_routes_and_parameters():
    for text in ("/api/overlay/events", "/api/overlay/geometry", "/overlay/stream.mjpg",
                 '"total"', '"points"', '"video"', '"still"', "Fira Sans"):
        assert text in BOARD_PAGE
    assert BOARD_SCRIPT in BOARD_PAGE

def test_board_page_asks_nothing_of_the_network():
    stripped = BOARD_PAGE.replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in stripped and "https://" not in stripped and "@import" not in stripped
    assert "color-scheme" not in BOARD_PAGE

def test_board_page_has_no_timer_loops():
    assert "setInterval" not in BOARD_SCRIPT and "requestAnimationFrame(function loop" not in BOARD_SCRIPT

@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_board_script_parses(tmp_path):
    f = tmp_path / "board.js"; f.write_text(BOARD_SCRIPT)
    assert subprocess.run([NODE, "--check", str(f)], capture_output=True).returncode == 0
```

  And the `diffState` tests, each `@pytest.mark.skipif(NODE is None, ...)`. Use one helper `_diff(prev, next, first=False, still=False)` that runs node with a stub (`globalThis.location = {search: ""}; globalThis.document = {}; globalThis.EventSource = function () {};`), then `COMMON_JS`, then `console.log(JSON.stringify(diffState(prev, next, {first, still})))`, and returns the parsed list. Helpers `_d(id, label, cells, score)` and `_s(darts, ended=None)` build a dart and a state (total summed, tier via `boardfx.tier_for`). Write these cases, asserting the full list of `kind`s (and the fields named):

```python
# test_diff_first_dart_lands:            prev empty state, next [T20]            -> ["land"]
# test_diff_third_dart_shows_total:      prev 2 darts, next 3 (total 85)         -> ["land", "total"]; total value 85, tier "good", small False
# test_diff_nothing_changed:             same state twice                        -> []
# test_diff_connect_mid_round_is_steady: prev None, next 3 darts, first=True     -> ["steady","steady","steady"]   (Review Focus 1: no land, no total)
# test_diff_reconnect_between_rounds:    prev None, next no darts, ended pulled 3 darts, first=True -> []
# test_diff_still_treats_first_as_new:   prev None, next 3 darts, first=True, still=True -> ["land","land","land","total"]
# test_diff_still_short_round:           prev None, next no darts, ended pulled total 76 darts 2, first=True, still=True -> ["total"]; small True, value 76
# test_diff_correction_moves:            same id, cells triple:20 -> inner_single:20, 1 dart -> ["move"]
# test_diff_correction_of_full_round:    3 darts, one corrected so total 85 -> 45 -> ["move", "total"]; value 45
# test_diff_deleted_dart:                prev 2 darts, next 1 (ended null)       -> ["gone"]; id of the missing dart
# test_diff_emptied_round_is_not_pulled: prev 1 dart, next none, ended null      -> ["gone"]   (Review Focus 4: no clear, no total)
# test_diff_pulled_full_round:           prev 3 darts, next none, ended pulled 3 -> ["clear"]; how "pulled"
# test_diff_pulled_short_round:          prev 2 darts, next none, ended pulled total 76 darts 2 -> ["clear", "total"]; small True, value 76
# test_diff_reset_shows_no_total:        prev 2 darts, next none, ended reset    -> ["clear"]; how "reset"
# test_diff_dart_without_tip_still_lands: next one dart with tip None            -> ["land"], and the action's dart.tip is None (Review Focus 3)
```

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_overlaypage.py -q` — expect failures (`COMMON_JS` missing).
- [ ] **Step 3: Write `COMMON_JS`** (`PARAMS`, `STILL`, `connect`, `diffState`, `freezeAt`) and run the tests until the `diffState` cases pass.
- [ ] **Step 4: Write the board page** (markup, stylesheet, renderer) to the requirements above, and run the tests until all pass.
- [ ] **Step 5: Look at it on the real board.** The paths of the frame, the calibration and an output folder are given in your brief. First look at the frame itself and pick the three beds the darts in it are actually in. Then:

```
uv run python scripts/preview_overlay.py --frame <frame> --calibration <calibration> \
    --segments <the three beds> --shots <out>
```

  Open the board PNGs (they are the look's only test) and check, for each: both a lit black bed and a lit cream bed read at a glance as lit and in the same colour; the sisal texture, the wires and the darts are still visible through the light; nothing opaque sits on the board; the hollow total is legible and the board shows through it; `one` at 60, 180, 600 and 2000 ms shows the ring leaving the tip, the flash, then the settled glow; level 2 and 3 (scene `max`) are clearly brighter than level 1. Change the recipe and the custom properties and re-run until it holds. Keep the last set of PNGs.
- [ ] **Step 6: Run** the full suite — expect no failures.
- [ ] **Step 7: Commit** `git add src/dartscorer/overlaypage.py test_overlaypage.py` — message `Overlay: the board page`. In your report, list the PNG paths worth looking at and say plainly what still looks weak.

---

### Task 6: The scoreboard page

**Files:**
- Modify: `src/dartscorer/overlaypage.py`, `test_overlaypage.py`

**Interfaces:**
- Consumes: `COMMON_JS` (`connect`, `STILL`, `freezeAt`), the state, `GET /api/stats?scope=session:<id>` (`.scoring.three_dart_average`, a number or `null`).
- Produces: `SCORE_SCRIPT: str` (`COMMON_JS` + the scoreboard's own script), `SCORE_PAGE: str`.

```js
// in SCORE_SCRIPT — pure, tested through node
function scoreView(state, average) { /* -> {slots: [{label, points} | null] x3, total, last, average} */ }
```

`scoreView`: `slots` is always three entries, the round's darts in order padded with `null` (a fourth dart, if the record ever holds one, is ignored); `total` is `state.round.total`; `last` is `state.last_total` or `null`; `average` is the number formatted to one decimal (`"52.3"`), or `"–"` for `null`/`undefined`.

Requirements:

- Transparent page, no `color-scheme`. One plate filling `100vw`, laid out as in the spec's sketch, everything sized in `vw` so it scales with the browser source. Look: the spec's principle 3 and type section; words are lower case (`average`, `last round`).
- A dart filling a slot animates once (a quick wipe in the dart's light colour: cold for a single, hot otherwise; a miss is quiet). The total counts from its previous value to the new one with the same `@property` technique as the board page.
- After each state whose darts or `session_id` changed, fetch the session's stats (not more than once per 300 ms; a `setTimeout` debounce is fine, it draws nothing) and update the average. With no `session_id`, or a failed fetch, show `–`.
- When the round clears, the slots empty and the total returns to 0; `last round` then shows `last_total`.
- On `onDown`: the plate disappears (fully transparent page). It returns on the next state.
- Still mode: as on the board page, the first state counts as new, then `freezeAt(STILL)` and `dataset.frozen = "1"`. In still mode, wait for the stats fetch (or its failure) before freezing.

- [ ] **Step 1: Write the failing tests** (append to `test_overlaypage.py`).

```python
def test_score_page_names_its_sources():
    for text in ("/api/overlay/events", "/api/stats?scope=session:", "average", "last round", "Fira Sans"):
        assert text in SCORE_PAGE
    assert SCORE_SCRIPT in SCORE_PAGE and SCORE_SCRIPT.startswith(COMMON_JS)

def test_score_page_asks_nothing_of_the_network():
    stripped = SCORE_PAGE.replace("http://www.w3.org/2000/svg", "")
    assert "http://" not in stripped and "https://" not in stripped and "@import" not in stripped
    assert "color-scheme" not in SCORE_PAGE and "setInterval" not in SCORE_SCRIPT

# node tests (skip without node), through a helper _view(state, average) like _diff:
# test_view_empty_round:   no darts, average None -> slots [None, None, None], total 0, last None, average "–"
# test_view_two_darts:     [T20 60, 5 5], last_total 100, average 52.25 ->
#                          slots [{"label": "T20", "points": 60}, {"label": "5", "points": 5}, None], total 65, last 100, average "52.3"
# test_view_ignores_a_fourth_dart: four darts -> three slots
# test_view_miss:          a MISS dart -> {"label": "MISS", "points": 0}
# test_score_script_parses: node --check on SCORE_SCRIPT
```

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_overlaypage.py -q` — expect the new tests to fail.
- [ ] **Step 3: Implement `scoreView`, then the page.** Run until all pass.
- [ ] **Step 4: Look at it.** Run the same `--shots` command as Task 5 Step 5 and open the `score-*.png` files: three slots and a total that read at a glance at 1200 px wide and still read when the PNG is viewed small; the plate is the only opaque thing; `empty` looks intentional, not broken; the average and last round show values. Adjust and re-run until it holds.
- [ ] **Step 5: Run** the full suite — expect no failures.
- [ ] **Step 6: Commit** `git add src/dartscorer/overlaypage.py test_overlaypage.py` — message `Overlay: the scoreboard page`. List the PNGs worth looking at and what still looks weak.

---

### Task 7: OBS files, documentation, version

**Files:**
- Create: `obs/board.html`, `obs/scoreboard.html`
- Modify: `test_overlaypage.py`, `README.md`, `CLAUDE.md`, `pyproject.toml`, `uv.lock`

**Interfaces:**
- Consumes: `GET /overlay/ping.gif`, `/overlay`, `/overlay/score`.
- Produces: nothing other tasks use.

Each shell file is a complete, tiny HTML document: transparent background, no `color-scheme`, `const PORT = 8766;` as the first line of its script, a full-window borderless `<iframe>` that starts empty, and a probe that loads `http://127.0.0.1:<PORT>/overlay/ping.gif?<timestamp>` into an `Image` about once a second; on the first successful load it sets the iframe's `src` to the page (`/overlay` or `/overlay/score`, keeping the shell's own query string so `?total=off` still works) and stops probing. The inner page handles every later reconnect itself.

- [ ] **Step 1: Write the failing tests** (append to `test_overlaypage.py`).

```python
OBS = Path(__file__).parent / "obs"

@pytest.mark.parametrize("name,path", [("board.html", "/overlay"), ("scoreboard.html", "/overlay/score")])
def test_obs_shell_files(name, path):
    text = (OBS / name).read_text()
    assert "const PORT = 8766;" in text and "/overlay/ping.gif" in text and "<iframe" in text
    assert f'"{path}"' in text and "location.search" in text
    assert "https://" not in text and "color-scheme" not in text
    assert text.count("http://") == text.count("http://127.0.0.1:")
```

- [ ] **Step 2: Run** the overlay page tests — expect the two new cases to fail.
- [ ] **Step 3: Write the two files.** Run until they pass.
- [ ] **Step 4: Check a shell file in a browser:** start `uv run python scripts/preview_overlay.py --port 8766 --scene three` in the background, take a headless screenshot of `file://<repo>/obs/board.html` with the flags from Task 4 and `--timeout=5000`, and confirm the board picture with lights is in it. Stop the preview. If port 8766 is in use, do not kill anything: report it and skip this step.
- [ ] **Step 5: Documentation.**
  - `README.md`: a "Streaming with OBS" section: what the two pages are; add each as a Browser source with "Local file" pointing at `obs/board.html` / `obs/scoreboard.html`; set the board source to the size the scorer prints (twice the picture size) and the scoreboard to about 1200x360; tick "Use custom frame rate" and set 60; the URL parameters (`total=off`, `points=off`, `video=off`); the scorer window is the operator's view and is no longer captured; `scripts/preview_overlay.py --loop` for arranging the scene without throwing.
  - `CLAUDE.md`: add `live.py`, `overlaypage.py`, `scripts/preview_overlay.py`, `obs/` and the three new test files to the layout; add the preview command and the new test files to "Key commands"; add a "The stream overlay (0.6.0)" section, in the style of "The dart record", stating: the hub never raises and encodes only for viewers; the state is a full snapshot and the pages diff it; lights follow the record through the same read the OpenCV effects use; the published picture is the clean frame; every page animation is a seekable CSS animation because `still=<ms>` screenshots are how the look is reviewed; no external requests; `--no-web` also turns the overlay off.
- [ ] **Step 6: Version.** `pyproject.toml` `0.5.0` → `0.6.0`, then `uv lock` (only the project's own version line in `uv.lock` should change; if more changes, revert `uv.lock` and edit that one line by hand).
- [ ] **Step 7: Run** the full suite with the three new test files added to the command — expect no failures.
- [ ] **Step 8: Commit** `git add obs README.md CLAUDE.md pyproject.toml uv.lock test_overlaypage.py` — message `Bump to 0.6.0; OBS shell files; document the stream overlay`.

---

### Task 8: The board alone (added 2026-12-01)

Spec section "10. The board alone". Mask the picture to the board's rim so the wall in the corners is transparent.

**Files:**
- Modify: `src/dartscorer/config.py`, `src/dartscorer/live.py`, `src/dartscorer/overlaypage.py`, `test_live.py`, `test_overlaypage.py`, `README.md`, `CLAUDE.md`

**Interfaces:**
- Consumes: `build_geometry(mapping, width, height)`, `boardfx._arc`-style circle sampling (or its own), `BoardMapping.to_image_many`, the board page's set-up step and its `PARAMS`.
- Produces:

```python
# config.py, in the "Stream overlay" block
OVERLAY_BOARD_EDGE_MM = 225.5      # the board's rim: a standard board is 451 mm across
OVERLAY_EDGE_FEATHER_MM = 2.0      # width of the soft edge of the picture's mask

# live.py: build_geometry's result gains two keys
#   "edge":    one closed SVG path ("M x y L x y ... Z", 2 decimals) of the rim in picture pixels, or None
#   "feather": the feather width in picture pixels (OVERLAY_EDGE_FEATHER_MM * px_per_mm, 2 decimals), or None
```

Decisions:

- `edge` is a circle of `config.OVERLAY_BOARD_EDGE_MM` about the board centre, sampled at `config.OVERLAY_ARC_STEP_DEG`, plus `config.CANONICAL_CENTER`, through `to_image_many`. Points may lie outside the picture; do not clip them. `None` when there is no mapping or any point is not finite. A failure building the edge must not lose the cells.
- The board page reads `mask` from the URL (`mask=off` disables). When the geometry has an `edge` and the mask is not off, the `<img>` is masked to that outline with a soft edge `feather` picture-pixels wide, scaling with the page (the picture is shown at twice its size in OBS). Everything outside is fully transparent. The mask is applied in the set-up step, so a reconnect with new geometry replaces it. The lights, points and totals are not masked. No external request: an inline SVG mask or a `data:` URL built in the script are both fine; the only `http://` allowed remains the SVG namespace.
- Where the rim runs past the picture (the board is cut off by the frame at the top and right in the owner's crop), the soft edge must not fade the picture along the frame's own edge.
- With `edge` null (no calibration) the picture shows whole, with no script error.

- [ ] **Step 1: Write the failing tests.**

```python
# test_live.py
def test_geometry_has_the_board_edge():
    g = build_geometry(np.eye(3), 340, 340)
    assert g["edge"].startswith("M") and g["edge"].endswith("Z") and g["edge"].count("M") == 1
    nums = [float(v) for v in re.findall(r"-?\d+\.?\d*", g["edge"])]
    pts = np.array(nums).reshape(-1, 2)
    assert len(pts) >= 120
    r = np.hypot(pts[:, 0] - 170.0, pts[:, 1] - 170.0)
    assert np.allclose(r, config.OVERLAY_BOARD_EDGE_MM, atol=0.02)
    assert pts.min() < 0 and pts.max() > 340          # runs past the picture, unclipped
    assert g["feather"] == pytest.approx(config.OVERLAY_EDGE_FEATHER_MM)

def test_geometry_edge_scales_with_the_picture():
    g = build_geometry(np.diag([0.5, 0.5, 1.0]), 680, 680)   # 2 px per mm
    assert g["feather"] == pytest.approx(2 * config.OVERLAY_EDGE_FEATHER_MM)

# and update test_geometry_without_mapping: the expected dict gains "edge": None, "feather": None

# test_overlaypage.py
def test_board_page_can_drop_the_mask():
    assert '"mask"' in BOARD_PAGE and "edge" in BOARD_SCRIPT and "feather" in BOARD_SCRIPT
```

- [ ] **Step 2: Run** `QT_QPA_PLATFORM=offscreen uv run python -m pytest test_live.py test_overlaypage.py -q` (node on PATH) and see the new tests fail.
- [ ] **Step 3: Add the two constants, then `edge` and `feather` to `build_geometry`.** Run `test_live.py` until it passes.
- [ ] **Step 4: Mask the picture in the board page.** Run `test_overlaypage.py` until it passes.
- [ ] **Step 5: Check it for real, on the owner's frame.** Hold a scene with the preview on a free port and photograph the live page over a transparent background:

```
uv run python scripts/preview_overlay.py --frame <jpg> --calibration <npz> --port 8813 --scene three &
/usr/bin/chromium --headless=new --disable-gpu --hide-scrollbars --window-size=1264,1114 \
    --default-background-color=00000000 --timeout=3000 --screenshot=<png> "http://127.0.0.1:8813/overlay?still=900"
```

  Then with Pillow (`uv run python -c ...`): the alpha at the bottom-left corner pixel is 0 (wall in that frame), the alpha at the board centre is 255, and the alpha along the top edge above the board centre is 255 (the board is cut off by the frame there; the picture must not fade). Open the PNG and look: the rim follows the board's real edge all the way round (no sliver of wall inside it, no bite out of the board), the soft edge is clean, the lights and the total are untouched. Take a second shot with `&mask=off` and confirm the corner alpha is 255. If the rim sits visibly off the board's real edge, report by how much and in which direction rather than changing `OVERLAY_BOARD_EDGE_MM` on your own. Stop the preview by its PID.
- [ ] **Step 6: Documentation.** README "Streaming with OBS": one sentence that the picture is cut to the board's rim so the wall is transparent, that `mask=off` turns it off, and that the rim and its soft edge are `OVERLAY_BOARD_EDGE_MM` and `OVERLAY_EDGE_FEATHER_MM` in `config.py`; add `mask=off` to the parameter list. CLAUDE.md overlay section: one bullet saying the same.
- [ ] **Step 7: Run** the full suite, then commit with an explicit pathspec over the seven files: `Overlay: cut the picture to the board's rim`.

