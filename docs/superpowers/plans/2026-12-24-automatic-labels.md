# Automatic Labels Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `uv run autolabel` labels most play pictures without a person, lists the rounds that need one, and the tip dataset uses the result for training only.

**Architecture:** Three new modules: `autolabels.py` (files and rules, pure: no OpenCV, no network), `autocheck.py` (crops, questions, the Claude client, money) and `autolabelcli.py` (the command). The Label page, the dataset builder and publishing each read the label file through `autolabels.py`.

**Tech Stack:** Python 3.13, ultralytics, OpenCV, `anthropic` (new dependency), stdlib HTTP server, inline JavaScript, pytest.

**Spec:** `docs/superpowers/specs/2026-12-24-automatic-labels-design.md`

## Global Constraints

- The dart record is only ever read, through `record.read_label_rounds`. `dart_labels.jsonl` and `play_labels.jsonl` are never written by new code.
- An automatic label never carries `source: "click"`; it is never used for a picture a person has said anything about; it never reaches `val` or `test`.
- No paid call without a yes (or `--yes`), and never past the limit, questions in flight included.
- `anthropic` is imported only inside `autocheck.ClaudeClient`. `scorer.py`, `webapp.py` and everything they import must not import `autocheck`.
- What is sent holds pictures and the question only: no path, file name, session or score.
- Models `claude-haiku-5-5` (first look, count) and `claude-sonnet-5-6` (second look), effort `medium`, `max_tokens` 6000 and 8000.
- Values: propose at confidence 0.2; same proposal 7 px; same spot 3.5 px; agreement 3 px; a "no" settles only below confidence 0.6; covered at a mean difference of 22 over a 15x15 patch; dropped within 20 px of a covered tip; record match `config.SCORER_MATCH_RADIUS_PX` (12); list 30; default limit $5.
- Tests use `tmp_path` and a fake client. Never the real `data/`, never the network, never the scorer, never `store` or `weights` for real.
- Run Python only like this, from the worktree root: `PYTHONPATH=$PWD/src TZ=UTC QT_QPA_PLATFORM=offscreen PYTHONDONTWRITEBYTECODE=1 <main checkout>/.venv/bin/python -m pytest <files> -q -p no:cacheprovider`. Never `uv run`, never `uv sync`. That environment has no `anthropic`: nothing may need it at import time.
- Commit with an explicit pathspec, never anything under `.superpowers/`. The repo is public: no host names, account names or personal paths in code or docs. Every commit message ends with exactly this trailer and no other `Co-Authored-By` line: `Co-Authored-By: Claude & Lothrop (cycle.five@proton.me)`

## Review Focus

- The run is stopped (Ctrl+C, no network, credit used up) half way: every answer received is on disk, no label rests on a missing answer, and the next run asks only what is left.
- A dart is knocked or pulled between two pictures of a round: the old tip must not be carried into a picture where the dart is gone.
- The owner labels, skips or clears a picture after it was labelled automatically: the automatic label stops counting everywhere at once.
- A dart is deleted, restored or added in History after the run, or a picture is recorded again: lines for another `frame` are ignored, and the list follows the record.
- Thousands of automatic lines: opening the Label page must stay about as fast as today, and a missing, empty or damaged file reads as "none".

---

### Task 1: The label file and who has spoken

**Files:**
- Create: `src/dartscorer/autolabels.py`, `test_autolabels.py`
- Modify: `src/dartscorer/config.py` (constants below; both file names added to `STORE_INCLUDE` as `data/auto_labels.jsonl` and `data/auto_answers.jsonl`), `test_store.py` (only if it lists the included files)

**Interfaces:**
- Consumes: `playlabels.append_labels(path, entries)`, `dartlabels.read`, `for_round`, `labels_for_round`, `usable_pictures`, `pictures`, `resolve`.
- Produces, in `config.py`: `AUTO_LABELS_NAME = "auto_labels.jsonl"`, `AUTO_ANSWERS_NAME = "auto_answers.jsonl"`, `AUTO_PROPOSE_CONF = 0.2`, `AUTO_SAME_PROPOSAL_PX = 7.0`, `AUTO_SAME_SPOT_PX = 3.5`, `AUTO_AGREE_PX = 3.0`, `AUTO_SURE_CONF = 0.6`, `AUTO_COVERED_DIFF = 22.0`, `AUTO_COVERED_HALF_PX = 7`, `AUTO_COVERED_DROP_PX = 20.0`, `AUTO_LIST_MAX = 30`, `AUTO_LIMIT_USD = 5.0`.
- Produces, in `autolabels.py`:
  - `CHECK_VERSION = 1`; `STATES = ("labelled", "no_darts", "open")`
  - `labels_path_for(db_path) -> Path`, `answers_path_for(db_path) -> Path`
  - `read(path) -> dict[int, dict]`: newest valid line per `picture`; `{}` for a missing file. Line format as in the spec, "Files".
  - `make_line(round_, picture_id, size, state, tips, reasons, weights, now) -> dict` (`size` is `(width, height)`; `source` is `"auto"`)
  - `append(path, lines, existing: dict[int, dict]) -> int`: writes in one go only the lines that differ from `existing` in anything but `timestamp`; returns how many.
  - `current(round_, auto) -> dict[int, dict]`: this round's lines whose `frame` is still that dart's `frame_path`.
  - `spoken_for(round_, new, old) -> set[int]`: picture ids a person has said anything about (`new` is `dartlabels.read` output, `old` is `playlabels.read_labels` output): any line keyed to the picture in either file with the current frame, `excluded` and `cleared` included, or the picture is in `usable_pictures`.
  - `usable(round_, auto, spoken) -> list[dict]`: `current` lines with state `labelled` and a picture not in `spoken`.
  - `class AutoStore(path)` with `lines() -> dict[int, dict]`, re-read only when `dartlabels.file_stamp` changes, thread-safe.

- [ ] **Step 1: Write the failing tests** in `test_autolabels.py`:

```python
def test_newest_valid_line_wins_and_damage_is_skipped(tmp_path):      # two lines for picture 5, one torn, one with a tip outside the picture
    assert al.read(p)[5]["state"] == "open" and list(al.read(p)) == [5]
def test_missing_file_reads_as_none(tmp_path): assert al.read(tmp_path / "no") == {}
def test_append_writes_only_what_changed(tmp_path):
    assert al.append(p, [line], {}) == 1
    assert al.append(p, [{**line, "timestamp": 99}], al.read(p)) == 0
def test_a_line_for_an_older_frame_is_ignored(tmp_path): assert al.current(round_, auto) == {}
@pytest.mark.parametrize("how", ["labelled", "excluded", "cleared", "old file", "inherited and usable"])
def test_a_person_spoke(tmp_path, how): assert pid in al.spoken_for(round_, new, old)
def test_an_inherited_tip_on_a_picture_nobody_looked_at_is_not_spoken_for(tmp_path): assert third not in al.spoken_for(round_, new, old)
def test_usable_leaves_out_open_and_spoken(tmp_path): assert [l["picture"] for l in al.usable(round_, auto, {2})] == [1]
def test_both_files_are_in_the_snapshot(): assert {"data/auto_labels.jsonl", "data/auto_answers.jsonl"} <= set(config.STORE_INCLUDE)
```

- [ ] **Step 2: Run them, expect FAIL** (`No module named 'dartscorer.autolabels'`).
- [ ] **Step 3: Implement.** Validation follows `dartlabels._common_ok`: finite numbers, tips inside the picture, known state, integer ids.
- [ ] **Step 4: Run `test_autolabels.py test_store.py test_storecli.py`, expect PASS.**
- [ ] **Step 5: Commit** `Automatic labels: the file, and who has spoken`.

### Task 2: The rules

**Files:**
- Modify: `src/dartscorer/autolabels.py`, `test_autolabels.py`

**Interfaces:**
- Consumes: Task 1.
- Produces (all pure):
  - `merge_proposals(per_model: list[list[tuple]]) -> list[tuple]`: `(x, y, conf)`; within 7 px is one: the first model's point, the highest confidence.
  - `@dataclass Spot: picture: int; x: float; y: float; conf: float; at: dict[int, tuple[float, float]]` (`picture` is the earliest one it was proposed on, `at` its point on each).
  - `cluster(order: list[int], proposals: dict[int, list[tuple]], known: dict[int, list[tuple]]) -> list[Spot]`: 3.5 px; a proposal within 3.5 px of a `known` tip of the same picture makes no spot.
  - `known_tips(round_, new, old) -> dict[int, list[tuple]]`: per picture, `(x, y, seen)` of every dart a person's label resolves to there.
  - `read_answer(answer: dict | None, origin: tuple[int, int], spot: Spot) -> str`: `"yes"`, `"off"` (a tip, over 3 px away), `"hidden"` (a tip, not visible), `"no"`, `"none"` (no answer). The answer's `x`, `y` are pixels of the 8 times enlargement: `origin + (v + 0.5) / 8 - 0.5`.
  - `needs_second_look(spot, first: str) -> bool`; `judge(spot, first: str, second: str) -> str`: `"settled"`, `"not_tip"`, `"hidden"`, `"unsure"`, `"unanswered"`.
  - `picture_tips(order, spots, verdicts, known, covered) -> dict[int, dict]`: per picture `{"tips": [{"x","y","covered","by"}], "open": [reason codes]}`. `covered(spot_or_point, from_picture, to_picture) -> bool` is passed in. `verdicts` is `list[tuple[str, str]]`, `(judge result, "haiku" | "sonnet")`, one per spot.
  - `verdict(tips, open_reasons, count: dict | None) -> tuple[str, list[str]]`: `(state, reasons)`.
  - Reason codes: `"hidden"`, `"unmarked"`, `"unsure"`, `"unanswered"`.

- [ ] **Step 1: Write the failing tests:**

```python
def test_judge():
    lo, hi = spot(conf=.5), spot(conf=.7)
    assert al.judge(hi, "yes", "none") == "settled"
    assert al.judge(lo, "no", "none") == "not_tip"
    assert al.judge(hi, "no", "no") == "unsure"          # a "no" does not beat a confident model
    assert al.judge(lo, "off", "no") == "not_tip"
    assert al.judge(hi, "hidden", "off") == "hidden" and al.judge(hi, "off", "hidden") == "hidden"
    assert al.judge(hi, "off", "yes") == "settled"
    assert al.judge(hi, "off", "none") == "unanswered" and al.judge(hi, "none", "none") == "unanswered"
def test_second_look_only_where_the_first_did_not_settle():
    assert [al.needs_second_look(spot(conf=.7), a) for a in ("yes", "no", "off", "hidden", "none")] == [False, True, True, True, False]
    assert not al.needs_second_look(spot(conf=.5), "no")
def test_one_spot_over_three_pictures_is_asked_once(): assert len(spots) == 1 and spots[0].picture == 1 and set(spots[0].at) == {1, 2, 3}
def test_two_darts_close_together_stay_two(): assert len(al.cluster([1], {1: [(50, 50, .9), (55, 50, .9)]}, {})) == 2
def test_a_clicked_tip_is_free_and_kept_when_no_model_sees_it():       # tips[2] holds it with by == "click"
def test_a_settled_tip_is_carried_under_a_later_flight():
    assert out[2]["tips"] == [{"x": 50, "y": 50, "covered": True, "by": "haiku"}]
def test_a_carried_tip_uses_the_later_pictures_own_point_when_not_covered():
def test_a_tip_is_never_carried_backwards(): assert out[1]["tips"] == []
def test_an_unsettled_spot_14_px_from_a_covered_tip_is_dropped(): assert out[2]["open"] == []
def test_the_same_spot_near_an_uncovered_tip_stays_open(): assert out[2]["open"] == ["unsure"]
def test_verdict():
    ok = {"every_dart_marked": True, "every_ring_has_a_dart": True}
    assert al.verdict([t], [], ok) == ("labelled", [])
    assert al.verdict([], [], ok) == ("no_darts", [])
    assert al.verdict([t], [], {**ok, "every_dart_marked": False}) == ("open", ["unmarked"])
    assert al.verdict([t], [], {**ok, "every_ring_has_a_dart": False}) == ("open", ["unsure"])
    assert al.verdict([t], [], None) == ("open", ["unanswered"])
    assert al.verdict([t], ["hidden"], None) == ("open", ["hidden"])
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.** `needs_second_look` is false for `"none"`: a spot Haiku did not answer waits for the next run.
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** `Automatic labels: the rules`.

### Task 3: Asking Claude

**Files:**
- Create: `src/dartscorer/autocheck.py`, `test_autocheck.py`
- Modify: `src/dartscorer/config.py`

**Interfaces:**
- Consumes: `playlabels.append_labels`, the constants.
- Produces, in `config.py`: `AUTO_FIRST_MODEL`, `AUTO_SECOND_MODEL`; `AUTO_PRICES = {"claude-haiku-5-5": (0.10, 0.50), "claude-sonnet-5-6": (2.00, 10.00)}` with the comment `# $ per million tokens in / out, checked 2026-12-24`; `AUTO_TYPICAL_USD = {"first": 0.0005, "second": 0.0073, "count": 0.0005}`; `AUTO_SECOND_SHARE = 0.35`; `AUTO_PARALLEL = 12`.
- Produces, in `autocheck.py`:
  - `TIP_VERSION = 1`, `COUNT_VERSION = 1`, `TIP_SCHEMA`, `TIP_PROMPT`, `COUNT_SCHEMA`, `COUNT_PROMPT` (exact text below).
  - `tip_images(picture, x, y, seed) -> tuple[bytes, bytes, tuple[int, int]]`: (surroundings, enlargement, origin). Surroundings: 95 px each way, 3 times, ring of radius 26 at (285, 285). Enlargement: 35 px each way, 8 times, centre moved by up to 8 px each way with `random.Random(seed)`. Both JPEG quality 92; black outside the picture.
  - `count_image(picture, tips) -> bytes`: twice the size, a numbered cyan ring of radius 11 on every tip.
  - `is_covered(earlier, later, x, y) -> bool`: `AUTO_COVERED_DIFF` over the patch; pictures of different sizes count as covered.
  - `class Reply(NamedTuple): text: str | None; stop: str; tokens_in: int; tokens_out: int`
  - `class AskError(Exception)`: `fatal: bool`, and a message for the owner.
  - `class ClaudeClient`: `ask(model, max_tokens, schema, content) -> Reply`.
  - `class Answers(path)`: `tip(frame, x, y, model) -> dict | None` (nearest within 1.5 px, same frame, model and version), `count(frame, tips, model) -> dict | None` (same number of tips, each within 1.5 px), `add(entry)` (appended to the file at once, under a lock). Only lines with an `answer` are found.
  - `class Asker(client, answers, limit)`: `tips(jobs, model) -> None` and `counts(jobs) -> None` run `AUTO_PARALLEL` at a time and store through `answers`; `spent: float`, `stopped: str | None` (why it stopped early).
  - `estimate(n_spots, n_pictures) -> float`

- [ ] **Step 1: Write the failing tests** (a `FakeClient` records its calls and returns scripted `Reply`s or raises):

```python
def test_the_ring_marks_the_spot_and_the_enlargement_is_shifted():   # a white pixel at (x, y): found at origin-mapped place within 0.5 px, and origins differ between seeds
def test_a_spot_at_the_picture_corner_gives_full_size_images():      # 570x570 and 560x560
def test_an_answer_is_on_disk_before_the_next_question(tmp_path):
def test_an_answered_question_is_not_asked_again(tmp_path): assert len(client.calls) == 1
def test_a_changed_question_version_asks_again(tmp_path, monkeypatch):
@pytest.mark.parametrize("stop", ["max_tokens", "refusal", "schema_enforcement_failed"])
def test_an_unclean_answer_is_paid_but_not_an_answer(tmp_path, stop):
    assert asker.spent > 0 and answers.tip(F, 5, 5, M) is None
def test_broken_json_is_not_an_answer(tmp_path):
def test_the_limit_counts_questions_in_flight(tmp_path):             # every reply costs the worst case; spent never passes the limit
    assert asker.spent <= 0.02 and "limit" in asker.stopped
def test_a_fatal_error_stops_and_keeps_what_was_answered(tmp_path):
def test_five_failures_in_a_row_stop_the_run(tmp_path):
def test_estimate(): assert autocheck.estimate(1000, 400) == pytest.approx(1000*.0005 + 350*.0073 + 400*.0005)
def test_nothing_private_is_sent(tmp_path): assert "frames/" not in sent_text and "session" not in sent_text
def test_client_maps_errors(monkeypatch):                            # a stub `anthropic` module in sys.modules
    # AuthenticationError, or no credentials at construction -> fatal, message contains "ant auth login"
    # BadRequestError "credit balance is too low" -> fatal; APIConnectionError -> not fatal
def test_scorer_and_server_do_not_import_it():                       # a fresh interpreter: import dartscorer.scorer, dartscorer.webapp
    assert "dartscorer.autocheck" not in modules and "anthropic" not in modules
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.** The limit: a question starts only if `spent` plus the worst case of it and of all questions in flight stays within the limit. Worst case is `max_tokens` out plus 4000 tokens in, at that model's price. `ClaudeClient` makes `anthropic.Anthropic(max_retries=6)` with no key argument and calls `messages.create(model=..., max_tokens=..., output_config={"effort": "medium", "format": {"type": "json_schema", "schema": schema}}, messages=[{"role": "user", "content": content}])`; the text is that of the first block of type `text`, and only when `stop_reason == "end_turn"`. Send no `temperature`, `top_p` or `thinking`.

`TIP_PROMPT` (measured, do not reword), preceded in the message by `Image 1:`, image, `Image 2:`, image:

```text
Both images show the same spot on a steel-tip dartboard, seen by a fixed camera.
Image 1 is the surroundings (570x570). A cyan ring marks a spot where a detector believes a dart's tip enters the board.
Image 2 (560x560) is the area around that spot enlarged; the spot is somewhere near its middle, not exactly at it.

How a dart looks from this camera: the steel tip enters the board at the UPPER LEFT end of the dart. From there the dart runs down and to the right: a short steel point, the metal barrel (thick, often ringed), a thin shaft, and at the lower right end the flight (wide, flat, brightly coloured or patterned wings). In image 1 a whole dart is about 340 pixels long.

The detector makes one typical mistake: it marks the edge or corner of a FLIGHT, or a point along the shaft or barrel, as if it were a tip. Such a spot has the rest of its dart up and to the left of it, and no barrel starts there.

Decide:
- is_dart_tip: true only if a dart really begins at the ring, with its own barrel running down and to the right from there. A dart may begin under or beside another dart's flight, so look for a separate barrel leaving the spot. False if the ring is on a flight, shaft or barrel of a dart whose tip is elsewhere, on a hand, or on bare board.
- tip_visible: false if the exact entry point is covered by another dart.
- x, y: the pixel in IMAGE 2 where the steel point enters the board (a little up and left of the thick barrel's end). If it is not a dart tip, give 0, 0.
```

`TIP_SCHEMA`: an object, no additional properties, all required, in this order: `what_is_there` (string, description "One short sentence: what is inside the cyan ring in image 1, and which dart it belongs to"), `is_dart_tip`, `tip_visible` (booleans), `x`, `y` (integers).

`COUNT_PROMPT`:

```text
A steel-tip dartboard seen by a fixed camera, holding zero to four darts. Numbered cyan rings mark the dart tips found so far (there may be none).
Each dart enters the board at its UPPER LEFT end (the tip) and runs down and to the right: metal barrel, thin shaft, then a flight (wide coloured or patterned wings) at the lower right end. A whole dart is about 230 pixels long here. Darts may overlap: one dart's tip can be hidden under another's flight, and then its ring lies on that flight.
Find every dart by looking for its flight and barrel, then follow it up and left to its tip and see whether a ring is there. Every dart has one flight; count the flights.
every_dart_marked is true only if each dart in the board has its own ring at its tip. If a dart has none, give the pixel of its tip (or best guess) in unmarked_x and unmarked_y; otherwise 0, 0.
every_ring_has_a_dart is true only if a dart of its own leads down and to the right from every ring. A ring on another dart's flight is right when a separate barrel or shaft comes out from under that flight in line with the ring. It is false for a ring on bare board, or for a second ring on one dart.
If a hand is in the picture or you are not sure, answer false to both.
```

`COUNT_SCHEMA`: as above, in this order: `darts` (string, description "List every dart you can see, one short phrase each: flight colour, where, and its ring number or UNMARKED"), `every_dart_marked`, `every_ring_has_a_dart` (booleans), `unmarked_x`, `unmarked_y` (integers).

- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** `Automatic labels: asking Claude, within a limit`.

### Task 4: The command

**Files:**
- Create: `src/dartscorer/autolabelcli.py`, `test_autolabelcli.py`
- Modify: `pyproject.toml` (`autolabel = "dartscorer.autolabelcli:main"`, `anthropic>=2.25.0` in `dependencies`, version 0.18.0), `README.md` (the command, three lines), `src/dartscorer/config.py` (`AUTO_SAMPLE_NAME = "auto_sample.jpg"`, `AUTO_SAMPLE_COUNT = 20`)

**Interfaces:**
- Consumes: Tasks 1 to 3; `yolo_detector.tips_from_result`; `weights.file_sha256`.
- Produces:
  - `main(argv=None, *, client=None, propose=None, out=print, ask=input, scorer_running=None) -> int`: 0 done, 1 stopped early or an error, 2 bad usage.
  - Options: `--db PATH` (default the record), `--weights PATH` (repeatable, default `config.TIP_WEIGHTS_PATH`), `--limit USD`, `--yes`, `--dry-run`, `--test N`, `--session ID`.
  - `propose(paths: list[Path], weights: list[Path]) -> list[list[list[tuple]]]` (picture, model, proposals); the default loads ultralytics lazily.
  - `scorer_running(port) -> bool`: `GET /api/overlay/geometry` on loopback, 1 second. False when nothing answers, or on a 503 whose error is `overlay not running`; else True.
  - `run_rounds(rounds, person, db_dir, asker, propose, weights) -> list[dict]`: the new lines, for Task 5 too. `person` is `(new, old)`.

- [ ] **Step 1: Write the failing tests** (small drawn pictures, a real `Record` in `tmp_path`, a fake client and `propose`):

```python
def test_a_round_of_three_is_labelled_and_written(run):               # 3 lines "labelled" with 1, 2, 3 tips; exit 0; the last line names the Label page filter
def test_nothing_is_asked_without_a_yes(run):  assert run(ask=lambda _: "n") == 0 and not client.calls
def test_dry_run_estimates_and_writes_nothing(run):
def test_a_second_run_asks_nothing_and_writes_nothing(run):
def test_open_pictures_are_tried_again_free_of_charge(run):           # after the owner clicks the hidden dart on picture 1, picture 2 becomes "labelled" without a new tip question
def test_pictures_a_person_spoke_for_are_left_alone(run):
def test_a_covered_tip_is_carried_and_marked(run):
def test_a_dart_pulled_between_pictures_leaves_the_picture_open(run):  # the count says a ring has no dart
def test_stopping_at_the_limit_keeps_answers_and_says_so(run):        # exit 1, answers file has lines, no "labelled" line rests on a missing count
def test_ctrl_c_keeps_what_was_answered(run):
def test_refuses_while_the_scorer_runs(run):   assert run(scorer_running=lambda port: True) == 1 and "close the scorer" in text
def test_no_sign_in_gives_one_plain_line(run): assert "ant auth login" in text and "Traceback" not in text
def test_a_missing_or_unreadable_picture_is_skipped_and_counted(run):
def test_the_sample_sheet_names_session_and_round(run):               # the file exists and is a picture; at most 20 examples, from this run
def test_the_record_and_the_owners_files_are_untouched(run):          # bytes equal before and after, no -wal or -shm
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.** Only rounds with a picture that is neither spoken for nor labelled or `no_darts` are done, newest first; in such a round all unspoken pictures are proposed on, so that carrying forward sees them. Order over all rounds: propose, first looks, second looks, counts (only for pictures with nothing open), then the lines. A record that cannot be read prints the builder's line ("stop the scorer, or try again") and exits 1. The output is that of the spec's "What the owner sees".
- [ ] **Step 4: Run, expect PASS.** Then `uv lock` (the one allowed `uv` command, by the controller) so that `uv.lock` holds `anthropic`.
- [ ] **Step 5: Commit** `Automatic labels: uv run autolabel`.

### Task 5: Measuring itself

**Files:**
- Modify: `src/dartscorer/autolabelcli.py`, `test_autolabelcli.py`

**Interfaces:**
- Consumes: `run_rounds`, called with `person = (dartlabels.read(<missing path>), {})`, as if nobody had labelled.
- Produces: `score(lines, truth) -> dict` with `pictures`, `labelled`, `exact`, `covered`, `covered_exact`, `errors_px`, `wrong` (list of `(session_id, round number, picture)`). `truth` maps a picture id to its clicked tips. Exact: the same number of tips and a one-to-one match within 6 px.

- [ ] **Step 1: Write the failing tests:**

```python
def test_score_counts_exact_missed_extra_and_far():   # four pictures, one of each: exact == 1, len(wrong) == 3
def test_test_mode_writes_no_labels_but_keeps_the_answers(run):
def test_test_mode_uses_only_rounds_whose_every_picture_is_labelled(run):
def test_test_mode_takes_rounds_with_a_covered_tip_first(run):
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.** Rounds until N pictures are reached: first those where a clicked tip is covered later (`is_covered`), up to half of N, then others by a fixed seed. Pictures with a guessed tip are left out. Print one line per number and one line per wrong picture with `/?label=<round id>`. Say that the model may have trained on these pictures.
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** `Automatic labels: --test measures the whole thing`.

### Gate A: the paid test (controller, not a subagent)

- [ ] `--test 200 --limit 5` on copies of the record, the label files and the frames, in this worktree's own (ignored) `data/`, so that a restart loses nothing. Look at every wrong picture.
- [ ] At least 98% of the labelled pictures exact: go on. If covered tips are what fails, add a constant that leaves such pictures `open`, with a test, and go on. If anything else fails, stop and tell the owner.
- [ ] The whole suite passes; an Opus review of the branch. Ask the owner to review and merge what the big run needs (Tasks 1 to 5 as the first pull request, 0.18.0) and to run `uv run autolabel --limit 25`. Tasks 6 to 9 go on meanwhile on a second branch.
- [ ] Look at 100 random results of the big run before anything trains on them.

### Task 6: The list on the Label page

**Files:**
- Modify: `src/dartscorer/autolabels.py`, `src/dartscorer/dartlabels.py` (`FILTERS` gains `"needs_you"`), `src/dartscorer/webapp.py`, `src/dartscorer/labelpage.py`
- Test: `test_autolabels.py`, `test_webapp.py`, `test_labelpage.py`

**Interfaces:**
- Produces: `record_disagrees(round_, line) -> bool`; `needs_you(rounds, label_store, auto: dict) -> dict` in the shape of `dartlabels.queue`, each round with `reason` (`record`, `hidden`, `unmarked`, `unsure`), plus `more: int`. `GET /api/label/rounds` answers `counts.needs_you` for every filter (what the list would hold for that session, at most 30). `/label?filter=<name>` opens with that filter.
- `record_disagrees`, for the round's last `labelled` picture: a dart that the containment rule puts in it (`dartlabels._contains`) has a tip in the record and no automatic tip within 12 px; or fewer tips than such darts; or, when it is also the round's last picture, more tips than live darts.

- [ ] **Step 1: Write the failing tests:**

```python
def test_a_false_dart_in_the_record_is_found_and_deleting_it_takes_the_round_off():
def test_a_dart_the_scorer_missed_is_found():
def test_a_dart_added_by_hand_without_a_point_is_no_disagreement():
def test_three_fast_darts_on_the_first_picture_are_no_disagreement():      # 3 tips on picture 1, later pictures follow
def test_order_is_reason_then_newest(): assert [r["reason"] for r in got["rounds"]] == ["record", "hidden", "hidden", "unmarked", "unsure"]
def test_an_unanswered_picture_is_not_listed():
def test_a_round_leaves_when_labelled_or_its_open_pictures_are_skipped():
def test_the_list_stops_at_30_and_says_how_many_more():
def test_queue_route_needs_you(server):                                     # reasons in rows, counts.needs_you also with filter=all
def test_queue_route_without_the_file(server): assert data["counts"]["needs_you"] == 0
def test_page_reads_the_filter_from_the_address(): ...                      # node, as the page's other script tests; an unknown name falls back to "all"
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.** Only rounds with an automatic line are looked at. Words in the queue row: `record` "the record and the picture differ", `hidden` "a hidden tip", `unmarked` "a dart without a mark", `unsure` "not sure about a spot". The chip reads "Needs you 9", or "Needs you" at 0. After the last row: "and 41 more". With this filter, "Open in History" stays as it is: that is where a record mistake is fixed.
- [ ] **Step 4: Run, expect PASS,** and time `filter=all` on 2,000 rounds with 5,000 automatic lines: at most 1.3 times the time without the file.
- [ ] **Step 5: Commit** `Label page: the rounds that need you`.

### Task 7: The dataset

**Files:**
- Modify: `scripts/build_tip_dataset.py`, `test_build_tip_dataset.py`

**Interfaces:**
- Consumes: `autolabels.read`, `spoken_for`, `usable`, `labels_path_for`; `_check_picture`; `tipdata.play_stem`, `stem_day`.
- Produces: `collect_auto_frames(auto_path, dart_labels_path, labels_path, db_path, covered=True) -> tuple[dict, Counter]`: frames as `collect_play_frames` makes them, `origin` `"auto"`. Options `--auto-labels PATH` (default beside `--db`), `--no-auto`, `--no-covered`. `tips.json` `sources.frames.auto` and `sources.covered_tips`; the file in `sources.labels` only when used.

- [ ] **Step 1: Write the failing tests:**

```python
def test_automatic_pictures_go_to_train_only(...):
def test_the_split_of_the_owners_pictures_does_not_move(...):          # val and test identical with and without the file
def test_no_automatic_picture_from_a_val_or_test_round(...):
def test_holdout_day_keeps_automatic_pictures_out(...):
def test_a_picture_the_owner_labelled_skipped_or_cleared_never_uses_its_automatic_label(...):
def test_no_auto_and_no_covered(...):
def test_a_line_for_another_frame_or_size_is_skipped(...):
def test_sources_name_the_file_its_hash_and_the_counts(...): assert sources["frames"] == {"click": 0, "play": 2, "auto": 3}
def test_without_the_file_the_output_is_as_before(...): assert "auto" not in sources["frames"]
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.** Automatic frames are added after the split; the leak count covers them. When they outnumber the owner's, the last line reads `Next: uv run train --tip --epochs 40`.
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** `Tip dataset: automatic labels, for training only`.

### Task 8: Publishing says so

**Files:**
- Modify: `src/dartscorer/weights.py`, `test_weights.py`, `test_weightscli.py`

**Interfaces:**
- Produces: `clean_frames` keeps a whole-number `auto` and refuses any other kind; missing means none. `render_card`: the column is `training frames (click / play / auto)`, 0 for versions without it, and the sentence before the table ends with: `Auto counts pictures labelled by the previous tip model and checked by Claude, not by a person; no test picture is one.`

- [ ] **Step 1: Write the failing tests:**

```python
def test_clean_frames_keeps_auto(): assert weights.clean_frames({"click": 1, "play": 2, "auto": 3}) == {"click": 1, "play": 2, "auto": 3}
def test_clean_frames_refuses_a_bad_auto(): assert weights.clean_frames({"click": 1, "play": 2, "auto": "3"}) is None
def test_card_shows_auto_and_zero_for_older_versions():               # "| 40 / 7 / 0 |" and "| 40 / 7 / 2800 |"
def test_publish_refuses_when_the_automatic_label_file_is_not_the_snapshots():
```

- [ ] **Step 2: Run, expect FAIL.**
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run, expect PASS.**
- [ ] **Step 5: Commit** `Model card: count automatic pictures`.

### Task 9: Documentation

**Files:**
- Create: `docs/autolabel.md` (what it does, signing in with `ant auth login`, cost and limit, what is sent to Anthropic, the list, `--test`, the two files, going back with `--no-auto`)
- Modify: `README.md`, `CLAUDE.md` (a section "Automatic labels (0.18.0, 0.19.0)", the layout, the commands, the test list), `docs/weights.md`, `docs/store.md` (the two files), version 0.19.0 in `pyproject.toml` and `uv.lock`

- [ ] **Step 1: Write them.** No real host, account or path.
- [ ] **Step 2: Run the whole suite** (the command in Global Constraints, all `test_*.py`). Expected: all pass, except the known flake of issue #6.
- [ ] **Step 3: Commit** `Document automatic labels`.

### Gate B: does it help (controller, with the owner)

- [ ] Six trainings of 40 epochs with the scorer closed: the owner's labels only, plus automatic, plus automatic without covered tips; two seeds each, all built with `--holdout-from 20261224`. Compare on the owner's labelled pictures of that day and on every picture of sessions 66 to 69 by eye. Report the numbers, the bad ones too.
- [ ] The owner trains `tip-v3` the winning way with the ordinary commands, plays with it, and publishes it when content.
