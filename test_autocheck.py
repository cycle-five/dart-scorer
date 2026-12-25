"""Tests for asking Claude about dart pictures (fake client, temporary files, no network)."""

import base64
import json
import os
import subprocess
import sys
import threading
import time
import types
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
import cv2
import numpy as np
import pytest

from dartscorer import autocheck, config

M = config.AUTO_FIRST_MODEL
S = config.AUTO_SECOND_MODEL
F = "frames/session_3/dart_7.jpg"

TIP_ANSWER = {"what_is_there": "a tip", "is_dart_tip": True, "tip_visible": True, "x": 280, "y": 281}
COUNT_ANSWER = {"darts": "none", "every_dart_marked": True, "every_ring_has_a_dart": True,
                "unmarked_x": 0, "unmarked_y": 0}


def reply(answer=TIP_ANSWER, stop="end_turn", tokens_in=1000, tokens_out=200, text=None):
    if text is None and stop == "end_turn":
        text = json.dumps(answer)
    return autocheck.Reply(text, stop, tokens_in, tokens_out)


class FakeClient:
    """Records its calls; `script` is a list of replies or errors, or a function of the call."""

    def __init__(self, script=None):
        self.calls = []
        self.script = script
        self._lock = threading.Lock()

    def ask(self, model, max_tokens, schema, content):
        with self._lock:
            call = {"model": model, "max_tokens": max_tokens, "schema": schema, "content": content}
            self.calls.append(call)
            n = len(self.calls) - 1
        if callable(self.script):
            out = self.script(call)
        elif self.script:
            out = self.script[min(n, len(self.script) - 1)]
        else:
            out = reply()
        if isinstance(out, BaseException):
            raise out
        return out


@pytest.fixture
def picture_path(tmp_path):
    path = tmp_path / "picture.png"
    cv2.imwrite(str(path), np.full((200, 300, 3), 60, np.uint8))
    return path


def tip_jobs(path, n=1):
    return [autocheck.TipJob(F, path, 5.0 + 10 * i, 5.0) for i in range(n)]


def make(tmp_path, client, limit=5.0):
    answers = autocheck.Answers(tmp_path / "answers.jsonl")
    return autocheck.Asker(client, answers, limit), answers


def decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def stored(tmp_path):
    path = tmp_path / "answers.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines()]


# -- the pictures -------------------------------------------------------------

def test_the_ring_marks_the_spot_and_the_enlargement_is_shifted():
    x, y = 143, 91
    picture = np.zeros((300, 400, 3), np.uint8)
    picture[y, x] = 255
    origins = set()
    for seed in range(8):
        surroundings, enlargement, origin = autocheck.tip_images(picture, x, y, seed)
        big = decode(enlargement)
        assert big.shape == (560, 560, 3)
        bright = cv2.cvtColor(big, cv2.COLOR_BGR2GRAY)
        ys, xs = np.nonzero(bright > 128)
        found = [o + (v.mean() + 0.5) / autocheck.ENLARGE - 0.5 for o, v in zip(origin, (xs, ys))]
        assert abs(found[0] - x) <= 0.5 and abs(found[1] - y) <= 0.5
        assert abs(origin[0] + 35 - x) <= 8 and abs(origin[1] + 35 - y) <= 8
        origins.add(origin)
    assert len(origins) > 1
    around = decode(surroundings).astype(int)
    assert around.shape == (570, 570, 3)
    for px, py in ((311, 285), (259, 285), (285, 311), (285, 259)):  # cyan on the ring
        b, g, r = around[py, px]
        assert b > 150 and g > 150 and r < 110
    assert around[285, 285].min() > 150  # the white spot itself is inside it


def test_the_same_seed_makes_the_same_images():
    picture = np.random.RandomState(1).randint(0, 255, (100, 100, 3), np.uint8)
    assert autocheck.tip_images(picture, 50, 50, "a") == autocheck.tip_images(picture, 50, 50, "a")


def test_a_spot_at_the_picture_corner_gives_full_size_images():
    picture = np.full((100, 120, 3), 200, np.uint8)
    surroundings, enlargement, _ = autocheck.tip_images(picture, 0, 0, 1)
    around, big = decode(surroundings), decode(enlargement)
    assert around.shape == (570, 570, 3) and big.shape == (560, 560, 3)
    assert around[20, 20].max() < 20 and around[400, 400].min() > 180  # black outside


def test_the_count_picture_is_doubled_and_ringed():
    picture = np.zeros((100, 120, 3), np.uint8)
    out = decode(autocheck.count_image(picture, [(30, 40), (90, 60)])).astype(int)
    assert out.shape == (200, 240, 3)
    for cx, cy in ((60, 80), (180, 120)):
        b, g, r = out[cy, cx - 11]
        assert b > 150 and g > 150 and r < 110
        assert out[cy, cx].max() < 30
    assert decode(autocheck.count_image(picture, [])).max() < 10


def test_is_covered():
    earlier = np.zeros((100, 100, 3), np.uint8)
    later = earlier.copy()
    assert not autocheck.is_covered(earlier, later, 50, 50)
    later[30:70, 30:70] = 200
    assert autocheck.is_covered(earlier, later, 50, 50)
    assert not autocheck.is_covered(earlier, later, 10, 10)
    assert not autocheck.is_covered(earlier, earlier, 0, 99)
    assert autocheck.is_covered(earlier, np.zeros((90, 100, 3), np.uint8), 50, 50)


# -- storing and asking ---------------------------------------------------------

def test_an_answer_is_on_disk_before_the_next_question(tmp_path, picture_path, monkeypatch):
    monkeypatch.setattr(config, "AUTO_PARALLEL", 1)
    on_disk = []

    def script(call):
        on_disk.append(len(stored(tmp_path)))
        return reply()

    asker, _ = make(tmp_path, FakeClient(script))
    asker.tips(tip_jobs(picture_path, 3), M)
    assert on_disk == [0, 1, 2]
    assert len(stored(tmp_path)) == 3


def test_what_is_stored(tmp_path, picture_path):
    client = FakeClient()
    asker, answers = make(tmp_path, client)
    asker.tips(tip_jobs(picture_path), M)
    (line,) = stored(tmp_path)
    assert line == answers.tip(F, 5, 5, M)
    assert line["q"] == "tip" and line["version"] == autocheck.TIP_VERSION and line["model"] == M
    assert (line["frame"], line["x"], line["y"]) == (F, 5.0, 5.0)
    assert line["answer"] == TIP_ANSWER and line["stop"] == "end_turn"
    assert len(line["origin"]) == 2 and line["timestamp"] > 0
    usd = (1000 * 0.10 + 200 * 0.50) / 1e6
    assert (line["tokens_in"], line["tokens_out"]) == (1000, 200)
    assert line["usd"] == pytest.approx(usd) and asker.spent == pytest.approx(usd)
    assert asker.stopped is None
    call = client.calls[0]
    assert call["model"] == M and call["max_tokens"] == 6000 and call["schema"] == autocheck.TIP_SCHEMA
    assert [b["type"] for b in call["content"]] == ["text", "image", "text", "image", "text"]
    assert [call["content"][i]["text"] for i in (0, 2, 4)] == ["Image 1:", "Image 2:", autocheck.TIP_PROMPT]
    source = call["content"][1]["source"]
    assert source["type"] == "base64" and source["media_type"] == "image/jpeg"
    assert decode(base64.b64decode(source["data"])).shape == (570, 570, 3)


def test_a_count_is_asked_of_the_first_model_and_found_again(tmp_path, picture_path):
    client = FakeClient([reply(COUNT_ANSWER)])
    asker, answers = make(tmp_path, client)
    job = autocheck.CountJob(F, picture_path, ((10.0, 20.0), (50.0, 60.0)))
    asker.counts([job])
    asker.counts([job])
    (call,) = client.calls
    assert call["model"] == M and call["schema"] == autocheck.COUNT_SCHEMA
    assert [b["type"] for b in call["content"]] == ["image", "text"]
    assert call["content"][1]["text"] == autocheck.COUNT_PROMPT
    (line,) = stored(tmp_path)
    assert line["q"] == "count" and line["tips"] == [[10.0, 20.0], [50.0, 60.0]]
    again = autocheck.Answers(tmp_path / "answers.jsonl")
    assert again.count(F, ((51.0, 60.0), (10.0, 21.0)), M)["answer"] == COUNT_ANSWER
    assert again.count(F, ((10.0, 20.0),), M) is None
    assert again.count(F, ((10.0, 20.0), (50.0, 62.0)), M) is None
    assert again.tip(F, 10, 20, M) is None


def test_the_second_model_has_its_own_room_and_price(tmp_path, picture_path):
    client = FakeClient()
    asker, answers = make(tmp_path, client)
    asker.tips(tip_jobs(picture_path), S)
    assert client.calls[0]["max_tokens"] == 8000
    assert asker.spent == pytest.approx((1000 * 2.00 + 200 * 10.00) / 1e6)
    assert answers.tip(F, 5, 5, M) is None and answers.tip(F, 5, 5, S) is not None


def test_the_nearest_spot_within_reach_answers(tmp_path, picture_path):
    asker, answers = make(tmp_path, FakeClient())
    asker.tips([autocheck.TipJob(F, picture_path, 10.0, 10.0),
                autocheck.TipJob(F, picture_path, 12.0, 10.0)], M)
    assert answers.tip(F, 11.4, 10, M)["x"] == 12.0
    assert answers.tip(F, 10.6, 10, M)["x"] == 10.0
    assert answers.tip(F, 10, 11.6, M) is None
    assert answers.tip("frames/other.jpg", 10, 10, M) is None


def test_an_answered_question_is_not_asked_again(tmp_path, picture_path):
    client = FakeClient()
    asker, _ = make(tmp_path, client)
    asker.tips(tip_jobs(picture_path), M)
    asker.tips(tip_jobs(picture_path), M)
    later, _ = make(tmp_path, client)
    later.tips(tip_jobs(picture_path), M)
    assert len(client.calls) == 1 and later.spent == 0


def test_a_changed_question_version_asks_again(tmp_path, picture_path, monkeypatch):
    client = FakeClient()
    asker, answers = make(tmp_path, client)
    asker.tips(tip_jobs(picture_path), M)
    monkeypatch.setattr(autocheck, "TIP_VERSION", autocheck.TIP_VERSION + 1)
    assert answers.tip(F, 5, 5, M) is None
    asker.tips(tip_jobs(picture_path), M)
    assert len(client.calls) == 2


@pytest.mark.parametrize("stop", ["max_tokens", "refusal", "schema_enforcement_failed"])
def test_an_unclean_answer_is_paid_but_not_an_answer(tmp_path, picture_path, stop):
    # text that would parse must not count either
    client = FakeClient([reply(stop=stop, text=json.dumps(TIP_ANSWER))])
    asker, answers = make(tmp_path, client)
    asker.tips(tip_jobs(picture_path), M)
    assert asker.spent > 0 and answers.tip(F, 5, 5, M) is None
    (line,) = stored(tmp_path)
    assert line["answer"] is None and line["stop"] == stop and line["usd"] > 0
    asker.tips(tip_jobs(picture_path), M)
    assert len(client.calls) == 2


@pytest.mark.parametrize("text", [
    "{not json", "[1]", "null",
    json.dumps({**TIP_ANSWER, "x": "280"}), json.dumps({**TIP_ANSWER, "x": 280.5}),
    json.dumps({**TIP_ANSWER, "y": True}), json.dumps({**TIP_ANSWER, "is_dart_tip": "yes"}),
    json.dumps({k: v for k, v in TIP_ANSWER.items() if k != "tip_visible"}),
])
def test_broken_json_is_not_an_answer(tmp_path, picture_path, text):
    asker, answers = make(tmp_path, FakeClient([reply(text=text)]))
    asker.tips(tip_jobs(picture_path), M)
    assert answers.tip(F, 5, 5, M) is None and asker.spent > 0
    assert stored(tmp_path)[0]["answer"] is None
    assert asker.stopped is None


def test_damaged_lines_are_skipped(tmp_path, picture_path):
    asker, _ = make(tmp_path, FakeClient())
    asker.tips(tip_jobs(picture_path), M)
    path = tmp_path / "answers.jsonl"
    good = stored(tmp_path)[0]
    bad = [{**good, "answer": {"is_dart_tip": True}}, {**good, "origin": None},
           {**good, "x": "5"}, {**good, "frame": 3}]
    path.write_bytes(b"\xff{\n[]\n" + "".join(json.dumps(b) + "\n" for b in bad).encode()
                     + path.read_bytes() + b'{"q": "tip", "fra')
    assert autocheck.Answers(path).tip(F, 5, 5, M) == good


def test_the_limit_counts_questions_in_flight(tmp_path, picture_path):
    def script(call):
        time.sleep(0.02)
        return reply(tokens_in=4000, tokens_out=call["max_tokens"])

    client = FakeClient(script)
    asker, _ = make(tmp_path, client, limit=0.02)  # 0.0034 a question at worst
    asker.tips(tip_jobs(picture_path, 20), M)
    assert asker.spent <= 0.02 and "limit" in asker.stopped
    assert len(client.calls) == 5
    asker.tips(tip_jobs(picture_path, 20), M)
    assert len(client.calls) == 5


def test_cheap_answers_free_the_room_reserved_for_them(tmp_path, picture_path):
    client = FakeClient()
    asker, _ = make(tmp_path, client, limit=0.02)
    asker.tips(tip_jobs(picture_path, 20), M)
    assert len(client.calls) == 20 and asker.stopped is None


def test_questions_run_at_once(tmp_path, picture_path):
    barrier = threading.Barrier(config.AUTO_PARALLEL, timeout=10)

    def script(call):
        barrier.wait()
        return reply()

    asker, _ = make(tmp_path, FakeClient(script))
    asker.tips(tip_jobs(picture_path, config.AUTO_PARALLEL * 2), M)
    assert len(stored(tmp_path)) == config.AUTO_PARALLEL * 2


def test_a_fatal_error_stops_and_keeps_what_was_answered(tmp_path, picture_path, monkeypatch):
    monkeypatch.setattr(config, "AUTO_PARALLEL", 1)
    client = FakeClient([reply(), autocheck.AskError("No credit left.", fatal=True), reply()])
    asker, answers = make(tmp_path, client)
    asker.tips(tip_jobs(picture_path, 4), M)
    asker.counts([autocheck.CountJob(F, picture_path, ())])
    assert len(client.calls) == 2 and asker.stopped == "No credit left."
    assert answers.tip(F, 5, 5, M) is not None and len(stored(tmp_path)) == 1


def test_five_failures_in_a_row_stop_the_run(tmp_path, picture_path, monkeypatch):
    monkeypatch.setattr(config, "AUTO_PARALLEL", 1)
    fail = autocheck.AskError("Could not reach Claude.")
    client = FakeClient([fail, fail, fail, fail, reply(), fail])
    asker, _ = make(tmp_path, client)
    asker.tips(tip_jobs(picture_path, 20), M)
    assert len(client.calls) == 10
    assert "Five" in asker.stopped and "Could not reach Claude." in asker.stopped


def test_an_unreadable_picture_is_counted_and_not_asked(tmp_path, picture_path):
    broken = tmp_path / "broken.jpg"
    broken.write_bytes(b"not a picture")
    client = FakeClient()
    asker, _ = make(tmp_path, client)
    asker.tips([autocheck.TipJob("a", broken, 1, 1),
                autocheck.TipJob("b", tmp_path / "gone.jpg", 1, 1),
                *tip_jobs(picture_path)], M)
    assert asker.unreadable == 2 and len(client.calls) == 1 and asker.stopped is None


def test_an_error_in_storing_is_raised_and_stops(tmp_path, picture_path, monkeypatch):
    monkeypatch.setattr(config, "AUTO_PARALLEL", 1)
    client = FakeClient()
    asker, answers = make(tmp_path, client)

    def full(entry):
        raise OSError("disk full")

    monkeypatch.setattr(answers, "add", full)
    with pytest.raises(OSError):
        asker.tips(tip_jobs(picture_path, 5), M)
    assert len(client.calls) == 1


def test_an_answers_file_that_cannot_be_written_stops_before_anything_is_asked(
        tmp_path, picture_path):
    path = tmp_path / "answers.jsonl"
    path.write_text("")
    path.chmod(0o444)
    if os.access(path, os.W_OK):
        pytest.skip("this user can write a read-only file")
    client = FakeClient()
    asker, _ = make(tmp_path, client)
    with pytest.raises(OSError):
        asker.tips(tip_jobs(picture_path, 3), M)
    with pytest.raises(OSError):
        asker.counts([autocheck.CountJob(F, picture_path, ())])
    assert client.calls == [] and asker.spent == 0


def test_the_answers_directory_is_made_only_when_something_is_asked(tmp_path, picture_path):
    path = tmp_path / "new" / "answers.jsonl"
    client = FakeClient()
    asker = autocheck.Asker(client, autocheck.Answers(path), 5.0)
    asker.tips([], M)
    asker.counts([])
    assert not path.parent.exists()
    on_disk = []
    client.script = lambda call: on_disk.append(path.exists()) or reply()
    asker.tips(tip_jobs(picture_path), M)
    assert on_disk == [True]


def test_the_same_question_twice_in_one_list_is_asked_once(tmp_path, picture_path):
    client = FakeClient()
    asker, answers = make(tmp_path, client)
    jobs = [autocheck.TipJob(F, picture_path, 5.0, 5.0), autocheck.TipJob(F, picture_path, 6.0, 5.5),
            autocheck.TipJob("other", picture_path, 5.0, 5.0),
            autocheck.TipJob(F, picture_path, 8.0, 5.0)]
    asker.tips(jobs, M)
    assert len(client.calls) == 3
    assert answers.tip(F, 6.0, 5.5, M) is not None


def test_the_same_count_twice_in_one_list_is_asked_once(tmp_path, picture_path):
    client = FakeClient([reply(COUNT_ANSWER)])
    asker, _ = make(tmp_path, client)
    asker.counts([autocheck.CountJob(F, picture_path, ((10.0, 20.0), (50.0, 60.0))),
                  autocheck.CountJob(F, picture_path, ((50.0, 61.0), (10.0, 20.0))),
                  autocheck.CountJob(F, picture_path, ((10.0, 20.0),))])
    assert len(client.calls) == 2


def test_a_limit_that_is_not_a_number_allows_nothing(tmp_path, picture_path):
    client = FakeClient()
    asker, _ = make(tmp_path, client, limit=float("nan"))
    asker.tips(tip_jobs(picture_path, 3), M)
    assert client.calls == [] and "limit" in asker.stopped


def test_ctrl_c_finishes_what_is_in_flight_and_starts_no_more(tmp_path, picture_path, monkeypatch):
    monkeypatch.setattr(config, "AUTO_PARALLEL", 2)
    release = threading.Event()

    def script(call):
        release.wait(10)
        return reply()

    client = FakeClient(script)
    asker, _ = make(tmp_path, client)
    real_queue = autocheck.queue.Queue

    class Interrupted(real_queue):
        def get(self, *args, **kwargs):
            while len(client.calls) < 2:
                time.sleep(0.001)
            threading.Timer(0.05, release.set).start()
            raise KeyboardInterrupt

    monkeypatch.setattr(autocheck.queue, "Queue", Interrupted)
    with pytest.raises(KeyboardInterrupt):
        asker.tips(tip_jobs(picture_path, 10), M)
    assert len(client.calls) == 2 and len(stored(tmp_path)) == 2


def test_estimate():
    assert autocheck.estimate(1000, 400) == pytest.approx(1000 * .0005 + 350 * .0073 + 400 * .0005)


def test_nothing_private_is_sent(tmp_path, picture_path):
    client = FakeClient(lambda call: reply(
        COUNT_ANSWER if call["schema"] == autocheck.COUNT_SCHEMA else TIP_ANSWER))
    asker, _ = make(tmp_path, client)
    asker.tips(tip_jobs(picture_path), M)
    asker.counts([autocheck.CountJob(F, picture_path, ((5.0, 5.0),))])
    assert len(client.calls) == 2
    for call in client.calls:
        for block in call["content"]:
            assert set(block) == ({"type", "text"} if block["type"] == "text" else {"type", "source"})
        sent_text = json.dumps([call["schema"], [b for b in call["content"] if b["type"] == "text"]])
        assert "frames/" not in sent_text and "session" not in sent_text
        assert str(tmp_path) not in sent_text and "picture.png" not in sent_text


# -- the client ---------------------------------------------------------------

def stub_anthropic(monkeypatch, outcome, at_construction=None):
    """A stand-in `anthropic` module whose one request raises or returns `outcome`."""
    mod = types.ModuleType("anthropic")

    class AnthropicError(Exception):
        pass

    class APIError(AnthropicError):
        pass

    class APIConnectionError(APIError):
        pass

    class APIStatusError(APIError):
        def __init__(self, message="", status_code=400):
            super().__init__(message)
            self.status_code = status_code

    class CredentialsError(AnthropicError):
        pass

    class WorkloadIdentityError(AnthropicError):
        def __init__(self, message="", status_code=None):
            super().__init__(message)
            self.status_code = status_code

    for cls in (AnthropicError, APIError, APIConnectionError, APIStatusError, CredentialsError):
        setattr(mod, cls.__name__, cls)
    mod.WorkloadIdentityError = WorkloadIdentityError  # for the tests only
    mod.made, mod.requests = [], []

    class Anthropic:
        def __init__(self, **kwargs):
            mod.made.append(kwargs)
            if at_construction:
                raise at_construction(mod)
            self.messages = self

        def create(self, **kwargs):
            mod.requests.append(kwargs)
            out = outcome(mod)
            if isinstance(out, BaseException):
                raise out
            return out

    mod.Anthropic = Anthropic
    monkeypatch.setitem(sys.modules, "anthropic", mod)
    return mod


def message(stop="end_turn", blocks=(("thinking", ""), ("text", "{}"), ("text", "second"))):
    return types.SimpleNamespace(
        content=[types.SimpleNamespace(type=t, text=s) for t, s in blocks],
        stop_reason=stop,
        usage=types.SimpleNamespace(input_tokens=11, output_tokens=7))


def test_client_sends_the_measured_request(monkeypatch):
    mod = stub_anthropic(monkeypatch, lambda mod: message())
    content = [{"type": "text", "text": "hi"}]
    out = autocheck.ClaudeClient().ask(M, 6000, autocheck.TIP_SCHEMA, content)
    assert out == autocheck.Reply("{}", "end_turn", 11, 7)
    assert mod.made == [{"max_retries": 6}]
    assert mod.requests == [{
        "model": M, "max_tokens": 6000,
        "output_config": {"effort": "medium",
                          "format": {"type": "json_schema", "schema": autocheck.TIP_SCHEMA}},
        "messages": [{"role": "user", "content": content}]}]


def test_client_gives_no_text_of_an_unfinished_reply(monkeypatch):
    stub_anthropic(monkeypatch, lambda mod: message("max_tokens"))
    assert autocheck.ClaudeClient().ask(M, 1, {}, []) == autocheck.Reply(None, "max_tokens", 11, 7)


def mapped(monkeypatch, outcome):
    stub_anthropic(monkeypatch, outcome)
    client = autocheck.ClaudeClient()
    with pytest.raises(autocheck.AskError) as caught:
        client.ask(M, 1, {}, [])
    return caught.value


@pytest.mark.parametrize("outcome", [
    lambda mod: mod.APIStatusError("invalid x-api-key", 401),
    lambda mod: mod.CredentialsError("Config file could not be read"),
    lambda mod: mod.WorkloadIdentityError("invalid_grant", 400),
    lambda mod: TypeError('"Could not resolve authentication method. Expected one of ..."'),
])
def test_client_maps_errors_of_signing_in(monkeypatch, outcome):
    err = mapped(monkeypatch, outcome)
    assert err.fatal and "ant auth login" in str(err) and "\n" not in str(err)


@pytest.mark.parametrize("outcome, words", [
    (lambda mod: mod.APIStatusError("Your credit balance is too low to access", 400), "credit"),
    (lambda mod: mod.APIStatusError("billing_error", 402), "credit"),
    (lambda mod: mod.APIStatusError("forbidden", 403), "not allowed"),
    (lambda mod: mod.APIStatusError("model: nope", 404), M),
])
def test_client_maps_errors_that_end_the_run(monkeypatch, outcome, words):
    err = mapped(monkeypatch, outcome)
    assert err.fatal and words in str(err)


@pytest.mark.parametrize("outcome", [
    lambda mod: mod.APIConnectionError("Connection error."),
    lambda mod: mod.APIStatusError("overloaded", 529),
    lambda mod: mod.APIStatusError("rate limit", 429),
    lambda mod: mod.APIStatusError("image too large", 400),
    lambda mod: mod.WorkloadIdentityError("server error", 503),
    lambda mod: mod.AnthropicError("something else"),
    lambda mod: ValueError("unexpected"),
])
def test_client_maps_errors_that_may_pass(monkeypatch, outcome):
    err = mapped(monkeypatch, outcome)
    assert not err.fatal and str(err) and "\n" not in str(err)


def test_client_with_no_sign_in_or_no_library_at_construction(monkeypatch):
    stub_anthropic(monkeypatch, lambda mod: message(),
                   at_construction=lambda mod: mod.CredentialsError("no profile"))
    with pytest.raises(autocheck.AskError) as caught:
        autocheck.ClaudeClient()
    assert caught.value.fatal and "ant auth login" in str(caught.value)
    monkeypatch.setitem(sys.modules, "anthropic", None)
    with pytest.raises(autocheck.AskError) as caught:
        autocheck.ClaudeClient()
    assert caught.value.fatal and "anthropic" in str(caught.value)


def test_scorer_and_server_do_not_import_it():
    code = ("import sys, dartscorer.scorer, dartscorer.webapp\n"
            "assert 'dartscorer.autocheck' not in sys.modules\n"
            "assert 'anthropic' not in sys.modules\n")
    src = str(Path(autocheck.__file__).parents[1])
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": src})
    assert r.returncode == 0, r.stderr


def test_two_tips_do_not_match_the_same_one():
    # both of the first are within reach of (10, 10); only one of them may take it
    assert autocheck._apart(((10, 10), (10, 11)), ((10, 10), (30, 30))) is None
