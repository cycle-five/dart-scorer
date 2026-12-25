"""The detector with a second, whole-dart model. Stand-in models only."""

import types

import numpy as np
import pytest
import ultralytics

from dartscorer import config
from dartscorer.yolo_detector import YOLODartDetector

FRAME = np.zeros((480, 640, 3), np.uint8)
# 1 px is 1 mm and the board's centre is in the middle of the picture.
MAPPING = np.array([[1, 0, config.CANONICAL_CENTER[0] - 320],
                    [0, 1, config.CANONICAL_CENTER[1] - 240],
                    [0, 0, 1]], np.float64)


class Box:
    def __init__(self, bbox, conf):
        self.xyxy = np.array([bbox], dtype=float)
        self.conf = np.array([conf], dtype=float)


class Result:
    def __init__(self, boxes, keypoints=None):
        self.boxes = boxes
        self.keypoints = (None if keypoints is None else
                          types.SimpleNamespace(xy=np.array(keypoints, dtype=float)))


class Model:
    """A stand-in for ultralytics.YOLO; answers with what the test put in it."""

    def __init__(self, pose=False):
        self.pose = pose
        self.names = {0: "dart"}
        self.task = "pose" if pose else "detect"
        self.model = types.SimpleNamespace(kpt_shape=[2, 3] if pose else None)
        self.found = []   # tips: (x, y, conf, bbox); darts: (tip, tail, conf, bbox)
        self.error = None
        self.asked = []

    def predict(self, frame, **kwargs):
        self.asked.append(kwargs)
        if self.error:
            raise self.error
        seen = [f for f in self.found if f[2] >= kwargs["conf"]]
        if not self.pose:
            return [Result([Box(f[3], f[2]) for f in seen])]
        return [Result([Box(f[3], f[2]) for f in seen], [[f[0], f[1]] for f in seen])]


def tip(x, y, conf=0.9, bbox=None):
    return (x, y, conf, bbox or (x - 10, y - 10, x + 10, y + 10))


def dart(at, tail, conf=0.8, bbox=None):
    bbox = bbox or (min(at[0], tail[0]) - 5, min(at[1], tail[1]) - 5,
                    max(at[0], tail[0]) + 5, max(at[1], tail[1]) + 5)
    return (at, tail, conf, bbox)


@pytest.fixture
def make(tmp_path, monkeypatch):
    """make(...) -> (detector, tip model, whole-dart model)."""
    def build(second=True, tips=None, darts=None, homography=MAPPING):
        models = {"tip.pt": tips or Model(), "whole.pt": darts or Model(pose=True)}
        loaded = []

        def load(path):
            name = str(path).rsplit("/", 1)[-1]
            loaded.append(name)
            return models[name]

        monkeypatch.setattr(ultralytics, "YOLO", load)
        for name in models:
            (tmp_path / name).write_bytes(b"x")
        detector = YOLODartDetector(
            weights=tmp_path / "tip.pt", device="cpu", homography=homography,
            whole_weights=tmp_path / "whole.pt" if second else None)
        detector.loaded = loaded
        return detector, models["tip.pt"], models["whole.pt"]
    return build


# -- loading -----------------------------------------------------------------

def test_without_a_second_model_nothing_else_is_loaded(make):
    detector, tips, whole = make(second=False)
    assert detector.loaded == ["tip.pt"]
    assert detector.whole_model is None and detector.whole_weights is None
    tips.found = [tip(300, 200)]
    (det,) = detector.process_frame(FRAME)
    assert set(det) == {"tip", "tip_f", "bbox", "yolo_confidence", "yolo_class",
                        "classification", "segment", "score", "label", "confidence",
                        "geo_agrees"}
    assert whole.asked == []


def test_the_second_model_is_loaded(make, tmp_path):
    detector, _, whole = make()
    assert detector.whole_model is whole
    assert detector.whole_weights == tmp_path / "whole.pt"


def test_missing_second_weights_are_named(make, tmp_path):
    make()
    with pytest.raises(FileNotFoundError, match="nowhere.pt"):
        YOLODartDetector(weights=tmp_path / "tip.pt", whole_weights=tmp_path / "nowhere.pt")


def test_a_second_file_that_is_no_whole_dart_model_is_refused(make):
    with pytest.raises(ValueError, match="whole-dart model"):
        make(darts=Model())


def test_a_second_file_that_cannot_be_loaded_is_refused(tmp_path, monkeypatch):
    def load(path):
        if str(path).endswith("whole.pt"):
            raise RuntimeError("bad file")
        return Model()

    monkeypatch.setattr(ultralytics, "YOLO", load)
    for name in ("tip.pt", "whole.pt"):
        (tmp_path / name).write_bytes(b"x")
    with pytest.raises(ValueError, match="whole.pt"):
        YOLODartDetector(weights=tmp_path / "tip.pt", whole_weights=tmp_path / "whole.pt")


def test_the_second_model_needs_the_tip_model(make):
    segments = Model()
    segments.names = {0: "S1", 1: "S2"}
    with pytest.raises(ValueError, match="tip model"):
        make(tips=segments)


# -- each picture ------------------------------------------------------------

def test_both_models_are_asked(make):
    detector, tips, whole = make()
    detector.process_frame(FRAME)
    assert tips.asked == [{"conf": detector.conf, "iou": config.TIP_NMS_IOU,
                           "device": "cpu", "verbose": False}]
    assert whole.asked == [{"conf": config.WHOLE_CONF, "iou": config.WHOLE_NMS_IOU,
                            "device": "cpu", "verbose": False}]


def test_the_darts_of_both_models(make):
    detector, tips, whole = make()
    whole.found = [dart((300, 200), (360, 150)),
                   dart((200, 300), (150, 350), 0.5),
                   dart((302, 201), (361, 151), 0.3)]   # the first one again
    tips.found = [tip(303, 202, 0.7), tip(400, 300, 0.9), tip(420, 200, 0.4)]
    with_tip, hidden, lone, weak = detector.process_frame(FRAME)

    assert [d["weak"] for d in (with_tip, hidden, lone, weak)] == [False, False, False, True]
    assert weak["tip"] == (420, 200) and weak["tail"] is None and weak["hidden"] is False

    assert with_tip["tip"] == (303, 202) and with_tip["tail"] == (360, 150)
    assert with_tip["hidden"] is False and with_tip["yolo_confidence"] == 0.7
    assert with_tip["bbox"] == (293, 192, 313, 212) and with_tip["confidence"] > 0

    assert hidden["tip"] == (200, 300) and hidden["tail"] == (150, 350)
    assert hidden["hidden"] is True and hidden["confidence"] == 0.0
    assert hidden["yolo_confidence"] == 0.5 and hidden["segment"] != "unknown"

    assert lone["tip"] == (400, 300) and lone["tail"] is None
    assert lone["hidden"] is False


def test_cut_off_guesses_beyond_the_rim_are_dropped(make):
    detector, _, whole = make()
    whole.found = [
        dart((320, 5), (320, 90), bbox=(300, 0, 340, 100)),     # cut off, beyond: out
        dart((250, 40), (250, 100), bbox=(230, 0, 270, 110)),   # cut off, on the board
        dart((30, 240), (90, 240), bbox=(20, 220, 100, 260)),   # beyond, not cut off
    ]
    assert [d["tip"] for d in detector.process_frame(FRAME)] == [(250, 40), (30, 240)]


def test_a_cut_off_tip_beyond_the_rim_is_dropped_before_joining(make):
    detector, tips, whole = make()
    whole.found = [dart((320, 12), (320, 90), bbox=(300, 2, 340, 100))]
    tips.found = [tip(320, 9, bbox=(310, 0, 330, 19))]
    (det,) = detector.process_frame(FRAME)
    assert det["hidden"] is True and det["tip"] == (320, 12)


# -- the second model failing ------------------------------------------------

def test_a_failing_second_model_leaves_the_tips(make, capsys, tmp_path):
    detector, tips, whole = make()
    # 0.3 on purpose: under the 0.6 floor, which a tip model alone does not have.
    tips.found = [tip(300, 200, 0.3)]
    whole.found = [dart((300, 200), (360, 150))]
    assert len(detector.process_frame(FRAME)) == 1
    whole.error = RuntimeError("out of\nmemory")
    capsys.readouterr()

    (det,) = detector.process_frame(FRAME)
    assert det["tip"] == (300, 200) and "tail" not in det and "hidden" not in det
    assert capsys.readouterr().out == (
        "whole darts: disabled (out of memory); the tip model goes on alone\n")
    assert detector.whole_model is None
    assert detector.whole_weights == tmp_path / "whole.pt"
    assert "weak" not in det
    for _ in range(10):
        assert len(detector.process_frame(FRAME)) == 1
    assert capsys.readouterr().out == ""
    assert len(whole.asked) == 2 and len(tips.asked) == 12


def test_a_bad_answer_disables_the_second_model_too(make, capsys):
    detector, tips, whole = make()
    tips.found = [tip(300, 200)]
    whole.predict = lambda frame, **kwargs: [object()]
    assert len(detector.process_frame(FRAME)) == 1
    assert "whole darts: disabled" in capsys.readouterr().out


def test_a_failing_tip_model_still_raises(make):
    detector, tips, _ = make()
    tips.error = RuntimeError("tips gone")
    with pytest.raises(RuntimeError, match="tips gone"):
        detector.process_frame(FRAME)
    assert detector.whole_model is not None


# -- SPACE -------------------------------------------------------------------

def test_force_prefers_a_dart_with_a_tail(make):
    detector, tips, whole = make()
    whole.found = [dart((200, 300), (150, 350), 0.3), dart((250, 150), (200, 100), 0.5)]
    tips.found = [tip(400, 300, 0.99)]
    det = detector.force_dart(FRAME)
    assert det["tip"] == (250, 150) and det["forced"] and det["hidden"]
    assert det["confidence"] == 0.0


def test_force_joins_a_weak_tip_to_a_guess(make):
    detector, tips, whole = make()
    whole.found = [dart((200, 300), (150, 350))]
    tips.found = [tip(220, 300, 0.3)]   # within reach of the guess only
    det = detector.force_dart(FRAME)
    assert det["tip"] == (220, 300) and det["hidden"] is False
    assert detector.tracker.count == 1


def test_force_takes_the_strongest_lone_tip(make):
    detector, tips, _ = make()
    tips.found = [tip(200, 300, 0.25), tip(400, 300, 0.4), tip(300, 100, 0.1)]
    assert detector.force_dart(FRAME)["tip"] == (400, 300)
    assert tips.asked[0]["conf"] == config.FORCE_DART_CONF


def test_force_leaves_scored_and_removed_darts(make):
    detector, tips, whole = make()
    detector.tracker.force({"tip": (100, 100), "tail": (60, 60)})
    detector.tracker.force({"tip": (500, 100), "tail": (540, 60)})
    detector.tracker.remove(2)
    # Each tip is out of reach of its own dart, the tail is not.
    whole.found = [dart((150, 120), (62, 62), 0.9), dart((450, 120), (538, 60), 0.9)]
    tips.found = [tip(105, 100, 0.9)]   # and this one is near by the radius
    assert detector.force_dart(FRAME) is None
    assert detector.tracker.count == 1


def test_force_keeps_the_wide_radius(make):
    detector, tips, _ = make()
    detector.tracker.force({"tip": (100, 100)})
    tips.found = [tip(125, 100, 0.9)]   # beyond 12 px, within one tip box (32 px)
    assert detector.force_dart(FRAME) is None


def test_force_survives_the_second_model_failing(make, capsys):
    detector, tips, whole = make()
    tips.found = [tip(300, 200, 0.3)]
    whole.error = RuntimeError("gone")
    assert detector.force_dart(FRAME)["tip"] == (300, 200)
    assert capsys.readouterr().out == (
        "whole darts: disabled (gone); the tip model goes on alone\n")


# -- the debug picture -------------------------------------------------------

def scored(detector, **fields):
    detector.tracker.reset()
    detector.tracker.force({"tip": (200, 200), "confidence": 1.0, "segment": "S20",
                            **fields})
    return detector.get_debug_frame(FRAME, [])


def test_debug_draws_a_line_to_the_tail(make):
    detector, _, _ = make()
    plain = scored(detector)
    tailed = scored(detector, tail=(300.4, 300.6))
    assert not plain[260, 260].any() and tailed[260:262, 260:262].any()


def test_debug_draws_a_hidden_dart_as_unsure(make):
    detector, _, _ = make()
    assert tuple(scored(detector)[200, 200]) == (0, 255, 0)
    assert tuple(scored(detector, hidden=True)[200, 200]) == (0, 255, 255)


def test_debug_draws_no_settling_for_a_weak_tip(make):
    detector, tips, _ = make()
    tips.found = [tip(200, 200, 0.4)]
    detections = detector.process_frame(FRAME)
    assert [d["weak"] for d in detections] == [True]
    empty = detector.get_debug_frame(FRAME, [])
    assert np.array_equal(detector.get_debug_frame(FRAME, detections), empty)


def test_debug_draws_a_settling_dart_with_its_tail(make):
    detector, _, whole = make()
    whole.found = [dart((200, 200), (300, 300))]
    detections = detector.process_frame(FRAME)
    drawn = detector.get_debug_frame(FRAME, detections)
    assert drawn[260:262, 260:262].any()
