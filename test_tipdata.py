"""Tests for round grouping, leak-free splitting and tip label generation."""

import pytest

from dartscorer import tipdata
from dartscorer.yolo_detector import is_edge_artifact, is_tip_model, score_tip, tips_from_result


def stem(sec, ms=0, size="625x576", day="20260419"):
    return f"{day}_12{sec // 60:02d}{sec % 60:02d}_{ms:03d}_raw_{size}"


# --- parse_stem -------------------------------------------------------------

def test_parse_stem_reads_size_and_orders_by_time():
    a = tipdata.parse_stem("20260421_050828_422_raw_625x576")
    b = tipdata.parse_stem("20260421_050832_284_raw_625x576")
    assert a[1:] == (625, 576)
    assert b[0] - a[0] == pytest.approx(3.862, abs=1e-3)


def test_parse_stem_rejects_legacy_names():
    assert tipdata.parse_stem("frame_00138") is None
    assert tipdata.stem_day("frame_00138") is None
    assert tipdata.stem_day("20260421_050828_422_undistort_674x569") == "20260421"


# --- group_rounds -----------------------------------------------------------

def test_darts_accumulating_form_one_round():
    d1, d2, d3 = (0.5, 0.5), (0.3, 0.6), (0.7, 0.2)
    g = tipdata.group_rounds([
        (stem(0), [d1]), (stem(4), [d1, d2]), (stem(9), [d1, d2, d3]),
    ])
    assert len(set(g.values())) == 1


def test_new_round_starts_when_darts_are_pulled():
    d1, d2 = (0.5, 0.5), (0.3, 0.6)
    g = tipdata.group_rounds([
        (stem(0), [d1]), (stem(4), [d1, d2]),
        (stem(20), [(0.8, 0.8)]), (stem(24), [(0.8, 0.8), (0.1, 0.1)]),
    ])
    assert g[stem(0)] == g[stem(4)]
    assert g[stem(20)] == g[stem(24)]
    assert g[stem(0)] != g[stem(20)]


def test_same_count_different_dart_is_a_new_round():
    g = tipdata.group_rounds([(stem(0), [(0.5, 0.5)]), (stem(5), [(0.2, 0.2)])])
    assert g[stem(0)] != g[stem(5)]


def test_long_gap_splits_round_even_if_darts_match():
    d1 = (0.5, 0.5)
    g = tipdata.group_rounds([(stem(0), [d1]), (stem(300), [d1, (0.2, 0.2)])])
    assert g[stem(0)] != g[stem(300)]


def test_camera_change_splits_round():
    d1 = (0.5, 0.5)
    g = tipdata.group_rounds([
        (stem(0, size="674x569"), [d1]), (stem(3, size="625x576"), [d1, (0.2, 0.2)]),
    ])
    assert len(set(g.values())) == 2


def test_empty_frame_joins_following_frame_only_when_close_in_time():
    near = tipdata.group_rounds([(stem(0), []), (stem(5), [(0.5, 0.5)])])
    far = tipdata.group_rounds([(stem(0), []), (stem(90), [(0.5, 0.5)])])
    assert len(set(near.values())) == 1
    assert len(set(far.values())) == 2


def test_input_order_does_not_matter_and_legacy_stems_stand_alone():
    d1 = (0.5, 0.5)
    g = tipdata.group_rounds([
        (stem(4), [d1, (0.3, 0.6)]), ("frame_00001", [d1]), (stem(0), [d1]), ("frame_00002", [d1]),
    ])
    assert g[stem(0)] == g[stem(4)]
    assert len({g["frame_00001"], g["frame_00002"], g[stem(0)]}) == 3


# --- split_by_group ---------------------------------------------------------

def make_rounds(n_rounds, cls_of=lambda i: "A", day="20260419"):
    frames, classes = [], {}
    for i in range(n_rounds):
        base = (0.1 + 0.8 * i / n_rounds, 0.5)
        for k in range(3):
            s = stem(i * 20 + k * 3, day=day)
            frames.append((s, [base] + [(0.9, 0.1 * (j + 1)) for j in range(k)]))
            classes[s] = {cls_of(i)}
    return frames, classes


def test_split_never_puts_one_round_on_both_sides():
    frames, classes = make_rounds(60, cls_of=lambda i: "AB"[i % 2])
    groups = tipdata.group_rounds(frames)
    train, val, test = tipdata.split_by_group(groups, classes, val_fraction=0.2, seed=1)
    assert test == []
    assert tipdata.count_leaks(train, val, groups) == 0
    assert set(train) | set(val) == set(classes)
    assert not set(train) & set(val)
    assert len(val) % 3 == 0  # whole rounds only
    assert 0.1 < len(val) / len(classes) < 0.35


def test_split_keeps_rare_class_in_both_sides():
    frames, classes = make_rounds(40, cls_of=lambda i: "rare" if i < 3 else "common")
    groups = tipdata.group_rounds(frames)
    train, val, _ = tipdata.split_by_group(groups, classes, val_fraction=0.2, seed=7)
    assert tipdata.class_round_counts(val, groups, classes)["rare"] >= 1
    assert tipdata.class_round_counts(train, groups, classes)["rare"] >= 1


def test_class_with_a_single_round_stays_in_train():
    frames, classes = make_rounds(10, cls_of=lambda i: "solo" if i == 0 else "common")
    groups = tipdata.group_rounds(frames)
    train, val, _ = tipdata.split_by_group(groups, classes, val_fraction=0.5, seed=3)
    assert tipdata.class_round_counts(train, groups, classes)["solo"] == 1
    assert "solo" not in tipdata.class_round_counts(val, groups, classes)


def test_holdout_is_excluded_from_train_and_val():
    old, old_cls = make_rounds(20, day="20260410")
    new, new_cls = make_rounds(5, day="20260418")
    groups = tipdata.group_rounds(old + new)
    train, val, test = tipdata.split_by_group(
        groups, {**old_cls, **new_cls}, seed=1, holdout_from="20260418")
    assert set(test) == set(new_cls)
    assert not (set(train) | set(val)) & set(new_cls)


def test_split_is_deterministic():
    frames, classes = make_rounds(30)
    groups = tipdata.group_rounds(frames)
    assert tipdata.split_by_group(groups, classes, seed=5) == tipdata.split_by_group(groups, classes, seed=5)


# --- labels -----------------------------------------------------------------

def fields(line):
    return [float(v) for v in line.split()]


def test_tipbox_is_centred_on_the_tip():
    cls, cx, cy, w, h = fields(tipdata.tipbox_line(250, 144, 500, 400, 0.05))
    assert cls == 0
    assert (cx, cy) == (pytest.approx(0.5), pytest.approx(0.36))
    assert w * 500 == pytest.approx(25) and h * 400 == pytest.approx(25)


def test_tipbox_near_edge_shrinks_but_stays_centred_and_inside():
    _, cx, cy, w, h = fields(tipdata.tipbox_line(4, 398, 500, 400, 0.05))
    assert cx * 500 == pytest.approx(4, abs=1e-3) and cy * 400 == pytest.approx(398, abs=1e-3)
    assert cx - w / 2 >= -1e-6 and cy + h / 2 <= 1 + 1e-6
    assert w > 0 and h > 0


def test_pose_line_has_box_then_visible_keypoint():
    v = fields(tipdata.pose_line(100, 200, 500, 400, (0.25, 0.45, 0.1, 0.2)))
    assert v == pytest.approx([0, 0.25, 0.45, 0.1, 0.2, 0.2, 0.5, 2])


def test_radial_box_contains_tip_and_extends_away_from_centre():
    cx, cy, w, h = tipdata.radial_box(100, 200, 500, 400, 0.06, 0.01, 0.02)
    x1, x2 = (cx - w / 2) * 500, (cx + w / 2) * 500
    assert x1 <= 100 <= x2
    assert 100 - x1 > x2 - 100  # tip is left of centre, so the dart extends left


def test_match_boxes_pairs_each_tip_once():
    boxes = [(0.5, 0.5, 0.1, 0.1), (0.52, 0.5, 0.1, 0.1)]
    out = tipdata.match_boxes([(0.5, 0.5), (0.51, 0.5), (0.9, 0.9)], boxes)
    assert out == [boxes[0], boxes[1], None]


# --- detector helpers -------------------------------------------------------

def test_is_tip_model_by_class_count():
    assert is_tip_model({0: "dart"})
    assert not is_tip_model({i: str(i) for i in range(62)})


class _T:
    def __init__(self, v):
        self.v = v

    def tolist(self):
        return self.v

    def __getitem__(self, i):
        return _T(self.v[i]) if isinstance(self.v[i], list) else self.v[i]

    def __float__(self):
        return float(self.v)


class _Box:
    def __init__(self, xyxy, conf):
        self.xyxy, self.conf = _T([xyxy]), [conf]


class _Kpts:
    def __init__(self, xy):
        self.xy = _T(xy)


class _Result:
    def __init__(self, boxes, keypoints=None):
        self.boxes, self.keypoints = boxes, keypoints


def test_tips_from_result_uses_box_centre_for_detect_model():
    r = _Result([_Box([10, 20, 30, 60], 0.9)])
    assert tips_from_result(r) == [(20, 40, 0.9, (10, 20, 30, 60))]


def test_tips_from_result_prefers_keypoint_for_pose_model():
    r = _Result([_Box([10, 20, 30, 60], 0.8)], _Kpts([[[12.5, 58.0]]]))
    assert tips_from_result(r)[0][:2] == (12.5, 58.0)


def test_tips_from_result_handles_no_detections():
    assert tips_from_result(_Result(None)) == []
    assert tips_from_result(_Result([])) == []


# Numbers from the record, 2026-12-12: with the board empty the tip model put a
# box on the picture's right-hand edge, where the crop cuts the board's rim,
# and the scorer recorded nine one-dart rounds of a single miss.
def test_edge_artifact_is_a_cut_off_box_beyond_the_rim():
    assert is_edge_artifact((607.4, 93.1, 627.0, 119.9), (573, 627, 3), {"r": 238.0})


def test_edge_artifact_keeps_a_cut_off_dart_on_the_board():
    # A real dart high in the number ring, where the crop cuts the board's top.
    assert not is_edge_artifact((309.4, 0.0, 340.8, 29.2), (561, 631, 3), {"r": 201.0})


def test_edge_artifact_keeps_a_whole_box_in_the_wall():
    # A real dart in the wall, well inside the picture.
    assert not is_edge_artifact((502.0, 502.1, 533.2, 533.5), (573, 627, 3), {"r": 253.0})


def test_edge_artifact_without_geometry_goes_by_the_edge_alone():
    assert is_edge_artifact((607.4, 93.1, 627.0, 119.9), (573, 627, 3), None)
    assert not is_edge_artifact((300.0, 300.0, 331.0, 331.0), (573, 627, 3), None)


def test_edge_artifact_sees_every_edge():
    shape = (573, 627, 3)
    for bbox in ((0.0, 200, 19, 231), (200, 0.4, 231, 19), (200, 553, 231, 573.0), (607, 200, 626.6, 231)):
        assert is_edge_artifact(bbox, shape, {"r": 240.0}), bbox


def test_score_tip_without_homography_is_unknown():
    assert score_tip((10, 10), None)["segment"] == "unknown"


def test_score_tip_with_identity_homography():
    import numpy as np
    from dartscorer import config
    H = np.eye(3)
    cx, cy = config.CANONICAL_CENTER
    assert score_tip((cx, cy), H)["segment"] == "D_BULL"
    top = score_tip((cx, cy - 103), H)  # triple ring, straight up = 20
    assert (top["segment"], top["score"]) == ("T20", 60)
    assert score_tip((cx, cy - 300), H)["segment"] == "MISS"
    # crop offset shifts the point before the homography is applied
    assert score_tip((cx - 5, cy - 7), H, crop_offset=(5, 7))["segment"] == "D_BULL"


# --- annotation sources -----------------------------------------------------

def _rec(name, source=None, darts=True):
    r = {"filename": f"{name}.png"}
    if darts:
        r["darts"] = [{"tip_x": 1, "tip_y": 2, "segment": "S20"}]
    if source:
        r["source"] = source
    return r


def test_only_clicked_frames_are_trusted():
    out = tipdata.latest_annotations([_rec("a", "click"), _rec("b", "model"), _rec("c")])
    assert set(out) == {"a"}
    assert set(tipdata.latest_annotations(
        [_rec("a", "click"), _rec("b", "model"), _rec("c")], trusted_only=False)) == {"a", "b", "c"}


def test_newest_record_for_a_frame_wins():
    # model guess later re-clicked by hand -> trusted
    assert set(tipdata.latest_annotations([_rec("a", "model"), _rec("a", "click")])) == {"a"}
    # clicked, then replaced by an accepted model guess -> not trusted
    assert tipdata.latest_annotations([_rec("a", "click"), _rec("a", "model")]) == {}
    # newest record has no tips at all -> dropped
    assert tipdata.latest_annotations([_rec("a", "click"), _rec("a", darts=False)], trusted_only=False) == {}


def test_collector_tags_entries_and_magnifier_centres_on_cursor():
    import numpy as np
    from dartscorer import collect
    e = collect.annotation_entry("f.png", [(10, 20, "T20"), (5, 6, "MISS")], collect.SOURCE_CLICK)
    assert e["source"] == tipdata.TRUSTED_SOURCE and e["n_darts"] == 2
    assert e["darts"][0] == {"tip_x": 10, "tip_y": 20, "segment": "T20"}
    assert collect.SOURCE_MODEL != tipdata.TRUSTED_SOURCE

    src = np.zeros((400, 500, 3), np.uint8)
    src[100, 120] = (0, 255, 0)  # the pixel under the cursor
    disp = src.copy()
    collect.render_magnifier(disp, src, (120, 100))
    size, zoom = collect.MAGNIFIER_SOURCE_PX * collect.MAGNIFIER_ZOOM, collect.MAGNIFIER_ZOOM
    ox, oy = 500 - size - 4, 400 - size - 4  # cursor is top-left, inset goes bottom-right
    centre = disp[oy + size // 2 + zoom // 2, ox + size // 2 + zoom // 2]
    assert tuple(int(v) for v in centre) == (0, 255, 0)
    assert tuple(int(v) for v in disp[100, 120]) == (0, 255, 0)  # frame under cursor untouched

    edge = src.copy()
    collect.render_magnifier(edge, src, (0, 0))       # cursor in a corner must not crash
    collect.render_magnifier(edge, src, (999, 999))   # outside the image: no-op
    collect.render_magnifier(edge, src, None)


# --- camera lookup ----------------------------------------------------------

def _fake_sysfs(tmp_path, nodes):
    for n, (index, name) in nodes.items():
        d = tmp_path / f"video{n}"
        d.mkdir()
        (d / "index").write_text(f"{index}\n")
        (d / "name").write_text(f"{name}\n")
    return str(tmp_path)


CAMS = {0: (0, "C922 Pro Stream Webcam"), 1: (1, "C922 Pro Stream Webcam"),
        2: (0, "OBS Virtual Camera"),
        10: (0, "HD Webcam eMeet C950: HD Webcam"), 11: (1, "HD Webcam eMeet C950: HD Webcam")}


def test_camera_is_found_by_name_whatever_its_number(tmp_path):
    from dartscorer import config
    root = _fake_sysfs(tmp_path, CAMS)
    assert config.resolve_camera_device("C950", root, env={}) == "/dev/video10"
    assert config.resolve_camera_device("c922", root, env={}) == "/dev/video0"
    assert [d for d, _ in config.list_cameras(root)] == ["/dev/video0", "/dev/video2", "/dev/video10"]


def test_camera_lookup_errors_name_what_is_present(tmp_path):
    from dartscorer import config
    root = _fake_sysfs(tmp_path, {0: (0, "C922 Pro Stream Webcam"), 1: (0, "OBS Virtual Camera")})
    with pytest.raises(LookupError, match="No camera.*C922 Pro Stream Webcam"):
        config.resolve_camera_device("C950", root, env={})
    with pytest.raises(LookupError, match="More than one"):
        config.resolve_camera_device("c", root, env={})
    with pytest.raises(LookupError, match="none"):
        config.resolve_camera_device("C950", str(tmp_path / "missing"), env={})


def test_camera_env_override_wins(tmp_path):
    from dartscorer import config
    root = _fake_sysfs(tmp_path, CAMS)
    assert config.resolve_camera_device("C950", root, env={config.CAMERA_DEVICE_ENV: "/dev/video7"}) == "/dev/video7"


# --- dart tracker (live scoring) --------------------------------------------

def _det(x, y, conf=0.9, seg="S20"):
    return {"tip": (x, y), "yolo_confidence": conf, "segment": seg, "score": 20}


def _run(tracker, frames):
    out = []
    for dets in frames:
        out += [(d["ordinal"], d["tip"]) for d in tracker.update([dict(d) for d in dets])]
    return out


def _tracker():
    from dartscorer.yolo_detector import DartTracker
    return DartTracker(confirm_frames=4, confirm_radius=4, match_radius=12)


def test_dart_is_scored_once_after_holding_still():
    t = _tracker()
    assert _run(t, [[_det(100, 100)]] * 3) == []
    # confirmed on the 4th frame; the tip is the average of the four sightings
    assert _run(t, [[_det(101, 100)]] * 10) == [(1, (100, 100))]


def test_flicker_is_never_scored_and_does_not_steal_the_real_dart():
    # What happened live: dart 1 is in, a one-frame detection appears on a
    # flight while dart 2 is arriving, then darts 2 and 3 land for real.
    t = _tracker()
    d1, d2, d3, ghost = _det(300, 180), _det(370, 160), _det(320, 390), _det(400, 250)
    frames = [[d1]] * 5 + [[d1, ghost]] * 2 + [[d1, d2]] * 5 + [[d1, d2, d3]] * 5
    assert _run(t, frames) == [(1, (300, 180)), (2, (370, 160)), (3, (320, 390))]


def test_interrupted_candidate_starts_over():
    t = _tracker()
    assert _run(t, [[_det(50, 50)]] * 3 + [[]] + [[_det(50, 50)]] * 3) == []
    assert _run(t, [[_det(50, 50)]]) == [(1, (50, 50))]


def test_dart_landing_beside_a_scored_dart_is_still_counted():
    t = _tracker()
    a, b = _det(200, 200), _det(205, 201)
    assert _run(t, [[a]] * 4 + [[a, b]] * 4) == [(1, (200, 200)), (2, (205, 201))]


def test_two_darts_a_few_pixels_apart_are_both_counted():
    # Nothing in the tracker merges close detections: if the detector reports
    # two tips, they are two darts, however close.
    t = _tracker()
    a, b = _det(200, 200, 0.9), _det(202, 201, 0.6)
    assert _run(t, [[a, b]] * 8) == [(1, (200, 200)), (2, (202, 201))]


def test_scored_dart_missed_for_a_frame_is_not_scored_again():
    t = _tracker()
    a = _det(200, 200)
    assert len(_run(t, [[a]] * 4)) == 1
    assert _run(t, [[]] * 2 + [[a]] * 8) == []


def test_no_more_than_three_darts_and_reset_clears():
    t = _tracker()
    four = [_det(100, 100), _det(200, 100), _det(300, 100), _det(400, 100)]
    assert len(_run(t, [four] * 6)) == 3 and t.count == 3
    t.reset()
    assert t.count == 0 and _run(t, [[_det(100, 100)]] * 4) == [(1, (100, 100))]


# --- settled scoring and review keys ----------------------------------------

def test_dart_is_scored_once_from_its_averaged_tip():
    from dartscorer.yolo_detector import DartTracker
    calls = []

    def score_fn(tip):
        calls.append(tip)
        return {"segment": "T20" if tip[0] < 100.5 else "S20", "score": 60 if tip[0] < 100.5 else 20}

    t = DartTracker(confirm_frames=4, confirm_radius=4, match_radius=12, score_fn=score_fn)
    # the tip jitters across a wire at x=100.5: single frames disagree
    xs = [100.0, 101.0, 100.0, 100.0, 101.0, 101.0, 101.0]
    out = []
    for x in xs:
        out += t.update([{"tip": (int(round(x)), 50), "tip_f": (x, 50.0), "yolo_confidence": 0.9,
                          "segment": "per-frame", "score": 0}])
    assert len(out) == 1 and len(calls) == 1            # scored exactly once
    assert calls[0] == pytest.approx((100.25, 50.0))    # from the mean of the first 4 frames
    assert out[0]["segment"] == "T20" and out[0]["score"] == 60
    assert t.confirmed[1]["segment"] == "T20"           # and it stays that way
    for x in xs:
        assert t.update([{"tip": (int(round(x)), 50), "tip_f": (x, 50.0), "yolo_confidence": 0.9}]) == []
    assert t.confirmed[1]["segment"] == "T20" and len(calls) == 1


def test_confirmed_for_finds_the_scored_dart_behind_a_detection():
    t = _tracker()
    _run(t, [[_det(200, 200)]] * 4)
    assert t.confirmed_for(_det(203, 198))["ordinal"] == 1
    assert t.confirmed_for(_det(300, 300)) is None


def test_game_score_can_be_corrected_after_the_fact():
    from dartscorer.scorer import GameTracker
    g = GameTracker(101)
    for p in (20, 60, 5):
        g.add_score(p)
    assert g.remaining == 16
    assert g.replace_round(3, [20, 20, 5]) == 56   # the T20 was really an S20
    assert g.history == [20, 20, 5] and g.darts_thrown == 3
    g.replace_round(3, [60, 20, 5])                # 101-60-20-5
    assert g.remaining == 16


def test_typed_correction_rewrites_the_dart():
    from dartscorer.scorer import apply_correction
    det = {"segment": "S_BULL", "score": 25, "label": "x"}
    assert apply_correction(det, "db") and (det["segment"], det["score"]) == ("D_BULL", 50)
    assert apply_correction(det, "t20") and (det["segment"], det["score"]) == ("T20", 60)
    assert apply_correction(det, "m") and (det["segment"], det["score"]) == ("MISS", 0)
    assert not apply_correction(det, "t25") and det["segment"] == "MISS"   # invalid: unchanged


def test_play_stem_parses_back():
    s = tipdata.play_stem(1796082569.069, 632, 557)
    assert "_play_632x557" in s
    assert tipdata.parse_stem(s) == (pytest.approx(1796082569.069, abs=1e-3), 632, 557)
    assert tipdata.stem_day(s) == s[:8]


def test_pick_forced_takes_strongest_box_that_is_not_a_scored_dart():
    from dartscorer.yolo_detector import pick_forced
    scored = [{"tip": (100, 100)}, {"tip": None}]
    dets = [{"tip": (104, 100), "yolo_confidence": 0.20},   # the scored dart again
            {"tip": (300, 200), "yolo_confidence": 0.05},
            {"tip": (400, 250), "yolo_confidence": 0.11}]
    assert pick_forced(dets, scored, 12)["tip"] == (400, 250)
    assert pick_forced(dets[:1], scored, 12) is None
    assert pick_forced([], scored, 12) is None


def test_pick_forced_exclusion_radius_is_wider_than_a_match():
    from dartscorer.yolo_detector import pick_forced
    scored = [{"tip": (100, 100)}]
    near = [{"tip": (120, 100), "yolo_confidence": 0.1}]    # 20 px away
    far = [{"tip": (140, 100), "yolo_confidence": 0.1}]     # 40 px away
    assert pick_forced(near, scored, 30) is None
    assert pick_forced(far, scored, 30) == far[0]


def test_force_confirms_at_once_and_is_not_reported_again():
    t = _tracker()
    d = t.force({"tip": (50, 60), "tip_f": (50.0, 60.0)})
    assert d["ordinal"] == 1 and d["forced"] is True and t.count == 1
    for _ in range(6):
        assert t.update([{"tip": (51, 60)}]) == []


def test_force_refuses_a_fourth_dart_and_takes_a_dart_with_no_tip():
    t = _tracker()
    assert t.force({"tip": None})["ordinal"] == 1
    assert t.force({"tip": (10, 10)})["ordinal"] == 2
    assert t.force({"tip": (90, 90)})["ordinal"] == 3
    assert t.force({"tip": (200, 200)}) is None
    assert t.update([{"tip": (300, 300)}]) == []      # no crash on the tip-less dart
    assert t.confirmed_for({"tip": (10, 11)})["ordinal"] == 2


def test_has_seen_dart_is_false_until_the_model_finds_one():
    t = _tracker()
    assert not t.has_seen_dart
    t.force({"tip": None})
    assert not t.has_seen_dart
    for _ in range(4):
        t.update([{"tip": (70, 70)}])
    assert t.count == 2 and t.has_seen_dart


def test_force_drops_the_unsettled_candidate_it_replaces():
    t = _tracker()
    t.update([{"tip": (70, 70)}])
    t.force({"tip": (71, 70)})
    for _ in range(6):
        assert t.update([{"tip": (70, 70)}]) == []
    assert t.count == 1


def test_force_floor_is_above_the_ghost_boxes_seen_in_play():
    # Darts forced from boxes at 0.082 and 0.149 both sat on another dart's
    # barrel; a box that weak must open the typed prompt instead.
    from dartscorer import config
    assert 0.149 < config.FORCE_DART_CONF < config.YOLO_DEFAULT_CONF


# --- removing darts and following the record --------------------------------

def test_removed_dart_is_ignored_and_the_real_one_is_scored():
    t = _tracker()
    a, ghost, c, real = {"tip": (100, 100)}, {"tip": (200, 200)}, {"tip": (300, 300)}, {"tip": (400, 100)}
    assert len(_run(t, [[a, ghost, c]] * 4)) == 3
    ordinal = next(o for o, d in t.confirmed.items() if d["tip"] == (200, 200))
    assert t.remove(ordinal)["tip"] == (200, 200)
    assert sorted(t.confirmed) == [1, 2]
    assert [d["ordinal"] for d in t.confirmed.values()] == [1, 2]
    assert _run(t, [[a, ghost, c, real]] * 10) == [(3, (400, 100))]
    assert t.ignores(ghost) and not t.ignores(real)
    t.reset()
    assert t.removed == [] and len(_run(t, [[ghost]] * 4)) == 1


def test_remove_unknown_ordinal_changes_nothing():
    t = _tracker()
    _run(t, [[{"tip": (100, 100)}]] * 4 + [[{"tip": (100, 100)}, {"tip": (200, 200)}]])
    before = (dict(t.confirmed), list(t.candidates))
    assert t.remove(2) is None and t.remove(0) is None
    assert (t.confirmed, t.candidates) == before and t.removed == []


def _row(dart_id, segment, position):
    return {"id": dart_id, "segment": segment, "position": position}


def _recorded_tracker():
    """Three darts the record knows as ids 1, 2, 3: S20, S13, S5."""
    t = _tracker()
    for dart_id, (x, seg) in enumerate(zip((100, 200, 300), ("S20", "S13", "S5")), 1):
        t.force({"tip": (x, 100), "segment": seg, "dart_id": dart_id})
    return t


def _ids(tracker):
    return [(o, d["ordinal"], d.get("dart_id")) for o, d in tracker.confirmed.items()]


def _kinds(changes):
    return [(kind, d.get("dart_id")) for kind, d in changes]


def test_follow_removes_restores_adds_and_changes():
    t = _recorded_tracker()
    dart2 = t.confirmed[2]
    rows = [_row(1, "S20", 1), _row(3, "S5", 2)]
    assert t.follow(rows) == [("removed", dart2)]
    assert t.count == 2 and t.removed == [dart2]
    assert t.follow(rows) == []

    changes = t.follow(rows + [_row(9, "S4", 3)])
    assert _kinds(changes) == [("added", 9)]
    added = changes[0][1]
    assert added["tip"] is None and added["score"] == 4 and added["ordinal"] == 3
    assert added["segment"] == "S4" and added["forced"] is True
    assert added["yolo_confidence"] == 0.0 and added["confidence"] == 0.0
    assert added["geo_agrees"] is True and added["classification"] is None
    assert added["yolo_class"] == "typed"

    full = [_row(1, "S20", 1), _row(2, "S13", 2), _row(3, "S5", 3)]
    assert _kinds(t.follow(full)) == [("removed", 9), ("restored", 2)]
    assert _ids(t) == [(1, 1, 1), (2, 2, 2), (3, 3, 3)]
    assert t.confirmed[2] is dart2

    full[2] = _row(3, "T5", 3)
    dart3 = t.confirmed[3]
    assert t.follow(full) == [("changed", dart3)]
    assert dart3["segment"] == "T5" and dart3["score"] == 15
    assert t.confirmed[3] is dart3


def test_follow_takes_a_miss_from_the_record():
    t = _recorded_tracker()
    t.follow([_row(1, "MISS", 1), _row(2, "S13", 2), _row(3, "S5", 3)])
    assert t.confirmed[1]["score"] == 0 and t.confirmed[1]["label"] == "Miss → 0"


def test_follow_applies_a_delete_and_an_add_in_one_read():
    t = _recorded_tracker()
    changes = t.follow([_row(1, "S20", 1), _row(3, "S5", 2), _row(9, "S4", 3)])
    assert t.count == 3
    assert _kinds(changes) == [("removed", 2), ("added", 9)]
    assert _ids(t) == [(1, 1, 1), (2, 2, 3), (3, 3, 9)]


def test_follow_keeps_a_dart_without_a_record_id():
    t = _tracker()
    t.force({"tip": (100, 100), "segment": "S1"})
    t.force({"tip": (200, 100), "segment": "S2", "dart_id": 2})
    kept = t.confirmed[1]
    changes = t.follow([_row(5, "S3", 1)])
    assert _kinds(changes) == [("removed", 2), ("added", 5)]
    assert [d.get("dart_id") for d in t.confirmed.values()] == [5, None]
    assert t.confirmed[2] is kept and kept["ordinal"] == 2


def test_follow_without_a_difference_keeps_candidates_settling():
    t = _tracker()
    t.force({"tip": (100, 100), "segment": "S20", "dart_id": 1})
    new = {"tip": (300, 300)}
    assert _run(t, [[new]] * 3) == []
    assert t.follow([_row(1, "S20", 1)]) == []
    assert _run(t, [[new]]) == [(2, (300, 300))]


def test_follow_that_removes_a_dart_makes_candidates_settle_afresh():
    t = _tracker()
    t.force({"tip": (100, 100), "segment": "S20", "dart_id": 1})
    new = {"tip": (300, 300)}
    _run(t, [[new]] * 3)
    t.follow([])
    assert _run(t, [[new]] * 3) == [] and _run(t, [[new]]) == [(1, (300, 300))]


def _detector(tracker):
    from dartscorer.yolo_detector import YOLODartDetector
    d = YOLODartDetector.__new__(YOLODartDetector)
    d.tip_model = True
    d.tracker = tracker
    d.board_center = None
    return d


def test_force_dart_skips_a_removed_spot():
    import numpy as np
    t = _tracker()
    t.force({"tip": (100, 100)})
    t.remove(1)
    d = _detector(t)
    d._tip_detections = lambda frame, conf: [{"tip": (101, 100), "yolo_confidence": 0.9}]
    assert d.force_dart(np.zeros((400, 400, 3), np.uint8)) is None
    assert t.count == 0


def test_debug_drawing_skips_an_ignored_box():
    import numpy as np
    t = _tracker()
    t.force({"tip": (100, 100)})
    t.force({"tip": None})
    t.remove(2)
    t.remove(1)
    d = _detector(t)
    frame = np.zeros((300, 300, 3), np.uint8)
    drawn = d.get_debug_frame(frame, [{"tip": (101, 100)}])
    assert np.array_equal(drawn, d.get_debug_frame(frame, []))
    assert not np.array_equal(d.get_debug_frame(frame, [{"tip": (200, 200)}]), drawn)


def test_a_box_belongs_to_the_scored_dart_when_that_is_at_least_as_near():
    t = _tracker()
    t.confirmed = {1: {"tip": (100, 100)}, 2: {"tip": None}}
    t.removed = [{"tip": None}, {"tip": (110, 100)}]
    assert not t.ignores({"tip": (101, 100)})     # nearer the scored dart
    assert not t.ignores({"tip": (105, 100)})     # as near: the dart's
    assert t.ignores({"tip": (108, 100)})         # nearer the removed place
    assert not t.ignores({"tip": (130, 100)})     # near neither
    t.confirmed = {1: {"tip": None}}
    assert t.ignores({"tip": (101, 100)})


def test_removed_seen_dart_counts_only_darts_the_model_found():
    t = _tracker()
    assert not t.removed_seen_dart
    t.removed = [{"tip": None, "forced": True}]
    assert not t.removed_seen_dart
    t.removed.append({"tip": (1, 1)})
    assert t.removed_seen_dart


def test_visible_counts_scored_darts_found_in_the_detections():
    t = _tracker()
    t.force({"tip": (100, 100)})
    t.force({"tip": (105, 100)})
    t.force({"tip": None})
    assert t.placed == 2
    assert t.visible([]) == 0
    assert t.visible([_det(102, 100)]) == 1          # one box serves one dart
    assert t.visible([_det(100, 100), _det(106, 100), _det(400, 400)]) == 2


def test_visible_does_not_count_the_box_of_a_removed_dart():
    t = _tracker()
    t.force({"tip": (100, 100)})
    t.force({"tip": (111, 100)})
    t.remove(2)
    assert t.placed == 1
    assert t.visible([_det(111, 100)]) == 0
    assert t.visible([_det(100, 100), _det(111, 100)]) == 1
