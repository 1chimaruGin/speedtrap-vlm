"""data/build_comma2k19.py on a synthetic segment in the raw comma2k19 layout: signal units and signs,
keyframes, answers about now and the next 3 seconds, the vehicle ahead from radar, and the split.
Then utils.metrics.Comma2k19Scorer, which scores those answers."""
import json
import math

import numpy as np
import pytest

from data import build_comma2k19 as c2k
from utils.metrics import BehaviorScorer, Comma2k19Scorer

DRIVE = "99c94dc769b5d96e_2018-05-01--08-13-53"


def save(folder, t, value):
    """processed_log signals: numpy files named t and value, without an extension."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, arr in (("t", t), ("value", value)):
        with open(folder / name, "wb") as f:
            np.save(f, np.asarray(arr))


def matrix_to_quat(m):
    """Rotation matrices (N, 3, 3) -> Hamilton quaternions [w, x, y, z] (all rotations here have w > 0)."""
    w = np.sqrt(1 + m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]) / 2
    return np.stack([w, (m[:, 2, 1] - m[:, 1, 2]) / (4 * w), (m[:, 0, 2] - m[:, 2, 0]) / (4 * w),
                     (m[:, 1, 0] - m[:, 0, 1]) / (4 * w)], -1)


def camera_pose(compass_heading, lat_deg=37.4, lon_deg=-122.1):
    """frame_orientations and frame_positions for a camera at one place, facing the given compass
    headings (rad, clockwise from north), level with the road."""
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    north = np.array([-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)])
    east = np.array([-math.sin(lon), math.cos(lon), 0.0])
    down = np.cross(north, east)  # north x east = down (NED)
    h = np.asarray(compass_heading)[:, None]
    forward, right = np.cos(h) * north + np.sin(h) * east, -np.sin(h) * north + np.cos(h) * east
    m = np.stack([forward, right, np.broadcast_to(down, forward.shape)], -1)  # columns: camera axes in ECEF
    position = 6.371e6 * np.array([math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)])
    return matrix_to_quat(m), np.broadcast_to(position, forward.shape).copy()


def test_heading_from_pose_is_left_positive():
    q, p = camera_pose(np.array([0.0, 0.1, 0.2, 3.1, -3.1]))  # turning right (clockwise), across ±pi
    heading = c2k.heading_from_pose(q, p)
    assert np.allclose(heading[:3], [0.0, -0.1, -0.2], atol=1e-9)
    assert heading[4] - heading[3] == pytest.approx(-(2 * math.pi - 6.2), abs=1e-9)  # unwrapped, no jump


@pytest.fixture
def segment(tmp_path):
    """60 s at 25 m/s, braking to 15 m/s from 40 s to 45 s, turning right (pose) at 0.05 rad/s,
    steering wheel 30° to the right, and a car 30 m ahead closing at 2 m/s. Boot clock starts at 1000 s."""
    seg = tmp_path / "Chunk_3" / DRIVE / "7"
    t0 = 1000.0
    (seg / "global_pose").mkdir(parents=True)
    frame_t = np.arange(1200) / 20
    q, p = camera_pose(0.05 * frame_t)  # clockwise from north: a right turn
    for name, arr in (("frame_times", t0 + frame_t), ("frame_orientations", q), ("frame_positions", p)):
        with open(seg / "global_pose" / name, "wb") as f:
            np.save(f, arr)
    (seg / "video.hevc").write_bytes(b"")
    log = seg / "processed_log"
    t = t0 + np.arange(0, 60, 0.01)
    speed = np.where(t - t0 < 40, 25.0, np.where(t - t0 < 45, 25.0 - 2.0 * (t - t0 - 40), 15.0))
    save(log / "CAN/speed", t, speed[:, None])
    save(log / "CAN/steering_angle", t, np.full_like(t, -30.0))
    tr = t0 + np.arange(0, 60, 0.05)
    d = 30.0 - 2.0 * (tr - t0) / 10  # 30 m closing to 18 m over the minute
    radar = np.stack([d, np.zeros_like(tr), np.full_like(tr, -2.0), np.full_like(tr, np.nan), np.full_like(tr, np.nan),
                      np.full_like(tr, 1072.0), np.zeros_like(tr)], 1)
    # 60 m ahead, in the (curved) lane, not moving: a sign or a bridge, not a vehicle
    sign = np.array([[60.0, -0.002 * 60 * 60 / 2, -25.0, np.nan, np.nan, 1073.0, 0.0]])
    save(log / "CAN/radar", np.concatenate([tr, tr]), np.concatenate([radar, np.repeat(sign, len(tr), 0)]))
    return c2k.Segment(seg)


def test_signals_have_nuscenes_units_and_signs(segment):
    t = 1010.0
    assert segment.car == "Civic" and segment.drive == DRIVE and segment.name == "7"
    assert segment.speed_at(t) * 3.6 == pytest.approx(90.0)
    assert segment.yaw_rate_at(t) == pytest.approx(-0.05)  # turning right: negative, as in nuScenes
    assert segment.steer_at(t) == pytest.approx(math.radians(-30.0))
    assert segment.accel_at(1042.0) == pytest.approx(-2.0)
    assert segment.accel_at(t) == pytest.approx(0.0)


def test_keyframes_every_2_s_with_3_s_margins(segment):
    frames = c2k.keyframes(segment)
    times = segment.frame_times[frames] - 1000.0
    assert np.allclose(np.diff(frames), 40)
    assert times[0] == pytest.approx(3.0) and times[-1] == pytest.approx(55.0)  # signals end at 59.99 s
    assert len(frames) == 27


def test_answers_about_now_and_the_next_3_seconds(segment):
    assert c2k.behavior_now(segment, 1010.0) == \
        "The ego vehicle is slightly steering to the right. The ego vehicle is driving fast."
    assert BehaviorScorer.parse(c2k.behavior_now(segment, 1010.0)) == ("slightly steering to the right", "driving fast")
    # 0.05 rad/s for 3 s = 0.15 rad of heading: a slight turn
    assert c2k.action_next(segment, 1010.0) == "The ego vehicle will keep its speed and turn slightly right."
    assert c2k.action_next(segment, 1039.0) == "The ego vehicle will slow down and turn slightly right."


def test_the_vehicle_ahead_ignores_far_stationary_returns(segment):
    lead = segment.lead_at(1010.0)
    assert lead.address == 1072 and lead.distance == pytest.approx(28.0, abs=0.1)
    assert c2k.lead_now(lead) == "Yes, about 30 meters ahead."
    assert segment.same_track_at(lead, 1010.0, 1013.0) == pytest.approx(27.4, abs=0.1)
    assert c2k.gap_next(28.0, 27.4) == "It will stay about the same."
    assert c2k.gap_next(28.0, 20.0) == "It will get smaller."
    assert c2k.lead_now(None) == "No."


def test_classes():
    assert [c2k.speed_class(v) for v in (0, 20, 45, 80, 120)] == \
        ["not moving", "driving slowly", "driving with normal speed", "driving fast", "driving very fast"]
    assert [c2k.steer_class(y) for y in (0.1, 0.05, 0.0, -0.05, -0.1)] == BehaviorScorer.STEER


def test_records_are_in_the_dataset_format(segment):
    recs = c2k.segment_records(segment)
    assert len({r["keyframe"] for r in recs}) == 27
    r = recs[0]
    assert r["images"] == [f"CAM_FRONT/{DRIVE}/7/0060.jpg"] and r["scene"] == DRIVE
    assert set(r["can"]) == {"speed_kmh", "accel", "yaw_rate", "steer", "history"}
    assert r["can"]["history"]["dt"] == c2k.HISTORY_DT and len(r["can"]["history"]["speed_kmh"]) == 6
    kinds = {(x["category"], x["texts"][0]["user"]) for x in recs if x["keyframe"] == r["keyframe"]}
    assert kinds == {("behavior", c2k.Q_BEHAVIOR_NOW), ("prediction", c2k.Q_ACTION_NEXT),
                     ("perception", c2k.Q_LEAD_NOW), ("prediction", c2k.Q_GAP_NEXT)}
    json.dumps(recs)  # plain JSON types only


def test_split_is_by_drive_and_per_car():
    drives = [f"{c2k.RAV4}_2018-0{i}" for i in range(1, 10)] + [f"99c94dc769b5d96e_2018-{i:02d}" for i in range(1, 31)]
    val = c2k.split_drives(drives, 0.1, seed=0)
    assert sum(d.startswith(c2k.RAV4) for d in val) == 1 and len(val) == 4
    assert val == c2k.split_drives(list(reversed(drives)), 0.1, seed=0)  # order does not matter


# ---------------------------------------------------------------------------- Comma2k19Scorer
def row(kind, reference, prediction):
    question = {v: k for k, v in Comma2k19Scorer.KINDS.items()}[kind]
    return {"question": question, "reference": reference, "prediction": prediction, "kind": kind}


def test_scorer_knows_every_question_and_answer_the_builder_writes(segment):
    assert set(Comma2k19Scorer.KINDS) == {c2k.Q_BEHAVIOR_NOW, c2k.Q_LEAD_NOW, c2k.Q_ACTION_NEXT, c2k.Q_GAP_NEXT}
    records = c2k.segment_records(segment)
    rows = [{"question": r["texts"][0]["user"], "reference": r["texts"][0]["assistant"],
             "prediction": r["texts"][0]["assistant"], **Comma2k19Scorer().row_extras(r)} for r in records]
    assert {r["kind"] for r in rows} == set(Comma2k19Scorer.KINDS.values())
    for r in rows:  # every answer the builder writes parses
        if r["kind"] == "action_next":
            assert None not in Comma2k19Scorer.parse_action(r["reference"])
        elif r["kind"] == "lead_now":
            assert Comma2k19Scorer.parse_lead(r["reference"])[0] is not None
        elif r["kind"] == "gap_next":
            assert Comma2k19Scorer.parse_gap(r["reference"]) is not None
    scores = Comma2k19Scorer().score(rows)  # answering with the references scores 1 everywhere
    assert all(scores[k] == 1.0 for k in scores if k.endswith(("accuracy", "exact_match", "macro_recall")))
    # the builder's answer classes for gaps and lead distances
    assert [Comma2k19Scorer.parse_gap(c2k.gap_next(30, d)) for d in (25, 30, 35)] == Comma2k19Scorer.GAP
    assert Comma2k19Scorer.parse_lead(c2k.lead_now(c2k.Lead(42.0, 7))) == (True, 40.0)


def test_parse_answers():
    assert Comma2k19Scorer.parse_action("The ego vehicle will slow down and turn slightly left.") == \
        ("slow down", "turn slightly left")
    assert Comma2k19Scorer.parse_action("The ego vehicle will keep its speed and turn left.") == ("keep its speed", "turn left")
    assert Comma2k19Scorer.parse_action("No idea.") == (None, None)
    assert Comma2k19Scorer.parse_lead("Yes, about 35 meters ahead.") == (True, 35.0)
    assert Comma2k19Scorer.parse_lead("Yes.") == (True, None)
    assert Comma2k19Scorer.parse_lead("No.") == (False, None)
    assert Comma2k19Scorer.parse_lead("Maybe.") == (None, None)
    assert Comma2k19Scorer.parse_gap("It will stay about the same.") == "stay about the same"


def test_scores_per_kind_with_majority_baselines():
    keep = "The ego vehicle will keep its speed and go straight."
    slow = "The ego vehicle will slow down and go straight."
    rows = [row("action_next", keep, keep), row("action_next", keep, keep), row("action_next", keep, keep),
            row("action_next", slow, keep),  # a model that always says "keep its speed"
            row("lead_now", "Yes, about 30 meters ahead.", "Yes, about 45 meters ahead."),
            row("lead_now", "Yes, about 20 meters ahead.", "Yes, about 20 meters ahead."),
            row("lead_now", "No.", "Yes, about 60 meters ahead."),
            row("gap_next", "It will get smaller.", "It will get smaller."),
            row("behavior_now", "The ego vehicle is going straight. The ego vehicle is driving fast.",
                "The ego vehicle is going straight. The ego vehicle is driving very fast.")]
    s = Comma2k19Scorer().score(rows)
    assert s["questions_by_kind"] == {"behavior_now": 1, "lead_now": 3, "action_next": 4, "gap_next": 1}
    assert s["action_next_speed_accuracy"] == 0.75 == s["action_next_speed_majority_baseline"]
    assert s["action_next_speed_macro_recall"] == 0.5  # keep: 3/3, slow down: 0/1
    assert s["action_next_turn_accuracy"] == 1.0
    assert s["lead_now_accuracy"] == pytest.approx(2 / 3)
    assert s["lead_now_distance_mae_m"] == 7.5 and s["lead_now_distance_within_10m"] == 0.5
    assert s["gap_next_accuracy"] == 1.0
    assert (s["behavior_now_steering_accuracy"], s["behavior_now_speed_accuracy"]) == (1.0, 0.0)
    assert s["now_exact_match"] == 0.25 and s["next_exact_match"] == 0.8


def test_select_spreads_keyframes_over_val():
    records = [{"keyframe": f"kf{i:03d}", "texts": [{"user": q}]} for i in range(100) for q in Comma2k19Scorer.KINDS]
    records.append({"keyframe": "kf000", "texts": [{"user": "Some other question?"}]})
    picked = Comma2k19Scorer(keyframes=10).select(records)
    assert sorted({r["keyframe"] for r in picked}) == [f"kf{i:03d}" for i in range(0, 100, 10)]
    assert len(picked) == 40
    assert len(Comma2k19Scorer(keyframes=0).select(records)) == 400


def test_comma2k19_configs_and_eval_category():
    from eval import Evaluator
    from train import parse_args

    for name in ("image_can", "image_can_hist", "image_only"):
        args = parse_args(["--config", f"configs/comma2k19/{name}.yaml"])
        assert (args.experiment, args.data.as_posix(), args.size) == (name, "storage/comma2k19", (512, 384))
        assert args.questions_per_keyframe == 0 and args.batch_size * args.grad_accum == 8
    scorer = Evaluator.make_scorer("comma2k19", "val.jsonl", keyframes=50)
    assert isinstance(scorer, Comma2k19Scorer) and scorer.keyframes == 50
