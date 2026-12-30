"""CAN helpers: vector length, the text form, and the can_swapped donor map."""
from data import CAN_FIELDS, can_sentence, n_can_inputs, swap_map

CAN = {"speed_kmh": 25.97, "accel": -0.1035, "yaw_rate": -0.0326, "steer": -0.171,
       "history": {"dt": [-3.0, -2.5, -2.0, -1.5, -1.0, -0.5],
                   "speed_kmh": [21.5, None, 25.2, 25.7, 25.8, 25.9],
                   "accel": [1.43, None, 0.54, 0.07, -0.05, -0.13]}}


def test_n_can_inputs():
    assert n_can_inputs() == len(CAN_FIELDS) == 4
    assert n_can_inputs(6) == 4 + 6 * 3  # speed, accel, valid per history step


def test_can_sentence_without_history():
    s = can_sentence(CAN)
    assert s.startswith("Vehicle state: speed 26.0 km/h")
    assert "steering angle -0.171 rad" in s
    assert "last" not in s


def test_can_sentence_with_history_marks_missing_steps():
    s = can_sentence(CAN, history=True)
    assert "Speed over the last 3 s, oldest first: 21.5, n/a, 25.2" in s


def test_can_sentence_missing():
    assert can_sentence(None) == "Vehicle state: unavailable."


def test_swap_map_never_uses_the_same_scene_and_is_fixed_by_seed():
    keyframes = [f"kf{i}" for i in range(30)]
    scene_of = {kf: f"scene{i // 3}" for i, kf in enumerate(keyframes)}  # 3 keyframes per scene
    a, b = swap_map(keyframes, scene_of, seed=7), swap_map(keyframes, scene_of, seed=7)
    assert a == b
    assert set(a) == set(keyframes)
    assert all(scene_of[donor] != scene_of[kf] for kf, donor in a.items())
    assert swap_map(keyframes, scene_of, seed=8) != a
