"""Answer scoring: exact match, behavior parsing, and the DriveLM-style tags and scores."""
import pytest

from utils import BehaviorScorer, DriveLMScorer, ExactMatchScorer


def rows(*pairs):
    return [{"reference": r, "prediction": p} for r, p in pairs]


def test_exact_match_ignores_case_and_spacing():
    assert ExactMatchScorer.exact_match(rows(("Go straight.", "go   straight."), ("Yes.", "No."))) == 0.5
    assert ExactMatchScorer.exact_match([]) == 0.0


@pytest.mark.parametrize("text, expected", [
    ("The ego vehicle is slightly steering to the left. The ego vehicle is driving fast.",
     ("slightly steering to the left", "driving fast")),
    ("The ego vehicle is steering to the left. The ego vehicle is driving very fast.",
     ("steering to the left", "driving very fast")),
    ("The ego vehicle is going straight. The ego vehicle is not moving.", ("going straight", "not moving")),
    ("I am not sure.", (None, None)),
])
def test_behavior_parse(text, expected):
    assert BehaviorScorer.parse(text) == expected


def test_behavior_score():
    ref = "The ego vehicle is going straight. The ego vehicle is driving fast."
    scores = BehaviorScorer().score(rows(
        (ref, ref),
        (ref, "The ego vehicle is going straight. The ego vehicle is driving very fast."),  # speed one class off
        (ref, "The ego vehicle is steering to the right. The ego vehicle is not moving."),  # both wrong
        (ref, "gibberish"),
    ))
    assert scores["exact_match"] == 0.25
    assert scores["steering_accuracy"] == 0.5
    assert scores["speed_accuracy"] == 0.25
    assert scores["unparsed"] == 1
    assert scores["speed_within_one_class"] == 0.5


REF_OBJECTS = "<c1,CAM_FRONT,1088.3,497.5> and <c2,CAM_BACK,864.2,468.3>"


@pytest.mark.parametrize("answer, expected", [
    (REF_OBJECTS, 1.0),
    ("<c1,CAM_FRONT,1090.0,500.0> and <c2,CAM_BACK,870.0,470.0>", 1.0),  # within 16 px (L1)
    ("<c1,CAM_FRONT,1098.3,503.5>", 0.0),  # 10 + 6 = 16 px: not under the threshold
    ("<c1,CAM_FRONT,1088.3,497.5>", 2 / 3),  # precision 1, recall 0.5
    ("no objects", 0.0),
])
def test_match_f1(answer, expected):
    assert DriveLMScorer.match_f1(answer, REF_OBJECTS) == pytest.approx(expected, abs=1e-6)


def test_match_f1_matches_each_reference_point_once():
    duplicate = "<c1,CAM_FRONT,1088.3,497.5> <c1,CAM_FRONT,1088.3,497.5>"
    assert DriveLMScorer.match_f1(duplicate, "<c1,CAM_FRONT,1088.3,497.5>") == pytest.approx(2 / 3, abs=1e-6)


def raw_qa():
    """One scene with one keyframe, shaped like DriveLM's v1_1 QA file."""
    loc1, loc2 = "<c1,CAM_FRONT,1088.3,497.5>", "<c2,CAM_BACK,864.2,468.3>"
    return {"scene-1": {"key_frames": {"kf1": {
        "key_object_infos": {loc1: {"Visual_description": "Red car."}, loc2: {"Visual_description": "White truck."}},
        "QA": {
            "perception": [{"Q": "What are objects to the front?", "A": "A red car."},
                           {"Q": "What are the important objects?", "A": "A red car and a white truck."},
                           {"Q": "What is the moving status of object c1?", "A": "Going ahead."},
                           {"Q": "What is the moving status of object c2?", "A": "Stopped."}],
            "prediction": [{"Q": "What object should be noticed?", "A": f"Firstly notice {loc1}, then {loc2}."},
                           {"Q": "Would c1 be in the moving direction?", "A": "Yes."}],
            "planning": [{"Q": "What actions could the ego vehicle take based on c1?", "A": "Keep going."},
                         {"Q": "What actions could the ego vehicle take based on c2?", "A": "Keep going."},
                         {"Q": "In this scenario, what are safe actions to take for the ego vehicle?", "A": "Brake."}],
            "behavior": [{"Q": "Predict the behavior of the ego vehicle.", "A": "The ego vehicle is going straight."}],
        }}}}}


def test_tag_questions_follows_the_challenge_rules():
    tags = DriveLMScorer.tag_questions(raw_qa())
    assert tags == {
        "kf1_perception_1": [2],        # first answer naming every important object
        "kf1_perception_2": [0],        # first moving-status question
        "kf1_prediction_0": [3, 0],     # lists every object; also the first answer containing "no" ("notice")
        "kf1_planning_0": [1],          # first "what actions" question only
        "kf1_planning_2": [1],          # safe actions
        "kf1_behavior_0": [0],
    }
    assert DriveLMScorer.tag_questions(raw_qa(), keyframes={"other"}) == {}


def test_drivelm_score_groups_by_tag():
    pytest.importorskip("pycocoevalcap")
    scorer = DriveLMScorer("unused", "unused")
    obj = "<c1,CAM_FRONT,1088.3,497.5>"
    scores = scorer.score([
        {"category": "behavior", "tags": [0], "reference": "Going straight.", "prediction": "Going straight."},
        {"category": "perception", "tags": [0], "reference": "Going ahead.", "prediction": "Stopped."},
        {"category": "perception", "tags": [2], "reference": "A red car in front.", "prediction": "A red car in front."},
        {"category": "prediction", "tags": [3], "reference": obj, "prediction": obj},
        {"category": "planning", "tags": [1], "reference": "Keep going.", "prediction": "Keep going."},
    ])
    assert scores["questions_by_tag"] == {"accuracy": 2, "gpt": 1, "language": 1, "match": 1}
    assert scores["accuracy"] == 0.5
    assert scores["accuracy_by_kind"] == {"behavior": 1.0, "moving_status": 0.0}
    assert scores["match_f1"] == pytest.approx(100.0, abs=1e-4)
    assert set(scores["language"]) == {"BLEU-1", "BLEU-2", "BLEU-3", "BLEU-4", "ROUGE-L", "CIDEr"}
    assert scores["language"]["ROUGE-L"] == pytest.approx(1.0)
