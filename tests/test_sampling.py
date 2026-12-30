"""Per-epoch question sampling, the resumable epoch order, and the learning-rate schedule."""
import math

import pytest

from data.dataset import sample_questions
from train import EpochSampler, warmup_cosine

# one keyframe: 40 perception, 30 prediction, 20 planning questions and 1 behavior question
BY_CAT = {"perception": list(range(0, 40)), "prediction": list(range(40, 70)),
          "planning": list(range(70, 90)), "behavior": [90]}


def test_cap_and_even_spread():
    picked = sample_questions(BY_CAT, cap=16, epoch=0, key="0-kf")
    assert sum(len(v) for v in picked.values()) == 16
    assert len(picked["behavior"]) == 1  # all it has
    assert sorted(len(picked[c]) for c in ("perception", "prediction", "planning")) == [5, 5, 5]


def test_same_key_same_choice_new_epoch_new_questions():
    assert sample_questions(BY_CAT, 16, 0, "0-kf") == sample_questions(BY_CAT, 16, 0, "0-kf")
    e0, e1 = sample_questions(BY_CAT, 16, 0, "0-kf"), sample_questions(BY_CAT, 16, 1, "0-kf")
    assert not set(e0["perception"]) & set(e1["perception"])


def test_a_category_is_used_up_before_repeating():
    seen = []
    for epoch in range(8):  # quota 5 per epoch over 40 perception questions = 8 epochs
        seen += sample_questions(BY_CAT, 16, epoch, "0-kf")["perception"]
    assert sorted(seen) == BY_CAT["perception"]


def test_cap_larger_than_keyframe_keeps_everything():
    small = {"perception": [0, 1], "behavior": [2]}
    assert sample_questions(small, 16, 0, "k") == {"perception": [0, 1], "behavior": [2]}


def test_epoch_sampler_resume_replays_the_rest_of_the_order():
    s = EpochSampler(100, seed=3)
    s.set(epoch=2)
    full = list(s)
    s.set(epoch=2, skip=37)
    assert list(s) == full[37:] and len(s) == 63
    s.set(epoch=3)
    assert list(s) != full


def test_warmup_cosine():
    f = warmup_cosine(warmup=10, total=110, floor=0.1)
    assert f(0) == pytest.approx(0.1) and f(9) == pytest.approx(1.0)
    assert f(60) == pytest.approx(0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 0.5)))
    assert f(110) == pytest.approx(0.1) and f(500) == pytest.approx(0.1)
