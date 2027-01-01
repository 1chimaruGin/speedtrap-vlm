"""DriveLMDataset with the real Qwen3.5 processor on two synthetic keyframes: the prompt, the CAN
placeholders, answer-only labels, packing and the normalized CAN vector."""
import json

import pytest
import torch
from PIL import Image

from data import CAN_TOKEN, IGNORE_INDEX, DriveLMDataset

pytestmark = pytest.mark.network

CAMS = ["CAM_FRONT", "CAM_BACK"]
STATS = {"mean": {"speed_kmh": 20.0, "accel": 0.0, "yaw_rate": 0.0, "steer": 0.0},
         "std": {"speed_kmh": 10.0, "accel": 1.0, "yaw_rate": 0.1, "steer": 0.5}}


def can(speed):
    return {"speed_kmh": speed, "accel": 0.5, "yaw_rate": 0.01, "steer": -0.1,
            "history": {"dt": [-1.0, -0.5], "speed_kmh": [None, speed - 1], "accel": [None, 0.4]}}


@pytest.fixture
def split(tmp_path):
    """val.jsonl with 2 keyframes (3 questions each) and 64x64 camera images."""
    lines = []
    for k, (kf, scene, speed) in enumerate([("kfA", "scene-1", 30.0), ("kfB", "scene-2", 10.0)]):
        images = []
        for cam in CAMS:
            (tmp_path / cam).mkdir(exist_ok=True)
            Image.new("RGB", (64, 64), (40 * k, 80, 120)).save(tmp_path / cam / f"{kf}.jpg")
            images.append(f"{cam}/{kf}.jpg")
        qa = [("behavior", "Predict the behavior of the ego vehicle.", "The ego vehicle is going straight."),
              ("perception", "What is in front?", "A red car."),
              ("planning", "What should the ego vehicle do?", "Keep going.")]
        for i, (cat, q, a) in enumerate(qa):
            lines.append({"id": f"{kf}_{cat}_{i}", "images": images, "can": can(speed), "scene": scene,
                          "keyframe": kf, "category": cat, "texts": [{"user": q, "assistant": a}]})
    path = tmp_path / "val.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in lines))
    return path


def make(split, processor, **kw):
    proc, can_id = processor
    return DriveLMDataset(split, split.parent, proc, can_stats=STATS, image_size=(64, 64), cameras=CAMS,
                          can_token_id=can_id, **kw)


def decoded_answer(ds, item):
    return ds.tok.decode(item["input_ids"][item["labels"] != IGNORE_INDEX])


def test_image_can_prompt_and_labels(split, qwen_processor):
    ds = make(split, qwen_processor, experiment="image_can", n_can_tokens=4)
    assert len(ds) == 6
    item = ds[0]
    text = ds.tok.decode(item["input_ids"])
    assert text.count(CAN_TOKEN) == 4
    assert "CAM_FRONT: " in text and "CAM_BACK: " in text
    assert "<think>\n\n</think>" in text  # thinking off, as at inference
    image_id = ds.tok.convert_tokens_to_ids("<|image_pad|>")
    assert (item["input_ids"] == image_id).sum().item() == 2 * 4  # 2 cameras x (64/32)^2 tokens
    assert item["image_grid_thw"].tolist() == [[1, 4, 4], [1, 4, 4]]
    assert decoded_answer(ds, item).strip() == "The ego vehicle is going straight.<|im_end|>"


def test_can_text_writes_the_numbers_into_the_prompt(split, qwen_processor):
    ds = make(split, qwen_processor, experiment="can_text")
    text = ds.tok.decode(ds[0]["input_ids"])
    assert "Vehicle state: speed 30.0 km/h" in text and CAN_TOKEN not in text
    assert "can_values" not in ds[0]


def test_can_only_has_no_images(split, qwen_processor):
    ds = make(split, qwen_processor, experiment="can_only", n_can_tokens=4)
    item = ds[0]
    assert "pixel_values" not in item
    assert "<|image_pad|>" not in ds.tok.decode(item["input_ids"])


def test_packing_labels_every_answer(split, qwen_processor):
    ds = make(split, qwen_processor, experiment="image_can", n_can_tokens=4, pack=8)
    assert len(ds) == 2  # one pack per keyframe
    item = ds[0]
    assert item["n_questions"] == 3
    answers = decoded_answer(ds, item)
    for a in ("The ego vehicle is going straight.", "A red car.", "Keep going."):
        assert a in answers
    image_id = ds.tok.convert_tokens_to_ids("<|image_pad|>")
    assert (item["input_ids"] == image_id).sum().item() == 8  # images appear once per pack


def test_can_vector_with_history(split, qwen_processor):
    ds = make(split, qwen_processor, experiment="image_can_hist", n_can_tokens=4)
    assert ds.n_can_inputs == 4 + 2 * 3
    values, present = ds.can_tensor(can(30.0))
    assert present and values.shape == (10,)
    assert values[0].item() == pytest.approx(1.0)  # (30 - 20) / 10
    assert values[4:7].tolist() == [0.0, 0.0, 0.0]  # missing history step: zeros, valid = 0
    assert values[7:].tolist() == pytest.approx([0.9, 0.4, 1.0])
    values, present = ds.can_tensor(None)
    assert not present and torch.equal(values, torch.zeros(10))


# ---------------------------------------------------------------- inference on raw inputs
def predictor(qwen_processor, experiment):
    from inference import Predictor

    proc, _ = qwen_processor
    config = {"experiment": experiment, "image_size": "64x64", "cameras": CAMS, "can_tokens": 4,
              "can_inputs": 4 if experiment in ("image_can", "can_only") else 0, "can_stats": STATS}
    return Predictor(config, proc)


@pytest.mark.parametrize("experiment", ["image_can", "can_text", "can_only", "image_only"])
def test_predictor_builds_the_training_prompt(split, qwen_processor, experiment):
    """Raw inputs (images, CAN, question) give exactly the prompt and CAN vector training used."""
    from inference import Sample

    ds = make(split, qwen_processor, experiment=experiment, n_can_tokens=4)
    p = predictor(qwen_processor, experiment)
    r = ds.record(0)
    cams, ims = ds._images(r) if ds.exp.use_images else ([], [])
    sample = Sample(r["texts"][0]["user"], images=dict(zip(cams, ims, strict=True)), can=r["can"])
    assert p.prompt(sample) == ds.prompt_text(r, cams)
    assert [im.size for im in p.images(sample)] == [im.size for im in ims]
    if ds.exp.can_mode == "tensor":
        assert torch.equal(p.can(sample)[0], ds.can_tensor(r["can"])[0])


def test_predictor_resizes_images_and_needs_every_camera(qwen_processor):
    from inference import Sample

    p = predictor(qwen_processor, "image_can")
    big = Image.new("RGB", (1600, 900))
    assert [im.size for im in p.images(Sample("q", images={c: big for c in CAMS}))] == [(64, 64)] * 2
    with pytest.raises(ValueError, match="CAM_BACK"):
        p.images(Sample("q", images={"CAM_FRONT": big}))
    assert p.can(Sample("q"))[1] is False  # no CAN: the encoder's "missing" vectors
