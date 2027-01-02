"""scripts/export_model.py on a fake run with the tiny Qwen3.5: the weights survive the trip to
model.safetensors and back, config.json has what inference needs, and the model card has the scores."""
import importlib.util
import json
from pathlib import Path

import pytest
import torch

from inference import FORMAT, model_config
from models import EXPORT_FILE, SpeedtrapVLM, pack_export, unpack_export
from tests.conftest import TINY_CAN_TOKEN

ROOT = Path(__file__).resolve().parents[1]
CAMS = ["CAM_FRONT", "CAM_BACK"]
STATS = {"fields": ["speed_kmh", "accel", "yaw_rate", "steer"],
         "mean": {"speed_kmh": 20.0, "accel": 0.0, "yaw_rate": 0.0, "steer": 0.0},
         "std": {"speed_kmh": 10.0, "accel": 1.0, "yaw_rate": 0.1, "steer": 0.5}}


@pytest.fixture(scope="module")
def export_model():
    spec = importlib.util.spec_from_file_location("export_model", ROOT / "scripts/export_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build(tiny_qwen_dir, can_inputs=4):
    return SpeedtrapVLM.build(model_id=str(tiny_qwen_dir), lora_r=4, can_inputs=can_inputs, can_tokens=4,
                              can_token_id=TINY_CAN_TOKEN, gradient_checkpointing=False, device="cpu")


@pytest.fixture
def run(tmp_path, tiny_qwen_dir):
    """A run folder as train.py leaves it: config.json, two checkpoints, eval results."""
    torch.manual_seed(0)
    vlm = build(tiny_qwen_dir)
    with torch.no_grad():
        for p in vlm.llm.lora_parameters():
            p.add_(0.01)
    run = tmp_path / "image_can_test"
    for step in ("step_000005", "step_000010"):
        (run / step).mkdir(parents=True)
        vlm.save(run / step)
    args = {"experiment": "image_can", "model": str(tiny_qwen_dir), "image_size": "64x64", "cameras": "all",
            "lora_r": 4, "no_train_projector": False, "can_tokens": 4, "epochs": 2.0, "data": "unused"}
    (run / "config.json").write_text(json.dumps({"args": args, "can_stats": STATS, "can_inputs": 4,
                                                 "data_manifest": {"cameras": CAMS}}))
    (run / "eval_behavior.json").write_text(json.dumps({"exact_match": 0.74, "speed_accuracy": 0.82,
                                                        "steering_accuracy": 0.91}))
    (run / "eval_drivelm.json").write_text(json.dumps({"accuracy": 0.89, "match_f1": 31.68,
                                                       "language": {"CIDEr": 0.237}}))
    return run, vlm


def test_pack_and_unpack_are_inverse():
    trainable, can = {"a.lora_A": torch.ones(2, 3)}, {"mlp.0.weight": torch.zeros(4)}
    state = pack_export(trainable, can)
    assert set(state) == {"qwen.a.lora_A", "can_encoder.mlp.0.weight"}
    t, c = unpack_export(state)
    assert torch.equal(t["a.lora_A"], trainable["a.lora_A"]) and torch.equal(c["mlp.0.weight"], can["mlp.0.weight"])
    assert unpack_export(pack_export(trainable, None))[1] is None


def test_model_config_has_what_inference_needs(run):
    config = model_config(run[0])
    assert config["format"] == FORMAT
    assert config["cameras"] == CAMS  # "all" resolves to the cameras of the data manifest
    assert config["can_inputs"] == 4 and config["can_tokens"] == 4 and config["train_projector"]
    assert config["source"] == {"run": "image_can_test", "checkpoint": "step_000010", "epochs": 2.0}  # newest


def test_exported_weights_load_into_a_fresh_model(run, tiny_qwen_dir, tmp_path, export_model):
    run_dir, vlm = run
    out = tmp_path / "export"
    out.mkdir()
    n = export_model.export_weights(run_dir / "step_000010", out)
    assert n == sum(t.numel() for t in vlm.trainable_state_dict().values()) + \
        sum(p.numel() for p in vlm.can_encoder.parameters())

    torch.manual_seed(123)  # different random LoRA and CAN encoder before loading
    fresh = build(tiny_qwen_dir)
    fresh.load(out)
    for name, t in vlm.trainable_state_dict().items():
        assert torch.equal(fresh.trainable_state_dict()[name], t), name
    for (name, a), b in zip(vlm.can_encoder.state_dict().items(), fresh.can_encoder.state_dict().values(),
                            strict=True):
        assert torch.equal(a, b), name


def test_load_refuses_a_missing_can_encoder(run, tiny_qwen_dir, tmp_path, export_model):
    out = tmp_path / "export"
    out.mkdir()
    export_model.export_weights(run[0] / "step_000010", out)
    with pytest.raises(KeyError, match="CAN encoder"):
        build(tiny_qwen_dir, can_inputs=0).load(out)


def test_model_card_has_front_matter_and_scores(run, export_model):
    card = export_model.model_card(model_config(run[0]), run[0], n_params=43_000_000, n_examples=3)
    assert card.startswith("---\nlicense: cc-by-nc-sa-4.0\n")
    assert f"base_model: {model_config(run[0])['base_model']}" in card
    for score in ("89.0%", "31.7", "0.237", "74.0%", "82.0%", "91.0%"):
        assert score in card
    assert "3 held-out keyframes" in card and EXPORT_FILE not in card.split("---")[1]
    assert "<this repo id>" in card and "assets/teaser.png" not in card


def test_model_card_fills_in_the_repo_id_and_figures(run, export_model):
    card = export_model.model_card(model_config(run[0]), run[0], n_params=43_000_000, n_examples=0,
                                   repo_id="someone/speedtrap-vlm", figures=True)
    assert 'Predictor.from_pretrained("someone/speedtrap-vlm")' in card and "<this repo id>" not in card
    assert 'src="assets/teaser.png"' in card and 'src="assets/behavior_accuracy.png"' in card
    assert r"\url{https://github.com/1chimaruGin/speedtrap-vlm}" in card
    assert "examples/" not in card
