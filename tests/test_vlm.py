"""SpeedtrapVLM end to end on a tiny random Qwen3.5: build, loss, backward, generate, save and load."""
import pytest
import torch

from data import IGNORE_INDEX, Collator
from models import SpeedtrapVLM
from tests.conftest import TINY_CAN_TOKEN, TINY_IMAGE_TOKEN, TINY_VISION_END, TINY_VISION_START


@pytest.fixture
def vlm(tiny_qwen_dir):
    torch.manual_seed(0)
    return SpeedtrapVLM.build(model_id=str(tiny_qwen_dir), lora_r=4, can_inputs=22, can_tokens=4,
                              can_token_id=TINY_CAN_TOKEN, gradient_checkpointing=False, device="cpu")


def text_batch(n=2, length=20):
    """Prompt with 4 CAN placeholders, then an answer; one sample without CAN."""
    torch.manual_seed(1)
    ids = torch.randint(3, 400, (n, length))
    ids[:, 3:7] = TINY_CAN_TOKEN
    labels = torch.full_like(ids, IGNORE_INDEX)
    labels[:, 12:] = ids[:, 12:]
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels,
            "can_values": torch.randn(n, 22), "can_present": torch.tensor([True] + [False] * (n - 1))}


def test_build_trains_only_lora_projector_and_can_encoder(vlm):
    groups = {g["name"]: g for g in vlm.param_groups(lr=1e-4, projector_lr=1e-5, can_lr=1e-3)}
    assert list(groups) == ["lora", "projector", "can_encoder"]
    trainable = {n for n, p in vlm.qwen.named_parameters() if p.requires_grad}
    assert trainable and all("lora_" in n or "visual.merger" in n for n in trainable)
    assert not any("language_model" in n and "lora_" not in n for n in trainable)
    assert all(p.dtype == torch.float32 for p in vlm.vision_encoder.projector_parameters())


def test_loss_backward_reaches_lora_and_can_encoder(vlm):
    loss = vlm.loss(text_batch())
    assert torch.isfinite(loss) and loss.item() > 0
    loss.backward()
    assert all(p.grad is not None for p in vlm.llm.lora_parameters())
    assert vlm.can_encoder.mlp[0].weight.grad.abs().sum() > 0


def test_can_values_change_the_answer_logits(vlm):
    b = text_batch()
    inputs = {"input_ids": b["input_ids"], "attention_mask": b["attention_mask"]}

    def logits(values):
        with torch.no_grad(), vlm.can_context(b["input_ids"], values, b["can_present"]):
            return vlm.qwen(**inputs).logits

    a, c = logits(b["can_values"]), logits(b["can_values"] + 5.0)
    assert not torch.equal(a[0, 12:], c[0, 12:])  # sample 0 has CAN: its answer positions change
    assert torch.equal(a[0, :3], c[0, :3])  # positions before the placeholders cannot see them
    assert torch.equal(a[1], c[1])  # sample 1 has no CAN: it gets the learned "missing" vectors


def test_loss_with_an_image(vlm):
    """One 32x32 image: 2x2 patches of 16 px, merged into 1 image token."""
    ids = torch.tensor([[5, TINY_VISION_START, TINY_IMAGE_TOKEN, TINY_VISION_END, 6, 7, 8, 9]])
    labels = torch.full_like(ids, IGNORE_INDEX)
    labels[0, 5:] = ids[0, 5:]
    batch = {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels,
             "pixel_values": torch.randn(4, 3 * 2 * 16 * 16), "image_grid_thw": torch.tensor([[1, 2, 2]]),
             "mm_token_type_ids": (ids == TINY_IMAGE_TOKEN).long()}
    vlm.can_encoder = None  # this prompt has no CAN placeholders
    vlm._injector = None
    loss = vlm.loss(batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in vlm.vision_encoder.projector_parameters())


def test_generate_is_greedy_and_deterministic(vlm):
    b = text_batch()
    prompt = {"input_ids": b["input_ids"][:, :12], "attention_mask": b["attention_mask"][:, :12]}
    a = vlm.generate(prompt, b["can_values"], b["can_present"], max_new_tokens=4, do_sample=False)
    c = vlm.generate(prompt, b["can_values"], b["can_present"], max_new_tokens=4, do_sample=False)
    assert a.shape == (2, 16) and torch.equal(a, c)
    assert torch.equal(a[:, :12], prompt["input_ids"])


def test_save_and_load_roundtrip(vlm, tiny_qwen_dir, tmp_path):
    with torch.no_grad():
        for p in vlm.llm.lora_parameters():
            p.add_(0.01)
    vlm.save(tmp_path)
    torch.manual_seed(123)
    fresh = SpeedtrapVLM.build(model_id=str(tiny_qwen_dir), lora_r=4, can_inputs=22, can_tokens=4,
                               can_token_id=TINY_CAN_TOKEN, gradient_checkpointing=False, device="cpu")
    fresh.load(tmp_path)
    batch = text_batch()
    with torch.no_grad():
        assert fresh.loss(batch).item() == pytest.approx(vlm.loss(batch).item(), rel=1e-5)


def test_load_refuses_a_checkpoint_with_missing_or_unknown_weights(vlm):
    state = vlm.trainable_state_dict()
    with pytest.raises(KeyError, match="does not match"):
        vlm.load_trainable_state_dict(dict(list(state.items())[1:]))
    with pytest.raises(KeyError, match="does not match"):
        vlm.load_trainable_state_dict({**state, "not.a.weight": torch.zeros(1)})


def test_collator_pads_and_marks_can_placeholders():
    items = [{"input_ids": torch.tensor([1, TINY_CAN_TOKEN, 2]), "labels": torch.tensor([-100, -100, 2]),
              "id": "a", "category": "behavior", "can_values": torch.zeros(4), "can_present": True},
             {"input_ids": torch.tensor([1, TINY_CAN_TOKEN, 3, 4, 5]), "labels": torch.tensor([-100, -100, 3, 4, 5]),
              "id": "b", "category": "planning", "can_values": torch.ones(4), "can_present": False}]
    b = Collator(pad_token_id=0, can_token_id=TINY_CAN_TOKEN)(items)
    assert b["input_ids"].tolist() == [[1, TINY_CAN_TOKEN, 2, 0, 0], [1, TINY_CAN_TOKEN, 3, 4, 5]]
    assert b["attention_mask"].tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]]
    assert b["labels"][0].tolist() == [-100, -100, 2, -100, -100]
    assert b["can_token_mask"].sum(1).tolist() == [1, 1]
    assert b["can_present"].tolist() == [True, False] and b["ids"] == ["a", "b"]
