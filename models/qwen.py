"""Qwen3.5 vision-language model with LoRA adapters on the language model, set up for training on a
single 16 GB GPU: bf16 weights, frozen base, gradient checkpointing.

Install flash-linear-attention (requirements-train.txt): without it the 18 Gated DeltaNet layers
of Qwen3.5 run on a slow PyTorch fallback.
"""
from __future__ import annotations

import torch

# Language-model projections: full attention (q/k/v/o_proj), Gated DeltaNet (in_proj_qkv, in_proj_z,
# out_proj) and MLP. The vision tower is left frozen.
LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
                "gate_proj", "up_proj", "down_proj")


def load_model(model_id: str = "Qwen/Qwen3.5-2B", lora_r: int = 16, lora_alpha: int | None = None,
               lora_dropout: float = 0.0, gradient_checkpointing: bool = True, train_projector: bool = False,
               device: str | torch.device = "cuda"):
    """bf16 model with LoRA (r=lora_r, alpha=2r by default) on the language model only.

    train_projector also trains the vision-to-language projector (visual.merger, 25M params for
    2B), kept in float32 like the LoRA weights; run the forward pass under
    torch.autocast("cuda", dtype=torch.bfloat16). lora_r=0 returns the plain frozen model, for
    evaluating the base model.
    """
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16).to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    if not lora_r:
        return model.eval()

    from peft import LoraConfig, get_peft_model

    if gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    cfg = LoraConfig(r=lora_r, lora_alpha=lora_alpha or 2 * lora_r, lora_dropout=lora_dropout,
                     target_modules=r".*language_model.*\.(" + "|".join(LORA_TARGETS) + r")$")
    model = get_peft_model(model, cfg)
    if train_projector:
        merger = model.get_base_model().model.visual.merger
        merger.float()
        merger.requires_grad_(True)
    return model


def trainable_state_dict(model) -> dict[str, torch.Tensor]:
    """Only what training changes (LoRA, and the projector if trained), on the CPU."""
    return {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}


def load_trainable(model, state: dict[str, torch.Tensor]) -> None:
    """Load trainable_state_dict() output into a model built with the same load_model() options."""
    params = dict(model.named_parameters())
    want = {n for n, p in params.items() if p.requires_grad}
    missing, unexpected = sorted(want - state.keys()), sorted(state.keys() - params.keys())
    if missing or unexpected:
        raise KeyError(f"checkpoint does not match the model: missing {missing[:3]}…({len(missing)}), "
                       f"unexpected {unexpected[:3]}…({len(unexpected)})")
    with torch.no_grad():
        for n, t in state.items():
            params[n].copy_(t.to(params[n].dtype))


def to_device(inputs: dict, device, dtype=torch.bfloat16) -> dict:
    """Move model inputs to the device; pixel_values to the model's dtype."""
    out = {k: v.to(device) for k, v in inputs.items()}
    if "pixel_values" in out:
        out["pixel_values"] = out["pixel_values"].to(dtype)
    return out
