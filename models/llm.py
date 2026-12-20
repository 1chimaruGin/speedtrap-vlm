"""LanguageModel: the language-model half of Qwen3.5, with LoRA adapters.

Qwen3.5-2B's language model mixes two kinds of layers: full attention (q/k/v/o_proj) and Gated
DeltaNet, a linear-attention layer (in_proj_qkv, in_proj_z, out_proj). Every layer also has an MLP
(gate/up/down_proj). LoRA goes on all of these, in the language model only: the vision tower has
layers with some of the same names, and stays frozen.

Install flash-linear-attention (requirements-train.txt): without it the 18 Gated DeltaNet layers
run on a slow PyTorch fallback.
"""
from __future__ import annotations

import torch


class LanguageModel:
    """Sets up and gives access to the language model inside a loaded Qwen3.5 model.

        llm = LanguageModel(qwen)
        llm.enable_gradient_checkpointing()
        llm.add_lora(r=16)            # llm.model is now the LoRA-wrapped model
        llm.lora_parameters()         # what the optimizer trains
    """

    LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj",
                    "gate_proj", "up_proj", "down_proj")

    def __init__(self, model):
        self.model = model  # the whole Qwen3.5 model; after add_lora(), the peft model around it

    @classmethod
    def lora_target_regex(cls) -> str:
        """Module names inside the language model that end in one of LORA_TARGETS."""
        return r".*language_model.*\.(" + "|".join(cls.LORA_TARGETS) + r")$"

    def enable_gradient_checkpointing(self) -> None:
        """Recompute activations in the backward pass instead of storing them. With the base
        weights frozen, enable_input_require_grads is needed, or no gradient would reach the LoRA
        layers through the checkpointed blocks."""
        self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        self.model.enable_input_require_grads()

    def add_lora(self, r: int = 16, alpha: int | None = None, dropout: float = 0.0):
        """Wrap the model with LoRA adapters (rank r, alpha 2r by default) on the language model's
        layers. Returns the wrapped (peft) model, also kept as self.model."""
        from peft import LoraConfig, get_peft_model

        cfg = LoraConfig(r=r, lora_alpha=alpha or 2 * r, lora_dropout=dropout, target_modules=self.lora_target_regex())
        self.model = get_peft_model(self.model, cfg)
        return self.model

    def lora_parameters(self) -> list[torch.nn.Parameter]:
        """The LoRA adapter weights, in model order."""
        return [p for n, p in self.model.named_parameters() if p.requires_grad and "lora_" in n]

    @property
    def input_embeddings(self) -> torch.nn.Embedding:
        """The token embedding table; the CAN encoder hooks into it."""
        return self.model.get_input_embeddings()

    @property
    def hidden_size(self) -> int:
        return self.input_embeddings.weight.shape[1]
