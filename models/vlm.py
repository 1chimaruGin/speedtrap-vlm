"""SpeedtrapVLM: the whole model, built from its parts.

    camera images ─► VisionEncoder (ViT frozen, projector trained) ─┐
    CAN values ────► CanEncoder (trained) ──────────────────────────┼─► LanguageModel + LoRA ─► answer
    question ───────────────────────────────────────────────────────┘

    vlm = SpeedtrapVLM.build(lora_r=16, train_projector=True, can_inputs=22, can_token_id=can_id)
    loss = vlm.loss(batch)                          # a batch from data.make_loader
    vlm.save(folder); vlm.load(folder)              # trainable.pt (+ can_encoder.pt)
    vlm.load(export_folder)                         # or one model.safetensors (scripts/export_model.py)
    token_ids = vlm.generate(inputs, can_values, can_present, max_new_tokens=96)

The vision encoder and the language model are two halves of one Hugging Face model (`vlm.qwen`);
VisionEncoder and LanguageModel are views onto those halves, not copies. Keeping one model object
keeps the parameter names, and so the checkpoint keys, the model's own
(e.g. base_model.model.model.visual.merger.linear_fc1.weight).
"""
from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path

import torch
from torch import nn

from data import split_batch
from utils.losses import answer_only_loss

from .can_encoder import CanEncoder, CanInjector
from .llm import LanguageModel
from .vision_encoder import VisionEncoder

EXPORT_FILE = "model.safetensors"  # the exported model: trainable weights under "qwen.", CAN encoder under "can_encoder."


def pack_export(trainable: dict[str, torch.Tensor], can_encoder: dict[str, torch.Tensor] | None) -> dict:
    """trainable.pt and can_encoder.pt contents -> one flat dict for safetensors."""
    out = {f"qwen.{k}": v.contiguous() for k, v in trainable.items()}
    out.update({f"can_encoder.{k}": v.contiguous() for k, v in (can_encoder or {}).items()})
    return out


def unpack_export(state: dict[str, torch.Tensor]) -> tuple[dict, dict | None]:
    """The inverse of pack_export: (trainable, can_encoder or None)."""
    trainable = {k.removeprefix("qwen."): v for k, v in state.items() if k.startswith("qwen.")}
    can = {k.removeprefix("can_encoder."): v for k, v in state.items() if k.startswith("can_encoder.")}
    return trainable, can or None


class SpeedtrapVLM(nn.Module):
    """Qwen3.5 (VisionEncoder + LanguageModel with LoRA), plus a CanEncoder when the experiment
    feeds CAN as vectors."""

    def __init__(self, qwen, can_encoder: CanEncoder | None = None, can_token_id: int | None = None):
        super().__init__()
        self.qwen = qwen
        self.can_encoder = can_encoder
        self.can_token_id = can_token_id
        # views onto qwen's two halves; plain objects, not nn.Modules, so their weights are
        # registered once, under qwen
        self.vision_encoder = VisionEncoder(qwen)
        self.llm = LanguageModel(qwen)
        self._injector = CanInjector(qwen, can_encoder) if can_encoder is not None else None

    # ------------------------------------------------------------------ building
    @classmethod
    def build(cls, model_id: str = "Qwen/Qwen3.5-2B", lora_r: int = 16, lora_alpha: int | None = None,
              lora_dropout: float = 0.0, train_projector: bool = True, can_inputs: int = 0, can_tokens: int = 4,
              can_token_id: int | None = None, gradient_checkpointing: bool = True,
              device: str | torch.device = "cuda") -> SpeedtrapVLM:
        """Load Qwen3.5 in bf16 with everything frozen, then:
            LoRA on the language model (rank lora_r, alpha 2r by default; lora_r=0 = none),
            the projector trainable in float32 (train_projector),
            a CanEncoder with can_inputs inputs and can_tokens output vectors (can_inputs > 0)."""
        from transformers import AutoModelForImageTextToText

        qwen = AutoModelForImageTextToText.from_pretrained(model_id, dtype=torch.bfloat16).to(device)
        qwen.requires_grad_(False)
        if lora_r:
            llm = LanguageModel(qwen)
            if gradient_checkpointing:
                llm.enable_gradient_checkpointing()
            qwen = llm.add_lora(r=lora_r, alpha=lora_alpha, dropout=lora_dropout)
            if train_projector:
                VisionEncoder(qwen).train_projector()
        else:
            qwen.eval()  # the plain base model, for comparison

        encoder = None
        if can_inputs:
            if can_token_id is None:
                raise ValueError("a CAN encoder needs can_token_id, the id of <|can_pad|>")
            hidden = LanguageModel(qwen).hidden_size
            encoder = CanEncoder(hidden, n_inputs=can_inputs, n_tokens=can_tokens).to(device)
        return cls(qwen, encoder, can_token_id)

    @property
    def device(self) -> torch.device:
        return next(self.qwen.parameters()).device

    # ------------------------------------------------------------------ forward
    def can_context(self, input_ids: torch.Tensor, can_values=None, can_present=None, once: bool = False):
        """Context manager that puts the CAN vectors at the <|can_pad|> positions of input_ids
        during the forward passes inside it (does nothing without a CAN encoder)."""
        if self._injector is None or can_values is None:
            return nullcontext()
        dev = input_ids.device
        return self._injector(can_values.to(dev), can_present.to(dev), input_ids == self.can_token_id, once=once)

    def loss(self, batch: dict, per_sample: bool = False):
        """Answer-only cross-entropy of a collated batch (utils.losses.answer_only_loss).
        per_sample=True returns (mean loss, per-sample loss sums, per-sample token counts)."""
        inputs, extras = split_batch(batch)
        inputs = self.to_device(inputs)
        with torch.autocast(self.device.type, dtype=torch.bfloat16), \
                self.can_context(inputs["input_ids"], extras.get("can_values"), extras.get("can_present")):
            return answer_only_loss(self.qwen, inputs, per_sample=per_sample)

    @torch.no_grad()
    def generate(self, inputs: dict, can_values=None, can_present=None, **generate_kwargs) -> torch.Tensor:
        """Token ids from qwen.generate(), prompt included. `inputs` come from the processor."""
        inputs = self.to_device(inputs)
        with torch.autocast(self.device.type, dtype=torch.bfloat16), \
                self.can_context(inputs["input_ids"], can_values, can_present, once=True):
            return self.qwen.generate(**inputs, **generate_kwargs)

    def to_device(self, inputs: dict) -> dict:
        """Move model inputs to the model's device; pixel_values to bf16 like the vision tower."""
        out = {k: v.to(self.device) for k, v in inputs.items()}
        if "pixel_values" in out:
            out["pixel_values"] = out["pixel_values"].to(torch.bfloat16)
        return out

    # ------------------------------------------------------------------ training
    def param_groups(self, lr: float, projector_lr: float, can_lr: float) -> list[dict]:
        """Optimizer groups, each with its own learning rate: lora, projector, can_encoder.
        Groups with nothing to train are left out."""
        groups = [{"name": "lora", "lr": lr, "params": self.llm.lora_parameters()},
                  {"name": "projector", "lr": projector_lr, "params": self.vision_encoder.projector_parameters()}]
        if self.can_encoder is not None:
            groups.append({"name": "can_encoder", "lr": can_lr, "params": list(self.can_encoder.parameters())})
        return [g for g in groups if g["params"]]

    # ------------------------------------------------------------------ checkpoints
    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """What training changed in qwen (LoRA, and the projector if trained), on the CPU."""
        return {n: p.detach().cpu().clone() for n, p in self.qwen.named_parameters() if p.requires_grad}

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        """Load trainable_state_dict() output; the model must be built with the same options."""
        params = dict(self.qwen.named_parameters())
        want = {n for n, p in params.items() if p.requires_grad}
        missing, unexpected = sorted(want - state.keys()), sorted(state.keys() - params.keys())
        if missing or unexpected:
            raise KeyError(f"checkpoint does not match the model: missing {missing[:3]}…({len(missing)}), "
                           f"unexpected {unexpected[:3]}…({len(unexpected)})")
        with torch.no_grad():
            for n, t in state.items():
                params[n].copy_(t.to(params[n].dtype))

    def save(self, folder: Path) -> None:
        """trainable.pt (LoRA + projector) and, with a CAN encoder, can_encoder.pt."""
        torch.save(self.trainable_state_dict(), folder / "trainable.pt")
        if self.can_encoder is not None:
            torch.save(self.can_encoder.state_dict(), folder / "can_encoder.pt")

    def load(self, folder: Path) -> None:
        """Load a checkpoint folder from training (step_*) or an exported folder (model.safetensors)."""
        folder = Path(folder)
        if (folder / EXPORT_FILE).exists():
            from safetensors.torch import load_file

            trainable, can = unpack_export(load_file(folder / EXPORT_FILE))
        else:
            trainable = torch.load(folder / "trainable.pt", map_location="cpu")
            can = torch.load(folder / "can_encoder.pt", map_location="cpu") if self.can_encoder is not None else None
        self.load_trainable_state_dict(trainable)
        if (self.can_encoder is None) != (can is None):
            raise KeyError(f"{folder}: the checkpoint {'has' if can else 'lacks'} a CAN encoder, the model "
                           f"{'lacks' if self.can_encoder is None else 'has'} one")
        if self.can_encoder is not None:
            self.can_encoder.load_state_dict(can)
