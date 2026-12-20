"""VisionEncoder: the vision half of Qwen3.5, a ViT (kept frozen) and the projector that maps its
output into the language model's embedding space (`visual.merger`, 25M parameters for 2B).

Each camera image is cut into 16x16 px patches; the projector merges 2x2 neighbouring patches into
one token, so an image of W x H pixels becomes (W/32) * (H/32) tokens.

Only the projector can be trained (train.py does by default; --no-train-projector freezes it). It
is the smallest part that decides how image features look to the language model, so training it
adapts the model to driving scenes without touching the vision tower.
"""
from __future__ import annotations

import torch

PIXELS_PER_TOKEN = 32  # 16 px patches, merged 2 x 2


class VisionEncoder:
    """Gives access to the vision tower and projector inside a loaded Qwen3.5 model (with or
    without LoRA around it).

        vision = VisionEncoder(qwen)
        vision.train_projector()
        vision.projector_parameters()     # what the optimizer trains
    """

    def __init__(self, model):
        base = model.get_base_model() if hasattr(model, "get_base_model") else model  # unwrap LoRA
        self.tower = base.model.visual  # ViT + projector
        self.projector = self.tower.merger

    def train_projector(self) -> None:
        """Make the projector trainable, in float32 like the LoRA weights (run the forward pass
        under torch.autocast("cuda", dtype=torch.bfloat16)). The rest of the tower stays frozen."""
        self.projector.float()
        self.projector.requires_grad_(True)

    def projector_parameters(self) -> list[torch.nn.Parameter]:
        """The projector's trainable weights (none unless train_projector() was called)."""
        return [p for p in self.projector.parameters() if p.requires_grad]

    @staticmethod
    def tokens_per_image(width: int, height: int) -> int:
        return (width // PIXELS_PER_TOKEN) * (height // PIXELS_PER_TOKEN)
