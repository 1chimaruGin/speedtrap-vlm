"""CAN encoder: the 4 normalized CAN values -> n_tokens vectors in the language model's embedding
space, written over the embeddings of the n_tokens <|can_pad|> placeholders (experiments image_can,
can_only, can_swapped). The dataset must put the same number of placeholders in the prompt
(DriveLMDataset n_can_tokens).

It is attached with a forward hook on the input embedding layer, so the model still receives
input_ids: image placement and Qwen's 3D position ids keep working unchanged.

    enc = CanEncoder(hidden_size=2048, n_tokens=4).cuda()
    injector = CanInjector(model, enc)
    with injector(can_values, can_present, can_token_mask):
        loss = answer_only_loss(model, inputs)
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn

from data import CAN_FIELDS


class CanEncoder(nn.Module):
    """MLP from len(CAN_FIELDS) values to n_tokens vectors of hidden_size, returned as [B, n_tokens, D].
    Keyframes without CAN get learned vectors instead."""

    def __init__(self, hidden_size: int, n_inputs: int = len(CAN_FIELDS), width: int = 256,
                 out_rms: float = 0.015, n_tokens: int = 1):
        super().__init__()
        self.hidden_size, self.n_tokens = hidden_size, n_tokens
        self.mlp = nn.Sequential(nn.Linear(n_inputs, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, hidden_size * n_tokens))
        self.missing = nn.Parameter(torch.randn(n_tokens, hidden_size) * out_rms)
        # Start at the scale of the token embeddings (Qwen3.5-2B rows: RMS ~0.015). The scale is
        # measured on normalized inputs (about N(0, 1)) rather than derived, because the GELUs shrink
        # the signal by an amount that is hard to predict.
        nn.init.zeros_(self.mlp[-1].bias)
        with torch.no_grad():
            probe = self.mlp(torch.randn(4096, n_inputs))
            self.mlp[-1].weight.mul_(out_rms / probe.pow(2).mean().sqrt())

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # checkpoints from before n_tokens stored `missing` as [D]
        key = prefix + "missing"
        if key in state_dict and state_dict[key].dim() == 1:
            state_dict[key] = state_dict[key][None]
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(self, values: torch.Tensor, present: torch.Tensor | None = None) -> torch.Tensor:
        out = self.mlp(values.float()).view(len(values), self.n_tokens, self.hidden_size)
        if present is not None:
            out = torch.where(present[:, None, None], out, self.missing.expand_as(out))
        return out


class CanInjector:
    """Writes the CAN encoder output at the <|can_pad|> positions of the embedding output."""

    def __init__(self, model, encoder: CanEncoder):
        self.encoder = encoder
        self._ctx = None
        model.get_input_embeddings().register_forward_hook(self._hook)

    def _hook(self, module, args, out):
        if self._ctx is None:
            return out
        values, present, mask = self._ctx
        if mask.shape != out.shape[:2]:
            raise ValueError(f"can_token_mask {tuple(mask.shape)} does not match the embedded input {tuple(out.shape[:2])}")
        n = self.encoder.n_tokens
        if (mask.sum(1) != n).any():
            raise ValueError(f"every sample needs exactly {n} <|can_pad|> tokens (CanEncoder n_tokens), "
                             f"got {mask.sum(1).tolist()}")
        emb = self.encoder(values, present).to(out.dtype)  # [B, n, D]
        # k-th placeholder of a sample gets the k-th CAN vector
        k = (mask.cumsum(1) - 1).clamp(min=0)  # [B, L]
        spread = emb[torch.arange(len(emb), device=emb.device)[:, None], k]  # [B, L, D]
        return torch.where(mask[..., None], spread, out)

    @contextmanager
    def __call__(self, values, present, mask):
        self._ctx = (values, present, mask)
        try:
            yield
        finally:
            self._ctx = None
