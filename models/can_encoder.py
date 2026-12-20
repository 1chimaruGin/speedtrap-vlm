"""CAN encoder: turns the vehicle's CAN values into a few vectors the language model reads as tokens.

The dataset puts n_tokens `<|can_pad|>` placeholders in the prompt ("Vehicle state: <|can_pad|>...").
CanEncoder maps the normalized CAN vector (4 values, or 22 with the 3-second history) to n_tokens
vectors of the language model's width, and CanInjector writes them over the placeholders'
embeddings. The injector works through a forward hook on the embedding layer, so the model still
receives plain input_ids and Qwen's image placement and 3D position ids keep working unchanged.

    encoder = CanEncoder(hidden_size=2048, n_inputs=22, n_tokens=4)
    injector = CanInjector(qwen, encoder)
    with injector(can_values, can_present, can_token_mask):
        loss = answer_only_loss(qwen, inputs)

models.vlm.SpeedtrapVLM does this for you.
"""
from __future__ import annotations

from contextlib import contextmanager

import torch
from torch import nn

from data import CAN_FIELDS


class CanEncoder(nn.Module):
    """MLP: [B, n_inputs] CAN values -> [B, n_tokens, hidden_size] vectors.

    Keyframes without CAN (present=False) get learned `missing` vectors instead.
    """

    def __init__(self, hidden_size: int, n_inputs: int = len(CAN_FIELDS), width: int = 256,
                 out_rms: float = 0.015, n_tokens: int = 1):
        super().__init__()
        self.hidden_size, self.n_tokens = hidden_size, n_tokens
        self.mlp = nn.Sequential(nn.Linear(n_inputs, width), nn.GELU(), nn.Linear(width, width), nn.GELU(),
                                 nn.Linear(width, hidden_size * n_tokens))
        self.missing = nn.Parameter(torch.randn(n_tokens, hidden_size) * out_rms)
        self._start_at_embedding_scale(n_inputs, out_rms)

    def _start_at_embedding_scale(self, n_inputs: int, out_rms: float) -> None:
        """Scale the last layer so the outputs start at the size of ordinary token embeddings
        (Qwen3.5-2B rows: RMS ~0.015): big enough to be noticed, small enough not to drown the
        prompt. Measured on N(0, 1) inputs, because the GELUs shrink the signal by an amount that is
        hard to work out by hand."""
        nn.init.zeros_(self.mlp[-1].bias)
        with torch.no_grad():
            probe = self.mlp(torch.randn(4096, n_inputs))
            self.mlp[-1].weight.mul_(out_rms / probe.pow(2).mean().sqrt())

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # checkpoints from before n_tokens existed stored `missing` as [D]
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
    """Writes CanEncoder output at the <|can_pad|> positions of the model's input embeddings.

    Use it as a context manager around a forward pass. With once=True it writes on the first
    forward pass only: in generate() that is the prompt; later passes embed one new token each and
    have no placeholders.
    """

    def __init__(self, model, encoder: CanEncoder):
        self.encoder = encoder
        self._ctx = None
        model.get_input_embeddings().register_forward_hook(self._hook)

    @contextmanager
    def __call__(self, values: torch.Tensor, present: torch.Tensor, mask: torch.Tensor, once: bool = False):
        """values [B, n_inputs], present [B] bool, mask [B, L] bool (True at <|can_pad|>)."""
        self._ctx = (values, present, mask, once)
        try:
            yield
        finally:
            self._ctx = None

    def _hook(self, module, args, embedded):
        if self._ctx is None:
            return embedded
        values, present, mask, once = self._ctx
        if once:
            self._ctx = None
        if mask.shape != embedded.shape[:2]:
            raise ValueError(f"can_token_mask {tuple(mask.shape)} does not match the embedded input "
                             f"{tuple(embedded.shape[:2])}")
        n = self.encoder.n_tokens
        if (mask.sum(1) != n).any():
            raise ValueError(f"every sample needs exactly {n} <|can_pad|> tokens (CanEncoder n_tokens), "
                             f"got {mask.sum(1).tolist()}")
        can = self.encoder(values, present).to(embedded.dtype)  # [B, n, D]
        # the k-th placeholder of a sample gets the k-th CAN vector
        k = (mask.cumsum(1) - 1).clamp(min=0)  # [B, L]
        spread = can[torch.arange(len(can), device=can.device)[:, None], k]  # [B, L, D]
        return torch.where(mask[..., None], spread, embedded)
