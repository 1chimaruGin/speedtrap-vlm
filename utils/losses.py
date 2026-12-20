"""Loss helpers.

Qwen3.5's vocabulary has 248k entries, so the model's own loss builds float logits of shape
[batch, seq_len, 248320]: about 1.3 GB per 1,300-token sample before the backward pass, almost all
of it for prompt and image positions whose labels are -100. answer_only_loss runs the LM head only
where there is a label, and in chunks whose logits are recomputed in the backward pass instead of
kept, so a batch of long answers costs one chunk of logits (about 0.5 GB at 256 tokens), not
about 2 GB per 674-token answer. The loss value is the same as the model's own.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from data import IGNORE_INDEX


def _parts(model):
    base = model.get_base_model() if hasattr(model, "get_base_model") else model  # unwrap PEFT
    return base.model, base.lm_head


def _chunk_ce(lm_head, hidden, target):
    return F.cross_entropy(lm_head(hidden).float(), target, reduction="none")


def answer_only_loss(model, inputs: dict, chunk_tokens: int = 256, per_sample: bool = False):
    """Mean next-token cross-entropy over labelled positions, like the model's own loss.

    `inputs` are the model inputs from split_batch() (with "labels"). With per_sample=True it
    returns (mean loss, per-sample loss sums [B], per-sample labelled-token counts [B]) instead.
    """
    labels = inputs["labels"]
    core, lm_head = _parts(model)
    out = core(**{k: v for k, v in inputs.items() if k != "labels"})
    hidden = out.last_hidden_state
    target = labels[:, 1:]
    mask = target != IGNORE_INDEX
    h, t = hidden[:, :-1][mask], target[mask]
    grad = torch.is_grad_enabled()
    token_losses = [
        checkpoint(_chunk_ce, lm_head, h[i:i + chunk_tokens], t[i:i + chunk_tokens], use_reentrant=False)
        if grad else _chunk_ce(lm_head, h[i:i + chunk_tokens], t[i:i + chunk_tokens])
        for i in range(0, len(t), chunk_tokens)
    ]
    token_losses = torch.cat(token_losses) if token_losses else h.new_zeros(0, dtype=torch.float32)
    loss = token_losses.sum() / max(len(t), 1)
    if not per_sample:
        return loss
    rows = mask.nonzero()[:, 0]
    sums = torch.zeros(len(labels), device=loss.device).index_add(0, rows, token_losses.detach())
    return loss, sums, mask.sum(1)
