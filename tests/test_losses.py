"""answer_only_loss must equal ordinary cross-entropy over the labelled tokens."""
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from data import IGNORE_INDEX
from utils import answer_only_loss

V, D = 50, 8


class TinyLM(nn.Module):
    """The two parts answer_only_loss uses: .model (returns last_hidden_state) and .lm_head."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(V, D)
        self.lm_head = nn.Linear(D, V, bias=False)
        self.model = lambda input_ids, attention_mask=None: SimpleNamespace(last_hidden_state=self.embed(input_ids))

    def reference_loss(self, input_ids, labels):
        logits = self.lm_head(self.embed(input_ids))
        return F.cross_entropy(logits[:, :-1].reshape(-1, V), labels[:, 1:].reshape(-1), ignore_index=IGNORE_INDEX)


def batch():
    torch.manual_seed(0)
    ids = torch.randint(0, V, (3, 12))
    labels = torch.full_like(ids, IGNORE_INDEX)
    labels[0, 4:], labels[1, 9:], labels[2, 1:3] = ids[0, 4:], ids[1, 9:], ids[2, 1:3]
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids), "labels": labels}


@pytest.mark.parametrize("chunk_tokens", [1, 3, 256])
def test_same_value_and_gradient_as_full_cross_entropy(chunk_tokens):
    torch.manual_seed(1)
    lm, inputs = TinyLM(), batch()
    loss = answer_only_loss(lm, inputs, chunk_tokens=chunk_tokens)
    ref = lm.reference_loss(inputs["input_ids"], inputs["labels"])
    assert loss.item() == pytest.approx(ref.item(), rel=1e-5)
    (g,) = torch.autograd.grad(loss, lm.lm_head.weight)
    (g_ref,) = torch.autograd.grad(ref, lm.lm_head.weight)
    assert torch.allclose(g, g_ref, atol=1e-6)


def test_per_sample_sums_and_counts():
    lm, inputs = TinyLM(), batch()
    with torch.no_grad():
        loss, sums, counts = answer_only_loss(lm, inputs, per_sample=True)
    assert counts.tolist() == [8, 3, 2]  # labelled positions 4-11, 9-11, 1-2
    assert (sums.sum() / counts.sum()).item() == pytest.approx(loss.item(), rel=1e-5)
