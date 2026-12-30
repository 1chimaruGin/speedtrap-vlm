"""CanEncoder output, and CanInjector writing it over the <|can_pad|> embeddings."""
import pytest
import torch
from torch import nn

from models import CanEncoder, CanInjector

D, PAD = 16, 7


class TinyEmbedder(nn.Module):
    """Just enough of a model for CanInjector: an embedding table behind get_input_embeddings()."""

    def __init__(self):
        super().__init__()
        self.embed = nn.Embedding(10, D)

    def get_input_embeddings(self):
        return self.embed

    def forward(self, ids):
        return self.embed(ids)


def test_encoder_shape_and_starting_scale():
    torch.manual_seed(0)
    enc = CanEncoder(hidden_size=2048, n_inputs=22, n_tokens=4)
    out = enc(torch.randn(256, 22))
    assert out.shape == (256, 4, 2048)
    assert out.pow(2).mean().sqrt().item() == pytest.approx(0.015, rel=0.2)  # like Qwen3.5 token embeddings


def test_encoder_uses_missing_vectors_without_can():
    enc = CanEncoder(hidden_size=D, n_inputs=4, n_tokens=2)
    out = enc(torch.randn(2, 4), present=torch.tensor([True, False]))
    assert torch.equal(out[1], enc.missing)
    assert not torch.equal(out[0], enc.missing)


def test_encoder_loads_checkpoints_from_before_n_tokens():
    enc = CanEncoder(hidden_size=D, n_inputs=4, n_tokens=1)
    state = enc.state_dict()
    state["missing"] = state["missing"][0]  # old checkpoints stored it as [D]
    enc.load_state_dict(state)
    assert enc.missing.shape == (1, D)


def make_injector(n_tokens=2):
    torch.manual_seed(0)
    model = TinyEmbedder()
    enc = CanEncoder(hidden_size=D, n_inputs=4, n_tokens=n_tokens)
    return model, enc, CanInjector(model, enc)


def test_injector_writes_the_kth_vector_at_the_kth_placeholder():
    model, enc, inject = make_injector()
    ids = torch.tensor([[1, PAD, PAD, 2, 3], [4, 5, PAD, PAD, 6]])
    values, present = torch.randn(2, 4), torch.tensor([True, True])
    plain = model(ids)
    with inject(values, present, ids == PAD):
        out = model(ids)
    can = enc(values, present)
    assert torch.equal(out[0, 1], can[0, 0]) and torch.equal(out[0, 2], can[0, 1])
    assert torch.equal(out[1, 2], can[1, 0]) and torch.equal(out[1, 3], can[1, 1])
    keep = ids != PAD
    assert torch.equal(out[keep], plain[keep])
    assert torch.equal(model(ids), plain)  # outside the context nothing is changed


def test_injector_once_writes_only_on_the_first_pass():
    model, _, inject = make_injector()
    ids = torch.tensor([[1, PAD, PAD, 2]])
    plain = model(ids)
    with inject(torch.randn(1, 4), torch.tensor([True]), ids == PAD, once=True):
        first, second = model(ids), model(ids)
    assert not torch.equal(first, plain)
    assert torch.equal(second, plain)


def test_injector_rejects_a_wrong_placeholder_count():
    model, _, inject = make_injector(n_tokens=2)
    ids = torch.tensor([[1, PAD, 2, 3]])
    with pytest.raises(ValueError, match="exactly 2"), inject(torch.randn(1, 4), torch.tensor([True]), ids == PAD):
        model(ids)


def test_gradients_reach_the_encoder():
    model, enc, inject = make_injector()
    ids = torch.tensor([[1, PAD, PAD, 2]])
    with inject(torch.randn(1, 4), torch.tensor([True]), ids == PAD):
        model(ids).sum().backward()
    assert enc.mlp[0].weight.grad is not None and enc.mlp[0].weight.grad.abs().sum() > 0
