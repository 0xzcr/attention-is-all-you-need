"""Properties the paper's design depends on. Run: .venv/bin/python -m pytest -q"""

import math

import torch

from transformer import Transformer, noam_rate, positional_encoding, scaled_dot_product_attention, subsequent_mask

PAD = 0


def small_model():
    torch.manual_seed(0)
    model = Transformer(vocab_size=20, pad_id=PAD, layers=2, d_model=32, heads=4, d_ff=64, dropout=0.0, max_len=32)
    return model.eval()


def test_attention_weights_are_a_distribution_and_respect_the_mask():
    query = torch.randn(1, 1, 3, 8)
    key = torch.randn(1, 1, 3, 8)
    _, weights = scaled_dot_product_attention(query, key, key, subsequent_mask(3))
    assert torch.allclose(weights.sum(-1), torch.ones(1, 1, 3))
    assert weights[0, 0, 0, 1] == 0 and weights[0, 0, 0, 2] == 0   # position 0 can't see the future


def test_decoder_is_causal():
    """Changing a later target token must not change the logits at earlier positions."""
    model = small_model()
    source = torch.tensor([[3, 4, 5, 6]])
    target = torch.tensor([[1, 7, 8, 9]])
    changed = target.clone()
    changed[0, 3] = 10
    with torch.no_grad():
        before = model(source, target)
        after = model(source, changed)
    assert torch.allclose(before[:, :3], after[:, :3], atol=1e-6)
    assert not torch.allclose(before[:, 3], after[:, 3])


def test_source_padding_is_invisible():
    """Extra PAD tokens on the source must not change the output."""
    model = small_model()
    target = torch.tensor([[1, 7, 8]])
    with torch.no_grad():
        short = model(torch.tensor([[3, 4, 5]]), target)
        padded = model(torch.tensor([[3, 4, 5, PAD, PAD]]), target)
    assert torch.allclose(short, padded, atol=1e-5)


def test_positional_encoding_matches_the_formula():
    table = positional_encoding(50, 16)
    position, i = 7, 3
    assert math.isclose(table[position, 2 * i].item(), math.sin(position / 10000 ** (2 * i / 16)), rel_tol=1e-5)
    assert math.isclose(table[position, 2 * i + 1].item(), math.cos(position / 10000 ** (2 * i / 16)), rel_tol=1e-5)


def test_learning_rate_warms_up_then_decays():
    warmup = 4000
    assert noam_rate(100, 512, warmup) < noam_rate(warmup, 512, warmup)
    assert noam_rate(warmup * 4, 512, warmup) < noam_rate(warmup, 512, warmup)
    assert math.isclose(noam_rate(warmup, 512, warmup), 512 ** -0.5 * warmup ** -0.5)


def test_output_projection_is_tied_to_the_embedding():
    model = small_model()
    names = [name for name, _ in model.named_parameters()]
    assert not any("generator" in name or "output" in name.split(".")[0] for name in names)
    assert model.embedding.weight.shape == (20, 32)
