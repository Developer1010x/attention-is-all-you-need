import math

import pytest
import torch
import torch.nn.functional as F

from transformer.model import (
    ModelConfig,
    MultiHeadAttention,
    Transformer,
    causal_mask,
    padding_mask,
    scaled_dot_product_attention,
    sinusoidal_table,
)

PAD = 0


def tiny(**kw) -> Transformer:
    cfg = dict(vocab_size=50, d_model=32, n_heads=4, d_ff=64, n_layers=2, dropout=0.0, max_len=64)
    cfg.update(kw)
    torch.manual_seed(0)
    return Transformer(ModelConfig(**cfg)).eval()


# ---------------------------------------------------------------- Eq. (1)


def test_attention_matches_equation_1():
    torch.manual_seed(0)
    q, k, v = torch.randn(2, 5, 8), torch.randn(2, 7, 8), torch.randn(2, 7, 3)
    out, w = scaled_dot_product_attention(q, k, v)
    ref_w = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(8), dim=-1)
    torch.testing.assert_close(w, ref_w)
    torch.testing.assert_close(out, ref_w @ v)
    assert out.shape == (2, 5, 3) and w.shape == (2, 5, 7)


def test_attention_matches_torch_sdpa():
    torch.manual_seed(1)
    q, k, v = torch.randn(3, 2, 6, 16), torch.randn(3, 2, 6, 16), torch.randn(3, 2, 6, 16)
    mask = causal_mask(6)
    out, _ = scaled_dot_product_attention(q, k, v, mask)
    ref = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
    torch.testing.assert_close(out, ref)


def test_masked_positions_get_zero_weight():
    torch.manual_seed(0)
    x = torch.randn(1, 4, 8)
    _, w = scaled_dot_product_attention(x, x, x, causal_mask(4)[0])
    assert torch.all(w.triu(diagonal=1) == 0)
    torch.testing.assert_close(w.sum(-1), torch.ones(1, 4))


def test_mask_helpers():
    toks = torch.tensor([[5, 6, 0, 0], [7, 0, 0, 0]])
    pm = padding_mask(toks, PAD)
    assert pm.shape == (2, 1, 1, 4)
    assert pm[0, 0, 0].tolist() == [True, True, False, False]
    cm = causal_mask(3)
    assert cm[0, 0].tolist() == [[True, False, False], [True, True, False], [True, True, True]]


# ---------------------------------------------------------------- §3.2.2


def test_multihead_shapes_and_unequal_dk_dv():
    mha = MultiHeadAttention(d_model=32, n_heads=4, d_k=4, d_v=8)
    x, mem = torch.randn(2, 5, 32), torch.randn(2, 9, 32)
    assert mha(x, mem, mem, None).shape == (2, 5, 32)
    assert mha.w_q.weight.shape == (16, 32) and mha.w_v.weight.shape == (32, 32)
    assert mha.last_weights.shape == (2, 4, 5, 9)


def test_default_dk_is_dmodel_over_h():
    cfg = ModelConfig(vocab_size=10, d_model=512, n_heads=8)
    assert cfg.d_k == cfg.d_v == 64  # §3.2.2


# ---------------------------------------------------------------- masking in the full model


@pytest.mark.parametrize("norm", ["post", "pre"])
def test_decoder_has_no_future_leakage(norm):
    model = tiny(norm_position=norm)
    src = torch.tensor([[4, 5, 6, 3]])
    tgt = torch.tensor([[2, 7, 8, 9, 10]])
    base = model(src, tgt)
    for t in range(1, tgt.size(1)):
        changed = tgt.clone()
        changed[0, t:] = torch.randint(4, 50, (tgt.size(1) - t,))
        out = model(src, changed)
        # logits at positions < t only see tokens < t
        torch.testing.assert_close(out[:, :t], base[:, :t])
        assert not torch.allclose(out[:, t:], base[:, t:])


def test_source_padding_is_ignored():
    model = tiny()
    src = torch.tensor([[4, 5, 6, 3]])
    padded = torch.tensor([[4, 5, 6, 3, PAD, PAD, PAD]])
    tgt = torch.tensor([[2, 7, 8]])
    torch.testing.assert_close(model(src, tgt), model(padded, tgt), atol=1e-5, rtol=1e-5)


def test_batched_equals_unbatched_with_padding():
    model = tiny()
    s1, t1 = torch.tensor([[4, 5, 6, 7, 3]]), torch.tensor([[2, 8, 9, 10]])
    s2, t2 = torch.tensor([[11, 3]]), torch.tensor([[2, 12]])
    src = torch.tensor([[4, 5, 6, 7, 3], [11, 3, PAD, PAD, PAD]])
    tgt = torch.tensor([[2, 8, 9, 10], [2, 12, PAD, PAD]])
    out = model(src, tgt)
    torch.testing.assert_close(out[0:1], model(s1, t1), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out[1:2, :2], model(s2, t2), atol=1e-5, rtol=1e-5)


def test_output_shapes():
    model = tiny()
    src, tgt = torch.randint(4, 50, (3, 6)), torch.randint(4, 50, (3, 9))
    memory, src_mask = model.encode(src)
    assert memory.shape == (3, 6, 32) and src_mask.shape == (3, 1, 1, 6)
    assert model(src, tgt).shape == (3, 9, 50)


# ---------------------------------------------------------------- §3.4


def test_embeddings_are_tied_to_output_projection():
    model = tiny()
    assert model.out_proj.weight is model.embed.weight
    assert model.out_proj.weight.data_ptr() == model.embed.weight.data_ptr()
    n_shared = sum(p.numel() for p in model.parameters())  # parameters() de-duplicates
    untied = tiny(tie_embeddings=False)
    assert untied.num_parameters() - n_shared == 50 * 32
    # A gradient through the output layer reaches the embedding matrix.
    src, tgt = torch.tensor([[4, 3]]), torch.tensor([[2]])
    model(src, tgt)[0, 0, 7].backward()
    assert model.embed.weight.grad[7].abs().sum() > 0


def test_embedding_is_scaled_by_sqrt_dmodel():
    model = tiny()
    seen = {}
    model.pos.register_forward_hook(lambda m, inp, out: seen.setdefault("in", inp[0]))
    toks = torch.tensor([[5, 6, 7]])
    model.encode(toks)
    torch.testing.assert_close(seen["in"], model.embed(toks) * math.sqrt(32))


def test_parameter_count_close_to_table_3_base():
    """Paper base (N=6, d=512, d_ff=2048, h=8, ~37k shared BPE) is listed as 65M params."""
    cfg = ModelConfig(vocab_size=37000)
    with torch.device("meta"):
        n = Transformer(cfg).num_parameters()
    d, f, n_layers = 512, 2048, 6
    attn = 4 * (d * d + d)
    ffn = d * f + f + f * d + d
    ln = 2 * d
    expected = 37000 * d + n_layers * (attn + ffn + 2 * ln) + n_layers * (2 * attn + ffn + 3 * ln)
    assert n == expected
    assert 60e6 < n < 66e6  # 63.1M: within ~3% of the paper's "65M"


# ---------------------------------------------------------------- §3.5


def test_sinusoidal_formula():
    d = 16
    pe = sinusoidal_table(50, d)
    for pos in (0, 1, 7, 49):
        for i in range(d // 2):
            angle = pos / 10000 ** (2 * i / d)
            assert pe[pos, 2 * i].item() == pytest.approx(math.sin(angle), abs=1e-6)
            assert pe[pos, 2 * i + 1].item() == pytest.approx(math.cos(angle), abs=1e-6)


def test_sinusoid_relative_position_is_linear():
    """§3.5: PE_{pos+k} is a linear (rotation) function of PE_pos, for each frequency pair."""
    d, k = 16, 5
    pe = sinusoidal_table(40, d).double()
    for i in range(d // 2):
        w = 1 / 10000 ** (2 * i / d)
        rot = torch.tensor(
            [[math.cos(k * w), -math.sin(k * w)], [math.sin(k * w), math.cos(k * w)]],
            dtype=torch.float64,
        )
        pair = pe[:, 2 * i : 2 * i + 2]
        torch.testing.assert_close(pair[:-k] @ rot, pair[k:], atol=1e-5, rtol=1e-5)


def test_learned_positions_option():
    model = tiny(pos_encoding="learned")
    assert model.pos.learned.weight.shape == (64, 32)
    assert model(torch.tensor([[4, 3]]), torch.tensor([[2, 5]])).shape == (1, 2, 50)


def test_pre_ln_has_final_norm_and_post_ln_does_not():
    assert isinstance(tiny(norm_position="pre").enc_norm, torch.nn.LayerNorm)
    assert isinstance(tiny().enc_norm, torch.nn.Identity)
