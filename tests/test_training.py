import math

import pytest
import torch
import torch.nn.functional as F

from transformer.data import BOS_ID, EOS_ID, PAD_ID, collate, token_batches
from transformer.decode import beam_search, greedy_decode, length_penalty
from transformer.model import ModelConfig, Transformer
from transformer.optim import average_checkpoints, label_smoothed_nll, make_optimizer, noam_lr

# ---------------------------------------------------------------- Eq. (3)


def test_lr_schedule_matches_equation_3():
    d, w = 512, 4000
    peak = 1 / math.sqrt(d * w)  # step == warmup: both branches equal d^-0.5 * w^-0.5
    assert noam_lr(w, d, w) == pytest.approx(6.987712429686843e-4, rel=1e-12)
    assert noam_lr(w, d, w) == pytest.approx(peak)
    # linear warm-up: lr(step) = step * d^-0.5 * w^-1.5
    assert noam_lr(1, d, w) == pytest.approx(peak / w)
    assert noam_lr(2000, d, w) == pytest.approx(peak / 2)
    # inverse square-root decay afterwards
    assert noam_lr(16000, d, w) == pytest.approx(peak / 2)
    assert noam_lr(100000, d, w) == pytest.approx(d**-0.5 * 100000**-0.5)
    with pytest.raises(ValueError):
        noam_lr(0, d, w)


def test_lr_peaks_at_warmup():
    lrs = [noam_lr(s, 256, 1000) for s in range(1, 5000)]
    assert max(range(len(lrs)), key=lrs.__getitem__) + 1 == 1000


def test_adam_hyperparameters():
    opt = make_optimizer([torch.nn.Parameter(torch.zeros(1))])
    g = opt.param_groups[0]
    assert g["betas"] == (0.9, 0.98) and g["eps"] == 1e-9


# ---------------------------------------------------------------- §5.4 label smoothing


def test_label_smoothing_matches_torch_reference():
    torch.manual_seed(0)
    logits = torch.randn(12, 30)
    target = torch.randint(1, 30, (12,))
    target[[2, 7]] = PAD_ID
    for eps in (0.0, 0.1, 0.3):
        loss, nll, n = label_smoothed_nll(logits, target, eps, PAD_ID)
        ref = F.cross_entropy(
            logits, target, ignore_index=PAD_ID, label_smoothing=eps, reduction="sum"
        )
        torch.testing.assert_close(loss, ref)
        assert n == 10
        torch.testing.assert_close(
            nll, F.cross_entropy(logits, target, ignore_index=PAD_ID, reduction="sum")
        )


def test_label_smoothing_matches_explicit_smoothed_distribution():
    torch.manual_seed(1)
    logits, target, eps, k = torch.randn(5, 11), torch.tensor([1, 4, 4, 9, 10]), 0.1, 11
    q = torch.full((5, k), eps / k)
    q[torch.arange(5), target] += 1 - eps  # q'(k) = (1-eps) delta_{k,y} + eps/K
    ref = -(q * F.log_softmax(logits, -1)).sum()
    loss, _, _ = label_smoothed_nll(logits, target, eps, PAD_ID)
    torch.testing.assert_close(loss, ref)


# ---------------------------------------------------------------- §5.1 batching


def test_token_batches_cover_everything_once_and_respect_budget():
    torch.manual_seed(0)
    src = [list(range(4, 4 + n)) for n in torch.randint(1, 40, (300,)).tolist()]
    tgt = [list(range(4, 4 + n)) for n in torch.randint(1, 40, (300,)).tolist()]
    batches = token_batches(src, tgt, max_tokens=200, shuffle=True, seed=3)
    flat = sorted(i for b in batches for i in b)
    assert flat == list(range(300))
    for b in batches:
        batch = collate([src[i] for i in b], [tgt[i] for i in b])
        assert batch.src.numel() <= 200 and batch.tgt_in.numel() <= 200


def test_collate_shifts_target_right():
    batch = collate([[5, 6]], [[7, 8, 9]])
    assert batch.src.tolist() == [[5, 6, EOS_ID]]
    assert batch.tgt_in.tolist() == [[BOS_ID, 7, 8, 9]]
    assert batch.tgt_out.tolist() == [[7, 8, 9, EOS_ID]]
    assert batch.n_tgt_tokens == 4


# ---------------------------------------------------------------- §6.1 decoding + averaging


def toy_model(seed: int) -> Transformer:
    torch.manual_seed(seed)
    cfg = ModelConfig(vocab_size=20, d_model=32, n_heads=4, d_ff=64, n_layers=2, dropout=0.0)
    return Transformer(cfg).eval()


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_beam_size_one_equals_greedy(seed):
    model = toy_model(seed)
    src = torch.tensor([[5, 6, 7, 8, EOS_ID], [9, 10, EOS_ID, PAD_ID, PAD_ID]])
    g = greedy_decode(model, src, BOS_ID, EOS_ID, extra_len=12)
    b = beam_search(model, src, BOS_ID, EOS_ID, beam_size=1, alpha=0.6, extra_len=12)
    assert g == b


def test_beam_output_is_clean_and_bounded():
    model = toy_model(5)
    src = torch.tensor([[5, 6, 7, EOS_ID]])
    (hyp,) = beam_search(model, src, BOS_ID, EOS_ID, beam_size=4, extra_len=6)
    assert all(t not in (BOS_ID, EOS_ID, PAD_ID) for t in hyp)
    assert len(hyp) <= 4 + 6 - 1


def test_gnmt_length_penalty():
    assert length_penalty(1, 0.6) == pytest.approx(1.0)
    assert length_penalty(10, 0.6) == pytest.approx((15 / 6) ** 0.6)
    assert length_penalty(10, 0.0) == 1.0


def test_checkpoint_averaging(tmp_path):
    a, b = toy_model(0), toy_model(1)
    torch.save({"model": a.state_dict()}, tmp_path / "a.pt")
    torch.save({"model": b.state_dict()}, tmp_path / "b.pt")
    avg = average_checkpoints([tmp_path / "a.pt", tmp_path / "b.pt"])
    key = "encoder.0.ffn.w1.weight"
    torch.testing.assert_close(avg[key], (a.state_dict()[key] + b.state_dict()[key]) / 2)


# ---------------------------------------------------------------- end to end


@pytest.mark.slow
def test_overfits_a_tiny_batch():
    """With dropout and smoothing off, the model must memorise four short sentence pairs."""
    torch.manual_seed(0)
    cfg = ModelConfig(vocab_size=24, d_model=64, n_heads=4, d_ff=128, n_layers=2, dropout=0.0)
    model = Transformer(cfg)
    src = [[5, 6, 7, 8], [9, 10, 11], [12, 13, 14, 15, 16], [17, 18]]
    tgt = [[8, 7, 6, 5], [11, 10, 9], [16, 15, 14, 13, 12], [18, 17]]  # reverse the input
    batch = collate(src, tgt)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, betas=(0.9, 0.98), eps=1e-9)
    for _ in range(300):
        logits = model(batch.src, batch.tgt_in)
        loss, _, n = label_smoothed_nll(logits.reshape(-1, 24), batch.tgt_out.reshape(-1), 0.0, 0)
        opt.zero_grad()
        (loss / n).backward()
        opt.step()
    assert float(loss.detach() / n) < 0.01
    model.eval()
    assert greedy_decode(model, batch.src, BOS_ID, EOS_ID) == tgt
    assert beam_search(model, batch.src, BOS_ID, EOS_ID, beam_size=4) == tgt
