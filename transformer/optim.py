"""Training ingredients from §5.3, §5.4 and §6.1: optimiser, LR schedule, label smoothing,
checkpoint averaging."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def noam_lr(step: int, d_model: int, warmup_steps: int, scale: float = 1.0) -> float:
    """Eq. (3): lrate = d_model^-0.5 * min(step^-0.5, step * warmup_steps^-1.5).

    ``step`` counts from 1. ``scale`` is an optional multiplier (1.0 = the paper's formula).
    """
    if step < 1:
        raise ValueError("step_num starts at 1")
    return scale * d_model**-0.5 * min(step**-0.5, step * warmup_steps**-1.5)


def make_optimizer(params: Iterable[nn.Parameter]) -> torch.optim.Adam:
    """§5.3: Adam with beta1 = 0.9, beta2 = 0.98, eps = 1e-9. The LR is set every step."""
    return torch.optim.Adam(params, lr=0.0, betas=(0.9, 0.98), eps=1e-9)


def set_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def label_smoothed_nll(
    logits: Tensor, target: Tensor, epsilon: float, pad_id: int
) -> tuple[Tensor, Tensor, int]:
    """§5.4 label smoothing (Szegedy et al., 2016): train against
    q'(k) = (1 - eps) * [k == y] + eps / K, with K the vocabulary size.

    logits: (N, K), target: (N,). Padding targets are ignored.
    Returns (summed smoothed cross-entropy, summed plain NLL, number of real tokens).
    The plain NLL is what perplexity is computed from.
    """
    logits = logits.float()
    keep = target != pad_id
    logits, target = logits[keep], target[keep]
    logp = F.log_softmax(logits, dim=-1)
    nll = -logp.gather(-1, target[:, None]).squeeze(-1)  # -log p(y)
    uniform = -logp.mean(dim=-1)  # -(1/K) * sum_k log p(k)
    loss = (1.0 - epsilon) * nll + epsilon * uniform
    return loss.sum(), nll.sum().detach(), int(keep.sum())


def average_checkpoints(paths: list[str | Path]) -> dict[str, Tensor]:
    """§6.1: "a single model obtained by averaging the last 5 checkpoints".

    Element-wise mean of every floating-point tensor in the model state dicts.
    """
    if not paths:
        raise ValueError("need at least one checkpoint")
    avg: dict[str, Tensor] = {}
    for i, path in enumerate(paths):
        state = torch.load(path, map_location="cpu", weights_only=True)["model"]
        for key, value in state.items():
            if i == 0:
                avg[key] = value.clone().double() if value.is_floating_point() else value
            elif value.is_floating_point():
                avg[key] += value.double()
    for key, value in avg.items():
        if value.is_floating_point():
            avg[key] = (value / len(paths)).float()
    return avg
