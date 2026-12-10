"""Greedy decoding and beam search with the GNMT length penalty (§6.1).

§6.1: "We used beam search with a beam size of 4 and length penalty alpha = 0.6 [38]" and
"We set the maximum output length during inference to input length + 50, but terminate
early when possible."  The length penalty of [38] (Wu et al., 2016, GNMT) is
    lp(Y) = (5 + |Y|)^alpha / (5 + 1)^alpha,   score(Y) = log P(Y | X) / lp(Y).

Decoding re-runs the decoder over the whole prefix at every step (no key/value cache). That
is O(T^2) per sentence but Multi30k sentences are short, and it keeps the code obviously
equivalent to the training-time forward pass.
"""

from __future__ import annotations

import torch
from torch import Tensor

from .model import Transformer


def length_penalty(length: int, alpha: float) -> float:
    return ((5.0 + length) / 6.0) ** alpha


def _max_len(src: Tensor, pad_id: int, extra: int, model_max: int) -> int:
    src_len = int((src != pad_id).sum(dim=1).max())
    return min(src_len + extra, model_max)


@torch.no_grad()
def greedy_decode(
    model: Transformer, src: Tensor, bos_id: int, eos_id: int, extra_len: int = 50
) -> list[list[int]]:
    """Batched argmax decoding. Returns token ids per sentence, without BOS/EOS."""
    model.eval()
    pad_id = model.cfg.pad_id
    memory, src_mask = model.encode(src)
    max_len = _max_len(src, pad_id, extra_len, model.cfg.max_len)
    ys = torch.full((src.size(0), 1), bos_id, dtype=torch.long, device=src.device)
    finished = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
    for step in range(max_len):
        logits = model.decode(ys, memory, src_mask)[:, -1]
        nxt = logits.argmax(dim=-1)
        if step == max_len - 1:  # out of length budget: end every sentence (as beam_search)
            nxt = torch.full_like(nxt, eos_id)
        nxt = torch.where(finished, torch.full_like(nxt, pad_id), nxt)
        ys = torch.cat([ys, nxt[:, None]], dim=1)
        finished |= nxt == eos_id
        if bool(finished.all()):
            break
    out = []
    for row in ys[:, 1:].tolist():
        seq = []
        for tok in row:
            if tok in (eos_id, pad_id):
                break
            seq.append(tok)
        out.append(seq)
    return out


@torch.no_grad()
def beam_search(
    model: Transformer,
    src: Tensor,
    bos_id: int,
    eos_id: int,
    beam_size: int = 4,
    alpha: float = 0.6,
    extra_len: int = 50,
) -> list[list[int]]:
    """Batched beam search. Returns the best hypothesis per sentence, without BOS/EOS.

    At each step every alive hypothesis is extended by every token and the top 2k candidates
    per sentence (by raw log-probability) are scanned in rank order. An EOS candidate ranked
    inside the top k is moved to the finished set with its length-normalised score; non-EOS
    candidates refill the k alive beams. A sentence stops once it has k finished hypotheses
    and the k-th best of them scores at least as well as the best alive hypothesis would at
    the current length (the rule used by Hugging Face ``generate``). Stopping as soon as k
    hypotheses finish (fairseq's rule) was tried first and lets early, poor hypotheses end
    the search before a better, longer one completes. With k = 1 this is exactly greedy.
    """
    model.eval()
    k, pad_id = beam_size, model.cfg.pad_id
    b = src.size(0)
    device = src.device
    memory, src_mask = model.encode(src)
    memory = memory.repeat_interleave(k, dim=0)  # (B*k, S, d)
    src_mask = src_mask.repeat_interleave(k, dim=0)
    max_len = _max_len(src, pad_id, extra_len, model.cfg.max_len)

    tokens = torch.full((b * k, 1), bos_id, dtype=torch.long, device=device)
    scores = torch.zeros(b, k, device=device)
    scores[:, 1:] = float("-inf")  # all beams start identical: expand only the first
    finished: list[list[tuple[float, list[int]]]] = [[] for _ in range(b)]
    active = list(range(b))  # sentences still being searched; row r of the batch is active[r]

    for step in range(max_len):
        logp = model.decode(tokens, memory, src_mask)[:, -1].float().log_softmax(dim=-1)
        vocab = logp.size(-1)
        if step == max_len - 1:  # out of length budget: only EOS is allowed
            forced = torch.full_like(logp, float("-inf"))
            forced[:, eos_id] = logp[:, eos_id]
            logp = forced
        cand = (scores.view(-1, 1) + logp).view(len(active), k * vocab)
        top_scores, top_idx = cand.topk(2 * k, dim=-1)
        prev_tokens = tokens.tolist()
        lp_now = length_penalty(step + 1, alpha)  # every candidate has step+1 tokens

        keep_rows: list[int] = []  # rows whose sentence goes on to the next step
        new_tokens: list[list[int]] = []
        new_scores: list[list[float]] = []
        for r, (row_scores, row_idx) in enumerate(
            zip(top_scores.tolist(), top_idx.tolist(), strict=True)
        ):
            done_hyps = finished[active[r]]
            alive: list[tuple[float, list[int]]] = []
            for rank, (sc, idx) in enumerate(zip(row_scores, row_idx, strict=True)):
                if sc == float("-inf"):
                    break
                beam, tok = divmod(idx, vocab)
                seq = prev_tokens[r * k + beam] + [tok]
                if tok == eos_id:
                    if rank < k:  # only EOS candidates that would have made the beam
                        done_hyps.append((sc / lp_now, seq[1:-1]))  # strip BOS/EOS
                else:
                    alive.append((sc, seq))
                    if len(alive) == k:
                        break
            # Stop once the k-th best finished hypothesis beats the best alive one at the
            # current length (the Hugging Face rule). With k = 1 this is greedy.
            if not alive:
                continue
            if len(done_hyps) >= k:
                kth = sorted((f[0] for f in done_hyps), reverse=True)[k - 1]
                if kth >= alive[0][0] / lp_now:
                    continue
            while len(alive) < k:  # keep the tensor rectangular with dead beams
                alive.append((float("-inf"), prev_tokens[r * k] + [pad_id]))
            keep_rows.append(r)
            new_tokens.extend(seq for _, seq in alive)
            new_scores.append([sc for sc, _ in alive])
        if not keep_rows:
            break
        if len(keep_rows) < len(active):  # drop finished sentences from the batch
            rows = torch.tensor([r * k + j for r in keep_rows for j in range(k)], device=device)
            memory, src_mask = memory[rows], src_mask[rows]
            active = [active[r] for r in keep_rows]
        tokens = torch.tensor(new_tokens, dtype=torch.long, device=device)
        scores = torch.tensor(new_scores, device=device)

    return [max(f, key=lambda x: x[0])[1] if f else [] for f in finished]
