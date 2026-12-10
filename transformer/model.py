"""The encoder-decoder Transformer of Vaswani et al. (2017), "Attention Is All You Need".

Section and equation numbers in comments refer to arXiv:1706.03762v7.

Mask convention used throughout: a boolean tensor that broadcasts to
(batch, heads, query_len, key_len) where ``True`` means "this query may attend to this key".
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass
class ModelConfig:
    vocab_size: int
    d_model: int = 512  # §3.1: all sub-layers and embeddings produce d_model outputs
    n_heads: int = 8  # §3.2.2: h
    d_k: int | None = None  # §3.2.2: defaults to d_model / h
    d_v: int | None = None  # §3.2.2: defaults to d_model / h
    d_ff: int = 2048  # §3.3: inner-layer dimensionality
    n_layers: int = 6  # §3.1: N, used for both the encoder and the decoder stack
    dropout: float = 0.1  # §5.4: P_drop
    max_len: int = 512  # longest sequence the positional table covers
    pos_encoding: str = "sinusoidal"  # §3.5 ("sinusoidal") or Table 3 row (E) ("learned")
    norm_position: str = "post"  # "post" = paper (§3.1); "pre" = later Pre-LN variant
    pad_id: int = 0
    tie_embeddings: bool = True  # §3.4: one matrix for both embeddings + pre-softmax

    def __post_init__(self) -> None:
        if self.d_k is None:
            self.d_k = self.d_model // self.n_heads
        if self.d_v is None:
            self.d_v = self.d_model // self.n_heads
        if self.pos_encoding not in ("sinusoidal", "learned"):
            raise ValueError(f"pos_encoding must be sinusoidal|learned, got {self.pos_encoding}")
        if self.norm_position not in ("post", "pre"):
            raise ValueError(f"norm_position must be post|pre, got {self.norm_position}")

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------------------
# Masks
# --------------------------------------------------------------------------------------


def padding_mask(tokens: Tensor, pad_id: int) -> Tensor:
    """(B, L) token ids -> (B, 1, 1, L) mask, True where the key is a real token."""
    return (tokens != pad_id)[:, None, None, :]


def causal_mask(length: int, device: torch.device | None = None) -> Tensor:
    """(1, 1, L, L) lower-triangular mask: position i may attend to positions <= i (§3.2.3)."""
    return torch.ones(length, length, dtype=torch.bool, device=device).tril()[None, None]


# --------------------------------------------------------------------------------------
# Attention (§3.2)
# --------------------------------------------------------------------------------------


def scaled_dot_product_attention(
    q: Tensor, k: Tensor, v: Tensor, mask: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Eq. (1): Attention(Q, K, V) = softmax(Q K^T / sqrt(d_k)) V.

    q: (..., Lq, d_k), k: (..., Lk, d_k), v: (..., Lk, d_v).
    Illegal connections are set to -inf before the softmax (§3.2.3). Every query row in this
    model always has at least one legal key (the first source token / its own position), so
    no row is ever entirely -inf.
    Returns (output (..., Lq, d_v), attention weights (..., Lq, Lk)).
    """
    d_k = q.size(-1)
    scores = q @ k.transpose(-2, -1) / math.sqrt(d_k)
    if mask is not None:
        scores = scores.masked_fill(~mask, float("-inf"))
    weights = scores.softmax(dim=-1)
    return weights @ v, weights


class MultiHeadAttention(nn.Module):
    """§3.2.2: MultiHead(Q,K,V) = Concat(head_1..head_h) W^O, head_i = Attention(QW_i^Q, ...).

    The h per-head projections W_i^Q (d_model x d_k) are stored side by side as a single
    (d_model x h*d_k) linear layer, which is the same maths done in one matmul.
    """

    def __init__(self, d_model: int, n_heads: int, d_k: int, d_v: int) -> None:
        super().__init__()
        self.h, self.d_k, self.d_v = n_heads, d_k, d_v
        self.w_q = nn.Linear(d_model, n_heads * d_k)
        self.w_k = nn.Linear(d_model, n_heads * d_k)
        self.w_v = nn.Linear(d_model, n_heads * d_v)
        self.w_o = nn.Linear(n_heads * d_v, d_model)
        self.last_weights: Tensor | None = None  # kept for inspection / plotting

    def _split(self, x: Tensor, d: int) -> Tensor:
        b, length, _ = x.shape
        return x.view(b, length, self.h, d).transpose(1, 2)  # (B, h, L, d)

    def forward(self, query: Tensor, key: Tensor, value: Tensor, mask: Tensor | None) -> Tensor:
        q = self._split(self.w_q(query), self.d_k)
        k = self._split(self.w_k(key), self.d_k)
        v = self._split(self.w_v(value), self.d_v)
        out, weights = scaled_dot_product_attention(q, k, v, mask)
        self.last_weights = weights.detach()
        b, _, length, _ = out.shape
        out = out.transpose(1, 2).reshape(b, length, self.h * self.d_v)  # Concat(heads)
        return self.w_o(out)


class PositionwiseFeedForward(nn.Module):
    """Eq. (2): FFN(x) = max(0, x W1 + b1) W2 + b2, applied to each position independently."""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff)
        self.w2 = nn.Linear(d_ff, d_model)

    def forward(self, x: Tensor) -> Tensor:
        return self.w2(F.relu(self.w1(x)))


# --------------------------------------------------------------------------------------
# Positional information (§3.5)
# --------------------------------------------------------------------------------------


def sinusoidal_table(max_len: int, d_model: int) -> Tensor:
    """§3.5: PE(pos, 2i) = sin(pos / 10000^(2i/d_model)), PE(pos, 2i+1) = cos(same)."""
    pos = torch.arange(max_len, dtype=torch.float64)[:, None]  # (L, 1)
    two_i = torch.arange(0, d_model, 2, dtype=torch.float64)  # (d/2,) = 2i
    angle = pos / torch.pow(10000.0, two_i / d_model)  # (L, d/2)
    pe = torch.zeros(max_len, d_model, dtype=torch.float64)
    pe[:, 0::2] = torch.sin(angle)
    pe[:, 1::2] = torch.cos(angle[:, : d_model // 2])
    return pe.float()


class PositionalEncoding(nn.Module):
    """Adds either the fixed sinusoids (§3.5) or a learned position embedding (Table 3 (E))."""

    def __init__(self, kind: str, max_len: int, d_model: int) -> None:
        super().__init__()
        self.kind = kind
        if kind == "sinusoidal":
            self.register_buffer("table", sinusoidal_table(max_len, d_model), persistent=False)
        else:
            self.learned = nn.Embedding(max_len, d_model)
            nn.init.normal_(self.learned.weight, std=d_model**-0.5)

    def forward(self, x: Tensor) -> Tensor:
        length = x.size(1)
        if self.kind == "sinusoidal":
            return x + self.table[:length]
        return x + self.learned.weight[:length]


# --------------------------------------------------------------------------------------
# Residual sub-layer wrapper (§3.1 + §5.4)
# --------------------------------------------------------------------------------------


class SublayerConnection(nn.Module):
    """Residual connection + LayerNorm + residual dropout around one sub-layer.

    post (paper, §3.1): LayerNorm(x + Dropout(Sublayer(x)))
    pre  (Pre-LN, a later change, not in the paper): x + Dropout(Sublayer(LayerNorm(x)))
    §5.4: dropout is applied "to the output of each sub-layer, before it is added to the
    sub-layer input and normalized".
    """

    def __init__(self, d_model: int, dropout: float, norm_position: str) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.pre = norm_position == "pre"

    def forward(self, x: Tensor, sublayer) -> Tensor:
        if self.pre:
            return x + self.dropout(sublayer(self.norm(x)))
        return self.norm(x + self.dropout(sublayer(x)))


class EncoderLayer(nn.Module):
    """§3.1: self-attention sub-layer, then position-wise FFN sub-layer."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.d_k, cfg.d_v)
        self.ffn = PositionwiseFeedForward(cfg.d_model, cfg.d_ff)
        self.sub1 = SublayerConnection(cfg.d_model, cfg.dropout, cfg.norm_position)
        self.sub2 = SublayerConnection(cfg.d_model, cfg.dropout, cfg.norm_position)

    def forward(self, x: Tensor, src_mask: Tensor) -> Tensor:
        x = self.sub1(x, lambda y: self.self_attn(y, y, y, src_mask))
        return self.sub2(x, self.ffn)


class DecoderLayer(nn.Module):
    """§3.1: masked self-attention, encoder-decoder (cross) attention, then FFN."""

    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.d_k, cfg.d_v)
        self.cross_attn = MultiHeadAttention(cfg.d_model, cfg.n_heads, cfg.d_k, cfg.d_v)
        self.ffn = PositionwiseFeedForward(cfg.d_model, cfg.d_ff)
        self.sub1 = SublayerConnection(cfg.d_model, cfg.dropout, cfg.norm_position)
        self.sub2 = SublayerConnection(cfg.d_model, cfg.dropout, cfg.norm_position)
        self.sub3 = SublayerConnection(cfg.d_model, cfg.dropout, cfg.norm_position)

    def forward(self, x: Tensor, memory: Tensor, src_mask: Tensor, tgt_mask: Tensor) -> Tensor:
        x = self.sub1(x, lambda y: self.self_attn(y, y, y, tgt_mask))
        # §3.2.3: queries from the decoder, keys and values from the encoder output.
        x = self.sub2(x, lambda y: self.cross_attn(y, memory, memory, src_mask))
        return self.sub3(x, self.ffn)


# --------------------------------------------------------------------------------------
# The full model
# --------------------------------------------------------------------------------------


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        # §3.4: one shared embedding for source and target (shared BPE vocabulary) ...
        self.embed = nn.Embedding(cfg.vocab_size, d, padding_idx=cfg.pad_id)
        self.pos = PositionalEncoding(cfg.pos_encoding, cfg.max_len, d)
        self.emb_dropout = nn.Dropout(cfg.dropout)  # §5.4: dropout on embeddings + PE
        self.encoder = nn.ModuleList(EncoderLayer(cfg) for _ in range(cfg.n_layers))
        self.decoder = nn.ModuleList(DecoderLayer(cfg) for _ in range(cfg.n_layers))
        # Pre-LN stacks need a final LayerNorm; post-LN outputs are already normalised.
        pre = cfg.norm_position == "pre"
        self.enc_norm = nn.LayerNorm(d) if pre else nn.Identity()
        self.dec_norm = nn.LayerNorm(d) if pre else nn.Identity()
        # ... and the same matrix is the pre-softmax linear transformation.
        self.out_proj = nn.Linear(d, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.out_proj.weight = self.embed.weight
        self._init_weights()

    def _init_weights(self) -> None:
        # The paper does not specify an initialisation. Our choice: Xavier-uniform for every
        # projection matrix, zero biases, and N(0, d_model^-0.5) for the shared embedding so
        # that sqrt(d_model) * embedding has roughly unit variance per component.
        for name, p in self.named_parameters():
            if name.startswith("embed") or name.startswith("pos.learned"):
                continue
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
            elif name.endswith("bias"):
                nn.init.zeros_(p)
        nn.init.normal_(self.embed.weight, mean=0.0, std=self.cfg.d_model**-0.5)
        with torch.no_grad():
            self.embed.weight[self.cfg.pad_id].zero_()
        if not self.cfg.tie_embeddings:
            nn.init.normal_(self.out_proj.weight, mean=0.0, std=self.cfg.d_model**-0.5)

    def _embed(self, tokens: Tensor) -> Tensor:
        # §3.4: "In the embedding layers, we multiply those weights by sqrt(d_model)."
        x = self.embed(tokens) * math.sqrt(self.cfg.d_model)
        return self.emb_dropout(self.pos(x))

    def encode(self, src: Tensor) -> tuple[Tensor, Tensor]:
        """src (B, S) -> memory (B, S, d_model), src_mask (B, 1, 1, S)."""
        src_mask = padding_mask(src, self.cfg.pad_id)
        x = self._embed(src)
        for layer in self.encoder:
            x = layer(x, src_mask)
        return self.enc_norm(x), src_mask

    def decode(self, tgt_in: Tensor, memory: Tensor, src_mask: Tensor) -> Tensor:
        """tgt_in (B, T) shifted-right target -> logits (B, T, vocab)."""
        t = tgt_in.size(1)
        # §3.1: no attending to subsequent positions, and no attending to padding.
        # Sequences are right-padded and start with BOS, so key 0 is always legal and no
        # query row is ever fully masked.
        tgt_mask = causal_mask(t, tgt_in.device) & padding_mask(tgt_in, self.cfg.pad_id)
        x = self._embed(tgt_in)
        for layer in self.decoder:
            x = layer(x, memory, src_mask, tgt_mask)
        return self.out_proj(self.dec_norm(x))

    def forward(self, src: Tensor, tgt_in: Tensor) -> Tensor:
        memory, src_mask = self.encode(src)
        return self.decode(tgt_in, memory, src_mask)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())
