# The Transformer, explained against the code

A walkthrough of *Attention Is All You Need* (Vaswani et al., 2017,
[arXiv:1706.03762](https://arxiv.org/abs/1706.03762)), section by section, pointing at the
lines of this repository that implement each idea. Section and equation numbers refer to
arXiv v7 of the paper. Equations (1), (2) and (3) are the only numbered equations in it.

Contents

1. [The task and the shape of the model](#1-the-task-and-the-shape-of-the-model)
2. [Why attention replaced recurrence (§4, Table 1)](#2-why-attention-replaced-recurrence-4-table-1)
3. [Scaled dot-product attention (§3.2.1, Eq. 1)](#3-scaled-dot-product-attention-321-eq-1)
4. [Multi-head attention (§3.2.2)](#4-multi-head-attention-322)
5. [Masking (§3.1, §3.2.3)](#5-masking-31-323)
6. [Position-wise feed-forward network (§3.3, Eq. 2)](#6-position-wise-feed-forward-network-33-eq-2)
7. [Embeddings, weight tying and the sqrt(d_model) scale (§3.4)](#7-embeddings-weight-tying-and-the-sqrtd_model-scale-34)
8. [Positional encoding (§3.5)](#8-positional-encoding-35)
9. [Residual connections and LayerNorm (§3.1)](#9-residual-connections-and-layernorm-31)
10. [Training: batching, Adam and the LR schedule (§5.1, §5.3, Eq. 3)](#10-training-batching-adam-and-the-lr-schedule-51-53-eq-3)
11. [Regularisation: dropout and label smoothing (§5.4)](#11-regularisation-dropout-and-label-smoothing-54)
12. [Inference: checkpoint averaging and beam search (§6.1)](#12-inference-checkpoint-averaging-and-beam-search-61)
13. [What the ablations showed (§6.2, Table 3)](#13-what-the-ablations-showed-62-table-3)
14. [File tour](#14-file-tour)
15. [Ten interview questions](#15-ten-interview-questions)

---

## 1. The task and the shape of the model

Machine translation maps a source sentence `x_1..x_n` to a target sentence `y_1..y_m`.
The Transformer keeps the classic encoder-decoder split (§3): the **encoder** reads the
whole source at once and produces one vector per source token (the "memory"); the
**decoder** generates the target one token at a time, each step looking at the tokens it
has produced so far *and* at the encoder memory.

In this repository that is `Transformer.encode` and `Transformer.decode` in
[`transformer/model.py`](transformer/model.py). Training uses *teacher forcing*: the decoder
receives the true target shifted right by one (`BOS y_1 .. y_{m}`) and must predict
`y_1 .. y_m EOS` at every position in parallel (`collate` in
[`transformer/data.py`](transformer/data.py) builds `tgt_in` and `tgt_out`).

This repo is the full encoder-decoder model. A decoder-only GPT is the same decoder stack
with the cross-attention sub-layer removed and no encoder.

## 2. Why attention replaced recurrence (§4, Table 1)

§4 compares a layer type on three costs, with `n` the sequence length and `d` the width:

| layer | work per layer | sequential steps | longest path between two positions |
|---|---|---|---|
| self-attention | O(n² · d) | O(1) | O(1) |
| recurrent (RNN/LSTM) | O(n · d²) | O(n) | O(n) |
| convolution (kernel k) | O(k · n · d²) | O(1) | O(log_k n) (dilated) |
| restricted self-attention (window r) | O(r · n · d) | O(1) | O(n/r) |

Three consequences:

* **Parallelism.** An RNN must compute `h_t` after `h_{t-1}`: n dependent steps per layer.
  Self-attention computes every position in one batch of matrix multiplications, which is
  exactly what GPUs (and the Apple GPU used here) are good at. The paper's base model
  trained in 12 hours on 8 P100s (§5.2).
* **Path length.** Information from token 1 reaches token 50 in one attention hop, instead of
  passing through 49 recurrent updates. Shorter paths make long-range dependencies easier to
  learn (§4 cites Hochreiter et al.).
* **Cost.** Self-attention is quadratic in `n` but linear in `d`; recurrence is the
  opposite. For sentence-level translation `n` (tens of BPE tokens) is far below `d` (512),
  so attention is cheaper too. For long documents the n² term dominates, which is what
  later work (sparse, linear and flash attention) addresses.

## 3. Scaled dot-product attention (§3.2.1, Eq. 1)

```
Attention(Q, K, V) = softmax(Q Kᵀ / √d_k) V          (1)
```

Each query is compared with every key by a dot product; the softmax turns the scores into
weights that sum to one; the output is the weighted average of the values. Code:
`scaled_dot_product_attention` in `model.py`, five lines long.

**Why divide by √d_k?** Footnote 4 gives the argument: if the components of `q` and `k` are
independent with mean 0 and variance 1, then `q · k = Σ q_i k_i` has mean 0 and variance
`d_k`. With `d_k = 64` the raw scores have a standard deviation of 8, so the softmax is close
to one-hot and its gradient is close to zero almost everywhere. Dividing by √d_k restores unit
variance, keeping the softmax in a region where it still learns. Without the scale,
dot-product attention loses to additive attention at large `d_k` (§3.2.1, citing Britz et
al.); with it, it is as good and much faster because it is a plain matmul.

`tests/test_model.py::test_attention_matches_equation_1` checks the function against the
formula, and `test_attention_matches_torch_sdpa` against PyTorch's fused implementation.

## 4. Multi-head attention (§3.2.2)

```
MultiHead(Q, K, V) = Concat(head_1, ..., head_h) Wᴼ
head_i = Attention(Q W_iᵠ, K W_iᴷ, V W_iⱽ)
```

Instead of one attention over `d_model`-wide vectors, the model projects into `h` smaller
subspaces of size `d_k = d_v = d_model / h`, attends in each independently and concatenates.
One softmax can only produce one weighted average per position; "with a single attention
head, averaging inhibits this" (§3.2.2). With several heads, one head can track the
previous word while another tracks the subject of the sentence, for example.

Because each head is `h` times narrower, the total cost is about the same as one full-width
head. That is what Table 3 row (A) holds fixed: `h · d_k = d_model`.

In `MultiHeadAttention` the `h` projection matrices `W_iᵠ` (each `d_model × d_k`) are stored
side by side as one `nn.Linear(d_model, h·d_k)`, then reshaped to `(batch, h, length, d_k)`.
Same maths, one matmul instead of `h`. `d_k` and `d_v` are separate arguments so row (B),
which shrinks only `d_k`, can be run.

## 5. Masking (§3.1, §3.2.3)

Two masks, both boolean, `True` = may attend:

* **Padding mask** (`padding_mask`): sentences in a batch have different lengths and are
  right-padded with `<pad>`. No query may attend to a pad key, otherwise a sentence's
  representation would depend on how long its neighbours in the batch were.
  `test_batched_equals_unbatched_with_padding` proves that batching does not change outputs.
* **Causal mask** (`causal_mask`): during training the decoder sees the whole target at once,
  so position `i` must not look at positions `> i`. Otherwise it could copy the answer.
  §3.2.3: "We implement this inside of scaled dot-product attention by masking out (setting
  to −∞) all values in the input of the softmax which correspond to illegal connections."
  `exp(−∞) = 0`, so illegal positions get exactly zero weight.
  `test_decoder_has_no_future_leakage` changes every future token and checks that earlier
  logits do not move.

The decoder's self-attention uses `causal & padding`; the encoder's self-attention and the
decoder's cross-attention use the source padding mask.

## 6. Position-wise feed-forward network (§3.3, Eq. 2)

```
FFN(x) = max(0, x W₁ + b₁) W₂ + b₂                  (2)
```

Two linear layers with a ReLU, applied to every position separately and identically
(equivalently, two 1×1 convolutions). Attention moves information *between* positions; the
FFN transforms each position's vector. The inner width `d_ff` is 4 × `d_model` in the paper
(2048 vs 512), and the FFN holds about two thirds of an encoder layer's parameters (half of a decoder
layer's, which has two attention blocks).
`PositionwiseFeedForward` in `model.py`.

## 7. Embeddings, weight tying and the sqrt(d_model) scale (§3.4)

Three matrices in a translation model map between token ids and `d_model` vectors: source
embedding, target embedding, and the pre-softmax projection. The paper shares **one**
matrix for all three ("similar to [30]", Press and Wolf), which is possible because
source and target share a BPE vocabulary (§5.1). Benefits: fewer parameters (one
`vocab × d_model` matrix instead of three) and the output layer gets gradient for every
word that appears on either side.

Code: `self.out_proj.weight = self.embed.weight` in `Transformer.__init__`. The test
`test_embeddings_are_tied_to_output_projection` checks the two are the same tensor and that
the gradient from the output layer reaches the embedding.

**Why multiply by √d_model?** The paper only states that it does. The usual explanation,
and the reason for our initialisation: the shared matrix is initialised with small values
(here N(0, d_model^-½), which keeps the initial logits of the tied output layer small), so
each embedding component has variance `1/d_model`. Multiplying by √d_model gives unit
variance, the same scale as the sinusoidal positional encodings (values in [−1, 1]), so the
position signal neither drowns the word signal nor is drowned by it.
`test_embedding_is_scaled_by_sqrt_dmodel` checks the factor.

## 8. Positional encoding (§3.5)

Self-attention is permutation-equivariant: shuffle the input tokens and the outputs shuffle the same
way. Word order has to be injected explicitly. The paper adds a fixed vector to each
embedding:

```
PE(pos, 2i)   = sin(pos / 10000^(2i/d_model))
PE(pos, 2i+1) = cos(pos / 10000^(2i/d_model))
```

Each pair of dimensions is a sinusoid with its own wavelength, from 2π up to 10000·2π.
Low dimensions change quickly with position (fine detail); high dimensions change slowly
(coarse position). The paper's stated reason for this form: for any fixed offset `k`,
`PE(pos+k)` is a linear function of `PE(pos)` (each sin/cos pair is rotated by an angle
that depends only on `k`), which should make relative positions easy to attend to.
`test_sinusoid_relative_position_is_linear` verifies that rotation numerically, and
`test_sinusoidal_formula` checks values against the formula.

The paper also tried learned position embeddings and found "nearly identical results"
(Table 3 row (E)); it kept sinusoids because they "may allow the model to extrapolate to
sequence lengths longer than the ones encountered during training". Both are implemented
(`PositionalEncoding`, `pos_encoding="sinusoidal" | "learned"`).

## 9. Residual connections and LayerNorm (§3.1)

Every sub-layer (attention or FFN) is wrapped as

```
LayerNorm(x + Dropout(Sublayer(x)))      # "post-LN", the paper
```

The residual path lets gradients flow straight through a deep stack; LayerNorm keeps
activations at a stable scale. `SublayerConnection` in `model.py`.

**Pre-LN** (`x + Dropout(Sublayer(LayerNorm(x)))`, plus one final LayerNorm per stack) is a
later change, not in the paper. It keeps an un-normalised identity path from input to output,
which makes deep models train stably without a warm-up (Xiong et al., 2020, *On Layer
Normalization in the Transformer Architecture*). Post-LN normalises the residual stream after
every sub-layer; early in training its gradients near the output are large, which is one
reason the paper needs the learning-rate warm-up of §5.3. Available here as
`norm_position="pre"`; every experiment in the README uses the paper's post-LN.

## 10. Training: batching, Adam and the LR schedule (§5.1, §5.3, Eq. 3)

**Batching (§5.1).** Batches are defined by *tokens*, not sentences: "approximately 25000
source tokens and 25000 target tokens", grouped "by approximate sequence length". Grouping
by length keeps padding (wasted compute) low; counting tokens keeps the amount of signal per
step constant whether sentences are short or long. `token_batches` sorts by length, cuts a
batch when its padded source or target size would exceed `max_tokens`, and shuffles the batch
order every epoch. This repo uses 4096 tokens per side, because Multi30k is small and a batch
of 25k tokens would be ~6% of an epoch.

**Adam (§5.3).** β₁ = 0.9, β₂ = 0.98, ε = 10⁻⁹. β₂ = 0.98 is lower than Adam's default 0.999,
so the second-moment estimate adapts faster.

**Schedule (Eq. 3).**

```
lrate = d_model^-0.5 · min(step^-0.5, step · warmup^-1.5)      (3)
```

Linear warm-up for `warmup` steps, then decay ∝ 1/√step. The two branches meet at
`step = warmup`, where the rate peaks at `1/√(d_model · warmup)`: 7.0 × 10⁻⁴ for the paper's
d_model = 512, warmup = 4000. The `d_model^-0.5` factor lowers the rate for wider models.
Why warm up? At the start Adam's second-moment estimates are based on very few gradients and
are unreliable, and (as above) post-LN Transformers have large gradients near the output at
initialisation; a large step can then push the model somewhere it never recovers from.
`noam_lr` in [`transformer/optim.py`](transformer/optim.py), tested against hand-derived
values in `test_lr_schedule_matches_equation_3`.

## 11. Regularisation: dropout and label smoothing (§5.4)

**Residual dropout**: on the output of every sub-layer before it is added back, and on the
sum of embeddings and positional encodings, P_drop = 0.1. The paper mentions no attention-
weight dropout, so there is none here (`SublayerConnection.dropout`, `Transformer.emb_dropout`).

**Label smoothing** (Szegedy et al., 2016), ε_ls = 0.1. Instead of the one-hot target, train
against

```
q'(k) = (1 − ε) · [k = y] + ε / K          (K = vocabulary size)
```

so the loss is `(1 − ε) · NLL + ε · mean_k(−log p_k)`. The model is penalised for being
over-confident. The paper's own summary: it "hurts perplexity, as the model learns to be more
unsure, but improves accuracy and BLEU score". `label_smoothed_nll` returns both the smoothed
loss (what is optimised) and the plain NLL (what perplexity is reported from). It is tested
against `torch.nn.functional.cross_entropy(label_smoothing=ε)` and against an explicitly built
`q'` distribution.

## 12. Inference: checkpoint averaging and beam search (§6.1)

**Checkpoint averaging.** "For the base models, we used a single model obtained by averaging
the last 5 checkpoints, which were written at 10-minute intervals." Averaging weights from
nearby points late in training is a cheap ensemble: it smooths out the noise of the last
few updates. `average_checkpoints` in `optim.py`; checkpoints here are written every 500
steps instead of every 10 minutes.

**Greedy decoding** takes the most likely token at every step. It can commit early to a
word that leads nowhere.

**Beam search** keeps the `k` best partial translations (k = 4) and extends all of them at
every step. Raw log-probability always prefers short outputs (each extra token multiplies
in a probability < 1), so finished hypotheses are compared after dividing by the GNMT length
penalty (Wu et al., 2016, the paper's reference [38]):

```
lp(Y) = ((5 + |Y|) / 6)^α,    α = 0.6
```

Maximum output length is source length + 50, "but terminate early when possible" (§6.1).
`beam_search` in [`transformer/decode.py`](transformer/decode.py) is batched (sentences ×
beams flattened into one decoder batch). The stopping rule took one iteration: the first
version stopped a sentence once `k` hypotheses had finished (fairseq's rule), and the
overfit test caught it returning a short wrong hypothesis because poor beams happened to
emit EOS before the correct, longer one finished. The current rule stops when the k-th best
finished score already beats the best alive hypothesis at the current length.
`test_beam_size_one_equals_greedy` checks that k = 1 reproduces greedy exactly.

## 13. What the ablations showed (§6.2, Table 3)

See the README's results section for the numbers and the conditions. In short:

* **Dropout matters most (reproduces).** Without it the model memorises 29,000 captions: dev
  perplexity 7.68 against 6.18, and about 2 BLEU lost.
* **Small d_k hurts (reproduces).** A query and key squeezed into 8 numbers cannot express a
  precise match, so the attention weights are less informative.
* **Too many heads hurts (partly).** Sixteen heads means d_k = 16, so this is the same effect
  as row (B) seen from another side.
* **One head was not worse (does not reproduce).** Short captions with largely similar word
  order in both languages may simply not need several attention patterns per layer, and the
  model still has three layers. That explanation is a guess; it was not tested.
* **Learned positions were worse (does not reproduce)**, probably at least partly because of
  how they are initialised here. Sinusoids are useful from step 1; a small learned table has
  to grow first.
* **Label smoothing was inconclusive**: the gap is inside the seed noise.

The more useful lesson was about measurement. The first sweep scored one final checkpoint at a
high learning rate, and one run's BLEU moved six points within 100 steps: more than any effect
being measured. Measure the noise of the baseline before trusting a comparison.

## 14. File tour

| file | what it holds | paper |
|---|---|---|
| `transformer/model.py` | masks, Eq. 1 attention, multi-head attention, FFN, sinusoidal/learned positions, post-/pre-LN sub-layer wrapper, encoder/decoder layers, tied embeddings | §3.1–3.5 |
| `transformer/optim.py` | Adam settings, Eq. 3 schedule, label-smoothed loss, checkpoint averaging | §5.3, §5.4, §6.1 |
| `transformer/data.py` | Multi30k download (pinned commit + sha256), shared SentencePiece BPE, token-based batching, teacher-forcing shift | §5.1 |
| `transformer/decode.py` | greedy decoding, batched beam search with GNMT length penalty | §6.1 |
| `transformer/train.py` | training loop, validation perplexity, rolling checkpoints | §5 |
| `transformer/evaluate.py` | translate a split, detokenise, sacreBLEU with signature | §6.1 |
| `transformer/ablate.py` | reduced Table 3 sweep with a fixed step budget | §6.2 |
| `tests/` | the checks referenced throughout this document | |

## 15. Ten interview questions

**1. Why does self-attention scale the dot product by 1/√d_k?**
If query and key components are independent with unit variance, their dot product has
variance d_k. Large-magnitude scores saturate the softmax into a near one-hot distribution
whose gradients vanish. Dividing by √d_k returns the scores to unit variance (§3.2.1,
footnote 4).

**2. What is the computational complexity of a self-attention layer, and when is it worse
than an RNN?**
O(n²·d) work with O(1) sequential steps, versus O(n·d²) and O(n) steps for an RNN (Table 1).
It costs more than an RNN when n > d, i.e. for long sequences; memory for the n×n score
matrix grows quadratically as well.

**3. Why multiple heads instead of one big head?**
One softmax gives one weighted average per position. Several narrower heads can attend to
different positions for different reasons (syntax, coreference, adjacent words) at about the
same total cost, since h·d_k = d_model. Table 3 (A): one head was 0.9 BLEU worse than the
best setting; very many heads also hurt.

**4. How does the decoder avoid looking at future tokens during training, and why is that
needed?**
A lower-triangular mask sets scores for positions j > i to −∞ before the softmax, giving them
zero weight. Training feeds the whole shifted target in parallel, so without the mask
position i could read token i, which it is supposed to predict; at inference that token does
not exist yet.

**5. Why does the Transformer need positional encodings, and why sinusoids?**
Attention is permutation-equivariant, so order must be added explicitly. Sinusoids need no
parameters, let PE(pos+k) be a linear function of PE(pos) (helpful for relative attention),
and may extrapolate to longer sequences. Learned embeddings worked as well in the paper
(Table 3 (E)).

**6. What is weight tying and what does it buy?**
The source embedding, target embedding and pre-softmax projection share one matrix (§3.4),
which needs a shared vocabulary. It removes two vocab×d_model matrices (about 19M parameters
each at the paper's scale) and lets the output layer learn from every input occurrence of a
word. The embedding is multiplied by √d_model before use.

**7. Post-LN vs Pre-LN: what is the difference and why did the field move to Pre-LN?**
Post-LN (the paper) normalises after adding the residual: LN(x + F(x)). Pre-LN normalises
the sub-layer input: x + F(LN(x)), leaving a clean identity path. Pre-LN trains deep stacks
stably, often without warm-up; post-LN can reach slightly better results when it does train
but needs careful warm-up.

**8. Explain the learning-rate schedule of Eq. 3. Why warm up?**
Linear increase for warmup steps, then decay ∝ step^-0.5, scaled by d_model^-0.5; the peak
is 1/√(d_model·warmup). Early Adam variance estimates are noisy and post-LN gradients are
large at initialisation, so big early steps destabilise training.

**9. What does label smoothing do to perplexity and BLEU, and why?**
The target puts 1−ε on the correct token and spreads ε over the vocabulary. The model is
discouraged from assigning probability ~1 to anything, so the likelihood of the true token
(and so perplexity) gets worse, but the ranking of candidates (what BLEU and accuracy
depend on) improves and the model is better calibrated for beam search (§5.4).

**10. Why beam search with a length penalty instead of greedy decoding?**
Greedy makes irrevocable choices; beam search keeps k alternatives and recovers when an early
high-probability token leads to a poor continuation. Summed log-probabilities favour short
outputs, so finished hypotheses are compared after dividing by lp(Y) = ((5+|Y|)/6)^α. The
paper uses k = 4, α = 0.6, max length = source length + 50 (§6.1).
