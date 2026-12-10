# Attention Is All You Need, reproduced from scratch

[![CI](https://github.com/Developer1010x/attention-is-all-you-need/actions/workflows/ci.yml/badge.svg)](https://github.com/Developer1010x/attention-is-all-you-need/actions/workflows/ci.yml)

A from-scratch PyTorch implementation of the **encoder-decoder Transformer** from

> Ashish Vaswani, Noam Shazeer, Niki Parmar, Jakob Uszkoreit, Llion Jones, Aidan N. Gomez,
> Łukasz Kaiser, Illia Polosukhin. *Attention Is All You Need.* NeurIPS 2017.
> [arXiv:1706.03762](https://arxiv.org/abs/1706.03762)

trained for German→English translation on Multi30k on a single Apple M4 laptop, with the
paper's training recipe (§5), inference recipe (§6.1) and a reduced version of its ablation
study (§6.2, Table 3). Every equation and hyper-parameter was checked against the arXiv v7
text, and the code cites the section or equation it implements.

[EXPLAINED.md](EXPLAINED.md) is a teaching walkthrough mapping each part of the paper to the
code, with ten interview questions and answers.

## Contents

- [What is implemented](#what-is-implemented)
- [Architecture](#architecture)
- [Quickstart](#quickstart)
- [Results](#results)
- [Ablation study (reduced Table 3)](#ablation-study-reduced-table-3)
- [Design decisions and trade-offs](#design-decisions-and-trade-offs)
- [Reproducing the results](#reproducing-the-results)
- [Limitations](#limitations)
- [Repository layout](#repository-layout)
- [Documentation](#documentation)
- [Citation](#citation)

## What is implemented

| paper | component | where |
|---|---|---|
| §3.2.1, Eq. 1 | scaled dot-product attention with −∞ masking | `transformer/model.py` |
| §3.2.2 | multi-head attention (separate `d_k` and `d_v`) | `transformer/model.py` |
| §3.3, Eq. 2 | position-wise feed-forward network | `transformer/model.py` |
| §3.5 | sinusoidal positional encoding, plus learned positions (Table 3 (E)) | `transformer/model.py` |
| §3.1 | encoder and decoder stacks, residual + post-LayerNorm, causal and padding masks, cross-attention | `transformer/model.py` |
| §3.4 | shared source/target BPE vocabulary, embeddings tied to the pre-softmax projection, ×√d_model | `transformer/model.py`, `transformer/data.py` |
| §5.1 | token-based batching by approximate length | `transformer/data.py` |
| §5.3, Eq. 3 | Adam (β₁ 0.9, β₂ 0.98, ε 10⁻⁹), warm-up + inverse-square-root schedule | `transformer/optim.py` |
| §5.4 | residual and embedding dropout (0.1), label smoothing (ε_ls 0.1) | `transformer/model.py`, `transformer/optim.py` |
| §6.1 | checkpoint averaging (last 5), beam search (beam 4, length penalty α 0.6, max length = source + 50) | `transformer/optim.py`, `transformer/decode.py` |
| §6.2 | Table 3 rows (A), (B), (D), (E) at small scale | `transformer/ablate.py` |
| (later work) | Pre-LN option (`--norm-position pre`), not used in any result below | `transformer/model.py` |

**Not implemented / not reproduced:** WMT 2014 En-De and En-Fr training (4.5M and 36M
sentence pairs, 8 GPUs), the big model, Table 3 row (C) (model size), the English
constituency parsing experiment (§6.3), multi-GPU training, mixed precision, and a key/value
cache for decoding.

## Architecture

```
            source (German BPE ids)                    target so far (BOS y1 .. y_t)
                     │                                             │
      shared embedding × √d_model                   shared embedding × √d_model
         + positional encoding                         + positional encoding
             dropout 0.1                                    dropout 0.1
                     │                                             │
   ┌─────────────────▼─────────────────┐       ┌───────────────────▼───────────────────┐
   │  Encoder layer  (× N)             │       │  Decoder layer  (× N)                 │
   │  ┌─────────────────────────────┐  │       │  ┌─────────────────────────────────┐  │
   │  │ multi-head self-attention   │  │       │  │ masked multi-head self-attention│  │
   │  │ (source padding mask)       │  │       │  │ (causal + padding mask)         │  │
   │  └──────────── Add & LayerNorm ┘  │       │  └──────────────── Add & LayerNorm ┘  │
   │  ┌─────────────────────────────┐  │memory │  ┌─────────────────────────────────┐  │
   │  │ position-wise FFN (Eq. 2)   │  ├──────►│  │ multi-head cross-attention      │  │
   │  └──────────── Add & LayerNorm ┘  │ K, V  │  │ Q from decoder, K/V from encoder│  │
   └───────────────────────────────────┘       │  └──────────────── Add & LayerNorm ┘  │
                                               │  ┌─────────────────────────────────┐  │
                                               │  │ position-wise FFN (Eq. 2)       │  │
                                               │  └──────────────── Add & LayerNorm ┘  │
                                               └───────────────────┬───────────────────┘
                                                                   │
                                          linear (weights tied to the shared embedding)
                                                                   │
                                                          softmax → next token
```

Every "Add & LayerNorm" is `LayerNorm(x + Dropout(Sublayer(x)))` (§3.1, §5.4).

## Quickstart

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. Runs on Apple-silicon GPUs (MPS),
CUDA or CPU.

```bash
make setup    # .venv with torch, sentencepiece, sacrebleu, pytest, ruff
make data     # download Multi30k (pinned commit, sha256-checked), train BPE, encode
make test     # full test suite
make train    # train the scaled-down base model (65 min on an M4)
make eval     # sacreBLEU on test2016, greedy vs beam, last vs averaged checkpoints
make ablate   # reduced Table 3 study (19 runs, roughly 5-9 min each)
make lint     # ruff
```

Translate interactively from Python:

```python
from pathlib import Path
import torch
from transformer.data import BOS_ID, EOS_ID, collate, load_bpe
from transformer.decode import beam_search
from transformer.evaluate import load_model

sp = load_bpe()
model = load_model(sorted(Path("runs/base").glob("ckpt_*.pt"))[-5:], torch.device("cpu"))
src = collate([sp.encode("Ein Hund rennt über eine Wiese.")], [[0]]).src
print(sp.decode(beam_search(model, src, BOS_ID, EOS_ID, beam_size=4, alpha=0.6)[0]))
```

## Results

**These BLEU scores are not comparable to the paper's 27.3 (base) / 28.4 (big) on WMT 2014
English→German.** Different language direction, a different and much easier dataset
(short image captions), a much smaller model and a single laptop GPU. What this section
shows is that the recipe works end to end and that its inference tricks behave as §6.1
describes.

### Main run: scaled-down base model, Multi30k German→English

| | |
|---|---|
| data | Multi30k Task 1, 29,000 training pairs; scored on test2016 (`test_2016_flickr`, 1,000 sentences) |
| model | post-LN encoder-decoder, N = 3, d_model 512, h 8, d_k = d_v 64, d_ff 2048, P_drop 0.1, ε_ls 0.1, sinusoidal positions, tied 8k shared BPE embeddings, 26.17M parameters |
| training | Adam (0.9, 0.98, 1e-9), Eq. 3 with warm-up 1,000, ~4,096 source + 4,096 target tokens per batch, 7,289 steps = 57 epochs = 24.8M target tokens, seed 1 |
| hardware | Apple M4 (10-core CPU/GPU, 24 GB), macOS 26.7.3, PyTorch 2.15.0 on MPS, fp32; 65.0 min of training (about 6.4k target tokens/s) |
| scoring | sacreBLEU 2.6.0 on detokenised output, signature `nrefs:1\|case:mixed\|eff:no\|tok:13a\|smooth:exp\|version:2.6.0` |

| decoding | last checkpoint (step 7,289) | average of last 5 checkpoints (steps 5,500–7,289) |
|---|---:|---:|
| greedy | 37.50 | 38.86 |
| beam search, k = 4, α = 0.6 | 38.08 | **39.66** |

On the dev set the averaged model scores 40.22 greedy and 40.70 with the beam. This is a single
run with a single seed; in the ablation below, seeds of one configuration differ by up to 2.4
BLEU, so 39.66 is one draw, not a stable figure.

What reproduces from §6.1: **checkpoint averaging helped** (+1.36 greedy, +1.58 beam). That is
not luck with the last checkpoint: the five averaged checkpoints score 38.05–38.33 on their own
(beam, test2016; `results/base/checkpoint_bleu.jsonl`). **Beam search beat greedy** (+0.58 on
the last checkpoint, +0.80 on the average), for this one model. 

**Over-fitting.** Validation perplexity (per BPE token, from the unsmoothed NLL) bottomed
out early and then rose while training loss kept falling:

| step | 500 | 1,000 | 2,000 | 3,000 | 4,000 | 5,000 | 6,000 | 7,000 | 7,289 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| epoch | 4 | 8 | 16 | 24 | 31 | 39 | 47 | 54 | 57 |
| valid PPL | 15.32 | 8.56 | 6.10 | 6.09 | 6.34 | 6.61 | 6.95 | 7.20 | 7.35 |

So the 65-minute budget was about twice as long as needed for perplexity. Rising perplexity
does not necessarily mean falling BLEU (the model becomes over-confident on wrong tokens,
which hurts likelihood more than the arg-max), but intermediate checkpoints were not kept,
so whether BLEU peaked earlier as well was **not measured**. Full logs: `results/base/`.

## Ablation study (reduced Table 3)

**Conditions.** A small base (post-LN, N = 3, d_model 256, h 8, d_ff 1,024, 7.58M parameters),
1,500 steps per run (about 12 epochs), warm-up 400, Eq. 3 multiplied by 0.5, scored on the
1,014-sentence dev set with beam 4 on the average of the last five checkpoints (50 steps
apart). Three seeds for the base, two for each variant. Perplexity is per BPE token, lower is
better, for the same averaged weights. sacreBLEU signature as above.

| row | variant | params (M) | seeds | dev PPL | dev BLEU (beam 4) | per-seed BLEU | BLEU vs base |
|---|---|---:|---:|---:|---:|---|---:|
| base | h=8, d_k=d_v=32 | 7.58 | 3 | 6.18 | 38.63 | 39.61, 37.32, 38.97 |  |
| (A) | h=1, d_k=d_v=256 | 7.58 | 2 | 5.98 | 38.59 | 39.75, 37.43 | -0.04 |
| (A) | h=4, d_k=d_v=64 | 7.58 | 2 | 5.90 | 38.50 | 38.94, 38.07 | -0.13 |
| (A) | h=16, d_k=d_v=16 | 7.58 | 2 | 6.42 | 36.91 | 38.03, 35.79 | -1.72 |
| (B) | d_k=16 (d_v=32) | 6.99 | 2 | 6.46 | 36.78 | 37.97, 35.60 | -1.85 |
| (B) | d_k=8 (d_v=32) | 6.69 | 2 | 6.77 | 35.86 | 36.66, 35.07 | -2.77 |
| (D) | P_drop=0.0 | 7.58 | 2 | 7.68 | 36.48 | 36.48, 36.49 | -2.15 |
| (D) | eps_ls=0.0 | 7.58 | 2 | 6.18 | 37.75 | 38.37, 37.14 | -0.88 |
| (E) | learned positional embedding | 7.71 | 2 | 6.42 | 36.15 | 36.75, 35.55 | -2.48 |

**Noise.** The base alone spans 37.32–39.61 BLEU and 6.11–6.30 perplexity over three seeds.
Seed 2 scored lower than seed 1 in nearly every row. The last column compares means, and the
base mean has one more seed than the others. A difference is called clear below only if
**both** seeds fall outside the base's range; with two seeds that is a rule of thumb, not a
significance test.

| paper's conclusion (§6.2) | here | verdict |
|---|---|---|
| (D) dropout is "very helpful" against over-fitting | without it, 2.2 BLEU lower and perplexity 7.68 vs 6.18; both seeds outside the base range on both metrics | **reproduces** |
| (B) reducing d_k hurts | d_k = 8 is clearly worse on both metrics; d_k = 16 is clearly worse on perplexity, but one seed's BLEU is inside the base range | **reproduces** for d_k = 8, partly for 16 |
| (A) too many heads hurts | h = 16 is clearly worse on perplexity; BLEU is 1.7 lower but one seed is inside the range. Its d_k is 16, the same as the paper's 32-head row | **partly** |
| (A) one head is worse (−0.9 BLEU) | h = 1 is level on BLEU and slightly *better* on perplexity, as is h = 4 | **does not reproduce** |
| (D) label smoothing hurts perplexity, helps BLEU | without it, perplexity is unchanged and BLEU is 0.9 lower, inside the noise | **inconclusive** |
| (E) learned positions ≈ sinusoids | learned positions are 2.5 BLEU worse, clear on both metrics | **does not reproduce** |

Row (E) has a confound: the learned table is initialised at N(0, d_model^-½) and, unlike the
token embeddings, is not multiplied by √d_model, so it starts 16 times smaller than they are
and has only 1,500 steps to grow. This may be our initialisation rather than the method.

**A scoring problem found on the way.** The first version used Eq. 3 unscaled and scored the
last checkpoint, as Table 3 does. Two seeds of the same configuration then came out at 28.79
and 33.39. Scoring checkpoints 25 steps apart within *one* run gave greedy dev BLEU from 24.7
to 30.9, with output length from 0.95 to 1.31 times the reference: with d_model 256 and a
400-step warm-up Eq. 3 peaks at 3.1e-3, and the model was still jumping about when scored.
Halving the rate and averaging checkpoints was adopted for every row, and those records were
set aside in `results/unstable_protocol/`. The change was chosen on the dev set.

**Timings are not comparable between rows.** The Mac was on mains power until 13:44 and then
on battery in Low Power Mode for part of the sweep, and it slept between about 14:16 and
16:54 (the `wall_s` of 9,764 s for h = 16, seed 2 is mostly sleep). This affects time, not
BLEU or perplexity.
Raw records: `results/ablation.jsonl`.

## Design decisions and trade-offs

* **Multi30k De→En instead of WMT 2014 En-De.** WMT14 (4.5M pairs) needs days of multi-GPU
  time; Multi30k (29,000 training pairs of image captions) trains in about an hour on a laptop
  GPU. The cost: sentences are short and formulaic, so absolute BLEU is much higher than on
  news text and the regime is small-data (over-fitting matters more than in the paper).
* **Scaled-down "base".** The main model keeps the paper's widths (d_model 512, h 8,
  d_k = d_v 64, d_ff 2048, P_drop 0.1, ε_ls 0.1) but uses N = 3 layers instead of 6. On the M4
  a 40-second probe of the 6-layer model ran at about 3.5k target tokens/s, against 6.4k for
  the 3-layer run, so it would have seen roughly half as many epochs in the same hour.
* **Smaller batches and shorter warm-up.** 4,096 source and 4,096 target tokens per batch
  (paper: ~25,000 each), and warm-up 1,000 steps (paper: 4,000) because the whole run is
  about 7.3k steps, not 100k. Eq. 3 is unscaled in the
  main run; the ablation multiplies it by 0.5 for the reason given above.
* **Shared SentencePiece BPE, 8,000 pieces.** §5.1 uses a shared ~37k BPE vocabulary for
  4.5M sentence pairs; 8k is proportionate for 29k pairs. SentencePiece works on raw text and
  decodes back to detokenised text, so BLEU is computed on detokenised output against the
  untouched references (sacreBLEU's recommended practice) with no Moses scripts.
* **Checkpoints every 500 steps** instead of every 10 minutes, keeping the last 5 for
  averaging (§6.1).
* **Initialisation.** The paper does not specify one. Projections use Xavier-uniform; the
  shared embedding is N(0, d_model^-½) so that after the ×√d_model scale it has unit
  variance, matching the sinusoids' range.
* **No attention-weight dropout.** §5.4 lists only residual and embedding dropout, so that is
  all this implementation applies (some later implementations add attention dropout).
* **Readable over fast.** Attention is written out (not `torch.nn.functional.
  scaled_dot_product_attention`, though a test checks they agree), the decoder re-runs the
  full prefix at every step instead of using a key/value cache, and training is fp32. That
  costs speed; the gain is that every line maps onto the paper.
* **Beam stopping rule.** A sentence stops when the k-th best finished hypothesis scores at
  least as well as the best alive hypothesis at the current length. The simpler "stop after k
  hypotheses finish" rule was tried first; the overfit test showed it returning a short wrong
  translation. See [EXPLAINED.md §12](EXPLAINED.md#12-inference-checkpoint-averaging-and-beam-search-61).
* **Fixed step budget for the ablation**, like Table 3's fixed 100k steps, rather than a fixed
  wall-clock budget; per-run time is reported alongside.

## Reproducing the results

Everything below was run on the Apple M4 described above, in this order.

```bash
make setup
make data      # prints the sha256 of each file and BPE token counts
make test      # 35 tests
make train     # = python -m transformer.train --name base --d-model 512 --n-heads 8 \
               #     --d-ff 2048 --n-layers 3 --max-tokens 4096 --max-steps 7289 \
               #     --warmup-steps 1000 --eval-every 500 --ckpt-every 500 --keep-ckpts 5
make eval      # last checkpoint, then the average of the last 5; greedy and beam
make ablate    # = python -m transformer.ablate --steps 1500 --warmup 400 \
               #     --lr-scale 0.5 --seeds 1,2   (plus a third seed for base)
```

* The reported main run was stopped by a 65-minute wall-clock cap (`--max-minutes 65`),
  which it hit at step 7,289 (power mode was not recorded); `make train` fixes `--max-steps 7289` instead so the run is
  the same length on any hardware.
* `make eval` appends to `runs/base/eval.jsonl` and writes hypotheses to
  `runs/base/hyp_avg{1,5}/`. `make ablate` appends to `results/ablation.jsonl` (finished
  runs are skipped if it is restarted) and rewrites `results/ablation.md`.
* Seeds fix initialisation and batch order. MPS kernels are not bit-for-bit deterministic, so
  a re-run will land close to, but not exactly on, the numbers above.
* Multi30k is fetched from a pinned commit (`a3d2e0d`) of
  [multi30k/dataset](https://github.com/multi30k/dataset) and each file's sha256 is checked
  before use (`transformer/data.py`).
* CI (`.github/workflows/ci.yml`) runs ruff and `make test-fast` (everything except tests
  marked `slow` or `data`) on Ubuntu with CPU-only PyTorch.

## Limitations

* **Not the paper's benchmark.** No WMT 2014 training or newstest2014 evaluation, so nothing
  here confirms the 27.3 / 28.4 BLEU of Table 2. Multi30k captions are short and repetitive;
  conclusions that depend on long sentences or large data may not transfer either way.
* **One seed for the main run**, two for each ablation row and three for its base. Several
  ablation differences are no larger than the seed-to-seed spread.
* **The ablation departs from Table 3's method**: averaged checkpoints (the paper used none)
  and a halved learning rate. h = 32 and the "more dropout / more smoothing" rows were cut for
  time.
* **The main run's learning rate was not tuned.** Halving Eq. 3 helped the small model a lot;
  whether it would help the main model was not tested.
* **Small scale everywhere.** N = 3 instead of 6, d_model 256 for the ablation, batches about
  a sixth of the paper's, 1.5k-step ablation runs instead of 100k. Table 3's effects were
  measured on a well-trained model; ours are measured on short runs, where for example
  regularisation has had little time to matter.
* **The main run over-fitted** (validation perplexity rose after about 24 epochs) and no early
  stopping was used. Intermediate checkpoints were not kept, so BLEU at the perplexity
  minimum is unknown.
* **Dev BLEU for the ablation, test BLEU for the main run**, as in the paper (Table 3 is on
  newstest2013, Table 2 on newstest2014). Test2016 was not used for any choice made here.
* **Throughput is modest.** fp32, no fused attention, no key/value cache in decoding, single
  device: clarity was preferred over speed.
* **MPS non-determinism**: re-runs will differ slightly from the reported numbers.

## Repository layout

```
transformer/
  model.py      attention, multi-head, FFN, positional encodings, encoder/decoder, tying
  optim.py      Adam settings, Eq. 3 schedule, label smoothing, checkpoint averaging
  data.py       Multi30k download + checksums, shared BPE, token batching
  decode.py     greedy decoding, batched beam search with GNMT length penalty
  train.py      training loop (CLI: python -m transformer.train --help)
  evaluate.py   translation + sacreBLEU (CLI: python -m transformer.evaluate --help)
  ablate.py     reduced Table 3 sweep
tests/          pytest suite (markers: slow, data)
results/        JSON/Markdown results copied from the runs reported here
docs/           requirements and design
EXPLAINED.md    paper-to-code walkthrough and interview questions
```

## Documentation

- [Requirements](docs/REQUIREMENTS.md)
- [Design](docs/DESIGN.md)
- [Explained](EXPLAINED.md)

## Citation

```bibtex
@inproceedings{vaswani2017attention,
  title     = {Attention Is All You Need},
  author    = {Vaswani, Ashish and Shazeer, Noam and Parmar, Niki and Uszkoreit, Jakob and
               Jones, Llion and Gomez, Aidan N. and Kaiser, {\L}ukasz and Polosukhin, Illia},
  booktitle = {Advances in Neural Information Processing Systems},
  volume    = {30},
  year      = {2017},
  url       = {https://arxiv.org/abs/1706.03762}
}

@inproceedings{elliott2016multi30k,
  title     = {Multi30K: Multilingual English-German Image Descriptions},
  author    = {Elliott, Desmond and Frank, Stella and Sima'an, Khalil and Specia, Lucia},
  booktitle = {Proceedings of the 5th Workshop on Vision and Language},
  pages     = {70--74},
  year      = {2016},
  doi       = {10.18653/v1/W16-3210}
}
```

## Licence

Code: MIT (see [LICENSE](LICENSE)). The Multi30k data is not redistributed here; `make data`
downloads it from the [multi30k/dataset](https://github.com/multi30k/dataset) repository,
which does not state a licence for the text. Use it for research and cite the paper above.
