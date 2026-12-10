# attention-is-all-you-need: design

The theory is in [EXPLAINED.md](../EXPLAINED.md). This document describes how the code is organised.

## Pipeline

```mermaid
flowchart TD
    A[Multi30k raw text] --> B[Shared BPE model, 8,000 pieces]
    B --> C[(encoded splits in data/)]
    C --> D[Training with token-based batches]
    D --> E[(checkpoints in runs/)]
    E --> F[Average the last 5]
    F --> G[Greedy or beam decoding]
    G --> H[sacreBLEU]
```

## Modules (`transformer/`)

| Module | Responsibility |
|---|---|
| `data.py` | download, checksums, BPE, batching and padding |
| `model.py` | masks, attention, feed-forward network, positions, layers and weight tying |
| `optim.py` | optimiser settings, schedule, label smoothing and checkpoint averaging |
| `train.py` | training loop, validation and checkpoints |
| `decode.py` | greedy decoding and batched beam search |
| `evaluate.py` | load a model, translate a split and score it |
| `ablate.py` | train and score each variant, then summarise |

## Data and model

- A source sentence is its BPE ids followed by EOS; the decoder input starts with BOS.
- Examples are sorted by length, and a batch is closed when its padded source or target side
  would exceed the token limit.
- One matrix is used for the source embedding, the target embedding and the output projection.
- A boolean mask that is `True` where attention is allowed is used throughout.

## Decoding

Both decoders re-run the decoder on the whole prefix at each step. Beam search ranks finished
hypotheses by log-probability divided by the GNMT length penalty, and stops a sentence once its
k-th best finished hypothesis beats the best unfinished one at the current length.

## Files written

Each training run writes `config.json`, `log.jsonl`, `train_summary.json` and its checkpoints to
`runs/<name>/`. `make eval` adds `eval.jsonl` and the translations. The ablation appends to
`results/ablation.jsonl` and rewrites `results/ablation.md`; a finished run is skipped on restart.

## Decisions and trade-offs

- Multi30k instead of WMT 2014: trains in about an hour, but its BLEU cannot be compared with
  the paper's.
- Three layers instead of six: more epochs in the same time.
- No key/value cache and no fused attention: slower, but each step is easy to follow.
