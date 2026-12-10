# attention-is-all-you-need: requirements

This document describes what the project does in version 0.1.0.

## Purpose

To implement the encoder-decoder Transformer of Vaswani et al. (2017) from scratch, train it on
Multi30k German to English with the paper's recipe at small scale, and repeat part of its
ablation study.

## Users

- Someone studying the paper who wants code that follows it section by section.
- Someone who wants to reproduce the results on one machine.

## Functional requirements

| ID | The code must | Where |
|---|---|---|
| F1 | download Multi30k from a pinned commit, check each file and train a shared BPE model | `transformer/data.py` (`make data`) |
| F2 | provide the encoder-decoder model with attention, feed-forward layers and positional encodings | `transformer/model.py` |
| F3 | train with Adam, the warm-up schedule and label smoothing, saving checkpoints | `transformer/train.py`, `transformer/optim.py` |
| F4 | translate with greedy decoding or beam search with a length penalty | `transformer/decode.py` |
| F5 | average the last checkpoints and score translations with sacreBLEU | `transformer/evaluate.py` |
| F6 | run the reduced ablation study and write its table | `transformer/ablate.py` |

## Non-functional requirements

| ID | Requirement | How it is checked |
|---|---|---|
| N1 | Attention agrees with PyTorch's built-in implementation | `tests/test_model.py` |
| N2 | The decoder cannot see later positions, and padding is ignored | `tests/test_model.py` |
| N3 | The learning-rate schedule matches equation 3 | `tests/test_training.py` |
| N4 | Beam search with a beam of one equals greedy decoding | `tests/test_training.py` |
| N5 | CI needs no dataset download | tests marked `data` or `slow` are excluded |

## Environment

Python 3.12, installed through `uv`. The code uses CUDA, then Apple MPS, then the CPU. The
published results are from an Apple M4.

## Out of scope

- WMT 2014 training and the paper's big model.
- The constituency parsing experiment.
- Multi-GPU training, mixed precision and a key/value cache for decoding.
