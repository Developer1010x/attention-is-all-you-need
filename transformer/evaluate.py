"""Translate a split and score it with sacreBLEU on detokenised text.

python -m transformer.evaluate --run runs/base --split test --average 5
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from sacrebleu.metrics import BLEU

from .data import BOS_ID, DATA_DIR, EOS_ID, SPLITS, TGT_LANG, collate, load_bpe, load_split
from .data import read_lines as read_text_lines
from .decode import beam_search, greedy_decode
from .model import ModelConfig, Transformer
from .optim import average_checkpoints
from .train import pick_device


def load_model(ckpts: list[Path], device: torch.device) -> Transformer:
    """Load one checkpoint, or the element-wise average of several (§6.1)."""
    meta = torch.load(ckpts[-1], map_location="cpu", weights_only=True)
    model = Transformer(ModelConfig(**meta["model_config"]))
    state = average_checkpoints(ckpts) if len(ckpts) > 1 else meta["model"]
    model.load_state_dict(state)
    return model.to(device).eval()


def translate(
    model: Transformer,
    src: list[list[int]],
    method: str,
    beam_size: int = 4,
    alpha: float = 0.6,
    batch_sentences: int = 128,
) -> list[list[int]]:
    """Decode every source sentence; batches are formed by length and results re-ordered."""
    device = next(model.parameters()).device
    order = sorted(range(len(src)), key=lambda i: len(src[i]))
    out: list[list[int] | None] = [None] * len(src)
    for start in range(0, len(order), batch_sentences):
        idx = order[start : start + batch_sentences]
        batch = collate([src[i] for i in idx], [[0] for _ in idx]).to(device)
        if method == "greedy":
            hyps = greedy_decode(model, batch.src, BOS_ID, EOS_ID)
        else:
            hyps = beam_search(model, batch.src, BOS_ID, EOS_ID, beam_size, alpha)
        for i, h in zip(idx, hyps, strict=True):
            out[i] = h
    return out  # type: ignore[return-value]


def bleu(hyps: list[str], refs: list[str]) -> tuple[float, str]:
    """Corpus sacreBLEU (default 13a tokenisation, case-sensitive) on detokenised strings."""
    metric = BLEU()
    score = metric.corpus_score(hyps, [refs])
    return score.score, str(metric.get_signature())


def evaluate_run(
    ckpts: list[Path],
    split: str,
    methods: list[str],
    data_dir: Path = DATA_DIR,
    device_name: str = "auto",
    beam_size: int = 4,
    alpha: float = 0.6,
    save_dir: Path | None = None,
) -> dict:
    device = pick_device(device_name)
    sp = load_bpe(data_dir)
    model = load_model(ckpts, device)
    src, _ = load_split(split, data_dir)
    refs = read_text_lines(data_dir / "raw" / f"{split}.{TGT_LANG}")
    results = {}
    for method in methods:
        t0 = time.time()
        ids = translate(model, src, method, beam_size, alpha)
        hyps = [sp.decode(h) for h in ids]
        score, sig = bleu(hyps, refs)
        results[method] = {
            "bleu": round(score, 2),
            "signature": sig,
            "decode_s": round(time.time() - t0, 1),
        }
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            (save_dir / f"{split}.{method}.hyp.{TGT_LANG}").write_text("\n".join(hyps) + "\n")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True, help="run directory with ckpt_*.pt")
    ap.add_argument("--split", choices=list(SPLITS), default="test")
    ap.add_argument("--average", type=int, default=1, help="average the last N checkpoints")
    ap.add_argument("--methods", default="greedy,beam")
    ap.add_argument("--beam-size", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=0.6)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    ckpts = sorted(args.run.glob("ckpt_*.pt"))[-args.average :]
    if not ckpts:
        raise SystemExit(f"no checkpoints in {args.run}")
    res = evaluate_run(
        ckpts,
        args.split,
        args.methods.split(","),
        args.data_dir,
        args.device,
        args.beam_size,
        args.alpha,
        save_dir=args.run / f"hyp_avg{len(ckpts)}",
    )
    record = {"run": str(args.run), "split": args.split, "checkpoints": [c.name for c in ckpts]}
    record.update(res)
    print(json.dumps(record, indent=2))
    with open(args.run / "eval.jsonl", "a") as f:
        f.write(json.dumps(record) + "\n")


if __name__ == "__main__":
    main()
