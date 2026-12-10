"""Train a Transformer on Multi30k De->En following the recipe of §5.

python -m transformer.train --name base --max-steps 6000 ...   (see --help)
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch

from .data import DATA_DIR, PAD_ID, collate, load_bpe, load_split, token_batches
from .model import ModelConfig, Transformer
from .optim import label_smoothed_nll, make_optimizer, noam_lr, set_lr


@dataclass
class TrainConfig:
    name: str = "base"
    # model (defaults: the scaled-down "base" used in the README)
    d_model: int = 256
    n_heads: int = 8
    d_k: int | None = None
    d_v: int | None = None
    d_ff: int = 1024
    n_layers: int = 3
    dropout: float = 0.1
    pos_encoding: str = "sinusoidal"
    norm_position: str = "post"
    # optimisation
    label_smoothing: float = 0.1
    max_tokens: int = 4096  # per batch, source and target each (§5.1 used ~25000)
    max_steps: int = 6000
    warmup_steps: int = 1000  # §5.3 used 4000 out of 100k steps
    lr_scale: float = 1.0
    max_minutes: float | None = None  # optional wall-clock cap
    seed: int = 1
    # bookkeeping
    eval_every: int = 500
    ckpt_every: int = 500
    keep_ckpts: int = 5
    out_dir: str = "runs"
    data_dir: str = str(DATA_DIR)
    device: str = "auto"

    def model_config(self, vocab_size: int) -> ModelConfig:
        return ModelConfig(
            vocab_size=vocab_size,
            d_model=self.d_model,
            n_heads=self.n_heads,
            d_k=self.d_k,
            d_v=self.d_v,
            d_ff=self.d_ff,
            n_layers=self.n_layers,
            dropout=self.dropout,
            pos_encoding=self.pos_encoding,
            norm_position=self.norm_position,
            pad_id=PAD_ID,
        )


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)


@torch.no_grad()
def evaluate_loss(
    model: Transformer, src, tgt, device: torch.device, max_tokens: int, epsilon: float
) -> dict:
    """Mean smoothed loss and per-BPE-token perplexity (from the plain NLL) on a split."""
    model.eval()
    tot_loss = tot_nll = 0.0
    tot_tok = 0
    for idx in token_batches(src, tgt, max_tokens, shuffle=False):
        batch = collate([src[i] for i in idx], [tgt[i] for i in idx]).to(device)
        logits = model(batch.src, batch.tgt_in)
        loss, nll, n = label_smoothed_nll(
            logits.reshape(-1, logits.size(-1)), batch.tgt_out.reshape(-1), epsilon, PAD_ID
        )
        tot_loss += float(loss)
        tot_nll += float(nll)
        tot_tok += n
    model.train()
    return {
        "loss": tot_loss / tot_tok,
        "nll": tot_nll / tot_tok,
        "ppl": math.exp(tot_nll / tot_tok),
    }


def train(cfg: TrainConfig) -> dict:
    seed_everything(cfg.seed)
    device = pick_device(cfg.device)
    data_dir = Path(cfg.data_dir)
    vocab_size = load_bpe(data_dir).vocab_size()
    tr_src, tr_tgt = load_split("train", data_dir)
    va_src, va_tgt = load_split("valid", data_dir)

    mcfg = cfg.model_config(vocab_size)
    model = Transformer(mcfg).to(device)
    optimizer = make_optimizer(model.parameters())
    run_dir = Path(cfg.out_dir) / cfg.name
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    log_f = open(run_dir / "log.jsonl", "w")

    def log(rec: dict) -> None:
        log_f.write(json.dumps(rec) + "\n")
        log_f.flush()

    n_params = model.num_parameters()
    print(f"[{cfg.name}] {n_params / 1e6:.2f}M parameters on {device}")
    step, epoch, tokens_seen = 0, 0, 0
    t0 = time.time()
    window_loss = window_tok = 0.0
    saved: list[Path] = []
    stop = False
    model.train()
    while not stop:
        epoch += 1
        for idx in token_batches(
            tr_src, tr_tgt, cfg.max_tokens, shuffle=True, seed=cfg.seed + epoch
        ):
            batch = collate([tr_src[i] for i in idx], [tr_tgt[i] for i in idx]).to(device)
            step += 1
            lr = noam_lr(step, cfg.d_model, cfg.warmup_steps, cfg.lr_scale)
            set_lr(optimizer, lr)
            logits = model(batch.src, batch.tgt_in)
            loss_sum, _, n_tok = label_smoothed_nll(
                logits.reshape(-1, logits.size(-1)),
                batch.tgt_out.reshape(-1),
                cfg.label_smoothing,
                PAD_ID,
            )
            loss = loss_sum / n_tok
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            tokens_seen += n_tok
            window_loss = window_loss + loss_sum.detach()  # stays on device: no sync per step
            window_tok += n_tok

            if step % 100 == 0:
                elapsed = time.time() - t0
                rec = {
                    "step": step,
                    "epoch": epoch,
                    "lr": lr,
                    "train_loss": float(window_loss) / window_tok,
                    "tokens": tokens_seen,
                    "elapsed_s": round(elapsed, 1),
                    "tgt_tok_per_s": round(tokens_seen / elapsed),
                }
                window_loss = window_tok = 0.0
                log(rec)
            if step % cfg.eval_every == 0 or step == cfg.max_steps:
                ev = evaluate_loss(
                    model, va_src, va_tgt, device, cfg.max_tokens, cfg.label_smoothing
                )
                rec = {"step": step, "epoch": epoch, "elapsed_s": round(time.time() - t0, 1)}
                rec.update({f"valid_{k}": v for k, v in ev.items()})
                log(rec)
                print(
                    f"[{cfg.name}] step {step:6d} ep {epoch:3d} lr {lr:.2e} "
                    f"valid loss {ev['loss']:.3f} ppl {ev['ppl']:.2f} "
                    f"({rec['elapsed_s']:.0f}s)",
                    flush=True,
                )
            if step % cfg.ckpt_every == 0 or step == cfg.max_steps:
                path = run_dir / f"ckpt_{step:07d}.pt"
                torch.save({"model": model.state_dict(), "model_config": mcfg.to_dict()}, path)
                saved.append(path)
                while len(saved) > cfg.keep_ckpts:
                    saved.pop(0).unlink()
            over_time = cfg.max_minutes is not None and time.time() - t0 > cfg.max_minutes * 60
            if step >= cfg.max_steps or over_time:
                stop = True
                break

    # Stopped by the time cap between two saves: save the final weights too.
    if not saved or saved[-1].name != f"ckpt_{step:07d}.pt":
        path = run_dir / f"ckpt_{step:07d}.pt"
        torch.save({"model": model.state_dict(), "model_config": mcfg.to_dict()}, path)
        saved.append(path)
        while len(saved) > cfg.keep_ckpts:
            saved.pop(0).unlink()
    final = evaluate_loss(model, va_src, va_tgt, device, cfg.max_tokens, cfg.label_smoothing)
    summary = {
        "name": cfg.name,
        "params": n_params,
        "steps": step,
        "epochs": epoch,
        "train_tgt_tokens": tokens_seen,
        "wall_s": round(time.time() - t0, 1),
        "device": str(device),
        "valid_loss": final["loss"],
        "valid_ppl": final["ppl"],
        "checkpoints": [str(p) for p in saved],
    }
    (run_dir / "train_summary.json").write_text(json.dumps(summary, indent=2))
    log_f.close()
    return summary


def config_from_args(argv: list[str] | None = None) -> TrainConfig:
    ap = argparse.ArgumentParser(description=__doc__)
    defaults = TrainConfig()
    for f in fields(TrainConfig):
        default = getattr(defaults, f.name)
        flag = "--" + f.name.replace("_", "-")
        if f.type in ("int | None", "float | None"):
            typ = int if f.type.startswith("int") else float
            ap.add_argument(flag, type=typ, default=default)
        else:
            ap.add_argument(flag, type=type(default), default=default)
    return TrainConfig(**vars(ap.parse_args(argv)))


def main() -> None:
    summary = train(config_from_args())
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
