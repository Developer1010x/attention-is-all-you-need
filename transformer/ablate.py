"""A reduced Table 3 (§6.2) at small scale: every variant gets the same number of steps.

python -m transformer.ablate --steps 1500 --seeds 1,2

Scoring differs from Table 3 on purpose. With Eq. 3 unscaled, one run's dev BLEU moved by 6
points between checkpoints 25 steps apart, which would swamp every effect being measured.
So the learning rate is halved and each run is scored on the average of its last five
checkpoints (50 steps apart); the last checkpoint's own score is recorded next to it.

Results are appended to results/ablation.jsonl (finished runs are skipped on restart) and
summarised in results/ablation.md.
"""

from __future__ import annotations

import argparse
import json
import statistics
from dataclasses import replace
from pathlib import Path

from .data import load_split
from .evaluate import evaluate_run, load_model
from .train import TrainConfig, evaluate_loss, pick_device, train

# The small "base" every row is compared with: d_model 256, h 8, d_k = d_v = 32, d_ff 1024,
# N = 3, P_drop 0.1, eps_ls 0.1, sinusoidal positions.
BASE = TrainConfig(d_model=256, n_heads=8, d_ff=1024, n_layers=3)

# name -> (Table 3 row, description, overrides)
VARIANTS: dict[str, tuple[str, str, dict]] = {
    "base": ("base", "h=8, d_k=d_v=32", {}),
    "A-h1": ("(A)", "h=1, d_k=d_v=256", {"n_heads": 1}),
    "A-h4": ("(A)", "h=4, d_k=d_v=64", {"n_heads": 4}),
    "A-h16": ("(A)", "h=16, d_k=d_v=16", {"n_heads": 16}),
    "B-dk16": ("(B)", "d_k=16 (d_v=32)", {"d_k": 16, "d_v": 32}),
    "B-dk8": ("(B)", "d_k=8 (d_v=32)", {"d_k": 8, "d_v": 32}),
    "D-drop0": ("(D)", "P_drop=0.0", {"dropout": 0.0}),
    "D-ls0": ("(D)", "eps_ls=0.0", {"label_smoothing": 0.0}),
    "E-learned": ("(E)", "learned positional embedding", {"pos_encoding": "learned"}),
}


def run_one(name: str, seed: int, steps: int, warmup: int, lr_scale: float, out_dir: Path) -> dict:
    row, desc, overrides = VARIANTS[name]
    cfg = replace(
        BASE,
        name=f"{name}-s{seed}",
        seed=seed,
        max_steps=steps,
        warmup_steps=warmup,
        lr_scale=lr_scale,
        eval_every=steps,
        ckpt_every=50,
        keep_ckpts=5,
        out_dir=str(out_dir),
        **overrides,
    )
    summary = train(cfg)
    ckpts = [Path(p) for p in summary["checkpoints"]]
    last = evaluate_run(ckpts[-1:], "valid", ["beam"])["beam"]
    avg = evaluate_run(ckpts, "valid", ["beam"])["beam"]
    device = pick_device(cfg.device)
    ppl = evaluate_loss(
        load_model(ckpts, device), *load_split("valid"), device, cfg.max_tokens, 0.0
    )["ppl"]
    return {
        "variant": name,
        "row": row,
        "description": desc,
        "seed": seed,
        "steps": summary["steps"],
        "lr_scale": lr_scale,
        "params": summary["params"],
        "wall_s": summary["wall_s"],
        "valid_ppl": round(ppl, 3),
        "valid_ppl_last": round(summary["valid_ppl"], 3),
        "valid_bleu_beam": avg["bleu"],
        "valid_bleu_beam_last": last["bleu"],
        "signature": avg["signature"],
    }


def summarise(records: list[dict]) -> str:
    by_variant: dict[str, list[dict]] = {}
    for r in records:
        by_variant.setdefault(r["variant"], []).append(r)
    lines = [
        "| row | variant | params (M) | seeds | dev PPL | dev BLEU (beam 4) | per-seed BLEU |"
        " BLEU vs base |",
        "|---|---|---:|---:|---:|---:|---|---:|",
    ]
    base_rs = by_variant.get("base")
    base_bleu = statistics.mean(r["valid_bleu_beam"] for r in base_rs) if base_rs else None
    for name in VARIANTS:
        rs = by_variant.get(name)
        if not rs:
            continue
        ppl = statistics.mean(r["valid_ppl"] for r in rs)
        beam = statistics.mean(r["valid_bleu_beam"] for r in rs)
        per_seed = ", ".join(
            f"{r['valid_bleu_beam']:.2f}" for r in sorted(rs, key=lambda r: r["seed"])
        )
        delta = f"{beam - base_bleu:+.2f}" if base_bleu is not None and name != "base" else ""
        lines.append(
            f"| {rs[0]['row']} | {rs[0]['description']} | {rs[0]['params'] / 1e6:.2f} | {len(rs)} "
            f"| {ppl:.2f} | {beam:.2f} | {per_seed} | {delta} |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--warmup", type=int, default=400)
    ap.add_argument("--lr-scale", type=float, default=0.5)
    ap.add_argument("--seeds", default="1,2")
    ap.add_argument("--variants", default=",".join(VARIANTS))
    ap.add_argument("--out-dir", type=Path, default=Path("runs/ablation"))
    ap.add_argument("--results", type=Path, default=Path("results/ablation.jsonl"))
    args = ap.parse_args()

    args.results.parent.mkdir(parents=True, exist_ok=True)
    records = []
    if args.results.exists():
        records = [json.loads(line) for line in args.results.read_text().splitlines() if line]
    done = {(r["variant"], r["seed"], r["steps"], r["lr_scale"]) for r in records}
    seeds = [int(s) for s in args.seeds.split(",")]
    for seed in seeds:  # seed-major order: one full sweep finishes before the second starts
        for name in args.variants.split(","):
            if (name, seed, args.steps, args.lr_scale) in done:
                continue
            rec = run_one(name, seed, args.steps, args.warmup, args.lr_scale, args.out_dir)
            print(json.dumps(rec), flush=True)
            records.append(rec)
            with open(args.results, "a") as f:
                f.write(json.dumps(rec) + "\n")
            # The per-run checkpoint is not needed once scored.
            for ckpt in (args.out_dir / f"{name}-s{seed}").glob("ckpt_*.pt"):
                ckpt.unlink()
    current = [r for r in records if (r["steps"], r["lr_scale"]) == (args.steps, args.lr_scale)]
    table = summarise(current)
    args.results.with_suffix(".md").write_text(table)
    print(table)


if __name__ == "__main__":
    main()
