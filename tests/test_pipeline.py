import json
import random
from pathlib import Path

import pytest

from transformer import data
from transformer.evaluate import evaluate_run
from transformer.train import TrainConfig, train

WORDS_DE = ["ein", "mann", "hund", "läuft", "auf", "der", "straße", "eine", "frau", "spielt"]
WORDS_EN = ["a", "man", "dog", "runs", "on", "the", "street", "a", "woman", "plays"]


def _synthetic_corpus(root: Path, n: int, seed: int, split: str) -> None:
    rng = random.Random(seed)
    de, en = [], []
    for _ in range(n):
        idx = [rng.randrange(len(WORDS_DE)) for _ in range(rng.randint(2, 7))]
        de.append(" ".join(WORDS_DE[i] for i in idx))
        en.append(" ".join(WORDS_EN[i] for i in idx))
    raw = root / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    (raw / f"{split}.de").write_text("\n".join(de) + "\n")
    (raw / f"{split}.en").write_text("\n".join(en) + "\n")


@pytest.mark.slow
def test_train_and_evaluate_end_to_end(tmp_path):
    """Tiny word-for-word 'translation' task: BPE -> train -> average -> greedy/beam BLEU."""
    for split, n, seed in (("train", 400, 0), ("valid", 40, 1), ("test", 40, 2)):
        _synthetic_corpus(tmp_path, n, seed, split)
    data.train_bpe(tmp_path, vocab_size=60)
    data.encode_splits(tmp_path)
    cfg = TrainConfig(
        name="tiny",
        d_model=64,
        n_heads=4,
        d_ff=128,
        n_layers=1,
        max_tokens=256,
        max_steps=300,
        warmup_steps=50,
        lr_scale=0.5,
        eval_every=100,
        ckpt_every=100,
        keep_ckpts=3,
        out_dir=str(tmp_path / "runs"),
        data_dir=str(tmp_path),
        device="cpu",
    )
    summary = train(cfg)
    assert summary["steps"] == 300
    assert len(summary["checkpoints"]) == 3
    log = [json.loads(line) for line in open(tmp_path / "runs/tiny/log.jsonl")]
    valid = [r["valid_loss"] for r in log if "valid_loss" in r]
    assert valid[-1] < valid[0]
    ckpts = [Path(p) for p in summary["checkpoints"]]
    res = evaluate_run(ckpts, "test", ["greedy", "beam"], tmp_path, "cpu")
    assert res["greedy"]["bleu"] > 20 and res["beam"]["bleu"] > 20
    assert res["beam"]["signature"].startswith("nrefs:1|case:mixed|eff:no|tok:13a")


@pytest.mark.data
def test_real_multi30k_bpe_roundtrip():
    root = Path("data")
    if not (root / "bpe.model").exists():
        pytest.skip("run `make data` first")
    sp = data.load_bpe(root)
    assert sp.pad_id() == data.PAD_ID and sp.eos_id() == data.EOS_ID
    src, tgt = data.load_split("valid", root)
    lines = data.read_lines(root / "raw" / "valid.en")
    assert len(src) == len(tgt) == len(lines) == 1014
    assert sum(sp.decode(t) == line for t, line in zip(tgt, lines, strict=True)) > 1000
