"""Multi30k German->English: download, shared BPE vocabulary, token-based batching.

Run as ``python -m transformer.data`` to download the raw text, train the shared
SentencePiece BPE model and write the encoded splits to ``data/``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import random
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor

# Pinned commit of https://github.com/multi30k/dataset so the data cannot change under us.
MULTI30K_COMMIT = "a3d2e0d26b56f3846f66a952536ffed4e401d05a"
MULTI30K_URL = (
    f"https://raw.githubusercontent.com/multi30k/dataset/{MULTI30K_COMMIT}/data/task1/raw/"
)
# split name -> file stem in the Multi30k repository
SPLITS = {"train": "train", "valid": "val", "test": "test_2016_flickr"}
EXPECTED_LINES = {"train": 29000, "valid": 1014, "test": 1000}
# sha256 of the decompressed files at MULTI30K_COMMIT (recorded on first download).
EXPECTED_SHA256 = {
    "test.de": "4be6b5b3236b79c25475c6bb829800a7ce559e9ba7a1f6c2394fe4d40be46d16",
    "test.en": "399a4382932c1aadd3ceb9bef1008d388a64c76d4ae4e9d4728c6f4301cac182",
    "train.de": "2c2b73fd2b548fbcde3a875e0a78d6ee94d498bfdee6bd3eae3945779e9ddf72",
    "train.en": "460a15fbd157e34a7a9957ee388c1ca247fe47af3ef25fb50442af6c274e0fc6",
    "valid.de": "660e09eb7e1da2f856ea13ee5ad3cf6d36b3d5b0b733c857e94c5747a3dfc660",
    "valid.en": "1f2a23d992769b5b3d209b0a10dd0b77c08cceb1f20dfb97ed0aafa49d107227",
}
SRC_LANG, TGT_LANG = "de", "en"

PAD_ID, UNK_ID, BOS_ID, EOS_ID = 0, 1, 2, 3

DATA_DIR = Path("data")


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as f:
        f.write(resp.read())
    tmp.rename(dest)


def download_multi30k(data_dir: Path = DATA_DIR) -> dict[str, str]:
    """Fetch the raw (untokenised) Task 1 files; returns sha256 of each decompressed file."""
    raw = data_dir / "raw"
    digests = {}
    for split, stem in SPLITS.items():
        for lang in (SRC_LANG, TGT_LANG):
            out = raw / f"{split}.{lang}"
            if not out.exists():
                gz = raw / f"{stem}.{lang}.gz"
                _download(MULTI30K_URL + f"{stem}.{lang}.gz", gz)
                out.write_bytes(gzip.decompress(gz.read_bytes()))
                gz.unlink()
            n = len(read_lines(out))
            if n != EXPECTED_LINES[split]:
                raise RuntimeError(f"{out}: expected {EXPECTED_LINES[split]} lines, got {n}")
            digest = hashlib.sha256(out.read_bytes()).hexdigest()
            if digest != EXPECTED_SHA256[out.name]:
                raise RuntimeError(f"{out}: sha256 {digest} does not match the pinned value")
            digests[out.name] = digest
    return digests


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").rstrip("\n").split("\n")


def train_bpe(data_dir: Path = DATA_DIR, vocab_size: int = 8000) -> Path:
    """Train one BPE model on German + English training text (§5.1: shared vocabulary)."""
    import sentencepiece as spm

    raw = data_dir / "raw"
    prefix = data_dir / "bpe"
    spm.SentencePieceTrainer.train(
        input=f"{raw / 'train.de'},{raw / 'train.en'}",
        model_prefix=str(prefix),
        vocab_size=vocab_size,
        model_type="bpe",
        character_coverage=1.0,
        pad_id=PAD_ID,
        unk_id=UNK_ID,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        input_sentence_size=0,
        num_threads=4,
        minloglevel=2,
    )
    return prefix.with_suffix(".model")


def load_bpe(data_dir: Path = DATA_DIR):
    import sentencepiece as spm

    return spm.SentencePieceProcessor(model_file=str(data_dir / "bpe.model"))


def encode_splits(data_dir: Path = DATA_DIR) -> None:
    sp = load_bpe(data_dir)
    raw = data_dir / "raw"
    for split in SPLITS:
        src = sp.encode(read_lines(raw / f"{split}.{SRC_LANG}"), out_type=int)
        tgt = sp.encode(read_lines(raw / f"{split}.{TGT_LANG}"), out_type=int)
        torch.save({"src": src, "tgt": tgt}, data_dir / f"{split}.pt")


def load_split(split: str, data_dir: Path = DATA_DIR) -> tuple[list[list[int]], list[list[int]]]:
    blob = torch.load(data_dir / f"{split}.pt", weights_only=True)
    return blob["src"], blob["tgt"]


# --------------------------------------------------------------------------------------
# Batching (§5.1: "Sentence pairs were batched together by approximate sequence length.")
# --------------------------------------------------------------------------------------


@dataclass
class Batch:
    src: Tensor  # (B, S) source ids + EOS, right-padded
    tgt_in: Tensor  # (B, T) BOS + target ids  (decoder input, "shifted right")
    tgt_out: Tensor  # (B, T) target ids + EOS (what the decoder must predict)
    n_tgt_tokens: int

    def to(self, device: torch.device) -> Batch:
        return Batch(
            self.src.to(device), self.tgt_in.to(device), self.tgt_out.to(device), self.n_tgt_tokens
        )


def _pad(seqs: list[list[int]]) -> Tensor:
    width = max(len(s) for s in seqs)
    out = torch.full((len(seqs), width), PAD_ID, dtype=torch.long)
    for i, s in enumerate(seqs):
        out[i, : len(s)] = torch.tensor(s, dtype=torch.long)
    return out


def collate(src: list[list[int]], tgt: list[list[int]]) -> Batch:
    s = _pad([x + [EOS_ID] for x in src])
    ti = _pad([[BOS_ID] + y for y in tgt])
    to = _pad([y + [EOS_ID] for y in tgt])
    return Batch(s, ti, to, int((to != PAD_ID).sum()))


def token_batches(
    src: list[list[int]],
    tgt: list[list[int]],
    max_tokens: int,
    shuffle: bool,
    seed: int = 0,
) -> list[list[int]]:
    """Group example indices into batches of roughly ``max_tokens`` source and target tokens.

    Examples are sorted by length (with random tie-breaking when shuffling) so that a batch
    holds sentences of similar length; a batch is closed when its *padded* source or target
    size would exceed ``max_tokens``. Batch order is shuffled when ``shuffle`` is true.
    """
    rng = random.Random(seed)
    idx = list(range(len(src)))
    if shuffle:
        rng.shuffle(idx)  # random tie-break among equal lengths
    idx.sort(key=lambda i: (len(tgt[i]), len(src[i])))
    batches, cur, max_s, max_t = [], [], 0, 0
    for i in idx:
        s, t = len(src[i]) + 1, len(tgt[i]) + 1
        ns, nt = max(max_s, s), max(max_t, t)
        if cur and (ns * (len(cur) + 1) > max_tokens or nt * (len(cur) + 1) > max_tokens):
            batches.append(cur)
            cur, ns, nt = [], s, t
        cur.append(i)
        max_s, max_t = ns, nt
    if cur:
        batches.append(cur)
    if shuffle:
        rng.shuffle(batches)
    return batches


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--vocab-size", type=int, default=8000)
    args = ap.parse_args()
    digests = download_multi30k(args.data_dir)
    for name, digest in sorted(digests.items()):
        print(f"{digest}  {name}")
    train_bpe(args.data_dir, args.vocab_size)
    encode_splits(args.data_dir)
    for split in SPLITS:
        src, tgt = load_split(split, args.data_dir)
        print(
            f"{split:5s}: {len(src):5d} pairs, {sum(map(len, src)):7d} src BPE tokens, "
            f"{sum(map(len, tgt)):7d} tgt BPE tokens"
        )


if __name__ == "__main__":
    main()
