from __future__ import annotations

import json
import math
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 31
random.seed(SEED)
torch.manual_seed(SEED)

ROOT = Path(__file__).resolve().parents[2]
P1_ROOT = ROOT / "problem1_word2vec"
CORPUS_PATH = ROOT / "dataset/corpus.txt"
MODELS_DIR = P1_ROOT / "models"
REPORTS_DIR = P1_ROOT / "reports"

VECTOR_SIZE = 300
WINDOW = 5
NEGATIVE_K = 5
EPOCHS = 1
BATCH_SIZE = 4096
LR = 0.03
MIN_COUNT = 1
MAX_PAIRS = 300000


@dataclass
class Vocab:
    stoi: dict[str, int]
    itos: list[str]
    counts: list[int]


def read_corpus(path: Path) -> list[list[str]]:
    return [line.strip().split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def craft_vocab(sentences: list[list[str]], min_count: int = 1) -> Vocab:
    count = Counter(tok for row in sentences for tok in row)
    words = [w for w, c in count.items() if c >= min_count]
    words.sort(key=lambda w: (-count[w], w))
    stoi = {w: i for i, w in enumerate(words)}
    itos = words
    counts = [count[w] for w in words]
    return Vocab(stoi=stoi, itos=itos, counts=counts)


def encode(sentences: list[list[str]], vocab: Vocab) -> list[list[int]]:
    encoded: list[list[int]] = []
    for row in sentences:
        ids = [vocab.stoi[w] for w in row if w in vocab.stoi]
        if len(ids) >= 2:
            encoded.append(ids)
    return encoded


def context_pairs(encoded: list[list[int]], window: int) -> tuple[list[int], list[int]]:
    centers: list[int] = []
    contexts: list[int] = []
    for line in encoded:
        n = len(line)
        for i, c in enumerate(line):
            lo = i - window if i - window > 0 else 0
            hi = i + window + 1 if i + window + 1 < n else n
            for j in range(lo, hi):
                if j == i:
                    continue
                centers.append(c)
                contexts.append(line[j])
    if len(centers) > MAX_PAIRS:
        pick = random.sample(range(len(centers)), MAX_PAIRS)
        centers = [centers[i] for i in pick]
        contexts = [contexts[i] for i in pick]
    return centers, contexts


class SGNS(nn.Module):
    def __init__(self, vocab_size: int, dim: int) -> None:
        super().__init__()
        self.in_emb = nn.Embedding(vocab_size, dim)
        self.out_emb = nn.Embedding(vocab_size, dim)
        nn.init.uniform_(self.in_emb.weight, -0.5 / dim, 0.5 / dim)
        nn.init.zeros_(self.out_emb.weight)

    def forward(self, center_ids: torch.Tensor, pos_ids: torch.Tensor, neg_ids: torch.Tensor) -> torch.Tensor:
        c = self.in_emb(center_ids)
        p = self.out_emb(pos_ids)
        n = self.out_emb(neg_ids)

        pos_score = torch.sum(c * p, dim=1)
        pos_loss = F.logsigmoid(pos_score)

        neg_score = torch.bmm(n, c.unsqueeze(2)).squeeze(2)
        neg_loss = F.logsigmoid(-neg_score).sum(dim=1)

        return -(pos_loss + neg_loss).mean()


def build_noise_distribution(counts: list[int]) -> torch.Tensor:
    x = torch.tensor(counts, dtype=torch.float32)
    x = x.pow(0.75)
    x /= x.sum()
    return x


def train_one_model(name: str, pairs: tuple[list[int], list[int]], noise: torch.Tensor, vocab_size: int) -> dict:
    centers, contexts = pairs
    model = SGNS(vocab_size=vocab_size, dim=VECTOR_SIZE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)

    idx = list(range(len(centers)))
    losses = []

    for epoch in range(1, EPOCHS + 1):
        random.shuffle(idx)
        running = 0.0
        seen = 0

        for start in range(0, len(idx), BATCH_SIZE):
            pick = idx[start : start + BATCH_SIZE]
            c = torch.tensor([centers[i] for i in pick], dtype=torch.long)
            p = torch.tensor([contexts[i] for i in pick], dtype=torch.long)

            neg = torch.multinomial(noise, num_samples=len(pick) * NEGATIVE_K, replacement=True)
            neg = neg.view(len(pick), NEGATIVE_K)

            loss = model(c, p, neg)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()

            batch = len(pick)
            running += float(loss.item()) * batch
            seen += batch

        avg = running / max(1, seen)
        losses.append(avg)
        print(f"{name:14s} | epoch {epoch:02d} | loss {avg:.4f}")

    return {
        "name": name,
        "model": model,
        "losses": losses,
    }


def save_vectors(model: SGNS, vocab: Vocab, target: Path) -> None:
    vec = model.in_emb.weight.detach().cpu()
    payload = {
        "itos": vocab.itos,
        "vectors": vec,
    }
    torch.save(payload, target)


def cosine_neighbors(word: str, blob: dict, k: int = 5) -> list[tuple[str, float]]:
    itos = blob["itos"]
    vectors = blob["vectors"]
    stoi = {w: i for i, w in enumerate(itos)}
    if word not in stoi:
        return []
    w = vectors[stoi[word]]
    sims = F.cosine_similarity(w.unsqueeze(0), vectors, dim=1)
    sims[stoi[word]] = -1.0
    top = torch.topk(sims, k=min(k, len(itos) - 1))
    return [(itos[i], float(v)) for v, i in zip(top.values.tolist(), top.indices.tolist())]


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    sentences = read_corpus(CORPUS_PATH)
    vocab = craft_vocab(sentences, min_count=MIN_COUNT)
    encoded = encode(sentences, vocab)
    pairs = context_pairs(encoded, WINDOW)

    print(f"scratch training corpus sentences: {len(encoded)}")
    print(f"scratch vocab size: {len(vocab.itos)}")

    noise = build_noise_distribution(vocab.counts)

    cbow_like = train_one_model("scratch-cbow", pairs, noise, len(vocab.itos))
    skipgram_like = train_one_model("scratch-skipgram", pairs, noise, len(vocab.itos))

    cbow_path = MODELS_DIR / "scratch_cbow.pt"
    skip_path = MODELS_DIR / "scratch_skipgram.pt"
    save_vectors(cbow_like["model"], vocab, cbow_path)
    save_vectors(skipgram_like["model"], vocab, skip_path)

    summary = {
        "vector_size": VECTOR_SIZE,
        "window": WINDOW,
        "negative_k": NEGATIVE_K,
        "epochs": EPOCHS,
        "lr": LR,
        "scratch_cbow_final_loss": cbow_like["losses"][-1],
        "scratch_skipgram_final_loss": skipgram_like["losses"][-1],
    }

    # Pick a stable campus-specific token if available.
    probe = "jodhpur" if "jodhpur" in vocab.stoi else vocab.itos[0]
    summary["probe_word"] = probe
    summary["scratch_cbow_neighbors"] = cosine_neighbors(probe, {"itos": vocab.itos, "vectors": cbow_like["model"].in_emb.weight.detach()})
    summary["scratch_skipgram_neighbors"] = cosine_neighbors(probe, {"itos": vocab.itos, "vectors": skipgram_like["model"].in_emb.weight.detach()})

    (REPORTS_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"saved scratch models in {MODELS_DIR}")


if __name__ == "__main__":
    main()
