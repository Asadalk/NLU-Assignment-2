from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

SEED = 31
random.seed(SEED)
torch.manual_seed(SEED)

ROOT = Path(__file__).resolve().parents[2]
P2_ROOT = ROOT / "problem2"
NAMES_PATH = ROOT / "TrainingNames.txt"
MODELS_DIR = P2_ROOT / "models"
LOGS_DIR = P2_ROOT / "logs"
OUTPUTS_DIR = P2_ROOT / "outputs"

BATCH_SIZE = 64
EPOCHS = 22
HIDDEN = 128
LR = 2e-3
EMBED = 32
DEVICE = "cpu"

BOS = "^"
EOS = "$"


class NameDataset(Dataset):
    def __init__(self, names: list[str], stoi: dict[str, int]) -> None:
        self.data = []
        for n in names:
            seq = BOS + n.lower() + EOS
            ids = [stoi[ch] for ch in seq]
            self.data.append(ids)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        x = self.data[i][:-1]
        y = self.data[i][1:]
        return torch.tensor(x, dtype=torch.long), torch.tensor(y, dtype=torch.long)


def collate_pad(batch):
    xs, ys = zip(*batch)
    max_len = max(len(t) for t in xs)
    px = torch.full((len(xs), max_len), 0, dtype=torch.long)
    py = torch.full((len(ys), max_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(zip(xs, ys)):
        px[i, : len(x)] = x
        py[i, : len(y)] = y
    return px, py


class VanillaRNNLM(nn.Module):
    def __init__(self, vocab: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, EMBED)
        self.rnn = nn.RNN(EMBED, HIDDEN, batch_first=True)
        self.fc = nn.Linear(HIDDEN, vocab)

    def forward(self, x):
        e = self.emb(x)
        h, _ = self.rnn(e)
        return self.fc(h)


class BLSTMLM(nn.Module):
    def __init__(self, vocab: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, EMBED)
        self.lstm = nn.LSTM(EMBED, HIDDEN, batch_first=True, bidirectional=True)
        self.fc = nn.Linear(HIDDEN * 2, vocab)

    def forward(self, x):
        e = self.emb(x)
        h, _ = self.lstm(e)
        return self.fc(h)


class AttentionRNNLM(nn.Module):
    def __init__(self, vocab: int):
        super().__init__()
        self.emb = nn.Embedding(vocab, EMBED)
        self.rnn = nn.RNN(EMBED, HIDDEN, batch_first=True)
        self.q = nn.Linear(HIDDEN, HIDDEN)
        self.k = nn.Linear(HIDDEN, HIDDEN)
        self.v = nn.Linear(HIDDEN, HIDDEN)
        self.fc = nn.Linear(HIDDEN * 2, vocab)

    def forward(self, x):
        e = self.emb(x)
        h, _ = self.rnn(e)

        q = self.q(h)
        k = self.k(h)
        v = self.v(h)

        score = torch.matmul(q, k.transpose(1, 2)) / math.sqrt(HIDDEN)
        tri = torch.triu(torch.ones_like(score), diagonal=1)
        score = score.masked_fill(tri.bool(), float("-inf"))
        attn = torch.softmax(score, dim=-1)
        ctx = torch.matmul(attn, v)

        mix = torch.cat([h, ctx], dim=-1)
        return self.fc(mix)


def load_names(path: Path) -> list[str]:
    lines = [x.strip() for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    return lines


def build_vocab(names: list[str]):
    chars = sorted(set("".join(n.lower() for n in names)))
    symbols = ["<pad>", BOS, EOS] + chars
    stoi = {c: i for i, c in enumerate(symbols)}
    itos = symbols
    return stoi, itos


def split_data(names: list[str], val_ratio: float = 0.15):
    names = names[:]
    random.shuffle(names)
    k = int(len(names) * (1 - val_ratio))
    return names[:k], names[k:]


def train_epoch(model, loader, opt):
    model.train()
    total_loss = 0.0
    total_tok = 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        cnt = (y != -100).sum().item()
        total_loss += loss.item() * cnt
        total_tok += cnt
    return total_loss / max(1, total_tok)


@torch.no_grad()
def eval_epoch(model, loader):
    model.eval()
    total_loss = 0.0
    total_tok = 0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1), ignore_index=-100)
        cnt = (y != -100).sum().item()
        total_loss += loss.item() * cnt
        total_tok += cnt
    return total_loss / max(1, total_tok)


@torch.no_grad()
def sample_name(model, stoi, itos, max_len=20, temperature=0.9):
    model.eval()
    seq = [stoi[BOS]]
    for _ in range(max_len):
        x = torch.tensor([seq], dtype=torch.long, device=DEVICE)
        logits = model(x)[0, -1] / temperature
        probs = torch.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1).item()
        if nxt == stoi[EOS]:
            break
        if nxt == 0:
            continue
        seq.append(nxt)
    txt = "".join(itos[i] for i in seq[1:]).strip()
    return txt.capitalize() if txt else "Aarav"


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_size_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def train_model(tag: str, model, train_loader, val_loader, stoi, itos):
    model = model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    best = float("inf")
    bad = 0
    history = []

    for epoch in range(1, EPOCHS + 1):
        tr = train_epoch(model, train_loader, opt)
        va = eval_epoch(model, val_loader)
        history.append({"epoch": epoch, "train": tr, "val": va})
        print(f"{tag:14s} | epoch {epoch:02d} | train {tr:.4f} | val {va:.4f}")

        if va < best:
            best = va
            bad = 0
            torch.save(model.state_dict(), MODELS_DIR / f"{tag}.pt")
        else:
            bad += 1
            if bad >= 5:
                break

    model.load_state_dict(torch.load(MODELS_DIR / f"{tag}.pt", map_location=DEVICE))

    generated = [sample_name(model, stoi, itos, temperature=0.8 + 0.2 * random.random()) for _ in range(300)]
    return history, generated


def novelty_diversity(generated: list[str], train_set: set[str]):
    unique = set(generated)
    novelty = sum(1 for n in generated if n.lower() not in train_set) / max(1, len(generated))
    diversity = len(unique) / max(1, len(generated))
    return novelty, diversity


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    names = load_names(NAMES_PATH)
    train_names, val_names = split_data(names)
    stoi, itos = build_vocab(names)

    train_ds = NameDataset(train_names, stoi)
    val_ds = NameDataset(val_names, stoi)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_pad)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_pad)

    vault = {
        "vanilla_rnn": VanillaRNNLM(len(itos)),
        "blstm": BLSTMLM(len(itos)),
        "attention_rnn": AttentionRNNLM(len(itos)),
    }

    summary = {}
    train_set = set(n.lower() for n in train_names)

    for tag, net in vault.items():
        hist, gen = train_model(tag, net, train_loader, val_loader, stoi, itos)
        (OUTPUTS_DIR / f"{tag}_samples.txt").write_text("\n".join(gen) + "\n", encoding="utf-8")
        (LOGS_DIR / f"{tag}_history.json").write_text(json.dumps(hist, indent=2), encoding="utf-8")

        nov, div = novelty_diversity(gen, train_set)
        pcount = count_params(net)
        pth = MODELS_DIR / f"{tag}.pt"
        summary[tag] = {
            "best_val_loss": min(h["val"] for h in hist),
            "params": pcount,
            "model_size_mb": model_size_mb(pth),
            "novelty_rate": nov,
            "diversity": div,
            "sample_preview": gen[:20],
        }

    # Choose winner by lowest validation loss, then novelty.
    ranking = sorted(summary.items(), key=lambda kv: (kv[1]["best_val_loss"], -kv[1]["novelty_rate"]))
    summary["best_model"] = ranking[0][0]

    (OUTPUTS_DIR / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Saved training artifacts in problem2/{models,logs,outputs}")


if __name__ == "__main__":
    main()
