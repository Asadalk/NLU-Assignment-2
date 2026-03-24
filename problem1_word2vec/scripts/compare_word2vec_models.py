from __future__ import annotations

import json
from pathlib import Path

import torch
from gensim.models import Word2Vec

ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = ROOT / "dataset"
P1_ROOT = ROOT / "problem1_word2vec"
MODELS_DIR = P1_ROOT / "models"
OUTPUTS_DIR = P1_ROOT / "outputs"

CBOW_MODEL_PATH = MODELS_DIR / "cbow.model"
SKIP_MODEL_PATH = MODELS_DIR / "skipgram.model"
SCRATCH_CBOW_PATH = MODELS_DIR / "scratch_cbow.pt"
SCRATCH_SKIP_PATH = MODELS_DIR / "scratch_skipgram.pt"

OUT_TXT = OUTPUTS_DIR / "word2vec_comparison.txt"
OUT_JSON = OUTPUTS_DIR / "word2vec_comparison.json"
FORM_JSON = OUTPUTS_DIR / "form_answers_p1.json"

QUERY_WORDS = ["research", "student", "phd", "exam", "course"]


def nns_gensim(model: Word2Vec, word: str, k: int = 5):
    if word not in model.wv:
        return []
    return [(w, float(s)) for w, s in model.wv.most_similar(word, topn=k)]


def nns_scratch(blob: dict, word: str, k: int = 5):
    itos = blob["itos"]
    vectors = blob["vectors"]
    stoi = {w: i for i, w in enumerate(itos)}
    if word not in stoi:
        return []
    row = vectors[stoi[word]]
    sims = torch.nn.functional.cosine_similarity(row.unsqueeze(0), vectors, dim=1)
    sims[stoi[word]] = -1
    tk = torch.topk(sims, k=min(k, len(itos) - 1))
    out = []
    for score, idx in zip(tk.values.tolist(), tk.indices.tolist()):
        out.append((itos[idx], float(score)))
    return out


def run_analogies(model: Word2Vec):
    tasks = [
        ("ug", "btech", "pg"),
        ("student", "course", "research"),
        ("mtech", "pg", "btech"),
    ]
    report = {}
    for a, b, c in tasks:
        key = f"{a}:{b}::{c}:?"
        if all(t in model.wv for t in (a, b, c)):
            vals = model.wv.most_similar(positive=[b, c], negative=[a], topn=3)
            report[key] = [(w, float(s)) for w, s in vals]
        else:
            report[key] = []
    return report


def top10_frequency() -> list[tuple[str, int]]:
    path = OUTPUTS_DIR / "word_frequency_top200.txt"
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        w, c = line.split("\t")
        rows.append((w, int(c)))
    return rows[:10]


def full_vector_csv(model: Word2Vec, word: str) -> str:
    vec = model.wv[word]
    return ", ".join(f"{x:.6f}" for x in vec.tolist())


def pick_non_jodhpur_word(model: Word2Vec) -> str:
    for w in model.wv.index_to_key:
        if w != "jodhpur" and len(w) > 3:
            return w
    return model.wv.index_to_key[0]


def parse_stats() -> dict:
    path = DATASET_DIR / "data_stats.txt"
    text = path.read_text(encoding="utf-8")
    out = {}
    for line in text.splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            out[k.strip().lower().replace(" ", "_")] = v.strip()
    return out


def corpus_size_mb() -> float:
    path = DATASET_DIR / "corpus.txt"
    return path.stat().st_size / (1024 * 1024)


def main() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)

    cbow = Word2Vec.load(str(CBOW_MODEL_PATH))
    skip = Word2Vec.load(str(SKIP_MODEL_PATH))
    scbow = torch.load(SCRATCH_CBOW_PATH, map_location="cpu")
    sskip = torch.load(SCRATCH_SKIP_PATH, map_location="cpu")

    result = {
        "cbow_neighbors": {},
        "skip_neighbors": {},
        "scratch_cbow_neighbors": {},
        "scratch_skip_neighbors": {},
        "cbow_analogies": run_analogies(cbow),
        "skip_analogies": run_analogies(skip),
        "top10_frequency": top10_frequency(),
        "dataset_stats": parse_stats(),
        "corpus_size_mb": corpus_size_mb(),
    }

    for word in QUERY_WORDS:
        result["cbow_neighbors"][word] = nns_gensim(cbow, word, k=5)
        result["skip_neighbors"][word] = nns_gensim(skip, word, k=5)
        result["scratch_cbow_neighbors"][word] = nns_scratch(scbow, word, k=5)
        result["scratch_skip_neighbors"][word] = nns_scratch(sskip, word, k=5)

    probe = pick_non_jodhpur_word(cbow)
    result["probe_word"] = probe
    result["probe_word_300d_vector"] = full_vector_csv(cbow, probe)

    OUT_JSON.write_text(json.dumps(result, indent=2), encoding="utf-8")

    lines = [
        "WORD2VEC COMPARISON",
        f"Corpus size (MB): {result['corpus_size_mb']:.4f}",
        f"Probe word: {probe}",
        "",
        "Top-10 frequency words:",
    ]
    for w, c in result["top10_frequency"]:
        lines.append(f"  {w}: {c}")

    lines.append("\nNearest neighbors (CBOW):")
    for w in QUERY_WORDS:
        lines.append(f"  {w}: {result['cbow_neighbors'][w]}")

    lines.append("\nNearest neighbors (Skip-gram):")
    for w in QUERY_WORDS:
        lines.append(f"  {w}: {result['skip_neighbors'][w]}")

    lines.append("\nAnalogies (CBOW):")
    for k, v in result["cbow_analogies"].items():
        lines.append(f"  {k} -> {v}")

    lines.append("\nAnalogies (Skip-gram):")
    for k, v in result["skip_analogies"].items():
        lines.append(f"  {k} -> {v}")

    OUT_TXT.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # Short, form-friendly payload.
    form = {
        "p1_corpus_size_mb": f"{result['corpus_size_mb']:.4f}",
        "p1_top10_frequency": ", ".join([f"{w},{c}" for w, c in result["top10_frequency"]]),
        "p1_probe_word_vector": f"{probe} - {result['probe_word_300d_vector']}",
        "p1_interesting_analogy": next(
            (
                f"{k} -> {v[0][0]} ({v[0][1]:.4f})"
                for k, v in result["skip_analogies"].items()
                if v
            ),
            "No clean analogy found",
        ),
    }
    FORM_JSON.write_text(json.dumps(form, indent=2), encoding="utf-8")

    print(f"Saved comparison text: {OUT_TXT}")
    print(f"Saved comparison json: {OUT_JSON}")
    print(f"Saved form-answer json: {FORM_JSON}")


if __name__ == "__main__":
    main()
