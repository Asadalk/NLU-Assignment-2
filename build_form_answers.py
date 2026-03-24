from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(".")
DATASET = ROOT / "dataset"
P2 = ROOT / "problem2/results"
OUT = ROOT / "form_answers.json"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def corpus_mb(path: Path) -> float:
    return path.stat().st_size / (1024 * 1024)


def preprocessing_steps() -> list[str]:
    return [
        "step-1: Collected 61 IITJ source documents from official pages, regulations, faculty and course materials.",
        "step-2: Converted text to lowercase and normalized degree aliases (ph d->phd, b tech->btech, m tech->mtech).",
        "step-3: Removed URLs, non-ASCII symbols, numbers, extra separators, and boilerplate phrases.",
        "step-4: Tokenized whitespace-separated words and removed weak/noise tokens and tiny artifacts.",
        "step-5: Built document-frequency profile and removed high-DF boilerplate/common stop tokens.",
        "step-6: Saved final cleaned corpus, frequency table, and word cloud visualization.",
    ]


def main() -> None:
    p1 = read_json(DATASET / "form_answers_p1.json")
    p2 = read_json(P2 / "metrics.json")
    probe_300d = (DATASET / "probe_300d_vector.txt").read_text(encoding="utf-8").splitlines()[0]

    best = p2["best_model"]
    vrnn = p2["vanilla_rnn"]

    payload = {
        "P1_corpus_size_mb": f"{corpus_mb(DATASET / 'corpus.txt'):.4f}",
        "P1_preprocessing_steps": preprocessing_steps(),
        "P1_embedding_vector": probe_300d,
        "P1_top10_frequency": p1["p1_top10_frequency"],
        "P1_interesting_analogy": p1["p1_interesting_analogy"],
        "P2_best_model": best,
        "P2_why_best": (
            f"{best} achieved the best validation loss ({p2[best]['best_val_loss']:.4f}) "
            f"with novelty={p2[best]['novelty_rate']:.4f} and diversity={p2[best]['diversity']:.4f}."
        ),
        "P2_vanilla_rnn_params": vrnn["params"],
        "P2_vanilla_rnn_model_size_mb": f"{vrnn['model_size_mb']:.4f}",
    }

    OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved form answers to {OUT}")


if __name__ == "__main__":
    main()
