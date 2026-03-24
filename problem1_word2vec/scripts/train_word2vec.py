from __future__ import annotations

import csv
from dataclasses import dataclass
from itertools import product
from pathlib import Path

from gensim.models import Word2Vec

ROOT = Path(__file__).resolve().parents[2]
P1_ROOT = ROOT / "problem1_word2vec"
CORPUS_PATH = ROOT / "dataset/corpus.txt"
OUT_DIR = P1_ROOT / "outputs"
MODELS_DIR = P1_ROOT / "models"
EXP_CSV = OUT_DIR / "w2v_experiments.csv"
BEST_TXT = OUT_DIR / "w2v_best_models.txt"
CBOW_MODEL = MODELS_DIR / "cbow.model"
SKIP_MODEL = MODELS_DIR / "skipgram.model"


@dataclass
class Trial:
    architecture: str
    size: int
    window: int
    negative: int
    loss: float


def spiral_hypergrid() -> list[tuple[int, int, int]]:
    dims = [100, 200]
    windows = [4, 6]
    negatives = [5, 10]
    return list(product(dims, windows, negatives))


def load_corpus(path: Path) -> list[list[str]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    bag = []
    for row in lines:
        row = row.strip()
        if not row:
            continue
        bag.append(row.split())
    return bag


def one_run(sentences: list[list[str]], *, sg: int, size: int, window: int, negative: int) -> Word2Vec:
    model = Word2Vec(
        sentences=sentences,
        vector_size=size,
        window=window,
        sg=sg,
        negative=negative,
        min_count=1,
        workers=4,
        epochs=8,
        alpha=0.035,
        min_alpha=0.0007,
        sample=1e-3,
        compute_loss=True,
        seed=31,
    )
    return model


def architecture_loop(sentences: list[list[str]], architecture: str) -> tuple[Word2Vec, Trial, list[Trial]]:
    sg = 1 if architecture == "skipgram" else 0
    trials: list[Trial] = []
    best_model = None
    best_trial = None

    grid = spiral_hypergrid()
    total = len(grid)
    print(f"Architecture: {architecture}")

    for idx, (size, window, negative) in enumerate(grid, start=1):
        print(f"  [{idx:02d}/{total}] size={size} window={window} neg={negative}")
        model = one_run(sentences, sg=sg, size=size, window=window, negative=negative)

        # Gensim accumulates a running training objective, normalize by corpus size for comparison.
        loss = float(model.get_latest_training_loss()) / max(1, len(sentences))
        trial = Trial(architecture, size, window, negative, loss)
        trials.append(trial)

        if (best_trial is None) or (trial.loss < best_trial.loss):
            best_trial = trial
            best_model = model

    assert best_model is not None and best_trial is not None
    print(
        f"  Best {architecture}: size={best_trial.size}, window={best_trial.window}, "
        f"neg={best_trial.negative}, loss/1k={best_trial.loss:.6f}"
    )
    return best_model, best_trial, trials


def save_experiments(rows: list[Trial], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(["architecture", "vector_size", "window", "negative", "loss_per_sentence"])
        for row in rows:
            writer.writerow([row.architecture, row.size, row.window, row.negative, f"{row.loss:.6f}"])


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading corpus...")
    sentences = load_corpus(CORPUS_PATH)
    print(f"Total sentences: {len(sentences)}")

    cbow_model, cbow_best, cbow_trials = architecture_loop(sentences, "cbow")
    skip_model, skip_best, skip_trials = architecture_loop(sentences, "skipgram")

    cbow_model.save(str(CBOW_MODEL))
    skip_model.save(str(SKIP_MODEL))

    all_trials = cbow_trials + skip_trials
    save_experiments(all_trials, EXP_CSV)

    BEST_TXT.write_text(
        "\n".join(
            [
                f"cbow: size={cbow_best.size}, window={cbow_best.window}, negative={cbow_best.negative}, loss={cbow_best.loss:.6f}",
                f"skipgram: size={skip_best.size}, window={skip_best.window}, negative={skip_best.negative}, loss={skip_best.loss:.6f}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"Saved: {CBOW_MODEL}")
    print(f"Saved: {SKIP_MODEL}")
    print(f"Saved: {EXP_CSV}")
    print(f"Saved: {BEST_TXT}")


if __name__ == "__main__":
    main()
