# NLU PA2 - B23CM1008

This repository contains complete code and artifacts for:
- Problem 1: Word embedding learning from IIT Jodhpur corpus (library and scratch)
- Problem 2: Character-level name generation (Vanilla RNN, BLSTM, Attention-RNN)

Run all commands from the repository root.

## Environment

This project uses Python 3.11 in `.venv`.

Install dependencies:

```bash
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

## Project Layout

- Problem 1 scripts: `problem1_word2vec/scripts/`
- Problem 1 models: `problem1_word2vec/models/`
- Problem 1 outputs: `problem1_word2vec/outputs/`
- Problem 1 reports: `problem1_word2vec/reports/`
- Problem 2 scripts: `problem2/scripts/`
- Problem 2 models: `problem2/models/`
- Problem 2 logs: `problem2/logs/`
- Problem 2 outputs: `problem2/outputs/`
- Shared corpus input/output: `dataset/`

## Problem 1 Pipeline

1. Preprocess raw corpus:

```bash
.venv/bin/python problem1_word2vec/scripts/preprocess.py
```

Outputs:
- `dataset/corpus.txt`
- `dataset/data_stats.txt`
- `problem1_word2vec/outputs/word_frequency_top200.txt`
- `problem1_word2vec/outputs/wordcloud.png`

2. Train Word2Vec baseline models (CBOW + Skip-gram):

```bash
.venv/bin/python problem1_word2vec/scripts/train_word2vec.py
```

Outputs:
- `problem1_word2vec/models/cbow.model`
- `problem1_word2vec/models/skipgram.model`
- `problem1_word2vec/outputs/w2v_experiments.csv`
- `problem1_word2vec/outputs/w2v_best_models.txt`

3. Train Word2Vec from scratch:

```bash
.venv/bin/python problem1_word2vec/scripts/train_word2vec_scratch.py
```

Outputs:
- `problem1_word2vec/models/scratch_cbow.pt`
- `problem1_word2vec/models/scratch_skipgram.pt`
- `problem1_word2vec/reports/summary.json`

4. Compare baseline vs scratch and generate semantic analysis:

```bash
.venv/bin/python problem1_word2vec/scripts/compare_word2vec_models.py
```

Outputs:
- `problem1_word2vec/outputs/word2vec_comparison.txt`
- `problem1_word2vec/outputs/word2vec_comparison.json`
- `problem1_word2vec/outputs/form_answers_p1.json`

## Problem 2 Pipeline

1. Generate 1000 names:

```bash
.venv/bin/python problem2/scripts/generate_training_names.py
```

Output:
- `TrainingNames.txt`

2. Train all three models and evaluate:

```bash
.venv/bin/python problem2/scripts/train_models.py
```

Outputs:
- `problem2/models/*.pt`
- `problem2/logs/*_history.json`
- `problem2/outputs/*_samples.txt`
- `problem2/outputs/metrics.json`