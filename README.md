# NLU PA2 - B23CM1008

This repository contains complete code and artifacts for:
- Problem 1: Word embedding learning from IIT Jodhpur corpus (library and scratch)
- Problem 2: Character-level name generation (Vanilla RNN, BLSTM, Attention-RNN)

## Environment

This project was run with Python 3.11 in `.venv`.

Install dependencies:

```bash
.venv/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

## Problem 1 Pipeline

1. Preprocess raw corpus:

```bash
.venv/bin/python preprocess.py
```

Outputs:
- `dataset/corpus.txt`
- `dataset/data_stats.txt`
- `dataset/word_frequency_top200.txt`
- `dataset/wordcloud.png`

2. Train Word2Vec baseline models (CBOW + Skip-gram):

```bash
.venv/bin/python train_word2vec.py
```

Outputs:
- `dataset/cbow.model`
- `dataset/skipgram.model`
- `dataset/w2v_experiments.csv`
- `dataset/w2v_best_models.txt`

3. Train Word2Vec from scratch:

```bash
.venv/bin/python train_word2vec_scratch.py
```

Outputs:
- `dataset/scratch_word2vec/scratch_cbow.pt`
- `dataset/scratch_word2vec/scratch_skipgram.pt`
- `dataset/scratch_word2vec/summary.json`

4. Compare baseline vs scratch and generate semantic analysis:

```bash
.venv/bin/python compare_word2vec_models.py
```

Outputs:
- `dataset/word2vec_comparison.txt`
- `dataset/word2vec_comparison.json`
- `dataset/form_answers_p1.json`

5. Optional dedicated 300-d vector export:

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
from gensim.models import Word2Vec
corpus=[l.split() for l in Path('dataset/corpus.txt').read_text().splitlines() if l.strip()]
m=Word2Vec(sentences=corpus,vector_size=300,window=6,sg=0,negative=5,min_count=1,workers=4,epochs=8,seed=31)
m.save('dataset/cbow_300.model')
w=next(x for x in m.wv.index_to_key if x!='jodhpur' and len(x)>3)
Path('dataset/probe_300d_vector.txt').write_text(w+' - '+', '.join(f'{v:.6f}' for v in m.wv[w])+"\n")
PY
```

## Problem 2 Pipeline

1. Generate 1000 names:

```bash
.venv/bin/python problem2/generate_training_names.py
```

Output:
- `TrainingNames.txt`

2. Train all three models and evaluate:

```bash
.venv/bin/python problem2/train_models.py
```

Outputs:
- `problem2/results/metrics.json`
- `problem2/results/*_samples.txt`
- `problem2/results/*.pt`
- `problem2/results/*_history.json`

## Consolidated Form Answers

Generate all Google-form answers from artifacts:

```bash
.venv/bin/python build_form_answers.py
```

Output:
- `form_answers.json`

## Submission Packaging

Final submission requires only:
- `B23CM1008-A2/report.pdf`
- `B23CM1008-A2/corpus.txt`
- zip file: `B23CM1008-A2.zip`

Create folder and copy corpus:

```bash
mkdir -p B23CM1008-A2
cp dataset/corpus.txt B23CM1008-A2/corpus.txt
```

After exporting your report from Overleaf to `report.pdf`:

```bash
cp report.pdf B23CM1008-A2/report.pdf
zip -r B23CM1008-A2.zip B23CM1008-A2
```
