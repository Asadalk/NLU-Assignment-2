import os
import re
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from wordcloud import WordCloud

ROOT = Path(__file__).resolve().parents[2]
P1_ROOT = ROOT / "problem1_word2vec"
RAW_DIR = ROOT / "dataset/raw"
CORPUS_FILE = ROOT / "dataset/corpus.txt"
STATS_FILE = ROOT / "dataset/data_stats.txt"
WORDCLOUD_FILE = P1_ROOT / "outputs/wordcloud.png"
WORD_FREQ_FILE = P1_ROOT / "outputs/word_frequency_top200.txt"

FIXED_BOILERPLATE = {
    "iit jodhpur home page",
    "home page",
    "sitemap",
    "home people details",
    "contact more",
    "important links",
    "feedback",
    "help",
    "arrow upward",
    "last updated",
    "link will open on intranet only",
    "copyright",
    "skip to main content",
    "quick links",
}

WEAK_TOKENS = {
    "l",
    "t",
    "p",
    "m",
    "c",
    "xx",
    "pdf",
    "jpeg",
    "jpg",
    "png",
}

STOPWORDS = {
    "the",
    "is",
    "are",
    "am",
    "was",
    "were",
    "be",
    "been",
    "being",
    "to",
    "of",
    "and",
    "in",
    "for",
    "on",
    "with",
    "a",
    "an",
    "by",
    "or",
    "at",
    "from",
    "as",
    "that",
    "this",
    "it",
    "we",
    "you",
}


def source_tag(file_name):
    token = file_name.lower()
    if "rules" in token or "academic" in token:
        return "academic_regulation"
    if "news" in token or "announce" in token or "circular" in token:
        return "news_circular"
    if "course" in token or "elective" in token:
        return "course_syllabus"
    if "faculty" in token or "people" in token:
        return "faculty_profile"
    return "website_pages"


def normalize_degree_aliases(text):
    aliases = [
        (r"\bph\s*d\b", "phd"),
        (r"\bb\s*tech\b", "btech"),
        (r"\bm\s*tech\b", "mtech"),
        (r"\bm\s*sc\b", "msc"),
        (r"\bunder\s*graduate\b", "ug"),
        (r"\bpost\s*graduate\b", "pg"),
    ]
    out = text
    for pattern, replacement in aliases:
        out = re.sub(pattern, replacement, out)
    return out


def strip_noise(text):
    staged = text.lower()
    staged = re.sub(r"http\S+|www\.\S+", " ", staged)
    staged = re.sub(r"[^\x00-\x7f]+", " ", staged)
    staged = normalize_degree_aliases(staged)
    staged = staged.replace("indian institute of technology jodhpur", " ")
    for phrase in FIXED_BOILERPLATE:
        staged = staged.replace(phrase, " ")
    staged = re.sub(r"\d+", " ", staged)
    staged = re.sub(r"[_\-=/|]+", " ", staged)
    staged = re.sub(r"[^a-z\s]", " ", staged)
    staged = re.sub(r"\s+", " ", staged).strip()
    return staged


def tokenize(text):
    raw = text.split()
    return [
        token
        for token in raw
        if token not in WEAK_TOKENS
        and (len(token) > 1 or token in {"a", "i"})
    ]


def dynamic_boilerplate(tokens_by_doc, threshold=0.8):
    df = Counter()
    total_docs = len(tokens_by_doc)
    for doc_tokens in tokens_by_doc:
        df.update(set(doc_tokens))

    high_df = {
        token
        for token, freq in df.items()
        if total_docs > 0 and (freq / total_docs) >= threshold
    }

    return high_df.union(STOPWORDS)


def build_clean_documents():
    records = []
    for path in sorted(RAW_DIR.glob("*.txt")):
        raw_text = path.read_text(encoding="utf-8", errors="ignore")
        cleaned_text = strip_noise(raw_text)
        tokens = tokenize(cleaned_text)
        if len(tokens) < 8:
            continue
        records.append(
            {
                "file": path.name,
                "source": source_tag(path.name),
                "tokens": tokens,
            }
        )
        print(f"Processed: {path.name}")
    return records


def write_outputs(records):
    CORPUS_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATS_FILE.parent.mkdir(parents=True, exist_ok=True)
    WORDCLOUD_FILE.parent.mkdir(parents=True, exist_ok=True)
    WORD_FREQ_FILE.parent.mkdir(parents=True, exist_ok=True)

    token_docs = [row["tokens"] for row in records]
    drop_tokens = dynamic_boilerplate(token_docs, threshold=0.85)

    refined_docs = []
    for row in records:
        refined = [tok for tok in row["tokens"] if tok not in drop_tokens]
        if len(refined) >= 6:
            refined_docs.append({**row, "tokens": refined})

    corpus_lines = [" ".join(row["tokens"]) for row in refined_docs]
    CORPUS_FILE.write_text("\n".join(corpus_lines), encoding="utf-8")

    all_tokens = [tok for row in refined_docs for tok in row["tokens"]]
    vocab = sorted(set(all_tokens))
    freq = Counter(all_tokens)
    source_counts = Counter(row["source"] for row in refined_docs)

    top_200 = freq.most_common(200)
    WORD_FREQ_FILE.write_text(
        "\n".join(f"{word}\t{count}" for word, count in top_200),
        encoding="utf-8",
    )

    stats_lines = [
        "DATASET PREPARATION STATISTICS",
        f"Total documents: {len(refined_docs)}",
        f"Total tokens: {len(all_tokens)}",
        f"Vocabulary size: {len(vocab)}",
        "Sources used:",
    ]
    for name, count in sorted(source_counts.items()):
        stats_lines.append(f"  - {name}: {count}")
    STATS_FILE.write_text("\n".join(stats_lines) + "\n", encoding="utf-8")

    cloud = WordCloud(
        width=1800,
        height=1000,
        background_color="white",
        max_words=200,
        colormap="viridis",
    ).generate_from_frequencies(dict(top_200))

    plt.figure(figsize=(16, 9))
    plt.imshow(cloud, interpolation="bilinear")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(WORDCLOUD_FILE, dpi=220)
    plt.close()

    print(f"\nClean corpus saved to: {CORPUS_FILE}")
    print(f"Statistics saved to: {STATS_FILE}")
    print(f"Word frequency table: {WORD_FREQ_FILE}")
    print(f"Word cloud image: {WORDCLOUD_FILE}")


def main():
    records = build_clean_documents()
    write_outputs(records)


if __name__ == "__main__":
    main()