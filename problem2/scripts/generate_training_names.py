from __future__ import annotations

import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_FILE = ROOT / "TrainingNames.txt"
TARGET = 1000
SEED = 31

PREF = [
    "aa", "ab", "ad", "ak", "an", "ar", "av", "bh", "ch", "da", "de", "dh", "ga", "ha",
    "ja", "ka", "kr", "la", "ma", "na", "pa", "pr", "ra", "ri", "sa", "sh", "su", "ta", "va", "vi",
]
MID = [
    "a", "aa", "ai", "an", "ar", "av", "e", "ee", "i", "ia", "in", "ir", "ish", "it", "k", "l", "m", "n",
    "o", "om", "oo", "r", "ri", "s", "t", "u", "v", "ya",
]
SUF = [
    "a", "ad", "aj", "ak", "al", "am", "an", "ansh", "ar", "as", "at", "ay", "deep", "esh", "et", "i",
    "ika", "il", "in", "ini", "it", "iya", "kar", "man", "mit", "na", "pal", "raj", "ran", "sha", "shree",
    "ta", "thi", "veer", "ya",
]


def style_name() -> str:
    roll = random.random()
    if roll < 0.2:
        parts = [random.choice(PREF), random.choice(SUF)]
    elif roll < 0.8:
        parts = [random.choice(PREF), random.choice(MID), random.choice(SUF)]
    else:
        parts = [random.choice(PREF), random.choice(MID), random.choice(MID), random.choice(SUF)]
    raw = "".join(parts)
    raw = raw.replace("aaa", "aa").replace("iii", "ii").replace("uuu", "uu")
    return raw.capitalize()


def main() -> None:
    random.seed(SEED)
    bank = set()
    while len(bank) < TARGET:
        name = style_name()
        if 4 <= len(name) <= 12:
            bank.add(name)

    names = sorted(bank)
    OUT_FILE.write_text("\n".join(names) + "\n", encoding="utf-8")
    print(f"Generated {len(names)} names at {OUT_FILE}")


if __name__ == "__main__":
    main()
