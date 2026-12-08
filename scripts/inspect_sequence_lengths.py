"""Step 6, part 1: run each of the four locked-in tokenizers over the real
train/val/test splits and report sequence-length distributions, so a max
length and truncation policy can be chosen with real numbers instead of a
guess. Nothing is saved here -- see docs/METHODOLOGY.md for the decision
once made, then scripts/tokenize_splits.py (step 6, part 2) for the actual
tokenized artifacts.

Usage: python scripts/inspect_sequence_lengths.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from language_classifier_modeling import config
from language_classifier_modeling.tokenizers import (
    ByteTokenizer,
    CharNgramTokenizer,
    SentencePieceTokenizer,
)

PERCENTILES = [50, 90, 95, 99, 99.9, 100]


def length_stats(tokenizer, texts: pd.Series, langs: pd.Series) -> dict:
    lengths = np.array([len(tokenizer.encode(t, l)) for t, l in zip(texts, langs)])
    stats = {f"p{p}": float(np.percentile(lengths, p)) for p in PERCENTILES}
    stats["mean"] = float(lengths.mean())
    return stats, lengths


def main() -> None:
    tokenizers = {
        "byte": ByteTokenizer(),
        "bpe": SentencePieceTokenizer(config.tokenizers_dir / "bpe_4k.model"),
        "unigram": SentencePieceTokenizer(config.tokenizers_dir / "unigram_4k.model"),
        "char_ngram": CharNgramTokenizer.load(config.tokenizers_dir / "char_ngram_3_4k.json"),
    }

    for split_name in ["train", "val", "test"]:
        df = config.load_split(split_name)
        if df is None:
            raise FileNotFoundError(f"{config.splits_dir}/{split_name}.csv not found.")
        langs = df["lang"].astype(str)

        print(f"\n=== {split_name} (n={len(df)}) ===")
        rows = []
        for name, tok in tokenizers.items():
            stats, lengths = length_stats(tok, df["text"], langs)
            row = {"tokenizer": name, **stats}
            rows.append(row)

            if split_name == "train":
                # worst-case languages at p99, per tokenizer -- the ones
                # that would get truncated most under a shared max length
                by_lang = pd.Series(lengths, index=langs.values)
                p99_by_lang = by_lang.groupby(level=0).quantile(0.99).sort_values(ascending=False)
                worst = p99_by_lang.head(5)
                print(f"  {name}: worst p99-by-language: "
                      + ", ".join(f"{lang}={v:.0f}" for lang, v in worst.items()))

        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
