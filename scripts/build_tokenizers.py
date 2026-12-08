"""Build the four locked-in tokenizers on data/splits/train.csv only, and
compute per-tokenizer descriptors (fertility, sequence length, parameter
count at dim=128).

Configs are not re-decided here -- see docs/METHODOLOGY.md for the screens
that locked them in. This script just trains/builds the real, final
artifacts used from here on.

Usage: python scripts/build_tokenizers.py
"""

from __future__ import annotations

import csv

import numpy as np
import pandas as pd

from language_classifier_modeling import config
from language_classifier_modeling.subword_screening import train_sentencepiece
from language_classifier_modeling.tokenizers import (
    ByteTokenizer,
    CharNgramTokenizer,
    SentencePieceTokenizer,
)

EMBEDDING_DIM = 128


def descriptors(name: str, tokenizer, texts: pd.Series, langs: pd.Series) -> dict:
    lengths = []
    total_tokens = 0
    total_chars = 0
    for text, lang in zip(texts, langs):
        ids = tokenizer.encode(text, lang)
        lengths.append(len(ids))
        total_tokens += len(ids)
        total_chars += len(text)

    lengths_arr = np.array(lengths)
    return {
        "tokenizer": name,
        "vocab_size": tokenizer.vocab_size,
        "fertility": total_tokens / total_chars if total_chars else 0.0,
        "mean_length": float(lengths_arr.mean()),
        "median_length": float(np.median(lengths_arr)),
        "p99_length": float(np.percentile(lengths_arr, 99)),
        "max_length": int(lengths_arr.max()),
        "embedding_params": tokenizer.vocab_size * EMBEDDING_DIM,
    }


def main() -> None:
    train_df = config.load_split("train")
    if train_df is None:
        raise FileNotFoundError(f"{config.splits_dir}/train.csv not found -- run scripts/make_split.py first.")

    config.tokenizers_dir.mkdir(parents=True, exist_ok=True)
    config.results_dir.mkdir(parents=True, exist_ok=True)

    tokenizers = {}

    tokenizers["byte"] = ByteTokenizer()

    bpe_prefix = config.tokenizers_dir / "bpe_4k"
    train_sentencepiece(
        train_df["text"], config.subword_vocab_size, "bpe", bpe_prefix,
        config.subword_character_coverage, config.subword_pad_id,
    )
    bpe_prefix.with_suffix(".txt").unlink()  # training corpus dump, duplicates train.csv
    tokenizers["bpe"] = SentencePieceTokenizer(bpe_prefix.with_suffix(".model"))

    unigram_prefix = config.tokenizers_dir / "unigram_4k"
    train_sentencepiece(
        train_df["text"], config.subword_vocab_size, "unigram", unigram_prefix,
        config.subword_character_coverage, config.subword_pad_id,
    )
    unigram_prefix.with_suffix(".txt").unlink()
    tokenizers["unigram"] = SentencePieceTokenizer(unigram_prefix.with_suffix(".model"))

    char_ngram = CharNgramTokenizer.fit(
        train_df["text"],
        train_df["lang"].astype(str),
        config.expected_script_keywords,
        config.char_ngram_max_features,
        config.char_ngram_min_per_script,
        config.char_ngram_script_order,
        config.char_ngram_default_n,
    )
    char_ngram.save(config.tokenizers_dir / "char_ngram_3_4k.json")
    tokenizers["char_ngram"] = char_ngram

    langs = train_df["lang"].astype(str)
    rows = [descriptors(name, tok, train_df["text"], langs) for name, tok in tokenizers.items()]
    descriptors_path = config.results_dir / "tokenizer_descriptors.csv"
    with descriptors_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print(f"wrote tokenizers to {config.tokenizers_dir}")
    print(f"wrote {descriptors_path}\n")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
