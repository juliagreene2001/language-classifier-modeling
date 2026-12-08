"""Unit tests for the vocab-size screening diagnostics.

Sentencepiece needs a real corpus of reasonable size to train a vocab of
reasonable size (byte_fallback alone needs ~260 required pieces), so these
use modestly sized synthetic corpora, not single-sentence toy examples --
still fast (a fraction of a second per training call).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from language_classifier_modeling.subword_screening import (
    byte_fallback_rate,
    fertility,
    rare_piece_usage_rate,
    script_starvation_ratio,
    train_sentencepiece,
)

# small enough to be fast, large enough that byte_fallback's ~260 required
# meta pieces fit comfortably below vocab_size
SMALL_VOCAB = 320


def repeated_corpus(sentence: str, n: int) -> pd.Series:
    return pd.Series([sentence] * n)


@pytest.fixture
def ascii_train_texts() -> pd.Series:
    sentences = [
        "the quick brown fox jumps over the lazy dog",
        "a journey of a thousand miles begins with a single step",
        "all that glitters is not gold and all that wanders is not lost",
    ]
    return pd.Series(sentences * 60)


def test_train_sentencepiece_roundtrips(tmp_path: Path, ascii_train_texts: pd.Series) -> None:
    sp = train_sentencepiece(ascii_train_texts, SMALL_VOCAB, "bpe", tmp_path / "m")
    ids = sp.encode("the quick brown fox", out_type=int)
    assert sp.decode(ids).strip() == "the quick brown fox"


def test_larger_vocab_has_lower_fertility(tmp_path: Path, ascii_train_texts: pd.Series) -> None:
    sp_small = train_sentencepiece(ascii_train_texts, SMALL_VOCAB, "bpe", tmp_path / "small")
    sp_large = train_sentencepiece(ascii_train_texts, round(SMALL_VOCAB * 1.3), "bpe", tmp_path / "large")

    fert_small = fertility(sp_small, ascii_train_texts)
    fert_large = fertility(sp_large, ascii_train_texts)

    # more vocab slots -> longer learned merges -> fewer tokens per character
    assert fert_large < fert_small


def test_byte_fallback_rate_high_for_unseen_script(tmp_path: Path, ascii_train_texts: pd.Series) -> None:
    sp = train_sentencepiece(ascii_train_texts, SMALL_VOCAB, "bpe", tmp_path / "m")

    in_distribution = pd.Series(["the quick brown fox jumps"])
    unseen_script = pd.Series(["漢字テスト"])  # kanji/katakana, never in training alphabet

    rate_in = byte_fallback_rate(sp, in_distribution)
    rate_unseen = byte_fallback_rate(sp, unseen_script)

    assert rate_in == 0.0
    assert rate_unseen > rate_in


def test_rare_piece_usage_higher_for_distributionally_different_text(
    tmp_path: Path, ascii_train_texts: pd.Series
) -> None:
    sp = train_sentencepiece(ascii_train_texts, SMALL_VOCAB, "bpe", tmp_path / "m")

    in_distribution = ascii_train_texts.iloc[:5]
    out_of_distribution = pd.Series(["xqzw vbkj plmn qrst uvwx zzzz"] * 5)

    rate_in = rare_piece_usage_rate(sp, ascii_train_texts, in_distribution, rare_threshold=10)
    rate_out = rare_piece_usage_rate(sp, ascii_train_texts, out_of_distribution, rare_threshold=10)

    assert rate_out > rate_in


def test_script_starvation_ratio_detects_overrepresentation(tmp_path: Path) -> None:
    # "latin" dominates the corpus with common, highly repeated text;
    # "other" contributes a handful of distinct characters (Greek letters,
    # sharing no substrings with "latin"'s text) that each appear only
    # once total -- guaranteed to land in the bottom-frequency tier.
    common = ("the quick brown fox jumps over the lazy dog " * 60).strip()
    rare = "αβγδ εζηθ ικλμ νξοπ ρστυ φχψω"

    train_df = pd.DataFrame({"lang": ["latin", "other"], "text": [common, rare]})
    sp = train_sentencepiece(train_df["text"], SMALL_VOCAB, "bpe", tmp_path / "m")

    result = script_starvation_ratio(sp, train_df, latin_languages=["latin"])

    assert 0.0 <= result["overall_latin_share"] <= 1.0
    assert 0.0 <= result["bottom_latin_share"] <= 1.0
    # latin dominates overall (highly repeated), but the bottom-frequency
    # tier is entirely "other"'s one-off characters -- confirms the metric
    # responds in the expected direction rather than being a no-op.
    assert result["overall_latin_share"] > 0.9
    assert result["bottom_latin_share"] < result["overall_latin_share"]
