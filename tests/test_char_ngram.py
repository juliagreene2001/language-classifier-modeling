"""Unit tests for the overlapping/non-overlapping trigram tokenizers."""

from __future__ import annotations

import pandas as pd

from language_classifier_modeling.char_ngram import (
    non_overlapping_trigram_vectorizer,
    non_overlapping_trigrams,
    overlapping_trigram_vectorizer,
    overlapping_trigrams,
)
from language_classifier_modeling.screening import nb_accuracy, token_language_mutual_information


def test_overlapping_produces_one_trigram_per_position() -> None:
    assert overlapping_trigrams("hello") == ["hel", "ell", "llo"]


def test_non_overlapping_produces_consecutive_chunks() -> None:
    assert non_overlapping_trigrams("hello") == ["hel", "lo"]


def test_overlapping_has_more_tokens_than_non_overlapping() -> None:
    text = "the quick brown fox"
    assert len(overlapping_trigrams(text)) > len(non_overlapping_trigrams(text))


def test_empty_and_short_strings_do_not_crash() -> None:
    assert overlapping_trigrams("") == []
    assert overlapping_trigrams("ab") == []  # shorter than one trigram
    assert non_overlapping_trigrams("") == []
    assert non_overlapping_trigrams("ab") == ["ab"]  # partial chunk kept


def test_vectorizer_factories_are_usable_by_screening_functions() -> None:
    train_texts = pd.Series(["aaaa aaaa aaaa"] * 20 + ["zzzz zzzz zzzz"] * 20)
    train_labels = pd.Series(["eng"] * 20 + ["fra"] * 20)
    held_out_texts = pd.Series(["aaaa aaaa aaaa"] * 5 + ["zzzz zzzz zzzz"] * 5)
    held_out_labels = pd.Series(["eng"] * 5 + ["fra"] * 5)

    for factory in [overlapping_trigram_vectorizer, non_overlapping_trigram_vectorizer]:
        accuracy = nb_accuracy(
            train_texts, train_labels, held_out_texts, held_out_labels, vectorizer_factory=factory
        )
        mi = token_language_mutual_information(train_texts, train_labels, vectorizer_factory=factory)
        assert accuracy > 0.9
        assert mi > 0.1
