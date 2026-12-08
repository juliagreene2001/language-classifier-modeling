"""Unit tests for the per-language expected-script filter."""

from __future__ import annotations

from language_classifier_modeling.script_filter import (
    char_matches_script,
    sentence_matches_script,
)


def test_matching_letter_passes() -> None:
    assert char_matches_script("a", ("LATIN",)) is True


def test_mismatched_letter_fails() -> None:
    assert char_matches_script("а", ("LATIN",)) is False  # Cyrillic 'а'


def test_digits_and_punctuation_always_pass() -> None:
    for ch in "0123456789.,!? \t":
        assert char_matches_script(ch, ("LATIN",)) is True


def test_sentence_matches_script_pure_latin() -> None:
    assert sentence_matches_script("Hello, world!", ("LATIN",)) is True


def test_sentence_matches_script_rejects_one_bad_letter() -> None:
    # Kabyle-in-Latin mislabeled as Arabic: no character matches ARABIC.
    assert sentence_matches_script("Kečč txedmeḍ lxedma yelhan.", ("ARABIC",)) is False


def test_digraphic_union_accepts_either_script() -> None:
    keywords = ("LATIN", "CYRILLIC")
    assert sentence_matches_script("Dobro jutro.", keywords) is True
    assert sentence_matches_script("Добро јутро.", keywords) is True


def test_cjk_sentence_passes_han_keyword() -> None:
    assert sentence_matches_script("推廣運動畀啲後生仔", ("CJK",)) is True


def test_embedded_latin_fails_cjk_only() -> None:
    assert sentence_matches_script("佢個名叫做David。", ("CJK",)) is False
