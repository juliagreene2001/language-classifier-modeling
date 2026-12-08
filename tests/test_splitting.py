"""Unit tests for the stratified train/val/test split."""

from __future__ import annotations

import pandas as pd
import pytest

from language_classifier_modeling.splitting import stratified_split


def make_df(n_per_lang: dict[str, int]) -> pd.DataFrame:
    rows = []
    for lang, n in n_per_lang.items():
        for i in range(n):
            rows.append({"lang": lang, "text": f"{lang} sentence {i}"})
    return pd.DataFrame(rows)


def test_proportions_hold_per_language() -> None:
    df = make_df({"eng": 1000, "fra": 200})

    train_df, val_df, test_df = stratified_split(df, 0.70, 0.15, 0.15, seed=0)

    for lang, n in [("eng", 1000), ("fra", 200)]:
        assert (train_df["lang"] == lang).sum() == round(n * 0.70)
        assert (val_df["lang"] == lang).sum() == round(n * 0.15)
        # test absorbs the rounding remainder
        assert (test_df["lang"] == lang).sum() == n - round(n * 0.70) - round(n * 0.15)


def test_every_row_ends_up_in_exactly_one_split() -> None:
    df = make_df({"eng": 97, "fra": 53})  # odd numbers, to exercise rounding

    train_df, val_df, test_df = stratified_split(df, 0.70, 0.15, 0.15, seed=0)

    assert len(train_df) + len(val_df) + len(test_df) == len(df)

    train_texts = set(train_df["text"])
    val_texts = set(val_df["text"])
    test_texts = set(test_df["text"])
    assert train_texts.isdisjoint(val_texts)
    assert train_texts.isdisjoint(test_texts)
    assert val_texts.isdisjoint(test_texts)
    assert train_texts | val_texts | test_texts == set(df["text"])


def test_reproducible_with_same_seed() -> None:
    df = make_df({"eng": 100})

    first = stratified_split(df, 0.70, 0.15, 0.15, seed=0)
    second = stratified_split(df, 0.70, 0.15, 0.15, seed=0)

    for a, b in zip(first, second):
        assert list(a["text"]) == list(b["text"])


def test_different_seeds_can_differ() -> None:
    df = make_df({"eng": 100})

    first = stratified_split(df, 0.70, 0.15, 0.15, seed=0)
    second = stratified_split(df, 0.70, 0.15, 0.15, seed=1)

    assert list(first[0]["text"]) != list(second[0]["text"])


def test_fractions_must_sum_to_one() -> None:
    df = make_df({"eng": 10})

    with pytest.raises(ValueError):
        stratified_split(df, 0.70, 0.15, 0.10, seed=0)
