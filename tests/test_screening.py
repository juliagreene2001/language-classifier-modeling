"""Unit tests for the sample-size screening logic.

Uses tiny synthetic dataframes, not the real filtered dataset, so these
run fast and don't depend on data being generated first.
"""

from __future__ import annotations

import pandas as pd

from language_classifier_modeling.screening import (
    nb_accuracy,
    run_trial,
    stratified_sample,
    token_language_mutual_information,
    train_held_out_split,
)


def make_df(n_per_lang: dict[str, int]) -> pd.DataFrame:
    rows = []
    for lang, n in n_per_lang.items():
        for i in range(n):
            rows.append({"lang": lang, "text": f"{lang} sentence number {i}"})
    return pd.DataFrame(rows)


def test_stratified_sample_respects_n_and_under_cap() -> None:
    df = make_df({"eng": 100, "glg": 5})

    sample = stratified_sample(df, n_per_language=10, languages=["eng", "glg"], seed=0)

    assert (sample["lang"] == "eng").sum() == 10
    assert (sample["lang"] == "glg").sum() == 5  # under cap: returns everything


def test_stratified_sample_is_reproducible() -> None:
    df = make_df({"eng": 100})

    first = stratified_sample(df, 10, ["eng"], seed=0)
    second = stratified_sample(df, 10, ["eng"], seed=0)

    assert sorted(first["text"]) == sorted(second["text"])


def test_train_held_out_split_keeps_proportions() -> None:
    df = make_df({"eng": 100, "fra": 50})

    train_df, held_out_df = train_held_out_split(df, held_out_frac=0.2, seed=0)

    assert (held_out_df["lang"] == "eng").sum() == 20
    assert (held_out_df["lang"] == "fra").sum() == 10
    assert (train_df["lang"] == "eng").sum() == 80
    assert (train_df["lang"] == "fra").sum() == 40


def test_nb_accuracy_high_when_languages_are_distinguishable() -> None:
    train_texts = pd.Series(["aaaa aaaa aaaa"] * 20 + ["zzzz zzzz zzzz"] * 20)
    train_labels = pd.Series(["eng"] * 20 + ["fra"] * 20)
    held_out_texts = pd.Series(["aaaa aaaa aaaa"] * 5 + ["zzzz zzzz zzzz"] * 5)
    held_out_labels = pd.Series(["eng"] * 5 + ["fra"] * 5)

    accuracy = nb_accuracy(train_texts, train_labels, held_out_texts, held_out_labels)

    assert accuracy > 0.9


def test_mutual_information_near_zero_when_token_distribution_is_identical() -> None:
    # same text distribution regardless of language label -> tokens carry no
    # information about language
    texts = pd.Series(["the quick brown fox"] * 20 + ["the quick brown fox"] * 20)
    labels = pd.Series(["eng"] * 20 + ["fra"] * 20)

    mi = token_language_mutual_information(texts, labels)

    assert mi < 1e-6


def test_mutual_information_high_when_tokens_are_language_specific() -> None:
    texts = pd.Series(["aaaa aaaa aaaa"] * 20 + ["zzzz zzzz zzzz"] * 20)
    labels = pd.Series(["eng"] * 20 + ["fra"] * 20)

    mi = token_language_mutual_information(texts, labels)

    assert mi > 0.1


def test_run_trial_returns_expected_shape() -> None:
    df = make_df({"eng": 50, "fra": 50})

    result = run_trial(df, n_per_language=50, languages=["eng", "fra"], trial_seed=0)

    assert set(result.keys()) == {"n_per_language", "trial_seed", "accuracy", "mutual_information"}
    assert result["n_per_language"] == 50
    assert 0.0 <= result["accuracy"] <= 1.0
    assert result["mutual_information"] >= 0.0
