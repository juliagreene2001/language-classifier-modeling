"""Unit tests for the step 9 baselines -- tiny synthetic data only (byte
tokenizer, no external file; a tiny fitted CharNgramTokenizer for the
per-script-n check). Not a real baseline run (step 9's actual runs happen
via scripts/baseline_nmf.py, not in tests)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

from language_classifier_modeling.baselines import bag_of_tokens_matrix, fit_nmf_baseline
from language_classifier_modeling.tokenizers import ByteTokenizer, CharNgramTokenizer

SCRIPT_OF_LANG = {"eng": ("LATIN",), "cmn": ("CJK",)}


# -- bag_of_tokens_matrix --------------------------------------------------


def test_bag_of_tokens_matrix_shape_and_dtype() -> None:
    tok = ByteTokenizer()
    texts = ["hi", "bye", "ok"]
    langs = ["eng", "eng", "eng"]
    matrix = bag_of_tokens_matrix(tok, texts, langs)

    assert matrix.shape == (3, tok.vocab_size)
    assert matrix.dtype == np.float64


def test_bag_of_tokens_matrix_is_sparse() -> None:
    tok = ByteTokenizer()
    matrix = bag_of_tokens_matrix(tok, ["hi"], ["eng"])
    assert sp.issparse(matrix)


def test_bag_of_tokens_matrix_counts_match_encode() -> None:
    tok = ByteTokenizer()
    text = "aab"
    matrix = bag_of_tokens_matrix(tok, [text], ["eng"])
    ids = tok.encode(text, "eng")
    expected = np.bincount(ids, minlength=tok.vocab_size)
    assert np.array_equal(matrix.toarray()[0], expected)


def test_bag_of_tokens_matrix_honors_per_script_n_for_char_ngram() -> None:
    eng_texts = pd.Series(["the quick brown fox"] * 10)
    cmn_texts = pd.Series(["推廣運動畀啲後生仔"] * 10)
    texts = pd.concat([eng_texts, cmn_texts], ignore_index=True)
    langs = pd.Series(["eng"] * 10 + ["cmn"] * 10)

    tok = CharNgramTokenizer.fit(
        texts, langs, SCRIPT_OF_LANG, max_features=4_000,
        script_ngram_order={("CJK",): 1}, default_n=3,
    )

    # cmn uses n=1 (per-character tokens): an 8-character cmn sentence
    # should produce 8 total token counts, not 6 trigrams.
    cmn_sentence = "推廣運動畀啲後生"
    matrix = bag_of_tokens_matrix(tok, [cmn_sentence], ["cmn"])
    assert matrix.sum() == 8

    # eng uses n=3 (trigrams): "thee" -> 2 overlapping trigrams.
    matrix_eng = bag_of_tokens_matrix(tok, ["thee"], ["eng"])
    assert matrix_eng.sum() == 2


def test_bag_of_tokens_matrix_empty_input_has_zero_rows() -> None:
    tok = ByteTokenizer()
    matrix = bag_of_tokens_matrix(tok, [], [])
    assert matrix.shape == (0, tok.vocab_size)


# -- fit_nmf_baseline --------------------------------------------------------


def test_nmf_baseline_caps_components_on_tiny_data() -> None:
    tok = ByteTokenizer()  # vocab_size=257
    train_texts = ["hi", "ho", "ha"]  # 3 samples -- far fewer than 128
    train_langs = ["eng", "eng", "eng"]

    result = fit_nmf_baseline(
        tok, train_texts, train_langs, other_splits={}, max_components=128
    )

    # capped by n_train_samples - 1 = 2, not the requested 128
    assert result["n_components_used"] == 2
    assert result["z_train"].shape == (3, 2)


def test_nmf_baseline_transforms_other_splits_through_the_fitted_factorization() -> None:
    tok = ByteTokenizer()
    train_texts = ["ab" * 3, "cd" * 3, "ef" * 3, "gh" * 3]
    train_langs = ["eng", "eng", "spa", "spa"]
    other_texts = ["ij" * 3, "kl" * 3]
    other_langs = ["eng", "spa"]

    result = fit_nmf_baseline(
        tok, train_texts, train_langs,
        other_splits={"test": (other_texts, other_langs)},
        max_components=128,
    )

    n_components = result["n_components_used"]
    assert result["z_test"].shape == (2, n_components)
    assert list(result["y_test"]) == other_langs
    assert result["reconstruction_err_"] >= 0.0
    # NMF factors are nonnegative by construction -- PCA's didn't have to be.
    assert (result["z_train"] >= 0.0).all()
    assert (result["z_test"] >= 0.0).all()


def test_nmf_baseline_raises_when_no_components_are_possible() -> None:
    tok = ByteTokenizer()
    with pytest.raises(ValueError):
        fit_nmf_baseline(tok, ["a"], ["eng"], other_splits={})  # 1 sample -> 0 components


def test_bag_of_tokens_matrix_handles_generators_and_normalize_length() -> None:
    tok = ByteTokenizer()
    texts = (t for t in ["aa", "abcd"])
    matrix = bag_of_tokens_matrix(tok, texts, langs=None, normalize_length=True)

    assert matrix.shape == (2, tok.vocab_size)
    assert np.allclose(matrix.sum(axis=1).A1, [1.0, 1.0])


def test_nmf_baseline_clamps_sub_epsilon_noise_to_exact_zero() -> None:
    tok = ByteTokenizer()
    train_texts = ["aaaa" * 4, "bbbb" * 4, "cccc" * 4, "dddd" * 4]
    train_langs = ["eng", "eng", "spa", "spa"]
    result = fit_nmf_baseline(tok, train_texts, train_langs, other_splits={}, max_components=3)

    z = result["z_train"]
    nonzero = z[z > 0.0]
    if len(nonzero) > 0:
        assert (nonzero >= 1e-12).all()
