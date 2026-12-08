"""Near-duplicate checks: unit tests on synthetic data, plus data-quality
checks against the real filtered pool (skipped if that data hasn't been
generated yet -- see scripts/filter_languages.py).

Thresholds below are calibrated to the actual, already-verified counts in
the current data (51 cross-language exact-duplicate groups / 102 rows;
2,257 within-language normalized-only duplicates), with headroom for
normal variation if the data is regenerated -- not an arbitrary "must be
zero" bar, since a small amount of this is a genuine, documented property
of Tatoeba (see docs/METHODOLOGY.md), not a bug.
"""

from __future__ import annotations

import pandas as pd
import pytest

from language_classifier_modeling import config
from language_classifier_modeling.duplicates import (
    cross_language_duplicates,
    normalize_text,
    within_language_duplicates,
)


def make_df(rows: list[tuple[str, str]]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=["lang", "text"])


# -- unit tests on synthetic data -------------------------------------------


def test_normalize_strips_case_punctuation_and_whitespace() -> None:
    assert normalize_text("Hello,  World!") == "hello world"


def test_normalize_strips_combining_diacritics() -> None:
    # "a" + combining acute accent vs. plain "a"
    assert normalize_text("café") == normalize_text("cafe")


def test_cross_language_duplicates_finds_shared_text() -> None:
    df = make_df([
        ("por", "Obrigado."),
        ("glg", "Obrigado."),
        ("eng", "Thanks."),
    ])

    result = cross_language_duplicates(df)

    assert len(result) == 2
    assert set(result["lang"]) == {"por", "glg"}


def test_cross_language_duplicates_ignores_language_unique_text() -> None:
    df = make_df([("eng", "Hello."), ("fra", "Bonjour.")])

    result = cross_language_duplicates(df)

    assert len(result) == 0


def test_within_language_duplicates_finds_repeats_in_same_language() -> None:
    df = make_df([
        ("eng", "Hello."),
        ("eng", "Hello."),
        ("eng", "Goodbye."),
    ])

    result = within_language_duplicates(df)

    assert len(result) == 2


def test_within_language_duplicates_does_not_flag_cross_language_matches() -> None:
    df = make_df([("eng", "Hi."), ("fra", "Hi.")])

    result = within_language_duplicates(df)

    assert len(result) == 0


def test_near_duplicate_detection_via_normalized_key() -> None:
    df = make_df([
        ("ara", "أحبه كثيرا."),
        ("ara", "أحبه كثيرًا."),  # same + optional diacritic
    ])
    df["norm"] = df["text"].apply(normalize_text)

    result = within_language_duplicates(df, key="norm")

    assert len(result) == 2


# -- data-quality checks against the real filtered pool ---------------------


@pytest.fixture(scope="module")
def real_df() -> pd.DataFrame:
    df = config.load_df()
    if df is None:
        pytest.skip(f"{config.filtered_path} not found -- run scripts/filter_languages.py first.")
    df = df.copy()
    df["lang"] = df["lang"].astype(str)
    df["norm"] = df["text"].apply(normalize_text)
    return df


def test_real_cross_language_exact_duplicate_rate_is_small(real_df: pd.DataFrame) -> None:
    dupes = cross_language_duplicates(real_df, key="text")
    rate = len(dupes) / len(real_df)
    assert rate < 0.001, (
        f"{len(dupes)}/{len(real_df)} ({rate:.4%}) rows share exact text across "
        "languages -- well above the previously observed ~0.034%, investigate."
    )


def test_real_within_language_near_duplicate_rate_is_reasonable(real_df: pd.DataFrame) -> None:
    dupes = within_language_duplicates(real_df, key="norm")
    rate = len(dupes) / len(real_df)
    assert rate < 0.02, (
        f"{len(dupes)}/{len(real_df)} ({rate:.4%}) rows are near-duplicates "
        "(case/punctuation/diacritic-insensitive) within their own language -- "
        "well above the previously observed ~0.74%, investigate."
    )
