"""Sample-size learning-curve screen: reusable, testable logic.

Two proxies, computed on overlapping character trigrams (the same feature
definition locked in for the char n-gram method and its NB baseline, so
this screen is measuring with the same ruler the real experiment will
use):

- `nb_accuracy`: fit a multinomial Naive Bayes classifier on trigram
  counts, score on a held-out split.
- `token_language_mutual_information`: how much raw information the
  trigram distribution carries about language identity, independent of
  any classifier's ability to exploit it.

`run_trial` is the unit of independent work (draw a sample at N, split,
score both proxies) -- it's a plain, picklable, module-level function so
it can be handed to a `ProcessPoolExecutor` to parallelize across the
(n_per_language, trial_seed) grid.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

VectorizerFactory = Callable[[int], CountVectorizer]


def stratified_sample(
    df: pd.DataFrame, n_per_language: int, languages: list[str], seed: int
) -> pd.DataFrame:
    """up to `n_per_language` rows per language, drawn without replacement.
    a language with fewer rows than `n_per_language` just returns everything
    it has (same behaviour as the reservoir-sampling cap)."""
    rng = np.random.default_rng(seed)
    parts = []
    for lang in languages:
        group = df.loc[df["lang"] == lang]
        n = min(n_per_language, len(group))
        idx = rng.choice(group.index, size=n, replace=False)
        parts.append(group.loc[idx])
    return pd.concat(parts, ignore_index=True)


def train_held_out_split(
    sample_df: pd.DataFrame, held_out_frac: float, seed: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """quick stratified train/held-out split for the screen -- not the real
    pipeline split, just enough structure to score the two proxies fairly."""
    rng = np.random.default_rng(seed)
    train_parts, held_out_parts = [], []
    for lang, group in sample_df.groupby("lang", observed=True):
        n_held_out = max(1, round(len(group) * held_out_frac))
        idx = rng.permutation(group.index)
        held_out_parts.append(group.loc[idx[:n_held_out]])
        train_parts.append(group.loc[idx[n_held_out:]])
    train_df = pd.concat(train_parts, ignore_index=True)
    held_out_df = pd.concat(held_out_parts, ignore_index=True)
    return train_df, held_out_df


def char_trigram_vectorizer(max_features: int) -> CountVectorizer:
    return CountVectorizer(analyzer="char", ngram_range=(3, 3), max_features=max_features)


def nb_accuracy(
    train_texts: pd.Series,
    train_labels: pd.Series,
    held_out_texts: pd.Series,
    held_out_labels: pd.Series,
    max_features: int = 4_000,
    vectorizer_factory: VectorizerFactory = char_trigram_vectorizer,
) -> float:
    vectorizer = vectorizer_factory(max_features)
    train_x = vectorizer.fit_transform(train_texts)
    held_out_x = vectorizer.transform(held_out_texts)

    clf = MultinomialNB()
    clf.fit(train_x, train_labels)
    return float(clf.score(held_out_x, held_out_labels))


def token_language_mutual_information(
    texts: pd.Series,
    labels: pd.Series,
    max_features: int = 4_000,
    vectorizer_factory: VectorizerFactory = char_trigram_vectorizer,
) -> float:
    """I(token; language), computed directly from token/language
    co-occurrence counts -- no classifier involved."""
    vectorizer = vectorizer_factory(max_features)
    counts = vectorizer.fit_transform(texts)

    languages = labels.unique()
    # lang_token_counts[i, j] = occurrences of token j across all of language i's text
    lang_token_counts = np.vstack(
        [np.asarray(counts[labels.to_numpy() == lang].sum(axis=0)).ravel() for lang in languages]
    )

    total = lang_token_counts.sum()
    if total == 0:
        return 0.0

    joint = lang_token_counts / total
    p_lang = joint.sum(axis=1, keepdims=True)
    p_token = joint.sum(axis=0, keepdims=True)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = joint / (p_lang * p_token)
        terms = joint * np.log(ratio)
    terms = np.nan_to_num(terms, nan=0.0, posinf=0.0, neginf=0.0)
    return float(terms.sum())


def run_trial(
    df: pd.DataFrame,
    n_per_language: int,
    languages: list[str],
    trial_seed: int,
    held_out_frac: float = 0.2,
    max_features: int = 4_000,
) -> dict:
    """one independent (n, seed) data point: draw a sample, split, score
    both proxies. module-level and picklable so it can run under
    ProcessPoolExecutor."""
    sample_df = stratified_sample(df, n_per_language, languages, trial_seed)
    train_df, held_out_df = train_held_out_split(sample_df, held_out_frac, trial_seed)

    accuracy = nb_accuracy(
        train_df["text"], train_df["lang"], held_out_df["text"], held_out_df["lang"], max_features
    )
    mi = token_language_mutual_information(train_df["text"], train_df["lang"], max_features)

    return {
        "n_per_language": n_per_language,
        "trial_seed": trial_seed,
        "accuracy": accuracy,
        "mutual_information": mi,
    }


# -- parallel-execution helpers --------------------------------------------
#
# each (n_per_language, trial_seed) trial is independent CPU-bound work, so
# a ProcessPoolExecutor over the grid is a direct speedup. the dataframe is
# ~12MB -- small enough to pass directly, but pickling it into every one of
# the (grid size x replicates) tasks is still wasted work. `init_worker`
# loads it once per worker process instead; `run_trial_cached` reads from
# that per-process cache.

_worker_df: pd.DataFrame | None = None


def init_worker() -> None:
    """ProcessPoolExecutor initializer: load the dataset once per worker
    process, not once per submitted task."""
    global _worker_df
    from language_classifier_modeling.config import load_df

    _worker_df = load_df()


def run_trial_cached(
    n_per_language: int,
    languages: list[str],
    trial_seed: int,
    held_out_frac: float = 0.2,
    max_features: int = 4_000,
) -> dict:
    """same as `run_trial`, but reads the dataframe from the per-worker
    cache set up by `init_worker` instead of taking it as an argument."""
    if _worker_df is None:
        raise RuntimeError("worker not initialized -- pass initializer=init_worker to the executor")
    return run_trial(_worker_df, n_per_language, languages, trial_seed, held_out_frac, max_features)
