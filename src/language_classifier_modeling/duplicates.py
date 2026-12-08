"""Exact and near-duplicate detection across/within languages.

Two distinct concerns, kept as separate functions:

- **Cross-language duplicates**: the same text (or near-identical text)
  appears under 2+ different language labels. Relevant because closely
  related languages (or shared-script, unrelated ones) can have identical
  or near-identical strings -- a classifier could trivially "solve" such a
  row by having memorized it under the other label, if the two copies end
  up in different splits.
- **Within-language duplicates**: the same text (or near-identical text)
  appears more than once under the *same* label -- redundant submissions,
  not a cross-language confound, but still worth knowing the scale of.

"Near" duplicate here means identical after normalizing case, punctuation,
and whitespace -- cheap and exact (O(n log n) via grouping), unlike true
fuzzy/edit-distance matching, which is O(n^2) and not something to run as
a fast test across 300k+ rows. This catches the common real pattern (e.g.
a sentence with/without a trailing period, or with/without an optional
diacritic) without needing pairwise comparison.
"""

from __future__ import annotations

import re
import unicodedata

import pandas as pd

_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)
_WHITESPACE_RE = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """lowercase, strip punctuation and combining marks (e.g. optional
    Arabic diacritics), collapse whitespace."""
    text = text.lower()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = _PUNCT_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


def cross_language_duplicates(df: pd.DataFrame, key: str = "text") -> pd.DataFrame:
    """rows whose `key` column value appears under 2+ distinct languages."""
    langs = df["lang"].astype(str)
    groups = langs.groupby(df[key]).agg(lambda s: frozenset(s))
    multi = groups[groups.apply(len) > 1]
    return df[df[key].isin(multi.index)]


def within_language_duplicates(df: pd.DataFrame, key: str = "text") -> pd.DataFrame:
    """rows that duplicate another row's `key` value within the same
    language (excludes cross-language matches)."""
    lang_str = df["lang"].astype(str)
    return df[pd.DataFrame({"lang": lang_str, key: df[key]}).duplicated(keep=False)]
