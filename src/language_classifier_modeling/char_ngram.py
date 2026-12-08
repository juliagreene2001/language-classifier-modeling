"""Character trigram tokenization, two variants.

Both produce 3-character tokens; the difference is the stride.

- **Overlapping** (stride 1, sklearn's built-in char analyzer): a sliding
  window, one trigram starting at every character position. Standard in
  n-gram language-ID practice (Cavnar & Trenkle, 1994; `langid.py`;
  fastText subword features) and the method locked in for the real
  pipeline (see docs/METHODOLOGY.md) -- creates an exact parallel to the
  NB baseline, since mean-pooling embeddings over overlapping n-grams is,
  up to normalization, a weighted sum over n-gram counts.
- **Non-overlapping** (stride 3): consecutive, non-repeating chunks. No
  segmentation ambiguity (unlike mixing multiple n), but roughly a third
  of the token count/compute of the overlapping variant, and sits on a
  different point of the fertility spectrum.

These are screened against each other empirically in
notebooks/04_ngram_style_screen.ipynb rather than the choice being
asserted from the literature alone.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sklearn.feature_extraction.text import CountVectorizer


def overlapping_ngrams(text: str, n: int) -> list[str]:
    """sliding window, stride 1: one n-gram per character position."""
    return [text[i : i + n] for i in range(len(text) - n + 1)]


def overlapping_trigrams(text: str) -> list[str]:
    """sliding window, stride 1: one trigram per character position."""
    return overlapping_ngrams(text, 3)


def non_overlapping_trigrams(text: str) -> list[str]:
    """consecutive chunks, stride 3. the final partial chunk (0-2 chars) is
    kept, not dropped -- it still carries real signal (e.g. a short
    sentence's final letters)."""
    return [text[i : i + 3] for i in range(0, len(text), 3)]


def overlapping_trigram_vectorizer(max_features: int):
    """equivalent to screening.char_trigram_vectorizer, expressed via the
    explicit tokenizer function above for symmetry with the non-overlapping
    variant."""
    from sklearn.feature_extraction.text import CountVectorizer

    return CountVectorizer(analyzer="char", ngram_range=(3, 3), max_features=max_features)


def non_overlapping_trigram_vectorizer(max_features: int):
    from sklearn.feature_extraction.text import CountVectorizer

    return CountVectorizer(analyzer=non_overlapping_trigrams, max_features=max_features)
