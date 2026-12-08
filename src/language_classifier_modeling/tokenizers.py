"""The four locked-in tokenizers (see docs/METHODOLOGY.md for why each
config was chosen): byte (no config), BPE and unigram (vocab=4,000,
character_coverage=0.998), and character n-grams -- n=3 for alphabetic
scripts, n=1 for logographic/syllabic ones (CJK, Hangul, Hiragana+Katakana)
-- see "Character n-gram script order and coverage" in docs/METHODOLOGY.md
for why a single fixed n doesn't work across scripts this different.

Each exposes `.vocab_size`, `.pad_id`, and `.encode(text, lang=None) ->
list[int]` (`lang` is only used by `CharNgramTokenizer`; the other three
ignore it, kept for a uniform call signature), so step 6 (tokenizing the
real dataset) and step 7 (the model) can treat all four uniformly despite
their very different internals. `.encode()` never returns an empty list
for non-empty input -- a sentence too short to yield even one n-gram still
needs *something* to pool over.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import sentencepiece as spm

from language_classifier_modeling.char_ngram import overlapping_ngrams

UNK_ID = 0
PAD_ID = 1


def is_logographic_script(text: str) -> bool:
    """Detects CJK ideographs, Hangul, or Kana purely from Unicode codepoints
    with zero ground-truth label leakage."""
    for ch in text:
        cp = ord(ch)
        # CJK Unified Ideographs, Extensions A-B
        if (0x4E00 <= cp <= 0x9FFF) or (0x3400 <= cp <= 0x4DBF) or (0x20000 <= cp <= 0x2A6DF):
            return True
        # Hangul Syllables, Jamo, Compatibility Jamo
        if (0xAC00 <= cp <= 0xD7AF) or (0x1100 <= cp <= 0x11FF) or (0x3130 <= cp <= 0x318F):
            return True
        # Hiragana and Katakana
        if 0x3040 <= cp <= 0x30FF:
            return True
    return False


class ByteTokenizer:
    """UTF-8 byte tokenizer: every byte value 0-255 is its own token id.
    Id 256 is reserved for <pad> (never produced by `.encode()`, since no
    real byte has that value), so vocab_size is 257, not 256 -- otherwise
    a batch collator padding with any real byte value would corrupt it."""

    vocab_size = 257
    pad_id = 256

    def encode(self, text: str, lang: str | None = None) -> list[int]:
        return list(text.encode("utf-8"))

    def decode(self, ids: list[int]) -> str:
        real_bytes = [i for i in ids if i != self.pad_id]
        return bytes(real_bytes).decode("utf-8", errors="replace")


class SentencePieceTokenizer:
    """Thin wrapper around a trained BPE or unigram sentencepiece model.
    The model must have been trained with an explicit `pad_id` (see
    `subword_screening.train_sentencepiece`'s `pad_id` argument) --
    otherwise sentencepiece's default `pad_id=-1` means padding has no
    safe id and would collide with a real piece (id 1 is `<s>` by
    default)."""

    def __init__(self, model_path: Path):
        self.sp = spm.SentencePieceProcessor(model_file=str(model_path))
        self.vocab_size = self.sp.get_piece_size()
        self.pad_id = self.sp.pad_id()
        if self.pad_id < 0:
            raise ValueError(
                f"{model_path} has no reserved pad id -- retrain with "
                "train_sentencepiece(..., pad_id=3)."
            )

    def encode(self, text: str, lang: str | None = None) -> list[int]:
        return self.sp.encode(text, out_type=int)

    def decode(self, ids: list[int]) -> str:
        return self.sp.decode([i for i in ids if i != self.pad_id])


class CharNgramTokenizer:
    """Character n-gram tokenizer with a per-language n and a fixed top-k
    vocabulary fit on training text; anything outside it maps to <unk>.
    Id 0 is reserved for <unk>, id 1 for <pad>, so the fitted vocabulary
    occupies ids [2, vocab_size).

    `n` is not uniform across languages: a fixed 3-character window is a
    sub-word fragment for an alphabetic script (recurs constantly, e.g.
    "ing"), but for a logographic script each *character* already carries
    a word's worth of meaning, so a 3-character window is closer to a
    3-word phrase -- combinatorially so sparse that most held-out windows
    were never seen in training, at any vocabulary size. Using n=1 for
    those scripts (the same move mBERT makes: splitting every CJK
    character into its own token) raises the best-possible held-out
    coverage from ~14-33% to ~96-99% (see docs/METHODOLOGY.md). `encode()`
    therefore needs the text's language to pick the right n -- the other
    three tokenizers ignore the `lang` argument, but this one requires it
    to behave correctly for logographic text.

    `fit()` also guarantees each script group a floor of vocab slots (its
    own top n-grams by frequency within that group) before the remaining
    budget is filled by global frequency, to protect against global
    ranking still starving a script group even after the n fix (screened
    directly -- see docs/METHODOLOGY.md)."""

    def __init__(self, vocab: dict[str, int], lang_to_n: dict[str, int], default_n: int = 3):
        self.vocab = vocab
        self.lang_to_n = lang_to_n
        self.default_n = default_n
        self.vocab_size = len(vocab) + 2
        self.pad_id = PAD_ID

    @classmethod
    def fit(
        cls,
        texts: Iterable[str],
        langs: Iterable[str],
        script_of_lang: dict[str, tuple[str, ...]],
        max_features: int = 4_000,
        min_per_script: dict[tuple[str, ...], int] | None = None,
        script_ngram_order: dict[tuple[str, ...], int] | None = None,
        default_n: int = 3,
    ) -> "CharNgramTokenizer":
        min_per_script = min_per_script or {}
        script_ngram_order = script_ngram_order or {}
        lang_to_n = {
            lang: script_ngram_order.get(script, default_n)
            for lang, script in script_of_lang.items()
        }

        global_counts: Counter[str] = Counter()
        per_script_counts: dict[tuple[str, ...], Counter[str]] = defaultdict(Counter)

        for text, lang in zip(texts, langs):
            n = lang_to_n.get(lang, default_n)
            ngrams = overlapping_ngrams(text, n)
            global_counts.update(ngrams)
            script = script_of_lang.get(lang)
            if script is not None:
                per_script_counts[script].update(ngrams)

        vocab: dict[str, int] = {}
        next_id = 2  # 0=<unk>, 1=<pad>

        for script, floor in min_per_script.items():
            if floor <= 0:
                continue
            for ngram, _ in per_script_counts[script].most_common(floor):
                if ngram not in vocab:
                    vocab[ngram] = next_id
                    next_id += 1

        for ngram, _ in global_counts.most_common():
            if len(vocab) >= max_features:
                break
            if ngram not in vocab:
                vocab[ngram] = next_id
                next_id += 1

        return cls(vocab, lang_to_n, default_n)

    def encode(self, text: str, lang: str | None = None) -> list[int]:
        if lang is not None:
            n = self.lang_to_n.get(lang, self.default_n)
        else:
            n = 1 if is_logographic_script(text) else self.default_n
        ngrams = overlapping_ngrams(text, n)
        if not ngrams and len(text) > 0:
            return [UNK_ID]
        return [self.vocab.get(ngram, UNK_ID) for ngram in ngrams]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"vocab": self.vocab, "lang_to_n": self.lang_to_n, "default_n": self.default_n}
        with path.open("w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False)

    @classmethod
    def load(cls, path: Path) -> "CharNgramTokenizer":
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        return cls(payload["vocab"], payload["lang_to_n"], payload["default_n"])
