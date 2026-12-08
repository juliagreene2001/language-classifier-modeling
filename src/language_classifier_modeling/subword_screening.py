"""BPE/unigram vocab-size screen (4k vs. 8k): reusable, testable logic.

Four diagnostics, train vs. held-out, per docs/METHODOLOGY.md:

- `fertility`: tokens per character -- a gap between train and held-out
  signals the vocab doesn't generalize (more fragmentation on unseen text).
- `rare_piece_usage_rate`: share of held-out tokens that resolve to a
  training-rare piece -- a sign of memorized, non-generalizing merges
  given the modest (~21k-sentence) tokenizer-fitting corpus.
- `byte_fallback_rate`: share of held-out tokens that fell back to a raw
  byte (`<0xXX>`) rather than a real piece.
- `script_starvation_ratio`: whether the bottom 20% of pieces by training
  frequency are disproportionately used by Latin-script languages,
  relative to Latin's overall share of training occurrences -- a sign the
  shared vocabulary is being captured by the largest script group.

`train_sentencepiece` writes to a real file because sentencepiece's
trainer needs one; callers that only want a throwaway model (as in the
screen) should pass a path inside a `tempfile.TemporaryDirectory()`.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path

import pandas as pd
import sentencepiece as spm

BYTE_FALLBACK_RE = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")


def train_sentencepiece(
    texts: pd.Series,
    vocab_size: int,
    model_type: str,
    model_prefix: Path,
    character_coverage: float = 0.998,
    pad_id: int = -1,
) -> spm.SentencePieceProcessor:
    """train a sentencepiece model (bpe or unigram) with byte fallback, on
    `texts`, writing model files to `model_prefix`.{model,vocab}.

    `character_coverage=1.0` would require a dedicated vocab slot for
    every distinct character -- infeasible here: this multilingual corpus
    (Han script especially) needs 5,562 required characters at 1.0, 4,284
    at 0.999 -- both exceed the 4,000 budget before any merges happen at
    all. 0.998 is the lowest round value that fits at vocab_size=4,000 for
    this corpus, and even then only ~321 BPE merge steps are possible once
    the alphabet is covered -- using the same coverage for both vocab
    sizes keeps the comparison fair (differing coverage would confound
    vocab size with alphabet-slot allocation)."""
    model_prefix.parent.mkdir(parents=True, exist_ok=True)
    corpus_path = model_prefix.with_suffix(".txt")
    with corpus_path.open("w", encoding="utf-8") as f:
        for text in texts:
            f.write(text.replace("\n", " ") + "\n")

    extra_kwargs = {}
    if pad_id >= 0:
        extra_kwargs["pad_id"] = pad_id
        extra_kwargs["pad_piece"] = "<pad>"

    spm.SentencePieceTrainer.train(
        input=str(corpus_path),
        model_prefix=str(model_prefix),
        vocab_size=vocab_size,
        model_type=model_type,
        byte_fallback=True,
        character_coverage=character_coverage,
        input_sentence_size=0,
        **extra_kwargs,
    )
    return spm.SentencePieceProcessor(model_file=str(model_prefix) + ".model")


def fertility(sp: spm.SentencePieceProcessor, texts: pd.Series) -> float:
    """total tokens / total characters, aggregated (not averaged per
    sentence, which is noisier for short sentences)."""
    total_tokens = 0
    total_chars = 0
    for text in texts:
        total_tokens += len(sp.encode(text, out_type=int))
        total_chars += len(text)
    return total_tokens / total_chars if total_chars else 0.0


def _piece_frequencies(sp: spm.SentencePieceProcessor, texts: pd.Series) -> Counter:
    counts: Counter = Counter()
    for text in texts:
        counts.update(sp.encode(text, out_type=int))
    return counts


def rare_piece_usage_rate(
    sp: spm.SentencePieceProcessor,
    train_texts: pd.Series,
    held_out_texts: pd.Series,
    rare_threshold: int = 10,
) -> float:
    """share of held-out tokens whose training frequency is below
    `rare_threshold` (including pieces never seen in training, frequency
    0 -- only byte-fallback pieces can reach held-out text this way)."""
    train_freq = _piece_frequencies(sp, train_texts)

    rare_count = 0
    total_count = 0
    for text in held_out_texts:
        for piece_id in sp.encode(text, out_type=int):
            total_count += 1
            if train_freq.get(piece_id, 0) < rare_threshold:
                rare_count += 1

    return rare_count / total_count if total_count else 0.0


def byte_fallback_rate(sp: spm.SentencePieceProcessor, texts: pd.Series) -> float:
    """share of emitted tokens that are raw byte fallback (`<0xXX>`) rather
    than a real piece (per-token denominator; multi-byte UTF-8 characters
    emit multiple `<0xXX>` tokens)."""
    fallback_count = 0
    total_count = 0
    for text in texts:
        for piece in sp.encode(text, out_type=str):
            total_count += 1
            if BYTE_FALLBACK_RE.match(piece):
                fallback_count += 1
    return fallback_count / total_count if total_count else 0.0


def byte_fallback_per_char(sp: spm.SentencePieceProcessor, texts: pd.Series) -> float:
    """raw byte-fallback tokens per non-whitespace input character, avoiding
    denominator inflation from multi-byte UTF-8 sequences."""
    fallback_count = 0
    total_chars = 0
    for text in texts:
        total_chars += sum(1 for ch in text if not ch.isspace())
        for piece in sp.encode(text, out_type=str):
            if BYTE_FALLBACK_RE.match(piece):
                fallback_count += 1
    return fallback_count / total_chars if total_chars else 0.0


def script_starvation_ratio(
    sp: spm.SentencePieceProcessor,
    train_df: pd.DataFrame,
    latin_languages: list[str],
    bottom_frac: float = 0.2,
) -> dict:
    """whether the least-frequent pieces in the vocab are disproportionately
    used by non-Latin or Latin scripts, relative to Latin's overall share of
    training-set token occurrences.

    Returns a dict with `overall_latin_share`, `bottom_latin_share`, and
    `ratio` (`bottom / overall`: `< 1` means non-Latin scripts are relegated
    to the rare tail and Latin dominates the frequent core, while `> 1` means
    Latin is over-represented in the rare tail)."""
    is_latin = train_df["lang"].astype(str).isin(latin_languages).to_numpy()

    piece_total = Counter()
    piece_latin = Counter()
    for text, latin in zip(train_df["text"], is_latin):
        for piece_id in sp.encode(text, out_type=int):
            piece_total[piece_id] += 1
            if latin:
                piece_latin[piece_id] += 1

    overall_total = sum(piece_total.values())
    overall_latin = sum(piece_latin.values())
    overall_latin_share = overall_latin / overall_total if overall_total else 0.0

    pieces_by_freq = sorted(piece_total.items(), key=lambda kv: kv[1])
    n_bottom = max(1, round(len(pieces_by_freq) * bottom_frac))
    bottom_piece_ids = [piece_id for piece_id, _ in pieces_by_freq[:n_bottom]]

    bottom_total = sum(piece_total[p] for p in bottom_piece_ids)
    bottom_latin = sum(piece_latin.get(p, 0) for p in bottom_piece_ids)
    bottom_latin_share = bottom_latin / bottom_total if bottom_total else 0.0

    ratio = bottom_latin_share / overall_latin_share if overall_latin_share else float("nan")

    return {
        "overall_latin_share": overall_latin_share,
        "bottom_latin_share": bottom_latin_share,
        "ratio": ratio,
    }
