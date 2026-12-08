"""Unit tests for the four locked-in tokenizers."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from language_classifier_modeling.subword_screening import train_sentencepiece
from language_classifier_modeling.tokenizers import (
    PAD_ID,
    UNK_ID,
    ByteTokenizer,
    CharNgramTokenizer,
    SentencePieceTokenizer,
)

# -- byte tokenizer -----------------------------------------------------


def test_byte_tokenizer_vocab_size_reserves_a_pad_slot() -> None:
    tok = ByteTokenizer()
    assert tok.vocab_size == 257
    assert tok.pad_id == 256


def test_byte_tokenizer_round_trips() -> None:
    tok = ByteTokenizer()
    text = "Héllo, 世界!"
    assert tok.decode(tok.encode(text)) == text


def test_byte_tokenizer_round_trips_non_bmp_emoji() -> None:
    tok = ByteTokenizer()
    text = "🌍🚀 hello"
    assert tok.decode(tok.encode(text)) == text


def test_byte_tokenizer_ids_never_collide_with_pad() -> None:
    tok = ByteTokenizer()
    for byte_id in tok.encode("Héllo, 世界! 🌍🚀"):
        assert 0 <= byte_id < 256
        assert byte_id != tok.pad_id


def test_byte_tokenizer_decode_ignores_pad_ids() -> None:
    tok = ByteTokenizer()
    ids = tok.encode("hi") + [tok.pad_id, tok.pad_id]
    assert tok.decode(ids) == "hi"


# -- char n-gram tokenizer ------------------------------------------------

SCRIPT_OF_LANG = {"eng": ("LATIN",), "cmn": ("CJK",), "kor": ("HANGUL",)}


def test_char_ngram_fit_caps_vocab_size() -> None:
    texts = pd.Series(["abcdefg", "hijklmno", "pqrstuv"] * 10)
    langs = pd.Series(["eng"] * 30)
    tok = CharNgramTokenizer.fit(texts, langs, SCRIPT_OF_LANG, max_features=3)
    assert tok.vocab_size == 3 + 2  # + <unk> + <pad>


def test_char_ngram_exposes_pad_id() -> None:
    # regression test: __init__ once dropped self.pad_id entirely, which
    # only surfaced downstream in experiment.run_training (make_collate_fn
    # needs tokenizer.pad_id) -- no test caught it at the time.
    texts = pd.Series(["hello world"] * 10)
    langs = pd.Series(["eng"] * 10)
    tok = CharNgramTokenizer.fit(texts, langs, SCRIPT_OF_LANG, max_features=5)
    assert tok.pad_id == PAD_ID


def test_char_ngram_unseen_ngram_maps_to_unk() -> None:
    texts = pd.Series(["aaaa"] * 10)
    langs = pd.Series(["eng"] * 10)
    tok = CharNgramTokenizer.fit(texts, langs, SCRIPT_OF_LANG, max_features=1)
    assert tok.encode("zzzz") == [UNK_ID, UNK_ID]


def test_char_ngram_short_text_never_returns_empty_list() -> None:
    texts = pd.Series(["hello world"] * 10)
    langs = pd.Series(["eng"] * 10)
    tok = CharNgramTokenizer.fit(texts, langs, SCRIPT_OF_LANG, max_features=10)

    assert tok.encode("") == []  # truly empty input stays empty
    assert tok.encode("a") == [UNK_ID]
    assert tok.encode("ab") == [UNK_ID]


def test_char_ngram_per_script_floor_reserves_slots_even_if_globally_rare() -> None:
    # "kor_rare" trigrams are frequent within kor but swamped by eng's
    # volume in a global ranking; a floor should still reserve them.
    eng_texts = pd.Series(["the quick brown fox jumps"] * 50)
    kor_texts = pd.Series(["가나다라"] * 3)
    texts = pd.concat([eng_texts, kor_texts], ignore_index=True)
    langs = pd.Series(["eng"] * 50 + ["kor"] * 3)

    no_floor = CharNgramTokenizer.fit(
        texts, langs, SCRIPT_OF_LANG, max_features=5, min_per_script={}
    )
    with_floor = CharNgramTokenizer.fit(
        texts, langs, SCRIPT_OF_LANG, max_features=5, min_per_script={("HANGUL",): 2}
    )

    kor_ngram = "가나다"
    assert no_floor.vocab.get(kor_ngram) is None
    assert with_floor.vocab.get(kor_ngram) is not None


def test_char_ngram_save_and_load_round_trip(tmp_path: Path) -> None:
    texts = pd.Series(["hello world"] * 10)
    langs = pd.Series(["eng"] * 10)
    tok = CharNgramTokenizer.fit(texts, langs, SCRIPT_OF_LANG, max_features=5)
    path = tmp_path / "vocab.json"
    tok.save(path)

    loaded = CharNgramTokenizer.load(path)
    assert loaded.vocab == tok.vocab
    assert loaded.vocab_size == tok.vocab_size
    assert loaded.lang_to_n == tok.lang_to_n
    assert loaded.encode("hello world", "eng") == tok.encode("hello world", "eng")


def test_char_ngram_uses_n1_for_logographic_scripts_and_n3_for_alphabetic() -> None:
    eng_texts = pd.Series(["the quick brown fox"] * 10)
    cmn_texts = pd.Series(["推廣運動畀啲後生仔"] * 10)
    texts = pd.concat([eng_texts, cmn_texts], ignore_index=True)
    langs = pd.Series(["eng"] * 10 + ["cmn"] * 10)

    tok = CharNgramTokenizer.fit(
        texts, langs, SCRIPT_OF_LANG, max_features=4_000,
        script_ngram_order={("CJK",): 1}, default_n=3,
    )

    assert tok.lang_to_n["eng"] == 3
    assert tok.lang_to_n["cmn"] == 1
    # a single Chinese character should be a real, in-vocabulary token now
    assert len(tok.encode("推廣運動", "cmn")) == 4
    assert tok.encode("推廣運動", "cmn").count(UNK_ID) == 0
    # zero-leakage check: calling encode without lang produces identical output via Unicode detection
    assert tok.encode("推廣運動") == tok.encode("推廣運動", "cmn")
    # eng still gets 3-character windows: "thee" -> 2 trigrams, not 4 letters
    assert len(tok.encode("thee", "eng")) == 2
    assert tok.encode("thee") == tok.encode("thee", "eng")


def test_char_ngram_unknown_lang_falls_back_to_default_n() -> None:
    texts = pd.Series(["hello world"] * 10)
    langs = pd.Series(["eng"] * 10)
    tok = CharNgramTokenizer.fit(
        texts, langs, SCRIPT_OF_LANG, max_features=10,
        script_ngram_order={("CJK",): 1}, default_n=3,
    )
    # no lang given, and an unrecognized lang: both fall back to default_n=3
    assert tok.encode("abcd") == tok.encode("abcd", "xx-unknown")


def test_pad_and_unk_ids_are_reserved_and_distinct() -> None:
    assert UNK_ID != PAD_ID


# -- sentencepiece tokenizer ------------------------------------------------


def test_sentencepiece_tokenizer_exposes_a_reserved_pad_id(tmp_path: Path) -> None:
    # byte_fallback reserves 256 piece slots, so vocab_size must clear that
    # floor regardless of how small the training corpus is.
    texts = pd.Series(["hello world " * 5, "goodbye world " * 5] * 20)
    prefix = tmp_path / "bpe_test"
    train_sentencepiece(texts, vocab_size=300, model_type="bpe", model_prefix=prefix, pad_id=3)

    tok = SentencePieceTokenizer(prefix.with_suffix(".model"))
    assert tok.vocab_size == 300
    assert tok.pad_id == 3
    ids = tok.encode("hello world")
    assert len(ids) > 0
    assert tok.decode(ids) == "hello world"
    assert tok.decode(ids + [tok.pad_id, tok.pad_id]) == "hello world"


def test_sentencepiece_tokenizer_rejects_a_model_without_pad_id(tmp_path: Path) -> None:
    texts = pd.Series(["hello world " * 5, "goodbye world " * 5] * 20)
    prefix = tmp_path / "bpe_nopad"
    train_sentencepiece(texts, vocab_size=300, model_type="bpe", model_prefix=prefix)  # no pad_id

    try:
        SentencePieceTokenizer(prefix.with_suffix(".model"))
        assert False, "expected ValueError for a model with no reserved pad id"
    except ValueError:
        pass
