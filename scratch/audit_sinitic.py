"""Audit script for Sinitic languages (cmn, yue, wuu) and tokenizers."""
import json
import os
import sys
import types
from pathlib import Path
from collections import Counter
import unicodedata
import pandas as pd
import numpy as np

# Mock sklearn to avoid missing dependency in transformers env
sys.modules['sklearn'] = types.ModuleType('sklearn')
sys.modules['sklearn.feature_extraction'] = types.ModuleType('sklearn.feature_extraction')
sys.modules['sklearn.feature_extraction.text'] = types.ModuleType('sklearn.feature_extraction.text')
sys.modules['sklearn.feature_extraction.text'].CountVectorizer = None

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from language_classifier_modeling.tokenizers import (
    ByteTokenizer,
    SentencePieceTokenizer,
    CharNgramTokenizer,
    UNK_ID,
    PAD_ID,
)
from language_classifier_modeling.char_ngram import overlapping_ngrams

def is_cjk(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x4E00 <= cp <= 0x9FFF or      # CJK Unified Ideographs
        0x3400 <= cp <= 0x4DBF or      # CJK Unified Ideographs Extension A
        0x20000 <= cp <= 0x2A6DF or    # Extension B
        0xF900 <= cp <= 0xFAFF or      # CJK Compatibility Ideographs
        0x2F800 <= cp <= 0x2FA1F       # CJK Compatibility Supplement
    )

def is_logographic_or_cjk_syllabic(ch: str) -> bool:
    cp = ord(ch)
    if is_cjk(ch):
        return True
    # Hangul Syllables and Jamo
    if (0xAC00 <= cp <= 0xD7AF) or (0x1100 <= cp <= 0x11FF) or (0x3130 <= cp <= 0x318F):
        return True
    # Hiragana and Katakana
    if (0x3040 <= cp <= 0x309F) or (0x30A0 <= cp <= 0x30FF):
        return True
    return False

def detect_ngram_order(text: str, default_n: int = 3) -> int:
    """Script-based dispatch: if text contains any CJK, Hangul, or Kana characters, use n=1; else default_n."""
    # Count logographic/syllabic characters
    for ch in text:
        if is_logographic_or_cjk_syllabic(ch):
            return 1
    return default_n

def detect_ngram_order_unicodedata(text: str, default_n: int = 3) -> int:
    for ch in text:
        if ch.isalpha():
            name = unicodedata.name(ch, "")
            if any(k in name for k in ("CJK", "HANGUL", "HIRAGANA", "KATAKANA")):
                return 1
    return default_n

def run_audit():
    repo_root = Path(__file__).resolve().parent.parent
    train_df = pd.read_csv(
        repo_root / "data" / "splits" / "train.csv",
        sep="\t",
        header=None,
        names=["id", "lang", "text"],
        quoting=3,
        keep_default_na=False,
    )
    val_df = pd.read_csv(
        repo_root / "data" / "splits" / "val.csv",
        sep="\t",
        header=None,
        names=["id", "lang", "text"],
        quoting=3,
        keep_default_na=False,
    )

    sinitic_langs = ["cmn", "yue", "wuu"]

    print("=" * 70)
    print("1. DATASET STATISTICS FOR SINITIC LANGUAGES")
    print("=" * 70)
    for split_name, df in [("train", train_df), ("val", val_df)]:
        print(f"\n--- Split: {split_name} (Total rows: {len(df)}) ---")
        for lang in sinitic_langs:
            sub = df[df["lang"] == lang]
            char_lens = sub["text"].str.len()
            print(f"  {lang}: {len(sub)} rows | Char length: mean={char_lens.mean():.2f}, median={char_lens.median():.0f}, min={char_lens.min()}, max={char_lens.max()}")
            # Sample sentences
            print(f"    Sample: {sub['text'].iloc[0]}")
            if len(sub) > 1:
                print(f"    Sample: {sub['text'].iloc[1]}")

    print("\n" + "=" * 70)
    print("2. BYTE TOKENIZER AUDIT")
    print("=" * 70)
    byte_tok = ByteTokenizer()
    print(f"ByteTokenizer vocab_size={byte_tok.vocab_size}, pad_id={byte_tok.pad_id}")

    for split_name, df in [("val", val_df), ("train", train_df)]:
        print(f"\n--- Split: {split_name} ---")
        for lang in sinitic_langs:
            sub = df[df["lang"] == lang]
            roundtrip_ok = True
            token_lens = []
            char_lens = []
            bytes_per_char = []
            for text in sub["text"]:
                enc = byte_tok.encode(text)
                dec = byte_tok.decode(enc)
                if dec != text:
                    roundtrip_ok = False
                token_lens.append(len(enc))
                char_lens.append(len(text))
                bytes_per_char.append(len(enc) / len(text) if len(text) > 0 else 0)

            t_arr = np.array(token_lens)
            b_arr = np.array(bytes_per_char)
            print(f"  {lang}: Round-trip fidelity: {'100% PERFECT' if roundtrip_ok else 'FAILED'}")
            print(f"        Token length: mean={t_arr.mean():.2f}, median={np.median(t_arr):.0f}, min={t_arr.min()}, max={t_arr.max()}, p95={np.percentile(t_arr, 95):.1f}")
            print(f"        Bytes/char ratio: mean={b_arr.mean():.2f}, min={b_arr.min():.2f}, max={b_arr.max():.2f}")

    print("\n" + "=" * 70)
    print("3. SENTENCEPIECE (BPE & UNIGRAM) AUDIT")
    print("=" * 70)
    bpe_path = repo_root / "tokenizers" / "bpe_4k.model"
    unigram_path = repo_root / "tokenizers" / "unigram_4k.model"

    bpe_tok = SentencePieceTokenizer(bpe_path)
    unigram_tok = SentencePieceTokenizer(unigram_path)

    # Inspect SentencePiece vocabs
    for name, sp_tok in [("BPE_4k", bpe_tok), ("Unigram_4k", unigram_tok)]:
        sp = sp_tok.sp
        vocab_size = sp.get_piece_size()
        cjk_single = 0
        cjk_multi = 0
        byte_pieces = 0
        other_pieces = 0
        cjk_pieces_list = []

        for i in range(vocab_size):
            piece = sp.id_to_piece(i)
            # check byte fallback piece <0x..>
            if piece.startswith("<0x") and piece.endswith(">"):
                byte_pieces += 1
            else:
                clean_p = piece.replace(" ", "")
                cjk_chars = [c for c in clean_p if is_cjk(c)]
                if len(cjk_chars) > 0:
                    if len(clean_p) == 1:
                        cjk_single += 1
                    else:
                        cjk_multi += 1
                    cjk_pieces_list.append(piece)
                else:
                    other_pieces += 1

        print(f"\n{name} Vocab Analysis (Total vocab={vocab_size}, pad_id={sp_tok.pad_id}, unk_id={sp.unk_id()}):")
        print(f"  Byte fallback pieces (<0xXX>): {byte_pieces}")
        print(f"  Single CJK character pieces: {cjk_single}")
        print(f"  Multi-character CJK subword pieces: {cjk_multi}")
        print(f"  Total CJK pieces: {cjk_single + cjk_multi} ({(cjk_single + cjk_multi) / vocab_size * 100:.1f}% of vocab)")
        print(f"  Sample CJK pieces: {cjk_pieces_list[:15]}")
        if cjk_multi > 0:
            multi_samples = [p for p in cjk_pieces_list if len(p.replace(' ', '')) > 1][:10]
            print(f"  Sample multi-char CJK subwords: {multi_samples}")

    # Now evaluate tokenization behavior on val and train
    for name, sp_tok in [("BPE_4k", bpe_tok), ("Unigram_4k", unigram_tok)]:
        print(f"\n--- Evaluation: {name} ---")
        sp = sp_tok.sp
        for split_name, df in [("val", val_df), ("train", train_df)]:
            print(f"  Split: {split_name}")
            for lang in sinitic_langs:
                sub = df[df["lang"] == lang]
                total_tokens = 0
                total_chars = 0
                total_unk = 0
                total_byte_fallback = 0
                sentences_with_unk = 0
                lengths = []

                for text in sub["text"]:
                    ids = sp_tok.encode(text)
                    lengths.append(len(ids))
                    total_tokens += len(ids)
                    total_chars += len(text)
                    
                    has_unk = False
                    for tid in ids:
                        piece = sp.id_to_piece(tid)
                        if tid == sp.unk_id():
                            total_unk += 1
                            has_unk = True
                        elif piece.startswith("<0x") and piece.endswith(">"):
                            total_byte_fallback += 1
                    if has_unk:
                        sentences_with_unk += 1

                n_s = len(sub)
                tok_arr = np.array(lengths)
                unk_token_rate = (total_unk / total_tokens * 100) if total_tokens else 0
                unk_sent_rate = (sentences_with_unk / n_s * 100) if n_s else 0
                byte_rate = (total_byte_fallback / total_tokens * 100) if total_tokens else 0
                fertility = (total_tokens / total_chars) if total_chars else 0

                print(f"    {lang}: fertility={fertility:.3f} tok/char | mean_len={tok_arr.mean():.2f} (char_len={sub['text'].str.len().mean():.2f})")
                print(f"          UNK token rate: {unk_token_rate:.2f}% ({total_unk}/{total_tokens}) | Sentences w/ UNK: {unk_sent_rate:.2f}% ({sentences_with_unk}/{n_s})")
                print(f"          Byte fallback rate: {byte_rate:.2f}% ({total_byte_fallback}/{total_tokens})")

    print("\n" + "=" * 70)
    print("4. CHAR N-GRAM TOKENIZER AUDIT")
    print("=" * 70)
    char_ngram_path = repo_root / "tokenizers" / "char_ngram_3_4k.json"
    char_tok = CharNgramTokenizer.load(char_ngram_path)
    print(f"CharNgramTokenizer vocab_size={char_tok.vocab_size}, default_n={char_tok.default_n}")
    print(f"lang_to_n for sinitic: { {k: char_tok.lang_to_n.get(k) for k in sinitic_langs} }")

    # Vocab composition
    cjk_vocab = {k: v for k, v in char_tok.vocab.items() if any(is_cjk(c) for c in k)}
    cjk_1grams = {k: v for k, v in cjk_vocab.items() if len(k) == 1}
    cjk_3grams = {k: v for k, v in cjk_vocab.items() if len(k) == 3}
    print(f"Vocab composition:")
    print(f"  Total n-grams in vocab: {len(char_tok.vocab)}")
    print(f"  Total 1-grams: {sum(1 for k in char_tok.vocab if len(k) == 1)}")
    print(f"  Total 3-grams: {sum(1 for k in char_tok.vocab if len(k) == 3)}")
    print(f"  CJK n-grams: {len(cjk_vocab)} (1-grams: {len(cjk_1grams)}, 3-grams: {len(cjk_3grams)})")
    print(f"  Top CJK 1-grams: {list(cjk_1grams.keys())[:20]}")

    # Evaluate on val and train with n=1 (lang passed)
    for split_name, df in [("val", val_df), ("train", train_df)]:
        print(f"\n--- Split: {split_name} (with ground-truth lang, n=1) ---")
        for lang in sinitic_langs:
            sub = df[df["lang"] == lang]
            total_tokens = 0
            total_chars = 0
            total_unk = 0
            sentences_with_unk = 0
            lengths = []

            for text in sub["text"]:
                ids = char_tok.encode(text, lang=lang)
                lengths.append(len(ids))
                total_tokens += len(ids)
                total_chars += len(text)
                unk_count = sum(1 for tid in ids if tid == UNK_ID)
                total_unk += unk_count
                if unk_count > 0:
                    sentences_with_unk += 1

            n_s = len(sub)
            t_arr = np.array(lengths)
            print(f"  {lang}: mean_tokens={t_arr.mean():.2f} (mean_chars={sub['text'].str.len().mean():.2f})")
            print(f"        UNK token rate: {total_unk / total_tokens * 100:.2f}% ({total_unk}/{total_tokens}) | Sentences w/ UNK: {sentences_with_unk / n_s * 100:.2f}% ({sentences_with_unk}/{n_s})")

    # Counterfactual: What if n=3 (the earlier disaster) was used?
    print("\n--- Counterfactual Comparison on val.csv: n=1 vs n=3 ---")
    for lang in sinitic_langs:
        sub = val_df[val_df["lang"] == lang]
        # n=3
        n3_tokens = 0
        n3_unk = 0
        n3_sent_unk = 0
        # n=1
        n1_tokens = 0
        n1_unk = 0
        n1_sent_unk = 0
        for text in sub["text"]:
            # n=3
            ng3 = overlapping_ngrams(text, 3)
            if not ng3 and len(text) > 0:
                ids3 = [UNK_ID]
            else:
                ids3 = [char_tok.vocab.get(ng, UNK_ID) for ng in ng3]
            n3_tokens += len(ids3)
            n3_unk += sum(1 for tid in ids3 if tid == UNK_ID)
            if any(tid == UNK_ID for tid in ids3):
                n3_sent_unk += 1

            # n=1
            ids1 = char_tok.encode(text, lang=lang)
            n1_tokens += len(ids1)
            n1_unk += sum(1 for tid in ids1 if tid == UNK_ID)
            if any(tid == UNK_ID for tid in ids1):
                n1_sent_unk += 1

        n_s = len(sub)
        print(f"  {lang}:")
        print(f"    Under n=1 (current): UNK token rate = {n1_unk / n1_tokens * 100:.2f}% | Sentences w/ UNK = {n1_sent_unk / n_s * 100:.2f}%")
        print(f"    Under n=3 (disaster): UNK token rate = {n3_unk / n3_tokens * 100:.2f}% | Sentences w/ UNK = {n3_sent_unk / n_s * 100:.2f}%")

    print("\n" + "=" * 70)
    print("5. CRITICAL LABEL-LEAKAGE CHECK & SCRIPT-BASED DISPATCH")
    print("=" * 70)
    print("Testing what happens when encode() is called without lang:")
    for lang in sinitic_langs:
        sub = val_df[val_df["lang"] == lang]
        no_lang_tokens = 0
        no_lang_unk = 0
        no_lang_sent_unk = 0
        for text in sub["text"]:
            ids = char_tok.encode(text) # lang=None -> defaults to 3
            no_lang_tokens += len(ids)
            no_lang_unk += sum(1 for tid in ids if tid == UNK_ID)
            if any(tid == UNK_ID for tid in ids):
                no_lang_sent_unk += 1
        print(f"  {lang} without lang (default n=3): UNK token rate = {no_lang_unk / no_lang_tokens * 100:.2f}% | Sentences w/ UNK = {no_lang_sent_unk / len(sub) * 100:.2f}%")

    print("\nTesting Script-Based Dispatch across the ENTIRE validation split (all 32 languages):")
    total_val_sentences = len(val_df)
    matches_gt = 0
    mismatches = []
    
    # Check for every sentence in val_df
    for idx, row in val_df.iterrows():
        text = str(row["text"])
        gt_lang = str(row["lang"])
        gt_n = char_tok.lang_to_n.get(gt_lang, char_tok.default_n)
        
        predicted_n = detect_ngram_order(text, default_n=3)
        if predicted_n == gt_n:
            matches_gt += 1
        else:
            mismatches.append((gt_lang, predicted_n, gt_n, text))

    print(f"  Script dispatch agreement with ground-truth language: {matches_gt}/{total_val_sentences} ({matches_gt / total_val_sentences * 100:.2f}%)")
    if mismatches:
        print(f"  Mismatches count: {len(mismatches)}")
        for m in mismatches[:10]:
            print(f"    Lang={m[0]}, Predicted n={m[1]}, Expected n={m[2]}: {m[3]}")
    else:
        print("  PERFECT: 0 mismatches across the entire dataset!")

    # Check encode equivalence
    encode_identical = 0
    for idx, row in val_df.iterrows():
        text = str(row["text"])
        gt_lang = str(row["lang"])
        ids_gt = char_tok.encode(text, lang=gt_lang)
        
        # Script-based encode:
        pred_n = detect_ngram_order(text, default_n=3)
        ngrams = overlapping_ngrams(text, pred_n)
        if not ngrams and len(text) > 0:
            ids_pred = [UNK_ID]
        else:
            ids_pred = [char_tok.vocab.get(ng, UNK_ID) for ng in ngrams]
            
        if ids_gt == ids_pred:
            encode_identical += 1

    print(f"  Encode identical token sequences: {encode_identical}/{total_val_sentences} ({encode_identical / total_val_sentences * 100:.2f}%)")

if __name__ == "__main__":
    run_audit()
