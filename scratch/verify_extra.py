"""Verify test.csv, benchmark dispatch, and inspect script floor details."""
import json
import time
import unicodedata
from pathlib import Path
import pandas as pd
import numpy as np

repo_root = Path(__file__).resolve().parent.parent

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
    if (0xAC00 <= cp <= 0xD7AF) or (0x1100 <= cp <= 0x11FF) or (0x3130 <= cp <= 0x318F):
        return True
    if (0x3040 <= cp <= 0x309F) or (0x30A0 <= cp <= 0x30FF):
        return True
    return False

def detect_ngram_order_fast(text: str, default_n: int = 3) -> int:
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

def main():
    test_df = pd.read_csv(
        repo_root / "data" / "splits" / "test.csv",
        sep="\t",
        header=None,
        names=["id", "lang", "text"],
        quoting=3,
        keep_default_na=False,
    )
    with open(repo_root / "tokenizers" / "char_ngram_3_4k.json", encoding="utf-8") as f:
        tok_data = json.load(f)
    lang_to_n = tok_data["lang_to_n"]

    print("Checking test.csv (9600 sentences)...")
    mismatches = 0
    for idx, row in test_df.iterrows():
        text = str(row["text"])
        gt_lang = str(row["lang"])
        gt_n = lang_to_n.get(gt_lang, 3)
        pred_n = detect_ngram_order_fast(text, default_n=3)
        if pred_n != gt_n:
            mismatches += 1
    print(f"test.csv script dispatch accuracy: {(len(test_df) - mismatches) / len(test_df) * 100:.2f}% ({mismatches} mismatches)")

    # Benchmark speeds on test_df texts (9,600 sentences)
    texts = test_df["text"].tolist()

    t0 = time.perf_counter()
    for _ in range(10):
        for t in texts:
            detect_ngram_order_fast(t)
    t_fast = (time.perf_counter() - t0) / 10

    t0 = time.perf_counter()
    for _ in range(10):
        for t in texts:
            detect_ngram_order_unicodedata(t)
    t_unicode = (time.perf_counter() - t0) / 10

    print(f"\nBenchmark for 9,600 sentences:")
    print(f"  Fast Unicode range check: {t_fast * 1000:.2f} ms ({t_fast / len(texts) * 1e6:.2f} µs/sentence)")
    print(f"  unicodedata.name check:   {t_unicode * 1000:.2f} ms ({t_unicode / len(texts) * 1e6:.2f} µs/sentence)")
    print(f"  Fast range check is {t_unicode / t_fast:.1f}x faster!")

    # Check the floor ranking details
    print("\nScript floor analysis:")
    # In CharNgramTokenizer.fit:
    # ids 2 to 301 are the first 300 items added. Let's see what scripts they belong to!
    items = sorted(tok_data["vocab"].items(), key=lambda x: x[1])
    # The first min_per_script items:
    # min_per_script: ("CJK",): 300, ("CJK", "HIRAGANA", "KATAKANA"): 300, ("HANGUL",): 300
    print(f"First 10 items in vocab: {items[:10]}")
    # Let's count how many items have id < 302, id between 302 and 602, etc.
    cjk_items_under_302 = sum(1 for k, v in items if v < 302 and any(is_cjk(c) for c in k))
    print(f"CJK items in first 300 slots (id 2..301): {cjk_items_under_302}")

if __name__ == "__main__":
    main()
