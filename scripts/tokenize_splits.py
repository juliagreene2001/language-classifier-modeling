"""Step 6: pre-encode train/val/test with each of the four locked-in
tokenizers and save the raw (variable-length) id sequences. No max length,
no truncation -- the model mean-pools over however many tokens a sentence
has, so sequences are padded dynamically to each batch's own longest
sequence at train time (with a mask), not to a global length fixed here.
See "Tokenization and padding policy" in docs/METHODOLOGY.md.

Usage: python scripts/tokenize_splits.py
"""

from __future__ import annotations

import json

from language_classifier_modeling import config
from language_classifier_modeling.experiment import TOKENIZER_FILES, load_tokenizer


def main() -> None:
    tokenizers = {name: load_tokenizer(name) for name in TOKENIZER_FILES}

    for split_name in ["train", "val", "test"]:
        df = config.load_split(split_name)
        if df is None:
            raise FileNotFoundError(f"{config.splits_dir}/{split_name}.csv not found.")
        langs = df["lang"].astype(str)

        for name, tok in tokenizers.items():
            out_dir = config.tokenized_dir / name
            out_dir.mkdir(parents=True, exist_ok=True)
            out_path = out_dir / f"{split_name}.jsonl"

            with out_path.open("w", encoding="utf-8") as f:
                for row_id, lang, text in zip(df["id"], langs, df["text"]):
                    ids = tok.encode(text)
                    f.write(json.dumps({"id": row_id, "lang": lang, "ids": ids}) + "\n")

            print(f"wrote {out_path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
