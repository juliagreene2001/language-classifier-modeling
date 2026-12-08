"""Build the real train/val/test split used by every tokenization method.

1. Draw the N=2,000/language sample (locked in by
   notebooks/03_sample_size_screen.ipynb) from the full filtered pool.
2. Split it 70/15/15, stratified per language, fixed seed.
3. Write data/splits/{train,val,test}.csv.

Usage: python scripts/make_split.py
"""

from __future__ import annotations

from language_classifier_modeling import config
from language_classifier_modeling.screening import stratified_sample
from language_classifier_modeling.splitting import stratified_split

n_per_language = 2_000
train_frac, val_frac, test_frac = 0.70, 0.15, 0.15


def main() -> None:
    df = config.load_df()
    if df is None:
        raise FileNotFoundError(
            f"{config.filtered_path} not found -- run scripts/filter_languages.py first."
        )

    sample_df = stratified_sample(df, n_per_language, config.languages, config.seed)
    train_df, val_df, test_df = stratified_split(
        sample_df, train_frac, val_frac, test_frac, config.seed
    )

    splits_dir = config.splits_dir
    splits_dir.mkdir(parents=True, exist_ok=True)

    # plain tab-joined write, not pandas.to_csv -- its default QUOTE_MINIMAL
    # would still wrap/double any literal quote character in the text (we
    # verified there are no embedded tabs/newlines, so no quoting is needed).
    for name, split_df in [("train", train_df), ("val", val_df), ("test", test_df)]:
        path = splits_dir / f"{name}.csv"
        with path.open("w", encoding="utf-8", newline="\n") as f:
            for sent_id, lang, text in zip(split_df["id"], split_df["lang"], split_df["text"]):
                f.write(f"{sent_id}\t{lang}\t{text}\n")
        print(f"wrote {path} ({len(split_df)} rows)")

    print(f"\n{'language':10s} {'train':>8s} {'val':>8s} {'test':>8s}")
    for lang in config.languages:
        n_train = (train_df["lang"] == lang).sum()
        n_val = (val_df["lang"] == lang).sum()
        n_test = (test_df["lang"] == lang).sum()
        print(f"{lang:10s} {n_train:>8d} {n_val:>8d} {n_test:>8d}")


if __name__ == "__main__":
    main()
