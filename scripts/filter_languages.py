"""Build data/filtered/sentences_filtered.csv from the raw Tatoeba dump.

Thin runner: all the actual sampling logic lives in
language_classifier_modeling.filtering, so it can be unit-tested without
needing the 727MB raw file. This script just wires that logic to the real
paths/parameters in language_classifier_modeling.config and writes the
result.

Usage: python scripts/filter_languages.py
"""

from __future__ import annotations

from language_classifier_modeling import config
from language_classifier_modeling.filtering import reservoir_sample_by_language


def main() -> None:
    if not config.raw_path.exists():
        raise FileNotFoundError(
            f"Raw data not found at {config.raw_path}. Download the Tatoeba "
            "sentences dump first (see README.md)."
        )

    reservoirs = reservoir_sample_by_language(
        config.raw_path,
        config.languages,
        config.max_per_language,
        config.seed,
        config.excluded_sentence_ids,
        config.expected_script_keywords,
    )

    # plain tab-joined write, matching the raw source's own format exactly
    # (verified: no embedded tabs/newlines in any sentence, so no quoting or
    # escaping is needed -- csv.writer's QUOTE_NONE+escapechar combination
    # was corrupting literal quote characters in the text, e.g. turning
    # `"palabra"` into `\""palabra\""`).
    config.filtered_path.parent.mkdir(parents=True, exist_ok=True)
    with config.filtered_path.open("w", encoding="utf-8", newline="\n") as f:
        for lang in config.languages:
            for sent_id, row_lang, text in reservoirs[lang]:
                f.write(f"{sent_id}\t{row_lang}\t{text}\n")

    print(f"wrote {config.filtered_path}")
    print(f"{'language':10s} {'kept':>8s} {'hit cap':>8s}")
    for lang in config.languages:
        kept = len(reservoirs[lang])
        hit_cap = kept == config.max_per_language
        print(f"{lang:10s} {kept:>8d} {str(hit_cap):>8s}")


if __name__ == "__main__":
    main()
