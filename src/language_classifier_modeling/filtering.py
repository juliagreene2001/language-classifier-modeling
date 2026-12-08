"""Reservoir sampling of the raw Tatoeba dump down to a per-language cap.

Pure function, no side effects, no file I/O here -- that's what makes it
testable independently of the 727MB raw file. `scripts/filter_languages.py`
is the thing that actually reads/writes files; this module is just the
sampling logic it calls.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

from language_classifier_modeling.script_filter import sentence_matches_script


def reservoir_sample_by_language(
    raw_path: Path,
    languages: list[str],
    cap: int,
    seed: int,
    excluded_ids: frozenset[str] = frozenset(),
    expected_script: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, list[tuple[str, str, str]]]:
    """single pass over raw_path; reservoir-sample up to `cap` rows per
    language, skipping any sentence id in `excluded_ids` (known-bad rows --
    see language_classifier_modeling.config) and, if `expected_script` is
    given, any sentence containing a letter outside that language's
    expected script (see script_filter.py) -- both checked before a row can
    ever enter a reservoir."""
    rng = random.Random(seed)
    wanted = set(languages)
    reservoirs: dict[str, list[tuple[str, str, str]]] = {lang: [] for lang in languages}
    seen_counts: dict[str, int] = {lang: 0 for lang in languages}

    with raw_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        for row in reader:
            if len(row) != 3:
                continue
            sent_id, lang, text = row
            if lang not in wanted or sent_id in excluded_ids:
                continue
            if expected_script is not None and lang in expected_script:
                if not sentence_matches_script(text, expected_script[lang]):
                    continue
            seen_counts[lang] += 1
            reservoir = reservoirs[lang]
            if len(reservoir) < cap:
                reservoir.append((sent_id, lang, text))
            else:
                j = rng.randint(0, seen_counts[lang] - 1)
                if j < cap:
                    reservoir[j] = (sent_id, lang, text)

    return reservoirs
