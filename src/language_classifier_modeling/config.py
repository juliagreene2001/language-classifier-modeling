"""Shared config: source of truth for language groups, repo paths, and
sampling parameters. Import from here instead of redefining these lists —
one place to change them, not N.

`load_df()` loads the filtered dataset on demand rather than on import, so
importing this module never has side effects and never fails just because
`filtered_path` doesn't exist yet (e.g. before `scripts/filter_languages.py`
has been run).
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def find_repo_root(start: Path) -> Path:
    """walk up from `start` until a directory containing pyproject.toml is found."""
    for path in [start, *start.parents]:
        if (path / "pyproject.toml").exists():
            return path
    raise FileNotFoundError("could not locate repo root (no pyproject.toml found above cwd).")


repo_root = find_repo_root(Path(__file__).resolve())

# romance cluster
romance = ["spa", "por", "ita", "fra", "cat", "glg"]
# east slavic cluster
east_slavic = ["rus", "ukr", "bel"]
# indo-aryan cluster
indo_aryan = ["hin", "mar"]
# turkic cluster (oghuz: tur, aze; kipchak: tat, kaz)
turkic = ["tur", "aze", "tat", "kaz"]
# sinitic cluster (han script, not mutually intelligible)
sinitic = ["cmn", "yue", "wuu"]
# scandinavian cluster
scandinavian = ["swe", "nob"]
# uralic cluster
uralic = ["fin", "est"]
# distinct: everything else, each sharing a script with a group above
distinct = ["eng", "deu", "ara", "srp", "kab", "pes", "jpn", "ell", "kor", "ind"]

languages = (
    romance + east_slavic + indo_aryan + turkic + sinitic + scandinavian + uralic + distinct
)

# script groupings, for checks like the vocab-size screen's script-starvation
# diagnostic. `srp` and `tat` are digraphic (both Cyrillic and Latin appear
# under the same label, see docs/METHODOLOGY.md) and deliberately left out
# of both buckets below rather than guessed into one.
latin_script = romance + scandinavian + uralic + ["tur", "aze", "eng", "deu", "kab", "ind"]
cyrillic_script = east_slavic + ["kaz"]
devanagari_script = list(indo_aryan)
perso_arabic_script = ["ara", "pes"]
han_script = list(sinitic)

raw_path = repo_root / "data" / "raw_data" / "sentences.csv"
filtered_path = repo_root / "data" / "filtered" / "sentences_filtered.csv"
splits_dir = repo_root / "data" / "splits"
tokenizers_dir = repo_root / "tokenizers"
results_dir = repo_root / "results"
tokenized_dir = repo_root / "data" / "tokenized"

# locked in by notebooks/05_vocab_size_screen.ipynb and
# notebooks/04_ngram_style_screen.ipynb -- see docs/METHODOLOGY.md
subword_vocab_size = 4_000
subword_character_coverage = 0.998
subword_pad_id = 3  # 0=<unk>, 1=<s>, 2=</s>, 3=<pad> -- see tokenizers.py
char_ngram_max_features = 4_000
char_ngram_default_n = 3

# logographic/syllabic scripts use n=1 (one character = one token), not the
# n=3 used for alphabetic scripts -- a 3-character window of Han/Hangul
# text is combinatorially far sparser than a 3-letter window of Latin text
# (each character already carries a word's worth of meaning), so n=3
# coverage is structurally poor there (~14-33% ceiling) while n=1 coverage
# is ~96-99%. Same move mBERT makes (splitting every CJK character into
# its own token before subword tokenization). See docs/METHODOLOGY.md.
char_ngram_script_order: dict[tuple[str, ...], int] = {
    ("HANGUL",): 1,
    ("CJK",): 1,
    ("CJK", "HIRAGANA", "KATAKANA"): 1,
}

# per-script-group floor for the char n-gram vocabulary, applied on top of
# the per-script n above -- screened directly (0/100/300/500) to guard
# against global ranking still starving a script group even after the n
# fix: 300 gets jpn/kor to ~90%/93% coverage (near their ceiling) without
# costing other scripts much more than floor=0 already did. See
# docs/METHODOLOGY.md.
char_ngram_min_per_script: dict[tuple[str, ...], int] = {
    ("CJK",): 300,
    ("CJK", "HIRAGANA", "KATAKANA"): 300,
    ("HANGUL",): 300,
}

# cap: generous headroom above the sample-size screen's grid (1k/2k/4k --
# kaz, the smallest language at 4,191 total after the script/exclusion
# filters below, is the binding ceiling, so 6k is not used). seed: fixed,
# so the filtered sample is identical on every rerun.
max_per_language = 10_000
seed = 0

# sentence ids excluded before reservoir sampling even sees them -- a
# known-bad pair identified during EDA/audit that the script filter below
# can't catch (both copies are in-script for their label):
# "2834903" / "13205084": the same text ("Я не жартую.") under two
# different labels (ukr / bel) -- genuinely ambiguous between the two, and
# excluded entirely rather than arbitrarily assigned to one, since keeping
# either copy while dropping the other has no principled basis.
excluded_sentence_ids = frozenset({"2834903", "13205084"})

# expected script keywords per language, checked against unicodedata.name()
# for every letter in a sentence (see script_filter.py) -- a sentence with
# even one letter outside these is dropped before it can enter a reservoir.
# `srp` and `tat` are digraphic (see docs/METHODOLOGY.md) and deliberately
# get the union of both scripts, not a single one.
expected_script_keywords: dict[str, tuple[str, ...]] = {
    # romance
    "spa": ("LATIN",), "por": ("LATIN",), "ita": ("LATIN",),
    "fra": ("LATIN",), "cat": ("LATIN",), "glg": ("LATIN",),
    # east slavic
    "rus": ("CYRILLIC",), "ukr": ("CYRILLIC",), "bel": ("CYRILLIC",),
    # indo-aryan
    "hin": ("DEVANAGARI",), "mar": ("DEVANAGARI",),
    # turkic
    "tur": ("LATIN",), "aze": ("LATIN",),
    "tat": ("LATIN", "CYRILLIC"), "kaz": ("CYRILLIC",),
    # sinitic (han script via CJK-named codepoints)
    "cmn": ("CJK",), "yue": ("CJK",), "wuu": ("CJK",),
    # scandinavian
    "swe": ("LATIN",), "nob": ("LATIN",),
    # uralic
    "fin": ("LATIN",), "est": ("LATIN",),
    # distinct
    "eng": ("LATIN",), "deu": ("LATIN",), "ara": ("ARABIC",),
    "srp": ("LATIN", "CYRILLIC"), "kab": ("LATIN",), "pes": ("ARABIC",),
    "jpn": ("CJK", "HIRAGANA", "KATAKANA"), "ell": ("GREEK",),
    "kor": ("HANGUL",), "ind": ("LATIN",),
}


# step 8: hyperparameter arms. `training_seeds` is distinct from the data
# `seed` above (that one controls reservoir sampling, this one controls
# model init/shuffling) -- 3 seeds per method/arm, per docs/METHODOLOGY.md.
training_seeds = [0, 1, 2]
max_epochs = 60
patience = 5

# shared arm: one pre-declared config, unmodified for every method. `dim`
# is fixed across both arms (a capacity knob, not something tuned per
# method -- see "Hyperparameters" in docs/METHODOLOGY.md).
shared_arm = {"dim": 128, "lr": 1e-3, "weight_decay": 0.0}

# tuned arm: small grid, same size for every method, screened on
# validation reconstruction loss at training_seeds[0] only, then the
# winning config is retrained at all of training_seeds.
tuned_grid = {"lr": [1e-3, 3e-3, 1e-2], "weight_decay": [0.0, 1e-4]}

# SparseLanguageAutoencoder's own shared/tuned arms -- always uses a
# nonzero L1 sparsity penalty so the shared and tuned sparse arms remain
# genuinely sparse rather than collapsing to an unregularized ReLU MLP.
sparse_shared_arm = {"dim": 128, "lr": 1e-3, "weight_decay": 0.0, "sparsity_weight": 1e-3}
sparse_tuned_grid = {
    "lr": [1e-3, 3e-3, 1e-2],
    "weight_decay": [0.0, 1e-4],
    "sparsity_weight": [3e-4, 1e-3, 3e-3],
}

# step 10: clusters for within-cluster macro-F1, the primary evaluation
# metric (see "Evaluation protocol" in docs/METHODOLOGY.md) -- overall
# macro-F1 is dominated by trivial cross-script discrimination (Cyrillic
# vs. Han vs. Arabic), so within-cluster is where tokenization differences
# actually show up. Turkic is split Oghuz/Kipchak (closer to each other
# within each branch than across); Scandinavian and Uralic are grouped
# together, as the methodology doc's own text names them jointly.
# Languages in `distinct` have no cluster-mate and contribute only to the
# overall (not within-cluster) score.
evaluation_clusters: dict[str, list[str]] = {
    "romance": romance,
    "east_slavic": east_slavic,
    "indo_aryan": indo_aryan,
    "turkic_oghuz": ["tur", "aze"],
    "turkic_kipchak": ["tat", "kaz"],
    "sinitic": sinitic,
    "scandinavian_uralic": scandinavian + uralic,
}


def _read_sentences_tsv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path,
        sep="\t",
        header=None,
        names=["id", "lang", "text"],
        quoting=3,  # QUOTE_NONE
        keep_default_na=False,
    )
    df["lang"] = pd.Categorical(df["lang"], categories=languages, ordered=True)
    return df


def load_df() -> pd.DataFrame | None:
    """load the filtered dataset, with `length` computed and `lang` ordered
    by group. returns None if `filtered_path` doesn't exist yet (run
    scripts/filter_languages.py first)."""
    if not filtered_path.exists():
        return None
    df = _read_sentences_tsv(filtered_path)
    df["length"] = df["text"].str.len()
    return df.sort_values("lang")


def load_split(name: str) -> pd.DataFrame | None:
    """load one of the real train/val/test splits built by
    scripts/make_split.py. `name` is "train", "val", or "test". returns
    None if the split hasn't been built yet."""
    path = splits_dir / f"{name}.csv"
    if not path.exists():
        return None
    return _read_sentences_tsv(path)
