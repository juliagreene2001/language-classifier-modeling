"""Step 10d-f: operational cost vs. performance (tokenizer descriptor
table), the shared-vs-tuned hyperparameter gap, and the srp/tat digraphia
error breakdown.

Built against the schema of `results/evaluation_performance.csv` --
columns `tokenizer, arm, architecture, seed, macro_f1` at minimum --
produced by a separate piece of work (step 10a-c, the frozen-probe
evaluation suite, `scripts/evaluate_probes.py`). That file, and the real
training/checkpoint artifacts this module reads
(`results/train_<tokenizer>_<arm>[_sparse]_seed<n>.json`,
`results/checkpoints/<tokenizer>_<arm>[_sparse]_seed<n>.pt`), are produced
by steps 7-10; this module degrades gracefully (missing `architecture`
defaults to `"dense"`) if any are stale or absent.
"""

from __future__ import annotations

import json
import math
import time

import pandas as pd
import torch

from language_classifier_modeling import config
from language_classifier_modeling.script_filter import sentence_matches_script

SCRIPT_TAGS = {"latin": ("LATIN",), "cyrillic": ("CYRILLIC",)}


def load_training_metrics() -> pd.DataFrame:
    """Reads every `results/train_<tokenizer>_<arm>[_sparse]_seed<n>.json`
    present on disk into one DataFrame (one row per run; `history` is
    dropped, missing `architecture` defaults to `"dense"`)."""
    rows = []
    for path in sorted(config.results_dir.glob("train_*.json")):
        with path.open("r", encoding="utf-8") as f:
            payload = json.load(f)
        row = {k: v for k, v in payload.items() if k != "history"}
        row.setdefault("architecture", "dense")
        rows.append(row)
    if not rows:
        return pd.DataFrame(columns=["tokenizer", "arm", "architecture", "seed", "seconds_per_epoch"])
    return pd.DataFrame(rows)


def merge_descriptor_table(
    latencies: dict[str, float] | dict[tuple[str, str], float] | None = None,
    performance_per_parameter: str = "macro_f1_per_log_param",
) -> pd.DataFrame:
    """One row per `(tokenizer, arm, architecture)`: joins static tokenizer
    descriptors with mean training cost (`seconds_per_epoch`) and mean
    `macro_f1`. Groups by `architecture` too so dense and sparse `shared`
    runs never collide."""
    descriptors = pd.read_csv(config.results_dir / "tokenizer_descriptors.csv")
    training = load_training_metrics()
    performance = pd.read_csv(config.results_dir / "evaluation_performance.csv")

    if "architecture" not in training.columns:
        training["architecture"] = "dense"
    else:
        training["architecture"] = training["architecture"].fillna("dense")

    if "architecture" not in performance.columns:
        performance["architecture"] = "dense"
    else:
        performance["architecture"] = performance["architecture"].fillna("dense")

    training_by_arm = training.groupby(["tokenizer", "arm", "architecture"], as_index=False)["seconds_per_epoch"].mean()
    performance_by_arm = performance.groupby(["tokenizer", "arm", "architecture"], as_index=False)["macro_f1"].mean()

    merged = training_by_arm.merge(performance_by_arm, on=["tokenizer", "arm", "architecture"], how="outer")
    merged = merged.merge(descriptors, on="tokenizer", how="left")

    # Explicit encoder (inference) and total (training) parameter counts per
    # (tokenizer, architecture): dense has emb (V*d) + decoder (V*d + V);
    # sparse adds sparse_encoder Linear(d, d) = d*d + d parameters.
    dim_series = (merged["embedding_params"] // merged["vocab_size"]).fillna(0).astype(int)
    sparse_extra = (dim_series * dim_series + dim_series).where(merged["architecture"] == "sparse", 0)
    decoder_params = merged["embedding_params"] + merged["vocab_size"]
    merged["encoder_params"] = merged["embedding_params"] + sparse_extra
    merged["total_params"] = merged["encoder_params"] + decoder_params

    if performance_per_parameter == "raw":
        merged["performance_per_parameter"] = merged["macro_f1"] / merged["embedding_params"]
    else:
        merged["performance_per_parameter"] = merged["macro_f1"] / merged["embedding_params"].apply(math.log10)

    if latencies:
        def _lookup_latency(row) -> float:
            key = (row["tokenizer"], row["architecture"])
            if key in latencies:
                return latencies[key]
            return latencies.get(row["tokenizer"], float("nan"))
        merged["inference_ms_per_sentence"] = merged.apply(_lookup_latency, axis=1)
    else:
        merged["inference_ms_per_sentence"] = float("nan")

    return merged


def measure_inference_latency(
    tokenizer,
    model,
    sentences: list[str],
    langs: list[str | None] | None = None,
    repeats: int = 5,
    warmup: int = 1,
) -> float:
    """CPU latency of `tokenizer.encode()` + embedding lookup + mean-pool
    (the encoder path only -- inference never needs the reconstruction
    decoder), in milliseconds per sentence. Each timed pass re-tokenizes
    and re-pads `sentences` from scratch (mirrors real single-batch
    inference, not a pre-tokenized benchmark). `warmup` passes are timed
    but discarded (first-call Python/torch overhead), then the mean of
    the remaining `repeats` passes is returned."""
    model.eval()
    langs = langs or [None] * len(sentences)

    def one_pass() -> float:
        start = time.perf_counter()
        ids_batch = [tokenizer.encode(text, lang) for text, lang in zip(sentences, langs)]
        max_len = max(len(ids) for ids in ids_batch)
        padded = torch.full((len(ids_batch), max_len), tokenizer.pad_id, dtype=torch.long)
        mask = torch.zeros((len(ids_batch), max_len), dtype=torch.long)
        for row, ids in enumerate(ids_batch):
            padded[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            mask[row, : len(ids)] = 1
        with torch.no_grad():
            model.encode(padded, mask)
        return (time.perf_counter() - start) * 1000 / len(sentences)

    for _ in range(warmup):
        one_pass()
    timings = [one_pass() for _ in range(repeats)]
    return sum(timings) / len(timings)


def shared_vs_tuned_gap(performance: pd.DataFrame) -> pd.DataFrame:
    """Averages `macro_f1` across seeds within each `(tokenizer, architecture,
    arm)` (or `(tokenizer, arm)` when only one architecture is present), then
    returns `delta_f1 = macro_f1_tuned - macro_f1_shared` alongside across-seed
    standard deviations."""
    has_arch = "architecture" in performance.columns and performance["architecture"].nunique(dropna=True) > 1
    group_keys = ["tokenizer", "architecture"] if has_arch else ["tokenizer"]

    stats = (
        performance.groupby([*group_keys, "arm"], as_index=False)["macro_f1"]
        .agg(mean="mean", std="std")
    )
    mean_piv = stats.pivot(index=group_keys, columns="arm", values="mean")
    std_piv = stats.pivot(index=group_keys, columns="arm", values="std")

    missing = {"shared", "tuned"} - set(mean_piv.columns)
    if missing:
        raise ValueError(f"expected both 'shared' and 'tuned' arms in performance data, missing {missing}")

    result = mean_piv.reset_index().rename(columns={"shared": "macro_f1_shared", "tuned": "macro_f1_tuned"})
    result["std_shared"] = std_piv["shared"].to_numpy()
    result["std_tuned"] = std_piv["tuned"].to_numpy()
    result["delta_f1"] = result["macro_f1_tuned"] - result["macro_f1_shared"]
    cols = [*group_keys, "macro_f1_shared", "std_shared", "macro_f1_tuned", "std_tuned", "delta_f1"]
    return result[cols]


def _tag_script(text: str) -> str:
    """One of `"latin"`, `"cyrillic"`, or `"ambiguous"` -- the latter
    covers both a sentence with no letters at all (vacuously matches
    both single-script keyword tuples) and a genuinely mixed-script
    sentence (matches neither), which the upstream digraphic filter
    (`config.expected_script_keywords["srp"/"tat"] = ("LATIN",
    "CYRILLIC")`) allows through for these two languages specifically.
    Reported as its own row rather than silently dropped."""
    is_latin = sentence_matches_script(text, SCRIPT_TAGS["latin"])
    is_cyrillic = sentence_matches_script(text, SCRIPT_TAGS["cyrillic"])
    if is_latin and not is_cyrillic:
        return "latin"
    if is_cyrillic and not is_latin:
        return "cyrillic"
    return "ambiguous"


def digraphia_breakdown(
    predictions: pd.DataFrame, languages: tuple[str, ...] = ("srp", "tat")
) -> pd.DataFrame:
    """`predictions`: one row per test sentence with columns `lang` (true
    label), `text`, `predicted`. Restricted to `languages` (the digraphic
    `srp`/`tat`), tags each sentence Cyrillic vs. Latin vs. ambiguous (see
    `_tag_script`) using the *single*-script keyword tuples, not the
    digraphic union each language is filtered against upstream -- here we
    want to know which single script each individual sentence actually
    used, not just that it's one of the two allowed.

    Returns one row per (lang, script_tag) with `n`, `accuracy`, and
    `macro_f1_or_equivalent`. Within a `(lang, script_tag)` slice, every row
    shares the same single true class `c`, so `accuracy` equals per-slice
    **recall** (`TP_c / (TP_c + FN_c)`), while within-slice precision is 1.0
    (whenever `TP_c > 0`, since `FP_c = 0` inside a single-class slice) and
    single-class F1 is `2 * acc / (1 + acc)`. `macro_f1_or_equivalent` is set
    equal to per-slice recall/accuracy purely for schema parity with the other
    evaluation CSVs. `most_confused_with` is the most common predicted label
    among that group's errors, or `None` if the group has zero errors.

    If `predictions` already carries a precomputed `script_tag` column, it is
    reused directly (avoiding redundant per-run Unicode scans)."""
    rows = []
    has_precomputed_tags = "script_tag" in predictions.columns
    for lang in languages:
        subset = predictions[predictions["lang"] == lang].copy()
        if subset.empty:
            continue
        if not has_precomputed_tags:
            unique_texts = subset["text"].unique()
            tag_map = {t: _tag_script(t) for t in unique_texts}
            subset["script_tag"] = subset["text"].map(tag_map)

        for script_tag, group in subset.groupby("script_tag"):
            n = len(group)
            accuracy = float((group["predicted"] == group["lang"]).mean())
            errors = group[group["predicted"] != group["lang"]]
            most_confused_with = (
                errors["predicted"].value_counts().idxmax() if len(errors) > 0 else None
            )
            rows.append(
                {
                    "lang": lang,
                    "script_tag": script_tag,
                    "n": n,
                    "accuracy": accuracy,
                    "macro_f1_or_equivalent": accuracy,
                    "most_confused_with": most_confused_with,
                }
            )

    if not rows:
        return pd.DataFrame(
            columns=["lang", "script_tag", "n", "accuracy", "macro_f1_or_equivalent", "most_confused_with"]
        )
    return pd.DataFrame(rows)
