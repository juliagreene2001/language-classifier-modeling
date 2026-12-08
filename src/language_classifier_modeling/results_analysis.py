"""Step 10a-c: scores a trained checkpoint's frozen embeddings, breaks
performance down by within-language sentence-length tercile, and tests
whether two methods' probe predictions differ by more than seed-to-seed
noise. Everything here operates on embeddings/predictions already
produced by step 7-9 -- it never trains anything and never touches the
language label except as the thing being probed (see evaluation.py).

Checkpoints are named `<tokenizer>_<arm>[_sparse]_seed<n>.pt` under
`results/checkpoints/` (see experiment.py); this module loads one such
checkpoint, rebuilds the matching `LanguageAutoencoder` or
`SparseLanguageAutoencoder`, and runs it in eval mode over a
`TokenizedSplit` to get frozen representations -- the exact same
`.encode()` used at train time, just with no gradient and no optimizer step.
"""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch

from language_classifier_modeling import config
from language_classifier_modeling.dataset import PackedBatchLoader, TokenizedSplit
from language_classifier_modeling.evaluation import evaluate_representation
from language_classifier_modeling.experiment import (
    TOKENIZER_FILES,
    checkpoint_path,
    format_run_name,
    load_checkpoint_model,
)


def _encode_split_with_model(
    model: torch.nn.Module,
    data: TokenizedSplit,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Encodes a `TokenizedSplit` in original row order with zero padding and
    zero sorting/unsorting via `PackedBatchLoader` + `model.encode_packed`."""
    if len(data) == 0:
        return np.empty((0, model.dim), dtype=np.float32), np.array([], dtype=object), []
    loader = PackedBatchLoader(data, batch_size=batch_size, shuffle=False)
    z_chunks = []
    with torch.inference_mode():
        for batch in loader:
            z_chunks.append(model.encode_packed(batch["flat_ids"], batch["offsets"]).numpy())
    return np.concatenate(z_chunks, axis=0), np.array(data.langs), list(data.lengths)


def load_frozen_embeddings(
    tokenizer_name: str,
    arm: str,
    seed: int,
    split_name: str,
    dim: int = 128,
    batch_size: int = 256,
    architecture: str = "dense",
    split_data: TokenizedSplit | None = None,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Loads `results/checkpoints/<tokenizer>_<arm>[_sparse]_seed<n>.pt`,
    rebuilds the matching autoencoder, and runs its frozen packed encoder over
    `data/tokenized/<tokenizer>/<split_name>.jsonl` in original row order."""
    model, _ = load_checkpoint_model(
        tokenizer_name, arm, seed, dim=dim, architecture=architecture
    )
    data = (
        split_data
        if split_data is not None
        else TokenizedSplit(config.tokenized_dir / tokenizer_name / f"{split_name}.jsonl")
    )
    return _encode_split_with_model(model, data, batch_size=batch_size)


def length_terciles_within_language(lengths: np.ndarray, langs: np.ndarray) -> np.ndarray:
    """Assigns each row a "short"/"med"/"long" tag using tercile
    boundaries computed *within its own language's* length distribution
    (token length under that run's own tokenizer, not raw character
    count -- token length is what the probe actually sees, and differs
    across methods for the same sentence, e.g. byte vs. char n-gram). A
    global tercile boundary would bin logographic and alphabetic
    languages inconsistently, since the same token count means very
    different things across scripts (see "Evaluation protocol" in
    docs/METHODOLOGY.md). Languages with fewer than 3 rows get every row
    tagged "med" -- there isn't enough data to split into thirds."""
    lengths = np.asarray(lengths, dtype=float)
    langs = np.asarray(langs)
    tags = np.full(len(lengths), "med", dtype=object)

    for lang in np.unique(langs):
        mask = langs == lang
        lang_lengths = lengths[mask]
        if mask.sum() < 3:
            continue
        low, high = np.percentile(lang_lengths, [100 / 3, 200 / 3])
        lang_tags = np.full(mask.sum(), "med", dtype=object)
        if low == high:
            lang_tags[lang_lengths < low] = "short"
            lang_tags[lang_lengths > high] = "long"
        else:
            lang_tags[lang_lengths <= low] = "short"
            lang_tags[lang_lengths >= high] = "long"
        tags[mask] = lang_tags

    return tags


def tercile_performance_breakdown(
    y_true: np.ndarray,
    predictions: np.ndarray,
    lengths: np.ndarray,
) -> dict[str, dict[str, float | int]]:
    """Computes macro-F1, accuracy, and count within each within-language length tercile."""
    from sklearn.metrics import accuracy_score, f1_score

    tercile_tags = length_terciles_within_language(lengths, y_true)
    all_labels = np.unique(y_true)
    breakdown: dict[str, dict[str, float | int]] = {}
    for tercile in ("short", "med", "long"):
        mask = tercile_tags == tercile
        if mask.sum() == 0:
            continue
        breakdown[tercile] = {
            "macro_f1": float(
                f1_score(y_true[mask], predictions[mask], average="macro", labels=all_labels, zero_division=0.0)
            ),
            "accuracy": float(accuracy_score(y_true[mask], predictions[mask])),
            "n": int(mask.sum()),
        }
    return breakdown


def evaluate_checkpoint(
    tokenizer_name: str,
    arm: str,
    seed: int,
    dim: int = 128,
    train_split: str = "train",
    eval_split: str = "test",
    probe_seed: int = 0,
    architecture: str = "dense",
    train_data: TokenizedSplit | None = None,
    eval_data: TokenizedSplit | None = None,
    eval_lengths: np.ndarray | None = None,
) -> dict:
    """Scores one checkpoint end to end using a single checkpoint/tokenizer load
    and a single `float64` linear probe fit (no duplicate `float32` refit), then
    breaks macro-F1 down across within-language length terciles of `eval_split`.
    Pass `eval_lengths` (e.g., raw character lengths from `test.csv`) so every
    tokenizer is scored on the exact same short/med/long sentence subsets."""
    model, _ = load_checkpoint_model(
        tokenizer_name, arm, seed, dim=dim, architecture=architecture
    )
    if train_data is None:
        train_data = TokenizedSplit(config.tokenized_dir / tokenizer_name / f"{train_split}.jsonl")
    if eval_data is None:
        eval_data = TokenizedSplit(config.tokenized_dir / tokenizer_name / f"{eval_split}.jsonl")

    z_train, y_train, _ = _encode_split_with_model(model, train_data)
    z_test, y_test, test_lengths = _encode_split_with_model(model, eval_data)

    name = format_run_name(tokenizer_name, arm, seed, architecture=architecture)
    report = evaluate_representation(
        z_train, y_train, z_test, y_test,
        name=name, clusters=config.evaluation_clusters, seed=probe_seed, verbose=False,
    )
    predictions = report.extra.pop("test_predictions")
    within_cluster_predictions = report.extra.pop("within_cluster_predictions", {})
    zero_norm_frac_train = report.extra.get("zero_norm_frac_train", 0.0)
    zero_norm_frac_test = report.extra.get("zero_norm_frac_test", 0.0)
    tercile_lengths = np.asarray(eval_lengths) if eval_lengths is not None else np.array(test_lengths)
    tercile_breakdown = tercile_performance_breakdown(y_test, predictions, tercile_lengths)

    return {
        "tokenizer": tokenizer_name,
        "arm": arm,
        "architecture": architecture,
        "seed": seed,
        "report": report.to_dict(),
        "length_tercile_breakdown": tercile_breakdown,
        "test_predictions": predictions.tolist(),
        "test_labels": y_test.tolist(),
        "within_cluster_predictions": within_cluster_predictions,
        "zero_norm_frac_train": zero_norm_frac_train,
        "zero_norm_frac_test": zero_norm_frac_test,
    }


def _macro_f1_from_codes(
    y_codes: np.ndarray, pred_codes: np.ndarray, n_classes: int
) -> float:
    """Vectorized macro-F1 over integer class codes `[0, n_classes)`."""
    valid_pred = pred_codes >= 0
    tp = np.bincount(
        y_codes[(y_codes == pred_codes) & valid_pred], minlength=n_classes
    ).astype(np.float64)
    fp = np.bincount(
        pred_codes[(y_codes != pred_codes) & valid_pred], minlength=n_classes
    ).astype(np.float64)
    valid_true = y_codes >= 0
    fn = np.bincount(
        y_codes[(y_codes != pred_codes) & valid_true], minlength=n_classes
    ).astype(np.float64)
    denom = 2.0 * tp + fp + fn
    f1 = np.divide(2.0 * tp, denom, out=np.zeros(n_classes, dtype=np.float64), where=denom > 0)
    return float(f1.mean())


def paired_bootstrap_macro_f1(
    y_true: np.ndarray,
    predictions_a: np.ndarray,
    predictions_b: np.ndarray,
    n_bootstrap: int = 1_000,
    seed: int = 0,
    target_labels: Iterable[str] | None = None,
) -> dict:
    """Class-stratified paired bootstrap test on macro-F1(a) - macro-F1(b)
    over aligned test sentences. Uses exact vectorized multinomial draws over
    unique `(pred_a, pred_b)` pairs within each true-class stratum (exact
    distributional equivalence to stratified resampling with replacement,
    ~250-400x faster than per-replicate index resampling). If `target_labels`
    is provided, computes macro-F1 over that label subset while accounting for
    false positives/negatives from/to all classes.

    Returns `observed_diff`, a 95% percentile CI `(ci_low, ci_high)`, and a
    null-centered Davison-Hinkley two-sided `p_value`:
    `(count(|diffs - observed_diff| >= |observed_diff|) + 1) / (n_bootstrap + 1)`."""
    y_true = np.asarray(y_true)
    predictions_a = np.asarray(predictions_a)
    predictions_b = np.asarray(predictions_b)
    n = len(y_true)
    all_classes = np.unique(y_true)
    eval_classes = np.array(sorted(set(target_labels) & set(all_classes))) if target_labels is not None else all_classes
    k = len(eval_classes)
    if k == 0:
        raise ValueError("target_labels has no overlap with y_true")

    code_map = {lbl: idx for idx, lbl in enumerate(eval_classes.tolist())}
    y_codes = np.array([code_map.get(v, -1) for v in y_true], dtype=np.int64)
    pa_codes = np.array([code_map.get(v, -1) for v in predictions_a], dtype=np.int64)
    pb_codes = np.array([code_map.get(v, -1) for v in predictions_b], dtype=np.int64)

    observed_diff = _macro_f1_from_codes(y_codes, pa_codes, k) - _macro_f1_from_codes(y_codes, pb_codes, k)

    rng = np.random.default_rng(seed)
    tp_a = np.zeros((n_bootstrap, k), dtype=np.float64)
    fp_a = np.zeros((n_bootstrap, k), dtype=np.float64)
    fn_a = np.zeros((n_bootstrap, k), dtype=np.float64)
    tp_b = np.zeros((n_bootstrap, k), dtype=np.float64)
    fp_b = np.zeros((n_bootstrap, k), dtype=np.float64)
    fn_b = np.zeros((n_bootstrap, k), dtype=np.float64)

    stride = k + 1  # maps codes in [-1, k-1] via (code + 1) into [0, k]
    for c in all_classes:
        mask = y_true == c
        n_c = int(mask.sum())
        if n_c == 0:
            continue
        yc = code_map.get(c.item() if hasattr(c, "item") else c, -1)
        pa_c = pa_codes[mask]
        pb_c = pb_codes[mask]
        pair_keys = (pa_c + 1) * stride + (pb_c + 1)
        uniq_keys, counts = np.unique(pair_keys, return_counts=True)
        probs = counts / float(n_c)
        draws = rng.multinomial(n_c, probs, size=n_bootstrap)  # [B, G]

        uniq_pa = (uniq_keys // stride) - 1
        uniq_pb = (uniq_keys % stride) - 1

        for g in range(len(uniq_keys)):
            d = draws[:, g]
            pa_g = int(uniq_pa[g])
            pb_g = int(uniq_pb[g])

            if yc >= 0:
                if pa_g == yc:
                    tp_a[:, yc] += d
                else:
                    fn_a[:, yc] += d
                    if pa_g >= 0:
                        fp_a[:, pa_g] += d

                if pb_g == yc:
                    tp_b[:, yc] += d
                else:
                    fn_b[:, yc] += d
                    if pb_g >= 0:
                        fp_b[:, pb_g] += d
            else:
                if pa_g >= 0:
                    fp_a[:, pa_g] += d
                if pb_g >= 0:
                    fp_b[:, pb_g] += d

    denom_a = 2.0 * tp_a + fp_a + fn_a
    f1_a = np.divide(2.0 * tp_a, denom_a, out=np.zeros_like(tp_a), where=denom_a > 0)
    denom_b = 2.0 * tp_b + fp_b + fn_b
    f1_b = np.divide(2.0 * tp_b, denom_b, out=np.zeros_like(tp_b), where=denom_b > 0)
    diffs = f1_a.mean(axis=1) - f1_b.mean(axis=1)

    ci_low, ci_high = np.percentile(diffs, [2.5, 97.5])
    diffs_null = diffs - observed_diff
    count_extreme = np.sum(np.abs(diffs_null) >= np.abs(observed_diff))
    p_value = float((count_extreme + 1) / (n_bootstrap + 1))

    return {
        "observed_diff": float(observed_diff),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": p_value,
        "n_bootstrap": n_bootstrap,
        "n": n,
    }


def holm_bonferroni(p_values: Iterable[float]) -> list[float]:
    """Step-down Holm-Bonferroni family-wise error rate adjustment."""
    p_list = [float(p) for p in p_values]
    m = len(p_list)
    if m == 0:
        return []
    order = sorted(range(m), key=p_list.__getitem__)
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, idx in enumerate(order):
        scaled = min(1.0, (m - rank) * p_list[idx])
        running_max = max(running_max, scaled)
        adjusted[idx] = running_max
    return adjusted


def sentence_predictions_dataframe(
    tokenizer_name: str,
    arm: str,
    seed: int,
    result: dict,
    split_name: str = "test",
    split_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Aligns one `evaluate_checkpoint()` result's test predictions back
    to the original sentence text, sanity-checking exact row alignment."""
    if split_df is None:
        split_df = config.load_split(split_name).reset_index(drop=True)
    else:
        split_df = split_df.reset_index(drop=True)
    labels = np.array(result["test_labels"])
    if len(split_df) != len(labels):
        raise ValueError(
            f"{split_name}.csv has {len(split_df)} rows but the checkpoint result has "
            f"{len(labels)} -- they should be the exact same tokenized split."
        )
    if not (split_df["lang"].astype(str).to_numpy() == labels).all():
        raise ValueError(
            f"{split_name}.csv's row order doesn't match the tokenized jsonl's row order "
            "-- the two are supposed to be built from the same source in the same order."
        )

    return pd.DataFrame({
        "tokenizer": tokenizer_name,
        "arm": arm,
        "seed": seed,
        "id": split_df["id"].to_numpy(),
        "lang": labels,
        "text": split_df["text"].to_numpy(),
        "predicted": result["test_predictions"],
    })


def all_run_names(tokenizer_names: list[str] | None = None) -> list[tuple[str, str, int]]:
    """Every `(tokenizer, arm, seed)` combination for the dense architecture."""
    tokenizer_names = tokenizer_names if tokenizer_names is not None else list(TOKENIZER_FILES)
    arms = ["shared", "tuned"]
    return [
        (tokenizer_name, arm, seed)
        for tokenizer_name, arm, seed in itertools.product(
            tokenizer_names, arms, config.training_seeds
        )
    ]


def all_run_specs(
    tokenizer_names: list[str] | None = None,
    architectures: tuple[str, ...] = ("dense", "sparse"),
) -> list[tuple[str, str, str, int]]:
    """Every `(tokenizer, arm, architecture, seed)` combination."""
    tokenizer_names = tokenizer_names if tokenizer_names is not None else list(TOKENIZER_FILES)
    arms = ["shared", "tuned"]
    return [
        (tokenizer_name, arm, architecture, seed)
        for architecture, tokenizer_name, arm, seed in itertools.product(
            architectures, tokenizer_names, arms, config.training_seeds
        )
    ]
