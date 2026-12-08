"""Step 10a-c: scores every trained checkpoint (step 8) and the KL-NMF
baseline (step 9) on the frozen-probe suite, the within-language
length-tercile breakdown, and pairwise paired-bootstrap significance on a
restricted set of ~20 scientifically meaningful pairs (see
`meaningful_pairs()`), not all C(28,2)=378 possible pairs across every
checkpoint+baseline combination -- almost none of those pairs are
questions anyone would ask (e.g. byte_shared_seed0 vs.
char_ngram_tuned_seed2), and testing all of them is both slower (the
bootstrap step scales with the square of the method count) and a weaker
write-up (a 378-row table nobody reads, inviting a multiple-comparisons
objection that doesn't even apply to the real ~20 questions). The
per-checkpoint/per-baseline evaluation results are saved to disk before
the significance step runs, so an issue there doesn't lose that (more
expensive) work.

Reads:
  - results/checkpoints/<tokenizer>_<arm>[_sparse]_seed<n>.pt (step 8)
  - results/embeddings/nmf_<tokenizer>.npz: arrays z_train/y_train/z_val/
    y_val/z_test/y_test (step 9, KL-NMF -- see baselines.py)

Writes:
  - results/evaluation_performance.csv
  - results/cluster_breakdown.csv
  - results/evaluation_representation_probes.csv
  - results/evaluation_significance.csv
  - results/evaluation_test_predictions.csv (tokenizer, arm, architecture, seed,
    id, lang, text, predicted -- one row per test sentence per run; feeds step
    10f's digraphia breakdown in scripts/evaluate_operational.py)

Usage: python scripts/evaluate_probes.py
"""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from language_classifier_modeling import config
from language_classifier_modeling.dataset import TokenizedSplit
from language_classifier_modeling.evaluation import evaluate_representation
from language_classifier_modeling.experiment import TOKENIZER_FILES, format_run_name
from language_classifier_modeling.results_analysis import (
    all_run_specs,
    checkpoint_path,
    evaluate_checkpoint,
    holm_bonferroni,
    paired_bootstrap_macro_f1,
    sentence_predictions_dataframe,
    tercile_performance_breakdown,
)

ARMS = ["shared", "tuned"]
ARCHITECTURES = ("dense", "sparse")
REPRESENTATIVE_SEED = config.training_seeds[0]
# B=10,000 ensures the minimum Holm-Bonferroni p-value across m=20 pairs
# (20 / 10001 = 0.002) easily resolves alpha=0.01 (unlike B=1,000 where 20/1001 = 0.020).
N_BOOTSTRAP = 10_000


def meaningful_pairs(architecture: str = "dense") -> list[tuple[str, str]]:
    pairs = []
    for tokenizer_name in TOKENIZER_FILES:
        pairs.append((
            format_run_name(tokenizer_name, "shared", REPRESENTATIVE_SEED, architecture=architecture),
            format_run_name(tokenizer_name, "tuned", REPRESENTATIVE_SEED, architecture=architecture),
        ))
        pairs.append((
            format_run_name(tokenizer_name, "tuned", REPRESENTATIVE_SEED, architecture=architecture),
            f"{tokenizer_name}_nmf",
        ))
    for arm in ARMS:
        for a, b in itertools.combinations(TOKENIZER_FILES, 2):
            pairs.append((
                format_run_name(a, arm, REPRESENTATIVE_SEED, architecture=architecture),
                format_run_name(b, arm, REPRESENTATIVE_SEED, architecture=architecture),
            ))
    return pairs


def load_nmf_baseline(tokenizer_name: str) -> dict | None:
    path = config.results_dir / "embeddings" / f"nmf_{tokenizer_name}.npz"
    if not path.exists():
        return None
    npz = np.load(path, allow_pickle=True)
    z_train, y_train = npz["z_train"], npz["y_train"]
    z_test, y_test = npz["z_test"], npz["y_test"]

    name = f"{tokenizer_name}_nmf"
    report = evaluate_representation(
        z_train, y_train, z_test, y_test,
        name=name, clusters=config.evaluation_clusters, verbose=False,
    )
    predictions = report.extra.pop("test_predictions")
    within_cluster_predictions = report.extra.pop("within_cluster_predictions", {})
    zero_norm_frac_train = report.extra.get("zero_norm_frac_train", 0.0)
    zero_norm_frac_test = report.extra.get("zero_norm_frac_test", 0.0)
    return {
        "name": name,
        "report": report,
        "predictions": predictions,
        "labels": y_test,
        "within_cluster_predictions": within_cluster_predictions,
        "zero_norm_frac_train": zero_norm_frac_train,
        "zero_norm_frac_test": zero_norm_frac_test,
    }


def main() -> None:
    performance_rows = []
    cluster_rows = []
    representation_rows = []
    predictions_by_method: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    cluster_predictions_by_method: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]] = {}
    test_prediction_frames = []

    split_cache: dict[tuple[str, str], TokenizedSplit] = {}
    test_split_df = config.load_split("test")
    # Shared raw character lengths so every tokenizer and KL-NMF are scored on the exact same
    # within-language short/med/long sentence subsets (no tokenizer-fertility tercile confound).
    test_char_lengths = (
        test_split_df["text"].str.len().to_numpy() if test_split_df is not None else None
    )

    for tokenizer_name, arm, architecture, seed in all_run_specs(architectures=ARCHITECTURES):
        run_name = format_run_name(tokenizer_name, arm, seed, architecture=architecture)
        ckpt_file = checkpoint_path(tokenizer_name, arm, seed, architecture=architecture)
        if not ckpt_file.exists():
            print(f"skipping {run_name}: no checkpoint found (not trained yet)")
            continue

        for split_name in ("train", "test"):
            if (tokenizer_name, split_name) not in split_cache:
                split_cache[(tokenizer_name, split_name)] = TokenizedSplit(
                    config.tokenized_dir / tokenizer_name / f"{split_name}.jsonl"
                )

        result = evaluate_checkpoint(
            tokenizer_name,
            arm,
            seed,
            architecture=architecture,
            train_data=split_cache[(tokenizer_name, "train")],
            eval_data=split_cache[(tokenizer_name, "test")],
            eval_lengths=test_char_lengths,
        )
        report = result["report"]
        report.pop("extra", None)

        pred_df = sentence_predictions_dataframe(
            tokenizer_name, arm, seed, result, split_df=test_split_df
        )
        pred_df.insert(2, "architecture", architecture)
        test_prediction_frames.append(pred_df)

        row = {
            "run": run_name,
            "tokenizer": tokenizer_name,
            "arm": arm,
            "architecture": architecture,
            "seed": seed,
            "macro_f1": report["probe_macro_f1"],
            "accuracy": report["probe_accuracy"],
        }
        for tercile, stats in result["length_tercile_breakdown"].items():
            row[f"{tercile}_macro_f1"] = stats["macro_f1"]
            row[f"{tercile}_accuracy"] = stats["accuracy"]
            row[f"{tercile}_n"] = stats["n"]
        performance_rows.append(row)

        for cluster_name, score in report["within_cluster_macro_f1"].items():
            cluster_rows.append({
                "run": run_name,
                "tokenizer": tokenizer_name,
                "arm": arm,
                "architecture": architecture,
                "seed": seed,
                "cluster": cluster_name,
                "macro_f1": score,
            })

        terc_f1 = {
            f"{t}_macro_f1": stats["macro_f1"]
            for t, stats in result["length_tercile_breakdown"].items()
        }
        representation_rows.append({
            "name": run_name,
            "architecture": architecture,
            **report,
            **terc_f1,
            "zero_norm_frac_train": result.get("zero_norm_frac_train", 0.0),
            "zero_norm_frac_test": result.get("zero_norm_frac_test", 0.0),
        })
        predictions_by_method[run_name] = (
            np.array(result["test_labels"]), np.array(result["test_predictions"])
        )
        cluster_predictions_by_method[run_name] = result.get("within_cluster_predictions", {})

    for tokenizer_name in TOKENIZER_FILES:
        nmf = load_nmf_baseline(tokenizer_name)
        if nmf is not None:
            rep_dict = nmf["report"].to_dict()
            rep_dict.pop("extra", None)
            nmf_terc_f1 = {}
            if test_char_lengths is not None and len(test_char_lengths) == len(nmf["labels"]):
                nmf_terc = tercile_performance_breakdown(nmf["labels"], nmf["predictions"], test_char_lengths)
                nmf_terc_f1 = {f"{t}_macro_f1": stats["macro_f1"] for t, stats in nmf_terc.items()}
            representation_rows.append({
                "name": nmf["name"],
                "architecture": "nmf",
                **rep_dict,
                **nmf_terc_f1,
                "zero_norm_frac_train": nmf.get("zero_norm_frac_train", 0.0),
                "zero_norm_frac_test": nmf.get("zero_norm_frac_test", 0.0),
            })
            predictions_by_method[nmf["name"]] = (nmf["labels"], nmf["predictions"])
            cluster_predictions_by_method[nmf["name"]] = nmf.get("within_cluster_predictions", {})

    config.results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(performance_rows).to_csv(config.results_dir / "evaluation_performance.csv", index=False)
    pd.DataFrame(cluster_rows).to_csv(config.results_dir / "cluster_breakdown.csv", index=False)
    pd.DataFrame(representation_rows).to_csv(
        config.results_dir / "evaluation_representation_probes.csv", index=False
    )
    if test_prediction_frames:
        predictions_df = pd.concat(test_prediction_frames, ignore_index=True)
        predictions_df.to_csv(config.results_dir / "evaluation_test_predictions.csv", index=False)
    print(f"wrote {len(performance_rows)} performance rows, {len(cluster_rows)} cluster rows, "
          f"{len(representation_rows)} representation rows")

    # Significance testing: overall (32-class probe) + per-cluster (each cluster's
    # dedicated within-cluster probe, matching cluster_breakdown.csv identically),
    # with Holm-Bonferroni correction per (architecture, scope).
    all_pairs = []
    for arch in ARCHITECTURES:
        for pair in meaningful_pairs(arch):
            all_pairs.append((arch, pair[0], pair[1]))

    significance_rows = []
    cluster_scopes = list(config.evaluation_clusters.keys())
    for arch, name_a, name_b in all_pairs:
        if name_a not in predictions_by_method or name_b not in predictions_by_method:
            continue
        y_a, preds_a = predictions_by_method[name_a]
        y_b, preds_b = predictions_by_method[name_b]
        if len(y_a) != len(y_b) or not np.array_equal(y_a, y_b):
            continue
        res = paired_bootstrap_macro_f1(y_a, preds_a, preds_b, n_bootstrap=N_BOOTSTRAP)
        significance_rows.append({
            "architecture": arch,
            "scope": "overall",
            "method_a": name_a,
            "method_b": name_b,
            **res,
        })

        cpreds_a = cluster_predictions_by_method.get(name_a, {})
        cpreds_b = cluster_predictions_by_method.get(name_b, {})
        for cname in cluster_scopes:
            if cname not in cpreds_a or cname not in cpreds_b:
                continue
            cy_a, cp_a = cpreds_a[cname]
            cy_b, cp_b = cpreds_b[cname]
            if len(cy_a) != len(cy_b) or not np.array_equal(cy_a, cy_b):
                continue
            cres = paired_bootstrap_macro_f1(cy_a, cp_a, cp_b, n_bootstrap=N_BOOTSTRAP)
            significance_rows.append({
                "architecture": arch,
                "scope": cname,
                "method_a": name_a,
                "method_b": name_b,
                **cres,
            })

    sig_df = pd.DataFrame(significance_rows)
    if not sig_df.empty:
        sig_df["p_value_holm"] = np.nan
        for (arch, scope_name), idx in sig_df.groupby(["architecture", "scope"]).groups.items():
            sig_df.loc[idx, "p_value_holm"] = holm_bonferroni(sig_df.loc[idx, "p_value"].tolist())
    sig_df.to_csv(config.results_dir / "evaluation_significance.csv", index=False)
    print(f"wrote {len(sig_df)} significance rows")


if __name__ == "__main__":
    main()
