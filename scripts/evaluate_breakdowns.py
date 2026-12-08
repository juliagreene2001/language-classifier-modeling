"""Step 10g: per-language and per-family (cluster) breakdown of all four
headline metrics (macro-F1, k-NN accuracy, silhouette, ARI/NMI) for each
tokenizer's single best-performing run (by overall `probe_macro_f1`, from
`evaluation_representation_probes.csv`) and the KL-NMF baseline, feeding the
visual notebook section built on top of `evaluate_probes.py`'s (overall-only)
output. Scoped to one representative run per tokenizer rather than all 48
checkpoints -- the notebook visuals compare tokenizers, not every arm/seed.

Per-language metrics use the single overall 32-class probe/k-NN/silhouette
already fit per run (one-vs-rest F1); per-family metrics use a fresh
probe/k-NN/k-means/silhouette fit restricted to that cluster's languages,
matching the existing `within_cluster_macro_f1` convention. See
`evaluation.full_breakdown_report` for the full reasoning, including why
ARI/NMI are intentionally omitted at the per-language level.

Reads:
  - results/evaluation_representation_probes.csv (step 10a-c, to pick each
    tokenizer's best run)
  - results/checkpoints/<tokenizer>_<arm>[_sparse]_seed<n>.pt (step 8)
  - results/embeddings/nmf_<tokenizer>.npz (step 9, KL-NMF)

Writes:
  - results/evaluation_per_language.csv
  - results/evaluation_per_family_full.csv

Usage: python scripts/evaluate_breakdowns.py
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from language_classifier_modeling import config
from language_classifier_modeling.evaluation import full_breakdown_report
from language_classifier_modeling.experiment import (
    TOKENIZER_FILES,
    format_run_name,
    parse_run_name,
)
from language_classifier_modeling.results_analysis import load_frozen_embeddings


def best_run_per_tokenizer() -> list[tuple[str, str, str, int]]:
    """`(tokenizer, arm, architecture, seed)` of each tokenizer's single
    highest-`probe_macro_f1` trained run (dense or sparse), from the already
    -written `evaluation_representation_probes.csv`."""
    probes = pd.read_csv(config.results_dir / "evaluation_representation_probes.csv")
    probes = probes[probes["architecture"].isin(["dense", "sparse"])].copy()

    parsed = probes["name"].apply(parse_run_name)
    probes = probes[parsed.notna()].copy()
    probes["_parsed"] = parsed[parsed.notna()]
    probes["tokenizer"] = probes["_parsed"].apply(lambda t: t[0])

    best_rows = probes.sort_values("probe_macro_f1", ascending=False).groupby("tokenizer").first()
    return [row["_parsed"] for _, row in best_rows.iterrows()]


def main() -> None:
    per_language_rows = []
    per_family_rows = []

    for tokenizer_name, arm, architecture, seed in best_run_per_tokenizer():
        run_name = format_run_name(tokenizer_name, arm, seed, architecture=architecture)

        z_train, y_train, _ = load_frozen_embeddings(
            tokenizer_name, arm, seed, "train", architecture=architecture,
        )
        z_test, y_test, _ = load_frozen_embeddings(
            tokenizer_name, arm, seed, "test", architecture=architecture,
        )

        breakdown = full_breakdown_report(
            z_train, y_train, z_test, y_test, config.evaluation_clusters, seed=0
        )
        print(f"done: {run_name}")

        for lang, metrics in breakdown["per_language"].items():
            per_language_rows.append({
                "run": run_name, "tokenizer": tokenizer_name, "arm": arm,
                "architecture": architecture, "seed": seed, "lang": lang, **metrics,
            })
        for cluster_name, metrics in breakdown["per_family"].items():
            per_family_rows.append({
                "run": run_name, "tokenizer": tokenizer_name, "arm": arm,
                "architecture": architecture, "seed": seed, "cluster": cluster_name, **metrics,
            })

    for tokenizer_name in TOKENIZER_FILES:
        npz_path = config.results_dir / "embeddings" / f"nmf_{tokenizer_name}.npz"
        if not npz_path.exists():
            print(f"skipping {tokenizer_name}_nmf: no NMF embeddings found")
            continue
        npz = np.load(npz_path, allow_pickle=True)
        run_name = f"{tokenizer_name}_nmf"
        breakdown = full_breakdown_report(
            npz["z_train"], npz["y_train"], npz["z_test"], npz["y_test"],
            config.evaluation_clusters, seed=0,
        )
        print(f"done: {run_name}")

        for lang, metrics in breakdown["per_language"].items():
            per_language_rows.append({
                "run": run_name, "tokenizer": tokenizer_name, "arm": "nmf",
                "architecture": "nmf", "seed": 0, "lang": lang, **metrics,
            })
        for cluster_name, metrics in breakdown["per_family"].items():
            per_family_rows.append({
                "run": run_name, "tokenizer": tokenizer_name, "arm": "nmf",
                "architecture": "nmf", "seed": 0, "cluster": cluster_name, **metrics,
            })

    config.results_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(per_language_rows).to_csv(
        config.results_dir / "evaluation_per_language.csv", index=False
    )
    pd.DataFrame(per_family_rows).to_csv(
        config.results_dir / "evaluation_per_family_full.csv", index=False
    )
    print(f"wrote {len(per_language_rows)} per-language rows, {len(per_family_rows)} per-family rows")


if __name__ == "__main__":
    main()
