"""Step 10d-f: operational cost vs. performance, the shared-vs-tuned gap,
and the srp/tat digraphia error breakdown.

Depends on artifacts produced by steps 5, 7, 8, and 10:
- `results/checkpoints/<tokenizer>_shared[_sparse]_seed0.pt` (step 8a) for the
  inference-latency measurement.
- `results/evaluation_performance.csv` (tokenizer, arm, architecture, seed,
  macro_f1, ...), produced by step 10a-c (scripts/evaluate_probes.py).
- `results/evaluation_test_predictions.csv` (tokenizer, arm, architecture,
  seed, id, lang, text, predicted -- one row per test sentence per run), also
  produced by scripts/evaluate_probes.py. The digraphia breakdown is run
  separately *per run* (grouped by tokenizer/arm/architecture/seed), not on
  every run's predictions pooled together -- pooling would blend different
  models' predictions into one number. Skipped with a message if the file is
  missing.

Usage: python scripts/evaluate_operational.py
"""

from __future__ import annotations

import pandas as pd

from language_classifier_modeling import config
from language_classifier_modeling.experiment import (
    TOKENIZER_FILES,
    checkpoint_path,
    load_checkpoint_model,
)
from language_classifier_modeling.operational_analysis import (
    _tag_script,
    digraphia_breakdown,
    measure_inference_latency,
    merge_descriptor_table,
    shared_vs_tuned_gap,
)

FALLBACK_SENTENCES = [
    "This is a short sample sentence used to benchmark English Latin script.",
    "Este es un ejemplo breve para medir la latencia en español.",
    "Это короткое предложение для измерения времени вывода.",
    "这是一个用于测试中文分词与推理延迟的短句。",
    "이것은 한국어 문장의 추론 지연 시간을 측정하기 위한 예시입니다.",
    "これは日本語の推論レイテンシを測定するための短い例文です。",
    "هذه جملة قصيرة لقياس زمن الاستدلال باللغة العربية.",
    "यह हिंदी में अनुमान विलंबता मापने के लिए एक छोटा वाक्य है।",
]


def _multilingual_benchmark_batch() -> tuple[list[str], list[str | None]]:
    """Draws 1 sentence per language (32 sentences across all 8 scripts)
    from `val.csv` so byte/subword/n-gram latency reflects multilingual UTF-8
    lengths rather than English ASCII only."""
    val_df = config.load_split("val")
    if val_df is None or val_df.empty:
        return FALLBACK_SENTENCES, [None] * len(FALLBACK_SENTENCES)
    sampled = val_df.groupby("lang", observed=True).first().reset_index()
    return sampled["text"].tolist(), [None] * len(sampled)


def measure_all_latencies() -> dict[tuple[str, str], float]:
    sentences, langs = _multilingual_benchmark_batch()
    latencies: dict[tuple[str, str], float] = {}
    for architecture in ("dense", "sparse"):
        for tokenizer_name in TOKENIZER_FILES:
            ckpt = checkpoint_path(tokenizer_name, "shared", config.training_seeds[0], architecture=architecture)
            if not ckpt.exists():
                continue
            model, tokenizer = load_checkpoint_model(
                tokenizer_name, "shared", config.training_seeds[0], architecture=architecture
            )
            latencies[(tokenizer_name, architecture)] = measure_inference_latency(
                tokenizer, model, sentences, langs=langs, repeats=50, warmup=5
            )
    return latencies


def main() -> None:
    performance_path = config.results_dir / "evaluation_performance.csv"
    if not performance_path.exists():
        raise FileNotFoundError(
            f"{performance_path} not found -- run the step 10a-c evaluation suite first."
        )
    performance = pd.read_csv(performance_path)

    latencies = measure_all_latencies()
    descriptors = merge_descriptor_table(latencies=latencies)
    descriptors_path = config.results_dir / "evaluation_descriptors.csv"
    descriptors.to_csv(descriptors_path, index=False)
    print(f"wrote {descriptors_path}")

    gap = shared_vs_tuned_gap(performance)
    gap_path = config.results_dir / "evaluation_tuning_gap.csv"
    gap.to_csv(gap_path, index=False)
    print(f"wrote {gap_path}")

    predictions_path = config.results_dir / "evaluation_test_predictions.csv"
    if predictions_path.exists():
        predictions = pd.read_csv(predictions_path)
        predictions = predictions[predictions["lang"].isin(["srp", "tat"])].copy()
        if "architecture" not in predictions.columns:
            predictions["architecture"] = "dense"
        # Precompute script_tag once per unique text instead of repeating across all 48 runs
        tag_map = {t: _tag_script(t) for t in predictions["text"].unique()}
        predictions["script_tag"] = predictions["text"].map(tag_map)
        breakdown_rows = []
        for (tokenizer_name, arm, architecture, seed), group in predictions.groupby(
            ["tokenizer", "arm", "architecture", "seed"]
        ):
            run_breakdown = digraphia_breakdown(group)
            run_breakdown.insert(0, "seed", seed)
            run_breakdown.insert(0, "architecture", architecture)
            run_breakdown.insert(0, "arm", arm)
            run_breakdown.insert(0, "tokenizer", tokenizer_name)
            breakdown_rows.append(run_breakdown)
        breakdown = pd.concat(breakdown_rows, ignore_index=True) if breakdown_rows else pd.DataFrame()
        breakdown_path = config.results_dir / "evaluation_digraphia_breakdown.csv"
        breakdown.to_csv(breakdown_path, index=False)
        print(f"wrote {breakdown_path}")
    else:
        print(f"skipped digraphia breakdown -- {predictions_path} not found yet")


if __name__ == "__main__":
    main()
