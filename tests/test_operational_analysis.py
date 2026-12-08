"""Unit tests for operational_analysis.py -- tiny synthetic fixtures only,
with config.results_dir monkeypatched to tmp_path (mirrors
tests/test_experiment.py's pattern). No real checkpoints, no real
evaluation run."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from language_classifier_modeling import config
from language_classifier_modeling.model import LanguageAutoencoder
from language_classifier_modeling.operational_analysis import (
    digraphia_breakdown,
    load_training_metrics,
    measure_inference_latency,
    merge_descriptor_table,
    shared_vs_tuned_gap,
)


@pytest.fixture
def tiny_results_dir(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(config, "results_dir", tmp_path)

    descriptors = pd.DataFrame(
        [
            {"tokenizer": "byte", "vocab_size": 257, "fertility": 1.5, "mean_length": 50.0,
             "median_length": 39.0, "p99_length": 285.0, "max_length": 1298, "embedding_params": 32896},
            {"tokenizer": "bpe", "vocab_size": 4000, "fertility": 0.7, "mean_length": 23.0,
             "median_length": 19.0, "p99_length": 111.0, "max_length": 643, "embedding_params": 512000},
        ]
    )
    descriptors.to_csv(tmp_path / "tokenizer_descriptors.csv", index=False)

    for tokenizer_name, arm, seed, spe in [
        ("byte", "shared", 0, 1.0), ("byte", "shared", 1, 1.2),
        ("byte", "tuned", 0, 0.9),
        ("bpe", "shared", 0, 0.5), ("bpe", "tuned", 0, 0.4),
    ]:
        payload = {
            "tokenizer": tokenizer_name, "arm": arm, "seed": seed,
            "seconds_per_epoch": spe, "best_val_loss": 1.0,
            "history": [{"epoch": 1, "train_loss": 1.0, "val_loss": 1.0}],
        }
        with (tmp_path / f"train_{tokenizer_name}_{arm}_seed{seed}.json").open("w", encoding="utf-8") as f:
            json.dump(payload, f)

    performance = pd.DataFrame(
        [
            {"tokenizer": "byte", "arm": "shared", "seed": 0, "macro_f1": 0.40},
            {"tokenizer": "byte", "arm": "shared", "seed": 1, "macro_f1": 0.42},
            {"tokenizer": "byte", "arm": "tuned", "seed": 0, "macro_f1": 0.50},
            {"tokenizer": "bpe", "arm": "shared", "seed": 0, "macro_f1": 0.60},
            {"tokenizer": "bpe", "arm": "tuned", "seed": 0, "macro_f1": 0.65},
        ]
    )
    performance.to_csv(tmp_path / "evaluation_performance.csv", index=False)

    return tmp_path


def test_load_training_metrics_reads_every_run_and_drops_history(tiny_results_dir) -> None:
    df = load_training_metrics()
    assert len(df) == 5
    assert "history" not in df.columns
    assert set(df["tokenizer"]) == {"byte", "bpe"}


def test_merge_descriptor_table_joins_all_three_sources(tiny_results_dir) -> None:
    merged = merge_descriptor_table()

    byte_shared = merged[(merged["tokenizer"] == "byte") & (merged["arm"] == "shared")].iloc[0]
    assert byte_shared["vocab_size"] == 257
    assert byte_shared["seconds_per_epoch"] == pytest.approx((1.0 + 1.2) / 2)
    assert byte_shared["macro_f1"] == pytest.approx((0.40 + 0.42) / 2)


def test_merge_descriptor_table_performance_per_parameter_log_scaled(tiny_results_dir) -> None:
    merged = merge_descriptor_table(performance_per_parameter="macro_f1_per_log_param")
    byte_shared = merged[(merged["tokenizer"] == "byte") & (merged["arm"] == "shared")].iloc[0]
    import math
    expected = byte_shared["macro_f1"] / math.log10(byte_shared["embedding_params"])
    assert byte_shared["performance_per_parameter"] == pytest.approx(expected)


def test_merge_descriptor_table_raw_ratio_option(tiny_results_dir) -> None:
    merged = merge_descriptor_table(performance_per_parameter="raw")
    byte_shared = merged[(merged["tokenizer"] == "byte") & (merged["arm"] == "shared")].iloc[0]
    expected = byte_shared["macro_f1"] / byte_shared["embedding_params"]
    assert byte_shared["performance_per_parameter"] == pytest.approx(expected)


def test_merge_descriptor_table_attaches_latencies_with_nan_for_missing(tiny_results_dir) -> None:
    merged = merge_descriptor_table(latencies={"byte": 0.05})
    byte_row = merged[merged["tokenizer"] == "byte"].iloc[0]
    bpe_row = merged[merged["tokenizer"] == "bpe"].iloc[0]
    assert byte_row["inference_ms_per_sentence"] == pytest.approx(0.05)
    assert pd.isna(bpe_row["inference_ms_per_sentence"])


def test_shared_vs_tuned_gap_computes_delta_per_tokenizer(tiny_results_dir) -> None:
    performance = pd.read_csv(tiny_results_dir / "evaluation_performance.csv")
    gap = shared_vs_tuned_gap(performance)

    byte_row = gap[gap["tokenizer"] == "byte"].iloc[0]
    assert byte_row["macro_f1_shared"] == pytest.approx((0.40 + 0.42) / 2)
    assert byte_row["macro_f1_tuned"] == pytest.approx(0.50)
    assert byte_row["delta_f1"] == pytest.approx(0.50 - (0.40 + 0.42) / 2)

    bpe_row = gap[gap["tokenizer"] == "bpe"].iloc[0]
    assert bpe_row["delta_f1"] == pytest.approx(0.65 - 0.60)


def test_shared_vs_tuned_gap_raises_if_an_arm_is_entirely_missing() -> None:
    performance = pd.DataFrame([{"tokenizer": "byte", "arm": "shared", "seed": 0, "macro_f1": 0.4}])
    with pytest.raises(ValueError):
        shared_vs_tuned_gap(performance)


def test_measure_inference_latency_returns_a_positive_float() -> None:
    from language_classifier_modeling.tokenizers import ByteTokenizer

    tokenizer = ByteTokenizer()
    model = LanguageAutoencoder(tokenizer.vocab_size, tokenizer.pad_id, dim=4)
    latency = measure_inference_latency(tokenizer, model, ["hello", "world"], repeats=2, warmup=1)
    assert latency > 0.0


def test_measure_inference_latency_scales_with_more_sentences() -> None:
    from language_classifier_modeling.tokenizers import ByteTokenizer

    tokenizer = ByteTokenizer()
    model = LanguageAutoencoder(tokenizer.vocab_size, tokenizer.pad_id, dim=4)
    few = ["hello"] * 2
    many = ["hello"] * 200
    latency_few = measure_inference_latency(tokenizer, model, few, repeats=3, warmup=1)
    latency_many = measure_inference_latency(tokenizer, model, many, repeats=3, warmup=1)
    # per-sentence cost should not blow up as batch size grows -- a loose
    # bound, since timing noise on a tiny workload is real
    assert latency_many < latency_few * 10


def test_digraphia_breakdown_tags_latin_and_cyrillic_separately() -> None:
    predictions = pd.DataFrame(
        [
            {"lang": "srp", "text": "Dobar dan", "predicted": "srp"},
            {"lang": "srp", "text": "Добар дан", "predicted": "hrv"},
            {"lang": "srp", "text": "Dobro jutro", "predicted": "srp"},
            {"lang": "tat", "text": "Рәхим итегез", "predicted": "tat"},
        ]
    )
    breakdown = digraphia_breakdown(predictions)

    srp_latin = breakdown[(breakdown["lang"] == "srp") & (breakdown["script_tag"] == "latin")].iloc[0]
    assert srp_latin["n"] == 2
    assert srp_latin["accuracy"] == pytest.approx(1.0)
    assert srp_latin["macro_f1_or_equivalent"] == pytest.approx(srp_latin["accuracy"])

    srp_cyrillic = breakdown[(breakdown["lang"] == "srp") & (breakdown["script_tag"] == "cyrillic")].iloc[0]
    assert srp_cyrillic["n"] == 1
    assert srp_cyrillic["accuracy"] == pytest.approx(0.0)
    assert srp_cyrillic["most_confused_with"] == "hrv"

    tat_cyrillic = breakdown[(breakdown["lang"] == "tat") & (breakdown["script_tag"] == "cyrillic")].iloc[0]
    assert tat_cyrillic["n"] == 1
    assert pd.isna(tat_cyrillic["most_confused_with"])


def test_digraphia_breakdown_tags_no_letter_sentences_as_ambiguous() -> None:
    predictions = pd.DataFrame([{"lang": "srp", "text": "123!", "predicted": "srp"}])
    breakdown = digraphia_breakdown(predictions)
    assert breakdown.iloc[0]["script_tag"] == "ambiguous"


def test_digraphia_breakdown_tags_genuinely_mixed_script_as_ambiguous() -> None:
    predictions = pd.DataFrame([{"lang": "tat", "text": "Dobaр", "predicted": "tat"}])
    breakdown = digraphia_breakdown(predictions)
    assert breakdown.iloc[0]["script_tag"] == "ambiguous"


def test_digraphia_breakdown_only_includes_requested_languages() -> None:
    predictions = pd.DataFrame(
        [
            {"lang": "srp", "text": "Dobar dan", "predicted": "srp"},
            {"lang": "eng", "text": "Hello there", "predicted": "eng"},
        ]
    )
    breakdown = digraphia_breakdown(predictions)
    assert set(breakdown["lang"]) == {"srp"}


def test_digraphia_breakdown_empty_result_has_expected_schema() -> None:
    predictions = pd.DataFrame([{"lang": "eng", "text": "Hello", "predicted": "eng"}])
    breakdown = digraphia_breakdown(predictions)
    assert breakdown.empty
    assert list(breakdown.columns) == [
        "lang", "script_tag", "n", "accuracy", "macro_f1_or_equivalent", "most_confused_with",
    ]


def test_operational_analysis_separates_dense_and_sparse_architectures(tiny_results_dir) -> None:
    # Add a sparse train JSON + sparse performance rows alongside dense
    import json

    (tiny_results_dir / "train_byte_sparse_shared_seed0.json").write_text(
        json.dumps(
            {
                "tokenizer": "byte",
                "arm": "shared",
                "architecture": "sparse",
                "seed": 0,
                "best_val_loss": 0.9,
                "best_epoch": 2,
                "seconds_per_epoch": 2.5,
            }
        ),
        encoding="utf-8",
    )
    train_df = load_training_metrics()
    assert set(train_df["architecture"]) == {"dense", "sparse"}

    perf = pd.DataFrame(
        [
            {"tokenizer": "byte", "arm": "shared", "architecture": "dense", "seed": 0, "macro_f1": 0.40},
            {"tokenizer": "byte", "arm": "tuned", "architecture": "dense", "seed": 0, "macro_f1": 0.50},
            {"tokenizer": "byte", "arm": "shared", "architecture": "sparse", "seed": 0, "macro_f1": 0.45},
            {"tokenizer": "byte", "arm": "tuned", "architecture": "sparse", "seed": 0, "macro_f1": 0.55},
        ]
    )
    gap = shared_vs_tuned_gap(perf)
    assert len(gap) == 2
    assert set(gap["architecture"]) == {"dense", "sparse"}
    assert "std_shared" in gap.columns
    assert "std_tuned" in gap.columns

    merged = merge_descriptor_table()
    dense_byte = merged[(merged["tokenizer"] == "byte") & (merged["architecture"] == "dense") & (merged["arm"] == "shared")].iloc[0]
    sparse_byte = merged[(merged["tokenizer"] == "byte") & (merged["architecture"] == "sparse") & (merged["arm"] == "shared")].iloc[0]
    assert dense_byte["encoder_params"] == 32896
    assert sparse_byte["encoder_params"] == 32896 + 128 * 128 + 128
    assert sparse_byte["total_params"] == dense_byte["total_params"] + 128 * 128 + 128
