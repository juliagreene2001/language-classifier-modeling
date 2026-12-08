"""Unit tests for step 11a/11b's reporting functions -- tiny, hand-
fabricated versions of the step 9/10 result files (which don't exist for
real yet), with config.results_dir monkeypatched so nothing touches the
real results/ directory. Verifies both the happy path and that missing
inputs are skipped, not fatal."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from language_classifier_modeling import config
from language_classifier_modeling.reporting import (
    build_figures,
    build_summary_table,
    build_what_did_not_work,
)


@pytest.fixture
def fake_results(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(config, "results_dir", tmp_path / "results")
    results_dir = tmp_path / "results"
    results_dir.mkdir(parents=True)

    pd.DataFrame(
        [
            {"tokenizer": "byte", "arm": "shared", "seed": 0, "macro_f1": 0.40, "accuracy": 0.55},
            {"tokenizer": "byte", "arm": "tuned", "seed": 0, "macro_f1": 0.45, "accuracy": 0.60},
            {"tokenizer": "bpe", "arm": "shared", "seed": 0, "macro_f1": 0.50, "accuracy": 0.65},
            {"tokenizer": "bpe", "arm": "tuned", "seed": 0, "macro_f1": 0.55, "accuracy": 0.70},
        ]
    ).to_csv(results_dir / "evaluation_performance.csv", index=False)

    pd.DataFrame(
        [
            {"tokenizer": "byte", "arm": "shared", "seed": 0, "cluster": "romance", "macro_f1": 0.30},
            {"tokenizer": "byte", "arm": "shared", "seed": 0, "cluster": "sinitic", "macro_f1": 0.20},
            {"tokenizer": "bpe", "arm": "shared", "seed": 0, "cluster": "romance", "macro_f1": 0.40},
            {"tokenizer": "bpe", "arm": "shared", "seed": 0, "cluster": "sinitic", "macro_f1": 0.35},
        ]
    ).to_csv(results_dir / "cluster_breakdown.csv", index=False)

    pd.DataFrame(
        [
            {"name": "byte_tuned", "probe_macro_f1": 0.45, "probe_accuracy": 0.60, "knn_accuracy": 0.5, "nmi": 0.4, "ari": 0.3, "silhouette": 0.1},
            {"name": "nmf_byte", "probe_macro_f1": 0.35, "probe_accuracy": 0.50, "knn_accuracy": 0.4, "nmi": 0.3, "ari": 0.2, "silhouette": 0.05},
        ]
    ).to_csv(results_dir / "evaluation_representation_probes.csv", index=False)

    pd.DataFrame(
        [{"method_a": "byte_tuned", "method_b": "nmf_byte", "observed_diff": 0.10, "ci_low": 0.02, "ci_high": 0.18, "p_value": 0.01}]
    ).to_csv(results_dir / "evaluation_significance.csv", index=False)

    pd.DataFrame(
        [
            {"tokenizer": "byte", "arm": "tuned", "vocab_size": 257, "fertility": 1.5, "embedding_params": 32896, "seconds_per_epoch": 1.2, "macro_f1": 0.45},
            {"tokenizer": "bpe", "arm": "tuned", "vocab_size": 4000, "fertility": 0.7, "embedding_params": 512000, "seconds_per_epoch": 1.0, "macro_f1": 0.55},
        ]
    ).to_csv(results_dir / "evaluation_descriptors.csv", index=False)

    pd.DataFrame(
        [{"tokenizer": "byte", "macro_f1_shared": 0.40, "macro_f1_tuned": 0.45, "delta_f1": 0.05}]
    ).to_csv(results_dir / "evaluation_tuning_gap.csv", index=False)

    pd.DataFrame(
        [{"lang": "srp", "script_tag": "cyrillic", "n": 100, "accuracy": 0.8, "most_confused_with": "rus"}]
    ).to_csv(results_dir / "evaluation_digraphia_breakdown.csv", index=False)

    return results_dir


def test_build_summary_table_includes_every_section_when_all_inputs_present(fake_results) -> None:
    out_path, missing = build_summary_table()

    assert missing == []
    text = out_path.read_text(encoding="utf-8")
    assert "0.45" in text  # byte tuned macro_f1
    assert "0.55" in text  # bpe tuned macro_f1


def test_build_summary_table_skips_missing_inputs_without_crashing(fake_results) -> None:
    (fake_results / "evaluation_significance.csv").unlink()

    out_path, missing = build_summary_table()

    assert set(missing) == {"evaluation_significance.csv"}
    text = out_path.read_text(encoding="utf-8")
    assert "Missing inputs" in text
    assert "evaluation_significance.csv" in text


def test_build_summary_table_with_no_inputs_at_all_still_writes_a_file(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(config, "results_dir", tmp_path / "empty_results")

    out_path, missing = build_summary_table()

    assert out_path.exists()
    assert len(missing) == 7


def test_build_figures_writes_expected_pngs(fake_results) -> None:
    written, missing = build_figures()

    assert missing == []
    names = {p.name for p in written}
    assert names == {"macro_f1_by_tokenizer.png", "within_cluster_macro_f1.png", "macro_f1_vs_params.png"}
    for path in written:
        assert path.exists()
        assert path.stat().st_size > 500  # a real rendered PNG, not an empty stub


def test_build_figures_skips_missing_inputs_without_crashing(fake_results) -> None:
    (fake_results / "cluster_breakdown.csv").unlink()

    written, missing = build_figures()

    assert missing == ["cluster_breakdown.csv"]
    names = {p.name for p in written}
    assert "within_cluster_macro_f1.png" not in names
    assert "macro_f1_by_tokenizer.png" in names


def test_build_what_did_not_work_pulls_real_findings_from_methodology(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(config, "results_dir", tmp_path / "results")

    out_path = build_what_did_not_work()

    text = out_path.read_text(encoding="utf-8")
    assert "script starvation" in text.lower()
    assert "0.8159" in text  # overlapping-trigram accuracy, a real number from the doc
    assert "cmn" in text and "9.5% UNK" in text  # jpn's fixed UNK rate, proving it's the real doc text
    assert "83.9% UNK" in text  # Finding #5 is captured (not dropped by line wrap)
    assert "from\n\nsomewhere" not in text  # no mid-sentence blank-line split
    assert "):\n\n| metric |" in text  # Finding #1 table starts cleanly on its own block


def test_build_what_did_not_work_raises_if_methodology_doc_is_missing(tmp_path, monkeypatch) -> None:
    import language_classifier_modeling.reporting as reporting_module

    monkeypatch.setattr(config, "results_dir", tmp_path / "results")
    monkeypatch.setattr(reporting_module, "METHODOLOGY_PATH", tmp_path / "does_not_exist.md")

    with pytest.raises(FileNotFoundError):
        build_what_did_not_work()
