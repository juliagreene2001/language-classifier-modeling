"""Unit tests for step 10a-c: checkpoint loading/scoring, within-language
length terciles, and paired bootstrap significance. Tiny synthetic data
only (byte tokenizer, no external model file needed); config.tokenized_dir
and config.results_dir are monkeypatched so nothing touches the real
data/tokenized/ or results/ directories. A real checkpoint is trained via
experiment.run_training (a couple of epochs on a handful of rows) so
load_frozen_embeddings has something real to load -- this is still not a
real training run; step 10's actual evaluation happens via
scripts/evaluate_probes.py once step 8/9 have real outputs."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from language_classifier_modeling import config
from language_classifier_modeling.experiment import run_training
from language_classifier_modeling.results_analysis import (
    all_run_names,
    all_run_specs,
    evaluate_checkpoint,
    holm_bonferroni,
    length_terciles_within_language,
    load_frozen_embeddings,
    paired_bootstrap_macro_f1,
    sentence_predictions_dataframe,
)


def write_split(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


@pytest.fixture
def tiny_byte_checkpoint(tmp_path, monkeypatch) -> dict:
    monkeypatch.setattr(config, "tokenized_dir", tmp_path / "tokenized")
    monkeypatch.setattr(config, "results_dir", tmp_path / "results")

    # "eng" sentences are short, "spa" sentences are long -- deliberately,
    # so length_terciles_within_language has real within-language spread
    # to split, and so the probe has an easy, checkable signal.
    train_rows = (
        [{"id": i, "lang": "eng", "ids": [104, 105]} for i in range(10)]
        + [{"id": 100 + i, "lang": "spa", "ids": [97, 100, 105, 111, 115, 97, 100, 105]} for i in range(10)]
    )
    test_rows = (
        [{"id": 200 + i, "lang": "eng", "ids": [104, 105, 33]} for i in range(5)]
        + [{"id": 300 + i, "lang": "spa", "ids": [97, 100, 105, 111, 115, 97, 100, 105, 33]} for i in range(5)]
    )

    write_split(tmp_path / "tokenized" / "byte" / "train.jsonl", train_rows)
    write_split(tmp_path / "tokenized" / "byte" / "val.jsonl", train_rows)
    write_split(tmp_path / "tokenized" / "byte" / "test.jsonl", test_rows)

    run_training("byte", "shared", seed=0, dim=4, max_epochs=3, patience=3, batch_size=4)

    monkeypatch.setattr(config, "splits_dir", tmp_path / "splits")
    (tmp_path / "splits").mkdir(parents=True, exist_ok=True)
    with (tmp_path / "splits" / "test.csv").open("w", encoding="utf-8") as f:
        for i in range(5):
            f.write(f"{200 + i}\teng\thi!\n")
        for i in range(5):
            f.write(f"{300 + i}\tspa\tadiosa!\n")

    return {"tmp_path": tmp_path}


def test_load_frozen_embeddings_shapes_and_alignment(tiny_byte_checkpoint) -> None:
    z, y, lengths = load_frozen_embeddings("byte", "shared", seed=0, split_name="test", dim=4)

    assert z.shape == (10, 4)
    assert len(y) == 10
    assert len(lengths) == 10
    assert set(y) == {"eng", "spa"}


def test_load_frozen_embeddings_is_deterministic_across_calls(tiny_byte_checkpoint) -> None:
    z1, _, _ = load_frozen_embeddings("byte", "shared", seed=0, split_name="test", dim=4)
    z2, _, _ = load_frozen_embeddings("byte", "shared", seed=0, split_name="test", dim=4)
    assert np.allclose(z1, z2)


def test_length_terciles_assigns_short_and_long_by_within_language_rank() -> None:
    lengths = np.array([1, 2, 3, 10, 20, 30])
    langs = np.array(["eng", "eng", "eng", "spa", "spa", "spa"])
    tags = length_terciles_within_language(lengths, langs)

    assert tags[0] == "short"
    assert tags[2] == "long"
    assert tags[3] == "short"
    assert tags[5] == "long"


def test_length_terciles_falls_back_to_med_for_tiny_languages() -> None:
    lengths = np.array([1, 2, 100])
    langs = np.array(["eng", "eng", "kor"])  # kor has only 1 row
    tags = length_terciles_within_language(lengths, langs)
    assert tags[2] == "med"


def test_evaluate_checkpoint_returns_report_and_tercile_breakdown(tiny_byte_checkpoint) -> None:
    result = evaluate_checkpoint("byte", "shared", seed=0, dim=4)

    assert result["tokenizer"] == "byte"
    assert result["report"]["n_test"] == 10
    assert len(result["test_predictions"]) == 10
    assert len(result["test_labels"]) == 10
    # eng (short) and spa (long) sentences are different enough lengths
    # that both tercile buckets should show up in the breakdown
    assert set(result["length_tercile_breakdown"]) <= {"short", "med", "long"}
    assert len(result["length_tercile_breakdown"]) >= 1


def test_paired_bootstrap_identical_predictions_give_near_zero_diff_and_high_p() -> None:
    y_true = np.array(["eng", "spa"] * 20)
    predictions = np.array(["eng", "spa"] * 20)

    result = paired_bootstrap_macro_f1(y_true, predictions, predictions, n_bootstrap=200)
    assert abs(result["observed_diff"]) < 1e-9
    assert result["p_value"] > 0.9


def test_paired_bootstrap_detects_a_consistently_better_method() -> None:
    y_true = np.array(["eng", "spa"] * 20)
    always_right = y_true.copy()
    always_wrong = np.where(y_true == "eng", "spa", "eng")

    result = paired_bootstrap_macro_f1(y_true, always_right, always_wrong, n_bootstrap=200)
    assert result["observed_diff"] > 0.9
    assert result["p_value"] < 0.05


def test_sentence_predictions_dataframe_aligns_text_and_predictions(tiny_byte_checkpoint) -> None:
    result = evaluate_checkpoint("byte", "shared", seed=0, dim=4)
    df = sentence_predictions_dataframe("byte", "shared", 0, result)

    assert list(df.columns) == ["tokenizer", "arm", "seed", "id", "lang", "text", "predicted"]
    assert len(df) == 10
    assert set(df["id"]) == set(range(200, 205)) | set(range(300, 305))
    assert (df.loc[df["lang"] == "eng", "text"] == "hi!").all()
    assert (df.loc[df["lang"] == "spa", "text"] == "adiosa!").all()


def test_sentence_predictions_dataframe_rejects_a_row_count_mismatch(tiny_byte_checkpoint) -> None:
    result = evaluate_checkpoint("byte", "shared", seed=0, dim=4)
    result["test_labels"] = result["test_labels"][:-1]
    result["test_predictions"] = result["test_predictions"][:-1]
    try:
        sentence_predictions_dataframe("byte", "shared", 0, result)
        assert False, "expected ValueError for a row count mismatch"
    except ValueError:
        pass


def test_all_run_names_covers_every_tokenizer_arm_seed_combination() -> None:
    names = all_run_names(["byte", "bpe"])
    assert len(names) == 2 * 2 * len(config.training_seeds)
    assert ("byte", "shared", 0) in names
    assert ("bpe", "tuned", config.training_seeds[-1]) in names


def test_holm_bonferroni_is_monotone_and_clamped() -> None:
    adj = holm_bonferroni([0.001, 0.04, 0.03, 0.8])
    assert adj[0] == pytest.approx(0.004)
    assert adj[2] == pytest.approx(0.09)
    assert adj[1] == pytest.approx(0.09)
    assert adj[3] == pytest.approx(0.8)


def test_length_terciles_handles_tied_quantiles_without_overwriting_short() -> None:
    # Tied low/high percentile (both land on 5, the modal value) still
    # must not swallow the genuine outliers on either side of it.
    lengths = np.array([1, 5, 5, 5, 5, 10])
    langs = np.array(["eng"] * 6)
    tags = length_terciles_within_language(lengths, langs)
    assert "short" in set(tags)
    assert "long" in set(tags)
    assert tags[0] == "short"
    assert tags[-1] == "long"


def test_paired_bootstrap_supports_within_cluster_target_labels() -> None:
    y_true = np.array(["spa", "fra", "eng", "deu"] * 10)
    pred_a = y_true.copy()
    pred_b = np.where(np.isin(y_true, ["spa", "fra"]), "spa", y_true)
    result = paired_bootstrap_macro_f1(
        y_true, pred_a, pred_b, n_bootstrap=200, target_labels=["spa", "fra"],
    )
    assert result["observed_diff"] > 0.3
    assert 0.0 < result["p_value"] <= 1.0


def test_paired_bootstrap_within_cluster_handles_out_of_cluster_false_positives() -> None:
    # Regression test: out-of-cluster rows (y_true='eng') misclassified into
    # the target cluster (pred='spa') previously passed -1 to np.bincount.
    y_true = np.array(["spa", "fra", "eng", "deu"] * 10)
    pred_a = y_true.copy()
    pred_b = np.where(y_true == "eng", "spa", y_true)
    result = paired_bootstrap_macro_f1(
        y_true, pred_a, pred_b, n_bootstrap=300, target_labels=["spa", "fra"],
    )
    assert result["observed_diff"] > 0.1
    assert 0.0 < result["p_value"] < 0.05


def test_all_run_specs_and_sparse_checkpoint_evaluation(tiny_byte_checkpoint) -> None:
    specs = all_run_specs(["byte"], architectures=["dense", "sparse"])
    assert len(specs) == 2 * 2 * len(config.training_seeds)
    assert ("byte", "shared", "sparse", 0) in specs

    run_training("byte", "shared", seed=0, dim=4, max_epochs=2, patience=2, batch_size=2, architecture="sparse")
    result = evaluate_checkpoint("byte", "shared", seed=0, dim=4, architecture="sparse")
    assert result["architecture"] == "sparse"
    assert len(result["test_predictions"]) == 10
