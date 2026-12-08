"""Unit tests for run_training -- tiny synthetic tokenized data, byte
tokenizer only (no external model file needed), with config.tokenized_dir
and config.results_dir monkeypatched so nothing touches the real
data/tokenized/ or results/ directories. Not a real training run (step 8's
actual shared/tuned arms are run via scripts/run_shared_arm.py and
scripts/tune.py, not in tests)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from language_classifier_modeling import config
from language_classifier_modeling.experiment import run_training


def write_split(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


@pytest.fixture
def tiny_byte_split(tmp_path, monkeypatch) -> Path:
    monkeypatch.setattr(config, "tokenized_dir", tmp_path / "tokenized")
    monkeypatch.setattr(config, "results_dir", tmp_path / "results")

    rows = [
        {"id": 1, "lang": "eng", "ids": [104, 105]},
        {"id": 2, "lang": "spa", "ids": [104, 111, 108, 97]},
        {"id": 3, "lang": "eng", "ids": [98, 121, 101]},
        {"id": 4, "lang": "spa", "ids": [97, 100, 105, 111, 115]},
    ]
    write_split(tmp_path / "tokenized" / "byte" / "train.jsonl", rows)
    write_split(tmp_path / "tokenized" / "byte" / "val.jsonl", rows)
    return tmp_path


def test_run_training_returns_metrics_and_saves_by_default(tiny_byte_split) -> None:
    metrics = run_training("byte", "shared", seed=0, dim=4, max_epochs=2, patience=2, batch_size=2)

    assert metrics["tokenizer"] == "byte"
    assert metrics["arm"] == "shared"
    assert metrics["seed"] == 0
    assert "best_val_loss" in metrics
    assert Path(metrics["checkpoint_path"]).exists()
    assert Path(metrics["metrics_path"]).exists()


def test_run_training_save_false_skips_disk_writes(tiny_byte_split) -> None:
    metrics = run_training(
        "byte", "tuned_screen", seed=0, dim=4, max_epochs=2, patience=2, batch_size=2, save=False,
    )

    assert "checkpoint_path" not in metrics
    assert not (config.results_dir / "checkpoints").exists()


def test_run_training_filenames_include_seed_to_avoid_collisions(tiny_byte_split) -> None:
    run_training("byte", "shared", seed=0, dim=4, max_epochs=1, patience=1, batch_size=2)
    run_training("byte", "shared", seed=1, dim=4, max_epochs=1, patience=1, batch_size=2)

    checkpoint_dir = config.results_dir / "checkpoints"
    assert (checkpoint_dir / "byte_shared_seed0.pt").exists()
    assert (checkpoint_dir / "byte_shared_seed1.pt").exists()


def test_run_training_metrics_file_round_trips_as_json(tiny_byte_split) -> None:
    metrics = run_training("byte", "shared", seed=0, dim=4, max_epochs=1, patience=1, batch_size=2)

    with open(metrics["metrics_path"], encoding="utf-8") as f:
        saved = json.load(f)
    assert saved["best_val_loss"] == metrics["best_val_loss"]
    assert saved["history"] == metrics["history"]


def test_run_training_supports_sparse_architecture_and_separate_checkpoint_names(tiny_byte_split) -> None:
    metrics = run_training(
        "byte", "shared", seed=0, dim=4, max_epochs=2, patience=2, batch_size=2,
        architecture="sparse", sparsity_weight=1e-3,
    )

    assert metrics["architecture"] == "sparse"
    assert metrics["sparsity_weight"] == 1e-3
    assert "best_val_recon_loss" in metrics
    assert "best_val_active_frac" in metrics
    assert Path(metrics["checkpoint_path"]).name == "byte_shared_sparse_seed0.pt"
    assert Path(metrics["metrics_path"]).name == "train_byte_shared_sparse_seed0.json"


def test_run_training_rejects_unknown_architecture(tiny_byte_split) -> None:
    with pytest.raises(ValueError):
        run_training("byte", "shared", seed=0, dim=4, max_epochs=1, save=False, architecture="unknown")


def test_select_best_sparse_candidate_enforces_sparsity_constraint() -> None:
    from language_classifier_modeling.experiment import select_best_sparse_candidate

    candidates = [
        {"lr": 1e-3, "weight_decay": 0.0, "sparsity_weight": 0.0, "val_recon_loss": 2.0, "val_active_frac": 0.90},
        {"lr": 3e-3, "weight_decay": 0.0, "sparsity_weight": 1e-3, "val_recon_loss": 2.1, "val_active_frac": 0.35},
        {"lr": 1e-2, "weight_decay": 0.0, "sparsity_weight": 3e-3, "val_recon_loss": 2.3, "val_active_frac": 0.25},
    ]
    winner = select_best_sparse_candidate(candidates, max_active_frac=0.50)
    assert winner["sparsity_weight"] == 1e-3
    assert winner["val_recon_loss"] == 2.1


def test_parse_run_name_and_latin_script_completeness() -> None:
    from language_classifier_modeling.experiment import format_run_name, parse_run_name

    for tok in ("byte", "bpe", "unigram", "char_ngram"):
        for arm in ("shared", "tuned"):
            for arch in ("dense", "sparse"):
                name = format_run_name(tok, arm, 2, architecture=arch)
                assert parse_run_name(name) == (tok, arm, arch, 2)
    assert parse_run_name("byte_nmf") is None

    # Every pure-Latin language in expected_script_keywords belongs in latin_script
    pure_latin = {lang for lang, sc in config.expected_script_keywords.items() if sc == ("LATIN",)}
    assert set(config.latin_script) == pure_latin
