"""Step 8b: unsupervised hyperparameter grid search + 3-seed retraining for
either `--architecture dense` or `--architecture sparse`.

Usage:
    python scripts/tune.py --architecture dense
    python scripts/tune.py --architecture sparse --tokenizer bpe
    python scripts/tune.py --architecture sparse --merge
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from language_classifier_modeling import config
from language_classifier_modeling.experiment import (
    MAX_TARGET_ACTIVE_FRAC,
    SCREEN_MAX_EPOCHS,
    SCREEN_PATIENCE,
    SCREENING_SEED,
    TOKENIZER_FILES,
    configure_threads,
    grid_configs,
    load_tokenized_splits,
    load_tokenizer,
    run_training,
    select_best_candidate,
)


def _log_path(architecture: str, tokenizer_name: str | None = None) -> Path:
    prefix = "hyperparameter_tuning_sparse" if architecture == "sparse" else "hyperparameter_tuning"
    suffix = f"_{tokenizer_name}" if tokenizer_name else ""
    return config.results_dir / f"{prefix}{suffix}.json"


def tune_one(tokenizer_name: str, architecture: str = "dense") -> dict:
    arm_cfg = config.sparse_shared_arm if architecture == "sparse" else config.shared_arm
    train_data, val_data = load_tokenized_splits(tokenizer_name)
    tokenizer = load_tokenizer(tokenizer_name)

    candidates = []
    for grid_config in grid_configs(architecture):
        metrics = run_training(
            tokenizer_name,
            "tuned_screen",
            SCREENING_SEED,
            architecture=architecture,
            dim=arm_cfg["dim"],
            max_epochs=SCREEN_MAX_EPOCHS,
            patience=SCREEN_PATIENCE,
            save=False,
            train_data=train_data,
            val_data=val_data,
            tokenizer=tokenizer,
            **grid_config,
        )
        entry = {**grid_config, "val_loss": metrics["best_val_loss"]}
        if architecture == "sparse":
            entry["val_recon_loss"] = metrics["best_val_recon_loss"]
            entry["val_active_frac"] = metrics["best_val_active_frac"]
            print(
                f"{tokenizer_name} sparse lr={grid_config['lr']} wd={grid_config['weight_decay']} "
                f"sw={grid_config['sparsity_weight']}: recon={entry['val_recon_loss']:.4f} "
                f"active={entry['val_active_frac']:.3f}"
            )
        else:
            print(
                f"{tokenizer_name} lr={grid_config['lr']} wd={grid_config['weight_decay']}: "
                f"val_loss={entry['val_loss']:.4f}"
            )
        candidates.append(entry)

    best = select_best_candidate(candidates, architecture=architecture, max_active_frac=MAX_TARGET_ACTIVE_FRAC)
    print(f"{tokenizer_name} {architecture} best: {best}")

    for seed in config.training_seeds:
        metrics = run_training(
            tokenizer_name,
            "tuned",
            seed,
            architecture=architecture,
            dim=arm_cfg["dim"],
            lr=best["lr"],
            weight_decay=best["weight_decay"],
            sparsity_weight=best.get("sparsity_weight", 0.0),
            max_epochs=config.max_epochs,
            patience=config.patience,
            train_data=train_data,
            val_data=val_data,
            tokenizer=tokenizer,
        )
        print(f"{tokenizer_name} tuned {architecture} seed={seed}: val_loss={metrics['best_val_loss']:.4f}")

    return {"candidates": candidates, "best": best}


def merge_logs(architecture: str = "dense") -> None:
    log = {
        "architecture": architecture,
        "screening_seed": SCREENING_SEED,
        "grid": grid_configs(architecture),
        "methods": {},
    }
    if architecture == "sparse":
        log["selection_criterion"] = f"min val_recon_loss subject to val_active_frac <= {MAX_TARGET_ACTIVE_FRAC}"
    for tokenizer_name in TOKENIZER_FILES:
        with _log_path(architecture, tokenizer_name).open(encoding="utf-8") as f:
            log["methods"][tokenizer_name] = json.load(f)

    out_path = _log_path(architecture)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(f"wrote {out_path}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=["dense", "sparse"], default="dense")
    parser.add_argument("--tokenizer", choices=list(TOKENIZER_FILES), default=None)
    parser.add_argument("--merge", action="store_true")
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args(argv)

    config.results_dir.mkdir(parents=True, exist_ok=True)

    if args.merge:
        merge_logs(args.architecture)
        return

    if args.tokenizer is not None:
        configure_threads(args.threads)
        result = tune_one(args.tokenizer, architecture=args.architecture)
        out_path = _log_path(args.architecture, args.tokenizer)
        with out_path.open("w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
        print(f"wrote {out_path}")
        return

    log = {
        "architecture": args.architecture,
        "screening_seed": SCREENING_SEED,
        "grid": grid_configs(args.architecture),
        "methods": {},
    }
    if args.architecture == "sparse":
        log["selection_criterion"] = f"min val_recon_loss subject to val_active_frac <= {MAX_TARGET_ACTIVE_FRAC}"
    for tokenizer_name in TOKENIZER_FILES:
        log["methods"][tokenizer_name] = tune_one(tokenizer_name, architecture=args.architecture)

    out_path = _log_path(args.architecture)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(log, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
