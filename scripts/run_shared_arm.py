"""Step 8a: train all 4 tokenizers under the shared hyperparameter arm across
`config.training_seeds` for either `--architecture dense` or `--architecture sparse`.

Usage:
    python scripts/run_shared_arm.py --architecture dense
    python scripts/run_shared_arm.py --architecture sparse --tokenizer bpe
"""

from __future__ import annotations

import argparse

from language_classifier_modeling import config
from language_classifier_modeling.experiment import (
    TOKENIZER_FILES,
    configure_threads,
    load_tokenized_splits,
    load_tokenizer,
    run_training,
)


def run_one(tokenizer_name: str, architecture: str = "dense") -> None:
    arm_cfg = config.sparse_shared_arm if architecture == "sparse" else config.shared_arm
    train_data, val_data = load_tokenized_splits(tokenizer_name)
    tokenizer = load_tokenizer(tokenizer_name)
    for seed in config.training_seeds:
        metrics = run_training(
            tokenizer_name,
            "shared",
            seed,
            architecture=architecture,
            dim=arm_cfg["dim"],
            lr=arm_cfg["lr"],
            weight_decay=arm_cfg["weight_decay"],
            sparsity_weight=arm_cfg.get("sparsity_weight", 0.0),
            max_epochs=config.max_epochs,
            patience=config.patience,
            train_data=train_data,
            val_data=val_data,
            tokenizer=tokenizer,
        )
        extra = (
            f" (recon={metrics['best_val_recon_loss']:.4f}, active={metrics['best_val_active_frac']:.3f})"
            if architecture == "sparse"
            else ""
        )
        print(
            f"{tokenizer_name} shared {architecture} seed={seed}: "
            f"val_loss={metrics['best_val_loss']:.4f}{extra} "
            f"({metrics['epochs_run']} epochs, {metrics['total_runtime_seconds']:.1f}s)"
        )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=["dense", "sparse"], default="dense")
    parser.add_argument("--tokenizer", choices=list(TOKENIZER_FILES), default=None)
    parser.add_argument("--threads", type=int, default=None)
    args = parser.parse_args(argv)

    if args.tokenizer is not None:
        configure_threads(args.threads)
        run_one(args.tokenizer, architecture=args.architecture)
        return

    for tokenizer_name in TOKENIZER_FILES:
        run_one(tokenizer_name, architecture=args.architecture)


if __name__ == "__main__":
    main()
