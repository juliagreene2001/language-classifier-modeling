"""Step 7c: CLI wrapper to train one autoencoder run (dense or sparse).

Usage:
    python scripts/train.py --tokenizer byte --arm shared --seed 0
    python scripts/train.py --tokenizer byte --architecture sparse --arm shared --seed 0
"""

from __future__ import annotations

import argparse

from language_classifier_modeling import config
from language_classifier_modeling.experiment import TOKENIZER_FILES, run_training


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", required=True, choices=list(TOKENIZER_FILES))
    parser.add_argument("--arm", default="shared", help="output filename label, e.g. 'shared' or 'tuned'")
    parser.add_argument("--architecture", default="dense", choices=["dense", "sparse"])
    parser.add_argument("--dim", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument(
        "--sparsity-weight",
        type=float,
        default=None,
        help="L1 weight for sparse AE (defaults to config.sparse_shared_arm['sparsity_weight'] for sparse, 0.0 for dense)",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-epochs", type=int, default=config.max_epochs)
    parser.add_argument("--patience", type=int, default=config.patience)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    sparsity_weight = (
        args.sparsity_weight
        if args.sparsity_weight is not None
        else (config.sparse_shared_arm["sparsity_weight"] if args.architecture == "sparse" else 0.0)
    )
    metrics = run_training(
        args.tokenizer, args.arm, args.seed,
        dim=args.dim, lr=args.lr, weight_decay=args.weight_decay,
        batch_size=args.batch_size, max_epochs=args.max_epochs, patience=args.patience,
        architecture=args.architecture, sparsity_weight=sparsity_weight,
    )
    print(f"wrote {metrics['checkpoint_path']}")
    print(f"wrote {metrics['metrics_path']}")
    print(f"best epoch {metrics['best_epoch']}, val loss {metrics['best_val_loss']:.4f}, "
          f"{metrics['epochs_run']} epochs in {metrics['total_runtime_seconds']:.1f}s")


if __name__ == "__main__":
    main()
