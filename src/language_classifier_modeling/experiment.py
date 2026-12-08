"""Unified experiment runner and shared helpers for training, tuning, and
checkpoint loading across both `dense` (`LanguageAutoencoder`) and `sparse`
(`SparseLanguageAutoencoder`) architectures."""

from __future__ import annotations

import itertools
import json
import os
import random
import re
import time
from pathlib import Path

import numpy as np
import torch

from language_classifier_modeling import config
from language_classifier_modeling.dataset import PackedBatchLoader, TokenizedSplit
from language_classifier_modeling.model import BagOfTokensAutoencoderBase, build_autoencoder
from language_classifier_modeling.tokenizers import (
    ByteTokenizer,
    CharNgramTokenizer,
    SentencePieceTokenizer,
)
from language_classifier_modeling.training import fit

TOKENIZER_FILES = {
    "byte": None,
    "bpe": "bpe_4k.model",
    "unigram": "unigram_4k.model",
    "char_ngram": "char_ngram_3_4k.json",
}

SCREENING_SEED = config.training_seeds[0]
SCREEN_MAX_EPOCHS = 15
SCREEN_PATIENCE = 3
MAX_TARGET_ACTIVE_FRAC = 0.50


_run_name_re = re.compile(r"^([a-z_]+?)_(shared|tuned)(_sparse)?_seed(\d+)$")


def format_run_name(
    tokenizer_name: str, arm: str, seed: int, architecture: str = "dense"
) -> str:
    suffix = "_sparse" if architecture == "sparse" else ""
    return f"{tokenizer_name}_{arm}{suffix}_seed{seed}"


def parse_run_name(name: str) -> tuple[str, str, str, int] | None:
    """Parses `<tokenizer>_<arm>[_sparse]_seed<n>` into `(tokenizer, arm, architecture, seed)`."""
    m = _run_name_re.match(name)
    if not m:
        return None
    tokenizer_name, arm, sparse_suffix, seed = m.groups()
    architecture = "sparse" if sparse_suffix else "dense"
    return tokenizer_name, arm, architecture, int(seed)


def checkpoint_path(
    tokenizer_name: str, arm: str, seed: int, architecture: str = "dense"
) -> Path:
    run_name = format_run_name(tokenizer_name, arm, seed, architecture=architecture)
    return config.results_dir / "checkpoints" / f"{run_name}.pt"


def load_tokenizer(name: str):
    if name == "byte":
        return ByteTokenizer()
    if name == "char_ngram":
        return CharNgramTokenizer.load(config.tokenizers_dir / TOKENIZER_FILES[name])
    return SentencePieceTokenizer(config.tokenizers_dir / TOKENIZER_FILES[name])


def load_tokenized_splits(tokenizer_name: str) -> tuple[TokenizedSplit, TokenizedSplit]:
    """Loads `(train_data, val_data)` once so multi-run sweeps reuse them."""
    split_dir = config.tokenized_dir / tokenizer_name
    return TokenizedSplit(split_dir / "train.jsonl"), TokenizedSplit(split_dir / "val.jsonl")


def load_checkpoint_model(
    tokenizer_name: str,
    arm: str,
    seed: int,
    dim: int = 128,
    architecture: str = "dense",
) -> tuple[BagOfTokensAutoencoderBase, object]:
    """Loads tokenizer and checkpoint once with `weights_only=True` and strict
    architecture verification (never silently flips dense <-> sparse)."""
    tokenizer = load_tokenizer(tokenizer_name)
    ckpt = checkpoint_path(tokenizer_name, arm, seed, architecture=architecture)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    has_sparse_keys = "sparse_encoder.weight" in state
    if architecture == "sparse" and not has_sparse_keys:
        raise ValueError(f"Requested architecture='sparse' but {ckpt} lacks sparse_encoder weights")
    if architecture == "dense" and has_sparse_keys:
        raise ValueError(f"Requested architecture='dense' but {ckpt} contains sparse_encoder weights")
    inferred_dim = int(state["embedding.weight"].shape[1]) if "embedding.weight" in state else dim
    model = build_autoencoder(
        architecture, tokenizer.vocab_size, tokenizer.pad_id, dim=inferred_dim
    )
    model.load_state_dict(state)
    model.eval()
    return model, tokenizer


def configure_threads(threads: int | None = None) -> int:
    """Caps PyTorch intra-op threads for concurrent per-tokenizer processes."""
    n = threads if threads is not None else max(1, (os.cpu_count() or 4) // 4)
    torch.set_num_threads(n)
    return n


def grid_configs(architecture: str = "dense") -> list[dict]:
    """Returns the hyperparameter grid list for `dense` or `sparse` tuning."""
    if architecture == "sparse":
        return [
            {"lr": lr, "weight_decay": wd, "sparsity_weight": sw}
            for lr, wd, sw in itertools.product(
                config.sparse_tuned_grid["lr"],
                config.sparse_tuned_grid["weight_decay"],
                config.sparse_tuned_grid["sparsity_weight"],
            )
        ]
    if architecture == "dense":
        return [
            {"lr": lr, "weight_decay": wd}
            for lr, wd in itertools.product(
                config.tuned_grid["lr"], config.tuned_grid["weight_decay"]
            )
        ]
    raise ValueError(f"architecture must be 'dense' or 'sparse', got {architecture!r}")


def select_best_sparse_candidate(
    candidates: list[dict], max_active_frac: float = MAX_TARGET_ACTIVE_FRAC
) -> dict:
    """Selects by validation reconstruction loss among candidates meeting
    `val_active_frac <= max_active_frac`; falls back to lowest `val_recon_loss`
    across all candidates if none meets the sparsity target."""
    sparse_enough = [c for c in candidates if c["val_active_frac"] <= max_active_frac]
    pool = sparse_enough if sparse_enough else candidates
    return min(pool, key=lambda c: c["val_recon_loss"])


def select_best_candidate(
    candidates: list[dict],
    architecture: str = "dense",
    max_active_frac: float = MAX_TARGET_ACTIVE_FRAC,
) -> dict:
    if architecture == "sparse":
        return select_best_sparse_candidate(candidates, max_active_frac=max_active_frac)
    return min(candidates, key=lambda c: c["val_loss"])


def run_training(
    tokenizer_name: str,
    arm: str,
    seed: int,
    dim: int = 128,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    batch_size: int = 256,
    max_epochs: int = config.max_epochs,
    patience: int = config.patience,
    save: bool = True,
    architecture: str = "dense",
    sparsity_weight: float = 0.0,
    train_data: TokenizedSplit | None = None,
    val_data: TokenizedSplit | None = None,
    tokenizer=None,
) -> dict:
    """Trains one `(tokenizer, arm, architecture, seed)` run using zero-padding
    `PackedBatchLoader` and returns its metrics dict."""
    if architecture not in ("dense", "sparse"):
        raise ValueError(f"architecture must be 'dense' or 'sparse', got {architecture!r}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    tokenizer = tokenizer if tokenizer is not None else load_tokenizer(tokenizer_name)
    if train_data is None or val_data is None:
        loaded_train, loaded_val = load_tokenized_splits(tokenizer_name)
        if train_data is None:
            train_data = loaded_train
        if val_data is None:
            val_data = loaded_val

    train_loader = PackedBatchLoader(train_data, batch_size=batch_size, shuffle=True, seed=seed)
    val_loader = PackedBatchLoader(val_data, batch_size=batch_size, shuffle=False, seed=seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_autoencoder(
        architecture,
        tokenizer.vocab_size,
        tokenizer.pad_id,
        dim=dim,
        sparsity_weight=sparsity_weight,
    )

    start = time.time()
    result = fit(
        model, train_loader, val_loader, device,
        lr=lr, weight_decay=weight_decay, max_epochs=max_epochs, patience=patience,
    )
    runtime = time.time() - start

    metrics = {
        "tokenizer": tokenizer_name,
        "arm": arm,
        "seed": seed,
        "architecture": architecture,
        "dim": dim,
        "lr": lr,
        "weight_decay": weight_decay,
        "sparsity_weight": sparsity_weight,
        "batch_size": batch_size,
        "patience": patience,
        "max_epochs": max_epochs,
        "best_epoch": result.best_epoch,
        "best_val_loss": result.best_val_loss,
        "best_val_recon_loss": result.best_val_recon_loss,
        "best_val_active_frac": result.best_val_active_frac,
        "epochs_run": len(result.history),
        "total_runtime_seconds": runtime,
        "seconds_per_epoch": runtime / len(result.history),
        "history": result.history,
    }

    if save:
        run_name = format_run_name(tokenizer_name, arm, seed, architecture=architecture)
        ckpt_path = checkpoint_path(tokenizer_name, arm, seed, architecture=architecture)
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(result.best_state, ckpt_path)

        config.results_dir.mkdir(parents=True, exist_ok=True)
        metrics_path = config.results_dir / f"train_{run_name}.json"
        with metrics_path.open("w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2)

        metrics["checkpoint_path"] = str(ckpt_path)
        metrics["metrics_path"] = str(metrics_path)

    return metrics
