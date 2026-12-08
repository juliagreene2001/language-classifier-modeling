"""Architecture-agnostic training loop and early stopping (step 7b/7c).

Supports both `PackedBatchLoader` (zero-padding `F.embedding_bag` batches) and
standard 2D padded `DataLoader`s, and both `LanguageAutoencoder` and
`SparseLanguageAutoencoder`. Validation loss (never the language label) drives
early stopping and best-checkpoint selection.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable

import torch
from torch import nn


@dataclass
class EarlyStopping:
    """Tracks the best finite validation loss alongside its exact epoch,
    reconstruction loss, active fraction, and detached state snapshot so
    `best_state` and summary metrics can never desync (even on NaN/inf)."""

    patience: int = 5
    best_loss: float = float("inf")
    best_epoch: int = 0
    best_val_recon_loss: float = float("inf")
    best_val_active_frac: float = 1.0
    best_state: dict | None = field(default=None, repr=False)
    epochs_without_improvement: int = 0

    def step(
        self,
        val_loss: float,
        model: nn.Module,
        *,
        epoch: int | None = None,
        val_recon_loss: float | None = None,
        val_active_frac: float | None = None,
    ) -> bool:
        """Call once per epoch. Returns True once `patience` consecutive epochs
        pass without a finite improvement."""
        if math.isfinite(val_loss) and val_loss < self.best_loss:
            self.best_loss = float(val_loss)
            self.best_epoch = epoch if epoch is not None else self.best_epoch + 1
            self.best_val_recon_loss = float(val_loss if val_recon_loss is None else val_recon_loss)
            self.best_val_active_frac = float(1.0 if val_active_frac is None else val_active_frac)
            self.best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            self.epochs_without_improvement = 0
        else:
            self.epochs_without_improvement += 1
        return self.epochs_without_improvement >= self.patience


def _epoch_metrics(
    model: nn.Module,
    loader: Iterable[dict],
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float, float]:
    """One pass over `loader`, returning `(mean_loss, mean_recon_loss, mean_active_frac)`."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = torch.zeros((), device=device, dtype=torch.float64)
    total_recon = torch.zeros((), device=device, dtype=torch.float64)
    total_active = torch.zeros((), device=device, dtype=torch.float64)
    total_sentences = 0

    ctx = torch.enable_grad() if is_train else torch.inference_mode()
    with ctx:
        for batch in loader:
            if "flat_ids" in batch:
                flat_ids = batch["flat_ids"].to(device, non_blocking=True)
                offsets = batch["offsets"].to(device, non_blocking=True)
                bag_ids = batch["bag_ids"].to(device, non_blocking=True)
                lengths = batch["lengths"].to(device, non_blocking=True)
                batch_size = int(lengths.size(0))
                if hasattr(model, "loss_components_packed"):
                    loss, recon, _, active_frac = model.loss_components_packed(
                        flat_ids, offsets, bag_ids, lengths
                    )
                else:
                    loss = model.loss_packed(flat_ids, offsets, bag_ids, lengths)
                    recon, active_frac = loss, loss.new_ones(())
            else:
                ids = batch["ids"].to(device, non_blocking=True)
                mask = batch["mask"].to(device, non_blocking=True)
                batch_size = int(ids.size(0))
                if hasattr(model, "loss_components"):
                    loss, recon, _, active_frac = model.loss_components(ids, mask)
                else:
                    loss = model.loss(ids, mask)
                    recon, active_frac = loss, loss.new_ones(())

            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

            total_loss += loss.detach().to(torch.float64) * batch_size
            total_recon += recon.detach().to(torch.float64) * batch_size
            total_active += active_frac.detach().to(torch.float64) * batch_size
            total_sentences += batch_size

    if total_sentences == 0:
        raise ValueError("loader yielded 0 sentences")
    return (
        (total_loss / total_sentences).item(),
        (total_recon / total_sentences).item(),
        (total_active / total_sentences).item(),
    )


def run_epoch(
    model: nn.Module,
    loader: Iterable[dict],
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> float:
    """One pass over `loader`, returning sentence-weighted mean loss."""
    mean_loss, _, _ = _epoch_metrics(model, loader, device, optimizer)
    return mean_loss


@dataclass
class FitResult:
    history: list[dict]
    best_val_loss: float
    best_epoch: int
    best_state: dict
    best_val_recon_loss: float = float("inf")
    best_val_active_frac: float = 1.0


def _build_optimizer(model: nn.Module, lr: float, weight_decay: float) -> torch.optim.Optimizer:
    """Decoupled AdamW exempting embedding tables and biases from weight decay."""
    decay_params = []
    no_decay_params = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if "embedding" in name or name.endswith(".bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr)


def fit(
    model: nn.Module,
    train_loader: Iterable[dict],
    val_loader: Iterable[dict],
    device: torch.device,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    max_epochs: int = 60,
    patience: int = 5,
) -> FitResult:
    """Trains `model` with early stopping on validation loss."""
    if max_epochs < 1:
        raise ValueError(f"max_epochs must be >= 1, got {max_epochs}")
    model.to(device)
    optimizer = _build_optimizer(model, lr=lr, weight_decay=weight_decay)
    early_stopping = EarlyStopping(patience=patience)
    history: list[dict] = []

    for epoch in range(1, max_epochs + 1):
        train_loss, train_recon, _ = _epoch_metrics(model, train_loader, device, optimizer)
        val_loss, val_recon, val_active = _epoch_metrics(model, val_loader, device, optimizer=None)
        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_recon_loss": train_recon,
            "val_loss": val_loss,
            "val_recon_loss": val_recon,
            "val_active_frac": val_active,
        })

        if early_stopping.step(
            val_loss,
            model,
            epoch=epoch,
            val_recon_loss=val_recon,
            val_active_frac=val_active,
        ):
            break

    if early_stopping.best_state is None:
        raise RuntimeError(
            "Training produced no finite validation loss; refusing to return an empty checkpoint."
        )

    return FitResult(
        history=history,
        best_val_loss=early_stopping.best_loss,
        best_epoch=early_stopping.best_epoch,
        best_state=early_stopping.best_state,
        best_val_recon_loss=early_stopping.best_val_recon_loss,
        best_val_active_frac=early_stopping.best_val_active_frac,
    )
