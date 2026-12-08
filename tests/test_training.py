"""Unit tests for EarlyStopping and fit() plumbing -- tiny synthetic data,
few epochs, only to verify the mechanics (not a real training run; step 7's
actual runs happen via scripts/train.py)."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader

from language_classifier_modeling.dataset import make_collate_fn
from language_classifier_modeling.model import LanguageAutoencoder
from language_classifier_modeling.training import EarlyStopping, fit


def test_early_stopping_tracks_best_and_signals_stop_after_patience() -> None:
    model = LanguageAutoencoder(vocab_size=5, pad_id=0, dim=4)
    stopper = EarlyStopping(patience=2)

    assert stopper.step(1.0, model) is False  # improves (inf -> 1.0)
    assert stopper.best_loss == 1.0
    assert stopper.step(0.5, model) is False  # improves
    assert stopper.best_loss == 0.5
    assert stopper.step(0.6, model) is False  # worse, 1st strike
    assert stopper.step(0.7, model) is True  # worse, 2nd strike -> patience exhausted
    assert stopper.best_loss == 0.5  # unaffected by the two worse epochs


def test_early_stopping_best_state_is_a_snapshot_not_a_live_reference() -> None:
    model = LanguageAutoencoder(vocab_size=5, pad_id=0, dim=4)
    stopper = EarlyStopping(patience=1)
    stopper.step(1.0, model)
    snapshot = {k: v.clone() for k, v in stopper.best_state.items()}

    with torch.no_grad():
        for param in model.parameters():
            param.add_(1.0)

    for key, value in stopper.best_state.items():
        assert torch.equal(value, snapshot[key])


def tiny_loaders(vocab_size: int = 10, pad_id: int = 0):
    rows = [([1, 2, 3], "eng"), ([2, 2, 4], "eng"), ([5, 6], "spa"), ([6, 6, 6], "spa")]
    collate = make_collate_fn(pad_id)
    loader = DataLoader(rows, batch_size=2, shuffle=False, collate_fn=collate)
    return loader


def test_fit_runs_and_returns_a_best_checkpoint_at_or_before_the_last_epoch() -> None:
    model = LanguageAutoencoder(vocab_size=10, pad_id=0, dim=4)
    train_loader = tiny_loaders()
    val_loader = tiny_loaders()
    device = torch.device("cpu")

    result = fit(model, train_loader, val_loader, device, max_epochs=5, patience=2)

    assert len(result.history) <= 5
    assert result.best_epoch <= len(result.history)
    assert result.best_state is not None
    assert result.best_val_loss == min(h["val_loss"] for h in result.history)


def test_fit_reduces_training_loss_over_epochs() -> None:
    torch.manual_seed(0)
    model = LanguageAutoencoder(vocab_size=10, pad_id=0, dim=4)
    train_loader = tiny_loaders()
    val_loader = tiny_loaders()
    device = torch.device("cpu")

    result = fit(model, train_loader, val_loader, device, max_epochs=10, patience=10, lr=1e-2)

    assert result.history[-1]["train_loss"] < result.history[0]["train_loss"]


def test_early_stopping_ignores_non_finite_losses_and_tracks_exact_epoch() -> None:
    model = LanguageAutoencoder(vocab_size=5, pad_id=0, dim=4)
    stopper = EarlyStopping(patience=2)

    assert stopper.step(float("nan"), model, epoch=1) is False
    assert stopper.best_state is None
    assert stopper.step(1.2, model, epoch=2, val_recon_loss=1.0, val_active_frac=0.4) is False
    assert stopper.best_epoch == 2
    assert stopper.best_val_recon_loss == 1.0
    assert stopper.best_val_active_frac == 0.4
    assert stopper.step(float("nan"), model, epoch=3) is False
    assert stopper.step(float("inf"), model, epoch=4) is True
    assert stopper.best_epoch == 2


def test_fit_trains_sparse_autoencoder_and_exempts_embeddings_from_weight_decay() -> None:
    from language_classifier_modeling.model import SparseLanguageAutoencoder
    from language_classifier_modeling.training import _build_optimizer

    torch.manual_seed(0)
    model = SparseLanguageAutoencoder(vocab_size=10, pad_id=1, dim=4, sparsity_weight=1e-3)
    opt = _build_optimizer(model, lr=1e-2, weight_decay=1e-4)
    assert opt.param_groups[0]["weight_decay"] == 1e-4
    assert opt.param_groups[1]["weight_decay"] == 0.0
    no_decay_ids = {id(p) for p in opt.param_groups[1]["params"]}
    assert id(model.embedding.weight) in no_decay_ids
    assert id(model.decoder.bias) in no_decay_ids

    loader = tiny_loaders(pad_id=1)
    result = fit(model, loader, loader, torch.device("cpu"), max_epochs=6, patience=6, lr=1e-2)
    assert result.best_state is not None
    assert 0.0 <= result.best_val_active_frac <= 1.0
