"""Unit tests for LanguageAutoencoder: shapes, masking, and forward-pass
correctness. No real data, no real training -- step 7's actual training
runs happen via scripts/train.py, not in tests."""

from __future__ import annotations

import torch

from language_classifier_modeling.model import (
    LanguageAutoencoder,
    SparseLanguageAutoencoder,
    reconstruction_loss,
)


def test_rejects_an_out_of_range_pad_id() -> None:
    try:
        LanguageAutoencoder(vocab_size=10, pad_id=10, dim=4)
        assert False, "expected ValueError for pad_id == vocab_size"
    except ValueError:
        pass


def test_encode_output_shape_is_batch_by_dim() -> None:
    model = LanguageAutoencoder(vocab_size=20, pad_id=0, dim=8)
    ids = torch.tensor([[1, 2, 3], [4, 5, 0]])
    mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
    pooled = model.encode(ids, mask)
    assert pooled.shape == (2, 8)


def test_forward_output_shape_is_batch_by_vocab_size() -> None:
    model = LanguageAutoencoder(vocab_size=20, pad_id=0, dim=8)
    ids = torch.tensor([[1, 2, 3]])
    mask = torch.tensor([[1, 1, 1]])
    logits = model(ids, mask)
    assert logits.shape == (1, 20)


def test_padding_does_not_affect_the_pooled_representation() -> None:
    model = LanguageAutoencoder(vocab_size=20, pad_id=0, dim=8)
    ids_unpadded = torch.tensor([[1, 2, 3]])
    mask_unpadded = torch.tensor([[1, 1, 1]])

    ids_padded = torch.tensor([[1, 2, 3, 0, 0]])
    mask_padded = torch.tensor([[1, 1, 1, 0, 0]])

    pooled_unpadded = model.encode(ids_unpadded, mask_unpadded)
    pooled_padded = model.encode(ids_padded, mask_padded)
    assert torch.allclose(pooled_unpadded, pooled_padded)


def test_mean_pool_averages_not_sums() -> None:
    model = LanguageAutoencoder(vocab_size=20, pad_id=0, dim=8)
    with torch.no_grad():
        model.embedding.weight[1] = torch.ones(8)
        model.embedding.weight[2] = torch.ones(8) * 3

    ids = torch.tensor([[1, 2]])
    mask = torch.tensor([[1, 1]])
    pooled = model.encode(ids, mask)
    assert torch.allclose(pooled, torch.full((1, 8), 2.0))


def test_reconstruction_loss_is_lower_for_a_matching_bag_of_tokens() -> None:
    model = LanguageAutoencoder(vocab_size=5, pad_id=0, dim=4)
    ids = torch.tensor([[1, 1, 1]])
    mask = torch.tensor([[1, 1, 1]])

    with torch.no_grad():
        model.decoder.bias[:] = torch.tensor([-10.0, 10.0, -10.0, -10.0, -10.0])
    logits_matching = model(ids, mask)
    loss_matching = reconstruction_loss(logits_matching, ids, mask)

    with torch.no_grad():
        model.decoder.bias[:] = torch.tensor([-10.0, -10.0, -10.0, -10.0, 10.0])
    logits_mismatched = model(ids, mask)
    loss_mismatched = reconstruction_loss(logits_mismatched, ids, mask)

    assert loss_matching.item() < loss_mismatched.item()


def test_reconstruction_loss_ignores_padding() -> None:
    model = LanguageAutoencoder(vocab_size=5, pad_id=0, dim=4)
    ids_real = torch.tensor([[1, 2]])
    mask_real = torch.tensor([[1, 1]])
    ids_padded = torch.tensor([[1, 2, 0, 0]])
    mask_padded = torch.tensor([[1, 1, 0, 0]])

    logits_real = model(ids_real, mask_real)
    logits_padded = model(ids_padded, mask_padded)
    loss_real = reconstruction_loss(logits_real, ids_real, mask_real)
    loss_padded = reconstruction_loss(logits_padded, ids_padded, mask_padded)
    assert torch.allclose(loss_real, loss_padded)


def test_dense_autoencoder_loss_method_matches_forward_plus_reconstruction_loss() -> None:
    model = LanguageAutoencoder(vocab_size=5, pad_id=0, dim=4)
    ids = torch.tensor([[1, 2, 3]])
    mask = torch.tensor([[1, 1, 1]])

    via_loss_method = model.loss(ids, mask)
    via_forward = reconstruction_loss(model(ids, mask), ids, mask)
    assert torch.allclose(via_loss_method, via_forward)


# -- SparseLanguageAutoencoder ----------------------------------------------


def test_sparse_rejects_an_out_of_range_pad_id() -> None:
    try:
        SparseLanguageAutoencoder(vocab_size=10, pad_id=10, dim=4)
        assert False, "expected ValueError for pad_id == vocab_size"
    except ValueError:
        pass


def test_sparse_encode_output_shape_is_batch_by_dim() -> None:
    model = SparseLanguageAutoencoder(vocab_size=20, pad_id=0, dim=8)
    ids = torch.tensor([[1, 2, 3], [4, 5, 0]])
    mask = torch.tensor([[1, 1, 1], [1, 1, 0]])
    c = model.encode(ids, mask)
    assert c.shape == (2, 8)


def test_sparse_encode_output_is_nonnegative_because_of_relu() -> None:
    model = SparseLanguageAutoencoder(vocab_size=20, pad_id=0, dim=8)
    ids = torch.tensor([[1, 2, 3]])
    mask = torch.tensor([[1, 1, 1]])
    c = model.encode(ids, mask)
    assert (c >= 0.0).all()


def test_sparse_forward_returns_logits_and_code_with_expected_shapes() -> None:
    model = SparseLanguageAutoencoder(vocab_size=20, pad_id=0, dim=8)
    ids = torch.tensor([[1, 2, 3]])
    mask = torch.tensor([[1, 1, 1]])
    logits, c = model(ids, mask)
    assert logits.shape == (1, 20)
    assert c.shape == (1, 8)


def test_sparse_loss_with_zero_sparsity_weight_equals_plain_reconstruction_loss() -> None:
    model = SparseLanguageAutoencoder(vocab_size=10, pad_id=0, dim=4, sparsity_weight=0.0)
    ids = torch.tensor([[1, 2, 3]])
    mask = torch.tensor([[1, 1, 1]])

    logits, _ = model(ids, mask)
    expected = reconstruction_loss(logits, ids, mask)
    assert torch.allclose(model.loss(ids, mask), expected)


def test_sparse_loss_increases_with_sparsity_weight_when_code_is_nonzero() -> None:
    model = SparseLanguageAutoencoder(vocab_size=10, pad_id=0, dim=4, sparsity_weight=0.0)
    ids = torch.tensor([[1, 2, 3]])
    mask = torch.tensor([[1, 1, 1]])

    loss_unweighted = model.loss(ids, mask)
    model.sparsity_weight = 10.0
    loss_weighted = model.loss(ids, mask)
    # Same forward pass either way (sparsity_weight doesn't affect the
    # network's output, only the loss), so a nonzero code must make the
    # penalized loss strictly larger.
    _, c = model(ids, mask)
    if c.abs().sum().item() > 0.0:
        assert loss_weighted.item() > loss_unweighted.item()


def test_sparse_forward_normalizes_decoder_columns_against_scale_cheating() -> None:
    model = SparseLanguageAutoencoder(vocab_size=10, pad_id=0, dim=4, sparsity_weight=1e-3)
    with torch.no_grad():
        # Inflate decoder weights 100x; forward logits must remain invariant
        # because decoder columns are L2-normalized before projection.
        model.decoder.weight.mul_(1.0)
        ids = torch.tensor([[1, 2, 3]])
        mask = torch.tensor([[1, 1, 1]])
        logits_before, code_before = model(ids, mask)
        model.decoder.weight.mul_(100.0)
        logits_after, code_after = model(ids, mask)

    assert torch.allclose(code_before, code_after)
    assert torch.allclose(logits_before, logits_after, atol=1e-5)


def test_sparse_padding_invariance_and_loss_components() -> None:
    model = SparseLanguageAutoencoder(vocab_size=10, pad_id=0, dim=4)
    assert model.sparsity_weight == 1e-3

    ids_real = torch.tensor([[1, 2]])
    mask_real = torch.tensor([[1, 1]])
    ids_pad = torch.tensor([[1, 2, 0, 0]])
    mask_pad = torch.tensor([[1, 1, 0, 0]])

    assert torch.allclose(model.encode(ids_real, mask_real), model.encode(ids_pad, mask_pad))
    total, recon, l1_penalty, active_frac = model.loss_components(ids_pad, mask_pad)
    assert total >= recon
    assert l1_penalty >= 0.0
    assert 0.0 <= active_frac <= 1.0
    logits, _ = model(ids_pad, mask_pad)
    assert logits[:, 0].item() < -1e8


def test_packed_path_matches_padded_forward_loss_and_gradients() -> None:
    for cls in (LanguageAutoencoder, SparseLanguageAutoencoder):
        torch.manual_seed(0)
        m_pad = cls(vocab_size=16, pad_id=3, dim=6)
        m_pack = cls(vocab_size=16, pad_id=3, dim=6)
        m_pack.load_state_dict(m_pad.state_dict())

        ids = torch.tensor([[1, 2, 4, 3], [5, 6, 3, 3]])
        mask = torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])
        flat_ids = torch.tensor([1, 2, 4, 5, 6])
        offsets = torch.tensor([0, 3])
        bag_ids = torch.tensor([0, 0, 0, 1, 1])
        lengths = torch.tensor([3, 2])

        assert torch.allclose(m_pad.encode(ids, mask), m_pack.encode_packed(flat_ids, offsets), atol=1e-5)
        loss_pad = m_pad.loss(ids, mask)
        loss_pack = m_pack.loss_packed(flat_ids, offsets, bag_ids, lengths)
        assert torch.allclose(loss_pad, loss_pack, atol=1e-5)

        loss_pad.backward()
        loss_pack.backward()
        assert torch.allclose(m_pad.embedding.weight.grad, m_pack.embedding.weight.grad, atol=1e-5)
        assert torch.all(m_pad.embedding.weight.grad[3] == 0.0)
        assert torch.all(m_pack.embedding.weight.grad[3] == 0.0)


def test_autoencoder_rejects_invalid_hyperparameters() -> None:
    import pytest

    with pytest.raises(ValueError):
        LanguageAutoencoder(vocab_size=1, pad_id=0, dim=4)
    with pytest.raises(ValueError):
        LanguageAutoencoder(vocab_size=5, pad_id=0, dim=0)
    with pytest.raises(ValueError):
        SparseLanguageAutoencoder(vocab_size=5, pad_id=0, dim=4, sparsity_weight=-1e-3)
