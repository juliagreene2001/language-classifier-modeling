"""Two bag-of-tokens autoencoder architectures (see docs/METHODOLOGY.md,
"Scope: model capacity"), both trained solely to reconstruct each sentence's
bag of tokens, never on the language label.

Both share `BagOfTokensAutoencoderBase` (`Embedding(V, d)` -> length-normalized
mean pool -> linear decoder `Linear(d, V)`) and support both:
- **Packed 1D inputs** (`flat_ids`, `offsets`, `bag_ids`, `lengths`) via
  `F.embedding_bag(..., mode="mean")` and exact `logsumexp` cross-entropy
  (zero padding waste, ~1.5-4x faster on variable-length text), and
- **2D padded inputs** (`ids`, `mask`) as a clean compatibility path.

Both paths share the exact same `nn.Embedding` / `nn.Linear` `state_dict` keys.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def _masked_mean_pool(embedding: nn.Embedding, ids: Tensor, mask: Tensor) -> Tensor:
    """Length-normalized mean pooling over real (non-pad) tokens (2D padded path)."""
    embedded = embedding(ids)  # [batch, seq, dim]
    mask_f = mask.unsqueeze(-1).to(embedded.dtype)  # [batch, seq, 1]
    summed = (embedded * mask_f).sum(dim=1)  # [batch, dim]
    lengths = mask_f.sum(dim=1).clamp(min=1.0)  # [batch, 1]
    return summed / lengths


def reconstruction_loss(
    logits: Tensor, ids: Tensor, mask: Tensor, pad_id: int | None = None
) -> Tensor:
    """Mean per-token negative log-likelihood of each sentence's bag of tokens
    under the shared-softmax reconstruction, averaged equally per sentence
    (2D padded path)."""
    log_probs = torch.log_softmax(logits, dim=-1)  # [batch, vocab]
    mask_b = mask.bool()
    safe_idx = 1 if pad_id == 0 and logits.size(1) > 1 else 0
    safe_ids = ids.masked_fill(~mask_b, safe_idx)
    token_log_probs = log_probs.gather(1, safe_ids)  # [batch, seq]
    masked_log_probs = token_log_probs.masked_fill(~mask_b, 0.0)
    lengths = mask_b.sum(dim=1, dtype=logits.dtype).clamp(min=1.0)
    per_sentence = -masked_log_probs.sum(dim=1) / lengths
    return per_sentence.mean()


def reconstruction_loss_packed(
    logits: Tensor, flat_ids: Tensor, bag_ids: Tensor, lengths: Tensor
) -> Tensor:
    """Exact algebraic bag-of-tokens cross-entropy on packed 1D sequences
    (zero `[B, V]` `log_probs` allocation and zero `[B, L]` padding/gather):

        L = (1/B) * sum_i [1[L_i > 0] * logsumexp(z_i)]
            - (1/B) * sum_k [(1 / L_{bag(k)}) * z_{bag(k), tok(k)}]

    Mathematically identical to `reconstruction_loss` up to float32 rounding.
    """
    batch_size = logits.size(0)
    if batch_size == 0:
        return logits.new_zeros(())
    non_empty = (lengths > 0).to(logits.dtype)
    lse = torch.logsumexp(logits, dim=-1) * non_empty  # [B]
    if flat_ids.numel() == 0:
        return lse.mean()
    flat_idx = bag_ids * logits.size(1) + flat_ids
    inv_lengths = (1.0 / lengths.to(logits.dtype).clamp(min=1.0))[bag_ids]
    pos_term = (logits.reshape(-1).index_select(0, flat_idx) * inv_lengths).sum() / batch_size
    return lse.mean() - pos_term


class BagOfTokensAutoencoderBase(nn.Module):
    """Shared backbone for dense and sparse bag-of-tokens autoencoders."""

    def __init__(self, vocab_size: int, pad_id: int, dim: int = 128):
        super().__init__()
        if vocab_size < 2:
            raise ValueError(f"vocab_size must be >= 2, got {vocab_size}")
        if dim < 1:
            raise ValueError(f"dim must be >= 1, got {dim}")
        if not 0 <= pad_id < vocab_size:
            raise ValueError(f"pad_id={pad_id} must be a valid index into vocab_size={vocab_size}")
        self.vocab_size = vocab_size
        self.pad_id = pad_id
        self.dim = dim
        self.embedding = nn.Embedding(vocab_size, dim, padding_idx=pad_id)
        self.decoder = nn.Linear(dim, vocab_size)

    def pool(self, ids: Tensor, mask: Tensor) -> Tensor:
        """Masked mean-pool over 2D padded `(ids, mask)`."""
        return _masked_mean_pool(self.embedding, ids, mask)

    def pool_packed(self, flat_ids: Tensor, offsets: Tensor) -> Tensor:
        """Zero-padding mean-pool over 1D packed `(flat_ids, offsets)` via
        `F.embedding_bag(..., mode='mean')` using `self.embedding.weight`."""
        return F.embedding_bag(flat_ids, self.embedding.weight, offsets, mode="mean")

    def _decode(self, h: Tensor, *, normalize_columns: bool = False) -> Tensor:
        if normalize_columns:
            w = F.normalize(self.decoder.weight, p=2, dim=0, eps=1e-8)
            logits = F.linear(h, w, self.decoder.bias)
        else:
            logits = self.decoder(h)
        pad_mask = torch.arange(self.vocab_size, device=logits.device) == self.pad_id
        mask_val = -1e9 if logits.dtype in (torch.float32, torch.float64) else torch.finfo(logits.dtype).min
        return logits.masked_fill(pad_mask, mask_val)

    def loss(self, ids: Tensor, mask: Tensor) -> Tensor:
        total, _, _, _ = self.loss_components(ids, mask)
        return total

    def loss_packed(self, flat_ids: Tensor, offsets: Tensor, bag_ids: Tensor, lengths: Tensor) -> Tensor:
        total, _, _, _ = self.loss_components_packed(flat_ids, offsets, bag_ids, lengths)
        return total


class LanguageAutoencoder(BagOfTokensAutoencoderBase):
    """Dense rank-d log-linear bag-of-tokens autoencoder:
    `Embedding(V, d) -> mean-pool -> Linear(d, V) -> shared softmax`."""

    def encode(self, ids: Tensor, mask: Tensor) -> Tensor:
        return self.pool(ids, mask)

    def encode_packed(self, flat_ids: Tensor, offsets: Tensor) -> Tensor:
        return self.pool_packed(flat_ids, offsets)

    def forward(self, ids: Tensor, mask: Tensor) -> Tensor:
        return self._decode(self.encode(ids, mask), normalize_columns=False)

    def loss_components(self, ids: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        recon = reconstruction_loss(self(ids, mask), ids, mask, pad_id=self.pad_id)
        return recon, recon, recon.new_zeros(()), recon.new_ones(())

    def loss_components_packed(
        self, flat_ids: Tensor, offsets: Tensor, bag_ids: Tensor, lengths: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        logits = self._decode(self.encode_packed(flat_ids, offsets), normalize_columns=False)
        recon = reconstruction_loss_packed(logits, flat_ids, bag_ids, lengths)
        return recon, recon, recon.new_zeros(()), recon.new_ones(())


class SparseLanguageAutoencoder(BagOfTokensAutoencoderBase):
    """Sparse bag-of-tokens autoencoder:
    `Embedding(V, d) -> mean-pool -> Linear(d, d) + ReLU -> unit-norm-column
    Linear(d, V) -> shared softmax`, trained with reconstruction loss plus
    `sparsity_weight * mean(||c||_1)` (an Exponential / half-Laplace prior on
    the nonnegative activations). Unit-norm decoder columns block L1 scale-cheating."""

    def __init__(self, vocab_size: int, pad_id: int, dim: int = 128, sparsity_weight: float = 1e-3):
        super().__init__(vocab_size=vocab_size, pad_id=pad_id, dim=dim)
        if not math.isfinite(sparsity_weight) or sparsity_weight < 0.0:
            raise ValueError(f"sparsity_weight must be finite and >= 0, got {sparsity_weight}")
        self.sparsity_weight = sparsity_weight
        self.sparse_encoder = nn.Linear(dim, dim)

    def encode(self, ids: Tensor, mask: Tensor) -> Tensor:
        return torch.relu(self.sparse_encoder(self.pool(ids, mask)))

    def encode_packed(self, flat_ids: Tensor, offsets: Tensor) -> Tensor:
        return torch.relu(self.sparse_encoder(self.pool_packed(flat_ids, offsets)))

    def forward(self, ids: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        c = self.encode(ids, mask)
        logits = self._decode(c, normalize_columns=True)
        return logits, c

    def _sparse_terms(self, recon: Tensor, c: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        sparsity = c.sum(dim=1).mean()
        active_frac = (c > 0).to(c.dtype).mean()
        total = recon + self.sparsity_weight * sparsity
        return total, recon, sparsity, active_frac

    def loss_components(self, ids: Tensor, mask: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        logits, c = self(ids, mask)
        recon = reconstruction_loss(logits, ids, mask, pad_id=self.pad_id)
        return self._sparse_terms(recon, c)

    def loss_components_packed(
        self, flat_ids: Tensor, offsets: Tensor, bag_ids: Tensor, lengths: Tensor
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        c = self.encode_packed(flat_ids, offsets)
        logits = self._decode(c, normalize_columns=True)
        recon = reconstruction_loss_packed(logits, flat_ids, bag_ids, lengths)
        return self._sparse_terms(recon, c)


def build_autoencoder(
    architecture: str,
    vocab_size: int,
    pad_id: int,
    dim: int = 128,
    sparsity_weight: float = 0.0,
) -> BagOfTokensAutoencoderBase:
    """Single factory for instantiating dense or sparse autoencoders."""
    if architecture == "dense":
        return LanguageAutoencoder(vocab_size=vocab_size, pad_id=pad_id, dim=dim)
    if architecture == "sparse":
        return SparseLanguageAutoencoder(
            vocab_size=vocab_size, pad_id=pad_id, dim=dim, sparsity_weight=sparsity_weight
        )
    raise ValueError(f"architecture must be 'dense' or 'sparse', got {architecture!r}")
