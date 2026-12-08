"""Step 9: the one honest baseline every method is compared against.

**KL-NMF** (`fit_nmf_baseline`) is the unsupervised anchor: the real
model's reconstruction loss is categorical cross-entropy over length-normalized
bag-of-token distributions -- a multinomial/KL likelihood, not squared error --
so PCA (which assumes continuous, Gaussian data) is the wrong family to anchor
against, and empirical results confirmed this (every trained arm beat its PCA
baseline). KL-NMF (`beta_loss="kullback-leibler"`, `normalize_length=True`)
fits a nonnegative factorization of the same length-normalized empirical token
distributions by minimizing generalized KL divergence, which at optimality
simplifies to sentence-macro-averaged KL divergence (equivalent to equal-
sentence-weighted PLSA / multinomial mixture factorization) -- matching the
autoencoder's per-sentence KL weighting and point-estimate nature (no prior).
See docs/METHODOLOGY.md ("Evaluation: frozen-probe metrics", "On priors") for
the full reasoning, including why a fully Bayesian Gamma-Poisson factorization
is noted there as future work rather than used here.

A supervised (char n-gram NB) baseline was built and run earlier in the
project but was removed: this project already has one fixed-architecture
comparison (the trained encoder vs. KL-NMF, same latent dimension, same
likelihood family, run on all four tokenizers) and a second baseline
measuring a different thing (does labeling help) added a second,
differently-shaped comparison with no shared recipe across tokenizers --
it only ever ran on char n-gram, used a different classifier family
(generative NB vs. the discriminative linear probe used everywhere else),
and a different training-set size. One clean control is more defensible
than two baselines that can't be read side by side.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable

import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import NMF


def bag_of_tokens_matrix(
    tokenizer,
    texts: Iterable[str],
    langs: Iterable[str] | None = None,
    normalize_length: bool = False,
) -> sp.csr_matrix:
    """Encodes every (text, lang) pair with `tokenizer.encode(text, lang)`
    and bins the resulting ids into a sparse (n, tokenizer.vocab_size)
    count matrix -- built directly into CSR `(indptr, indices, data)`
    arrays to avoid gigabyte-scale dense `np.bincount` allocations and
    works safely on single-pass generators even when `langs is None`."""
    indptr = [0]
    indices: list[int] = []
    data: list[float] = []
    n_rows = 0

    items = zip(texts, langs) if langs is not None else ((text, None) for text in texts)
    for text, lang in items:
        n_rows += 1
        ids = tokenizer.encode(text, lang) if langs is not None else tokenizer.encode(text)
        if ids:
            counts = Counter(ids)
            for col_id in sorted(counts):
                indices.append(col_id)
                data.append(float(counts[col_id]))
        indptr.append(len(indices))

    mat = sp.csr_matrix(
        (
            np.asarray(data, dtype=np.float64),
            np.asarray(indices, dtype=np.int32),
            np.asarray(indptr, dtype=np.int32),
        ),
        shape=(n_rows, tokenizer.vocab_size),
    )
    if normalize_length and n_rows > 0:
        row_sums = np.asarray(mat.sum(axis=1)).ravel()
        row_sums[row_sums == 0] = 1.0
        mat = sp.diags(1.0 / row_sums) @ mat
    return mat


def fit_nmf_baseline(
    tokenizer,
    train_texts: Iterable[str],
    train_langs: Iterable[str],
    other_splits: dict[str, tuple[Iterable[str], Iterable[str]]],
    max_components: int = 128,
) -> dict:
    """Fits KL-NMF on `tokenizer`'s train bag-of-tokens counts and
    transforms train plus every split in `other_splits` (e.g. `{"val":
    (val_texts, val_langs), "test": (test_texts, test_langs)}`) through
    the same fitted factorization.

    `n_components` is capped at `min(max_components, n_features - 1,
    n_train_samples - 1)` -- same guard as the retired PCA baseline, only
    bites on tiny data (unit tests; a byte tokenizer's 257-wide vocab is
    still well above 128 on any real split). The actual count used is
    always returned, so a degraded run is visible rather than silently
    wrong.

    `beta_loss="kullback-leibler"` on length-normalized rows (`normalize_length=True`)
    minimizes sentence-macro-averaged KL divergence between each sentence's
    empirical token distribution and `W @ H` (equal-sentence-weighted PLSA /
    multinomial mixture factorization) -- matching the autoencoder's per-sentence
    KL weighting, unlike the Gaussian/squared-error assumption PCA made.
    `solver="mu"` (multiplicative updates) is required for that loss and
    runs directly on the sparse input, so this never needs the dense
    conversion the original PCA implementation did.

    Returns a dict with `z_train`, `y_train` (as a numpy array of the
    string labels), one `z_<split>`/`y_<split>` pair per key in
    `other_splits`, plus `n_components_used`, `n_features`, and
    `reconstruction_err_` (NMF's own fit-quality diagnostic, the KL-NMF
    analogue of PCA's explained-variance-ratio) -- enough to call
    `evaluation.evaluate_representation` on directly."""
    train_langs = np.asarray(list(train_langs))
    # langs intentionally not passed to encoding: the real autoencoder's
    # own pipeline (tokenize_splits.py) never gets the ground-truth label
    # either, so the baseline must use the same script-based dispatch, not
    # an oracle, to stay a fair comparison.
    x_train = bag_of_tokens_matrix(tokenizer, train_texts, normalize_length=True)

    n_components = min(max_components, x_train.shape[1] - 1, x_train.shape[0] - 1)
    if n_components < 1:
        raise ValueError(
            f"not enough features/samples to fit NMF: "
            f"n_features={x_train.shape[1]}, n_train_samples={x_train.shape[0]}"
        )

    nmf = NMF(
        n_components=n_components,
        beta_loss="kullback-leibler",
        solver="mu",
        init="nndsvda",
        random_state=0,
        max_iter=500,
    )
    z_train = nmf.fit_transform(x_train)
    # Multiplicative updates decay inactive topics asymptotically (~1e-160),
    # which destabilizes downstream StandardScaler; clamp numerical dust to 0.
    z_train[z_train < 1e-12] = 0.0

    result = {
        "z_train": z_train,
        "y_train": train_langs,
        "n_components_used": n_components,
        "n_features": x_train.shape[1],
        "reconstruction_err_": float(nmf.reconstruction_err_),
    }

    for split_name, (split_texts, split_langs) in other_splits.items():
        split_langs = np.asarray(list(split_langs))
        x_split = bag_of_tokens_matrix(tokenizer, split_texts, normalize_length=True)
        z_split = nmf.transform(x_split)
        z_split[z_split < 1e-12] = 0.0
        result[f"z_{split_name}"] = z_split
        result[f"y_{split_name}"] = split_langs

    return result
