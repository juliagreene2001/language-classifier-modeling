"""How we judge a representation -- follows the same shape as the
course's own `common/evaluation.py` (session 1/2 protocol: train a
representation, freeze it, probe it, compare: linear probe, k-NN,
clustering, silhouette), but several specifics are chosen independently
for this project's own question, not for course parity:

- **macro-F1, not accuracy, is the headline probe metric**, both overall
  and within-cluster (see `config.evaluation_clusters` and "Evaluation
  protocol" in docs/METHODOLOGY.md). Overall accuracy over 32 languages
  is dominated by trivial cross-script discrimination (Cyrillic vs. Han
  vs. Arabic is almost free), which would flatter every method equally
  and hide the differences this project is actually about.
- **`KNN_K = 5`, not the course's own `k=10`** -- see the comment at its
  definition below.
- **k-means/silhouette run on L2-normalized embeddings**, not raw ones --
  keeps the clustering geometry consistent with k-NN's own cosine metric.

This module never sees training -- the embeddings it scores are always
frozen first (see model.py / training.py). Labels appear only here, per
the course rule that labels measure a representation but never train it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
from threadpoolctl import threadpool_limits
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    f1_score,
    normalized_mutual_info_score,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

__all__ = [
    "RepresentationReport",
    "linear_probe",
    "knn_probe",
    "clustering_metrics",
    "silhouette",
    "within_cluster_macro_f1",
    "evaluate_representation",
    "full_breakdown_report",
    "compare_reports",
]

# Raised above the 44,800-row training split so overall linear_probe and
# knn_probe train on the full training set, matching within_cluster_macro_f1
# and avoiding silent 2.24x per-class training-size discrepancies.
MAX_PROBE_TRAIN = 50_000
MAX_SILHOUETTE = 10_000

# k=5, not the course's own k=10 -- sklearn's own default, and a
# deliberate choice independent of course parity: a wider k smooths the
# vote over more neighbors, which is exactly the wrong thing for the
# failure mode this project cares about (confusable *sibling* languages
# within the same cluster -- Bokmål vs. Swedish, Tatar vs. Kazakh). A
# wider neighborhood is more likely to pull in a few genuinely-close
# sibling-language points and dilute that signal; k=5 stays closer to
# "are this sentence's nearest neighbors actually the right language,"
# which is the more informative question here.
KNN_K = 5


@dataclass
class RepresentationReport:
    """The verdict on one representation. `probe_macro_f1` (overall) and
    `within_cluster_macro_f1` (per cluster, from `config.evaluation_clusters`)
    are the headline numbers; the rest (k-NN, NMI/ARI, silhouette) are
    secondary, reported for context -- same four-metric shape as the
    course's own protocol, with this project's own choices on the
    specifics (see the module docstring)."""

    name: str
    dim: int
    probe_macro_f1: float
    probe_accuracy: float
    within_cluster_macro_f1: dict[str, float]
    knn_accuracy: float
    nmi: float
    ari: float
    silhouette: float
    n_train: int = 0
    n_test: int = 0
    extra: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        within = ", ".join(f"{k}={v:.3f}" for k, v in self.within_cluster_macro_f1.items())
        return (
            f"{self.name:<22s} d={self.dim:<4d} "
            f"macro_f1={self.probe_macro_f1:.3f}  acc={self.probe_accuracy:.3f}  "
            f"knn={self.knn_accuracy:.3f}  NMI={self.nmi:.3f}  ARI={self.ari:.3f}  "
            f"sil={self.silhouette:+.3f}  within=[{within}]"
        )


def _subsample(z: np.ndarray, y: np.ndarray, n: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """A reproducible stratified random subset of at most `n` points."""
    if len(z) <= n:
        return z, y
    from sklearn.model_selection import StratifiedShuffleSplit

    # Verify if every class has at least 2 samples for StratifiedShuffleSplit
    _, counts = np.unique(y, return_counts=True)
    if (counts >= 2).all() and n >= len(counts):
        sss = StratifiedShuffleSplit(n_splits=1, train_size=n, random_state=seed)
        idx, _ = next(sss.split(z, y))
        return z[idx], y[idx]

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(z), size=n, replace=False)
    return z[idx], y[idx]


def linear_probe(
    z_train: np.ndarray,
    y_train: np.ndarray,
    z_test: np.ndarray,
    y_test: np.ndarray,
    *,
    C: float = 1.0,
    max_iter: int = 1000,
    max_train: int = MAX_PROBE_TRAIN,
    seed: int = 0,
) -> tuple[float, float, np.ndarray]:
    """Fits one multinomial logistic regression on frozen, standardized
    features. Returns `(macro_f1, accuracy, test_predictions)` -- the
    predictions are returned too so callers (error analysis, paired
    bootstrap) don't have to refit the probe.

    Casts to float64 internally -- see `clustering_metrics`'s docstring for
    why this module doesn't trust the caller to have upcast frozen (float32)
    embeddings first. Logistic regression's convex optimization doesn't
    bifurcate between local optima the way k-means can, so this is ordinary
    float32-rounding-sized noise here (~1e-5), not a qualitative difference
    -- but the same explicit cast keeps every probe in this module
    independent of whatever dtype a caller happens to hand it."""
    z_train = np.asarray(z_train, dtype=np.float64)
    z_test = np.asarray(z_test, dtype=np.float64)
    z_train, y_train = _subsample(z_train, y_train, max_train, seed)

    scaler = StandardScaler().fit(z_train)
    # Guard against subnormal / near-zero-variance columns (e.g. KL-NMF
    # multiplicative updates decaying inactive topics to ~1e-160), which
    # otherwise blow up standardized test features by 10^40-10^140.
    near_const = scaler.scale_ < 1e-8
    if np.any(near_const):
        scaler.scale_ = np.where(near_const, 1.0, scaler.scale_)
        scaler.var_ = np.where(near_const, 1.0, scaler.var_)
    clf = LogisticRegression(C=C, max_iter=max_iter, random_state=seed)
    clf.fit(scaler.transform(z_train), y_train)

    predictions = clf.predict(scaler.transform(z_test))
    unique_labels = np.unique(y_test)
    macro_f1 = float(f1_score(y_test, predictions, average="macro", labels=unique_labels, zero_division=0.0))
    accuracy = float(accuracy_score(y_test, predictions))
    return macro_f1, accuracy, predictions


def knn_probe(
    z_train: np.ndarray,
    y_train: np.ndarray,
    z_test: np.ndarray,
    y_test: np.ndarray,
    *,
    k: int = KNN_K,
    metric: str = "cosine",
    max_train: int = MAX_PROBE_TRAIN,
    seed: int = 0,
    return_predictions: bool = False,
) -> float | tuple[float, np.ndarray]:
    """Test accuracy of a k-NN classifier on frozen features. Cosine by
    default -- what a vector store would use. When `return_predictions=True`,
    also returns the per-test-point predicted labels (so callers can break
    accuracy down per language without refitting).

    Casts to float64 internally -- see `clustering_metrics`'s docstring."""
    z_train = np.asarray(z_train, dtype=np.float64)
    z_test = np.asarray(z_test, dtype=np.float64)
    z_train, y_train = _subsample(z_train, y_train, max_train, seed)

    clf = KNeighborsClassifier(n_neighbors=k, metric=metric, n_jobs=-1)
    clf.fit(z_train, y_train)
    if return_predictions:
        predictions = clf.predict(z_test)
        return float((predictions == y_test).mean()), predictions
    return float(clf.score(z_test, y_test))


def clustering_metrics(
    z: np.ndarray,
    y: np.ndarray,
    *,
    n_clusters: int | None = None,
    seed: int = 0,
    return_assignments: bool = False,
) -> tuple[float, float] | tuple[float, float, np.ndarray]:
    """Runs k-means on L2-normalized vectors (spherical k-means for cosine parity
    with k-NN), then scores the clusters against the true labels.
    Returns `(nmi, ari)`, both 0 for a random partition and 1 for a
    perfect match. With `return_assignments=True`, also returns the raw
    cluster assignment per row (e.g. to build the pair-confusion matrix
    ARI itself is computed from).

    Casts to float64 internally (same convention as `_cosine_silhouette_scores`)
    rather than trusting the caller to have upcast first: frozen embeddings
    come back from `model.encode_packed(...).numpy()` as float32, and for
    mostly-dense embeddings that never changes which k-means local optimum
    Lloyd's algorithm lands in -- but the ReLU+L1 sparse architecture's many
    exact-zero/tied coordinates can sit right at a boundary between two
    comparably-good local optima, where float32 vs. float64 rounding alone
    (not `random_state`, not thread scheduling) flips which one it converges
    to. Confirmed by feeding the same frozen embeddings through float32 and
    float64 and getting two different, but each internally reproducible,
    ARI values. Also pinned to a single BLAS thread as defense in depth,
    since multi-threaded floating-point summation order is its own
    (separate, smaller) source of non-reproducibility `random_state` alone
    doesn't close off."""
    z = np.asarray(z, dtype=np.float64)
    if n_clusters is None:
        n_clusters = len(np.unique(y))

    norms = np.linalg.norm(z, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    z_norm = z / norms

    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=seed)
    with threadpool_limits(limits=1):
        assignments = kmeans.fit_predict(z_norm)
    nmi = float(normalized_mutual_info_score(y, assignments))
    ari = float(adjusted_rand_score(y, assignments))
    if return_assignments:
        return nmi, ari, assignments
    return nmi, ari


def _cosine_silhouette_scores(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Exact O(N * C * d) per-sample cosine silhouette scores (`s(i)` for
    every row), the array `sklearn.metrics.silhouette_samples(z, y,
    metric="cosine")` would return.

    Cosine distance d(i, j) = 1 - z_hat_i . z_hat_j (for i != j, and 0 for i == j)
    is strictly linear in z_hat_j, so the mean distance from sample i to class c
    equals 1 - z_hat_i . mu_c (with the self-distance adjustment for i's own class).
    Mathematically identical to `sklearn.metrics.silhouette_samples(z, y, metric="cosine")`
    including zero-norm rows and singleton classes, while avoiding the O(N^2) pairwise
    distance matrix (~300x faster on 9,600 x 128 test splits). Returns an all-zero
    array if fewer than 2 classes are present (silhouette is undefined there).
    """
    z = np.asarray(z, dtype=np.float64)
    _, inv, counts = np.unique(y, return_inverse=True, return_counts=True)
    n_classes = len(counts)
    if n_classes < 2:
        return np.zeros(len(z), dtype=np.float64)

    norms = np.linalg.norm(z, axis=1, keepdims=True)
    zero_rows = norms[:, 0] == 0.0
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    z_norm = z / safe_norms

    # Class mean unit vectors [C, d]
    centroids = np.zeros((n_classes, z.shape[1]), dtype=np.float64)
    np.add.at(centroids, inv, z_norm)
    centroids /= counts[:, None]

    # Mean cosine distance from every point to every class [N, C]
    mean_dists = 1.0 - z_norm @ centroids.T
    np.clip(mean_dists, 0.0, 2.0, out=mean_dists)

    row_idx = np.arange(len(z))
    own_counts = counts[inv]
    own_mean = mean_dists[row_idx, inv]
    # Subtract the self-entry (1 - ||z_hat_i||^2: 0 for unit vectors, 1 for zero vectors)
    self_term = np.where(zero_rows, 1.0, 0.0)
    a = np.zeros(len(z), dtype=np.float64)
    multi = own_counts > 1
    a[multi] = (own_counts[multi] * own_mean[multi] - self_term[multi]) / (own_counts[multi] - 1)
    np.clip(a, 0.0, 2.0, out=a)

    # Nearest other-class mean distance b(i)
    other_dists = mean_dists.copy()
    other_dists[row_idx, inv] = np.inf
    b = other_dists.min(axis=1)

    denom = np.maximum(a, b)
    return np.divide(b - a, denom, out=np.zeros(len(z), dtype=np.float64), where=(denom > 0.0) & multi)


def _cosine_silhouette_exact(z: np.ndarray, y: np.ndarray) -> float:
    """Exact mean cosine silhouette score -- see `_cosine_silhouette_scores`."""
    return float(_cosine_silhouette_scores(z, y).mean())


def silhouette(
    z: np.ndarray,
    y: np.ndarray,
    *,
    metric: str = "cosine",
    max_samples: int = MAX_SILHOUETTE,
    seed: int = 0,
) -> float:
    """Mean silhouette coefficient of the true classes in this space under cosine distance
    -- a statement about geometry (how tight/separated the classes are), matching
    the metric used by k-NN retrieval."""
    z, y = _subsample(z, y, max_samples, seed)
    if len(np.unique(y)) < 2:
        return 0.0
    if metric == "cosine":
        return _cosine_silhouette_exact(z, y)
    return float(silhouette_score(z, y, metric=metric))


def within_cluster_macro_f1(
    z_train: np.ndarray,
    y_train: np.ndarray,
    z_test: np.ndarray,
    y_test: np.ndarray,
    clusters: dict[str, list[str]],
    *,
    seed: int = 0,
    return_predictions: bool = False,
) -> dict[str, float] | tuple[dict[str, float], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """Macro-F1 computed separately within each cluster of
    `config.evaluation_clusters` -- a fresh probe fit on only that
    cluster's training rows, scored on only that cluster's test rows, so
    a method can't inflate its within-cluster number via easy
    cross-script separation it can't actually achieve among
    confusable, same-script languages. Clusters with fewer than 2
    languages present in the data are skipped (macro-F1 among one class
    is undefined).

    When `return_predictions=True`, returns `(scores, cluster_predictions)`
    where `cluster_predictions[cluster_name] = (cluster_y_test, cluster_preds)`
    so downstream within-cluster paired bootstrap tests score the exact same
    per-cluster probe estimand reported in `cluster_breakdown.csv`."""
    scores: dict[str, float] = {}
    cluster_predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for cluster_name, langs in clusters.items():
        train_mask = np.isin(y_train, langs)
        test_mask = np.isin(y_test, langs)
        if train_mask.sum() == 0 or test_mask.sum() == 0:
            continue
        cluster_y_train = y_train[train_mask]
        cluster_y_test = y_test[test_mask]
        if len(np.unique(cluster_y_train)) < 2 or len(np.unique(cluster_y_test)) < 2:
            continue
        macro_f1, _, preds = linear_probe(
            z_train[train_mask], cluster_y_train, z_test[test_mask], cluster_y_test, seed=seed
        )
        scores[cluster_name] = macro_f1
        cluster_predictions[cluster_name] = (cluster_y_test, preds)
    if return_predictions:
        return scores, cluster_predictions
    return scores


def evaluate_representation(
    z: np.ndarray,
    y: np.ndarray,
    z_test: np.ndarray | None = None,
    y_test: np.ndarray | None = None,
    *,
    name: str = "representation",
    clusters: dict[str, list[str]] | None = None,
    test_size: float = 0.3,
    seed: int = 0,
    verbose: bool = True,
) -> RepresentationReport:
    """Scores one representation on every axis. Two calling conventions,
    same as the course's version:

    >>> evaluate_representation(z, y)                     # internal split
    >>> evaluate_representation(z_tr, y_tr, z_te, y_te)   # explicit split

    Use the explicit-split form whenever a canonical train/test split
    already exists (it always does here -- `data/splits/`) and you're
    comparing several representations of the *same* sentences."""
    z = np.asarray(z, dtype=np.float64)
    y = np.asarray(y)

    if z.ndim != 2:
        raise ValueError(f"expected z with shape (n, d), got {z.shape}")
    if len(z) != len(y):
        raise ValueError(f"z has {len(z)} rows but y has {len(y)} labels")

    if z_test is None:
        z_train, z_eval, y_train, y_eval = train_test_split(
            z, y, test_size=test_size, random_state=seed, stratify=y
        )
    else:
        if y_test is None:
            raise ValueError("z_test was given without y_test")
        z_train, y_train = z, y
        z_eval = np.asarray(z_test, dtype=np.float64)
        y_eval = np.asarray(y_test)

    macro_f1, accuracy, predictions = linear_probe(z_train, y_train, z_eval, y_eval, seed=seed)
    within, within_predictions = within_cluster_macro_f1(
        z_train, y_train, z_eval, y_eval, clusters or {}, seed=seed, return_predictions=True
    )
    knn_acc = knn_probe(z_train, y_train, z_eval, y_eval, seed=seed)
    nmi, ari = clustering_metrics(z_eval, y_eval, seed=seed)
    sil = silhouette(z_eval, y_eval, seed=seed)
    zero_norm_frac_train = float((np.linalg.norm(z_train, axis=1) == 0.0).mean()) if len(z_train) else 0.0
    zero_norm_frac_test = float((np.linalg.norm(z_eval, axis=1) == 0.0).mean()) if len(z_eval) else 0.0

    report = RepresentationReport(
        name=name,
        dim=z.shape[1],
        probe_macro_f1=macro_f1,
        probe_accuracy=accuracy,
        within_cluster_macro_f1=within,
        knn_accuracy=knn_acc,
        nmi=nmi,
        ari=ari,
        silhouette=sil,
        n_train=min(len(z_train), MAX_PROBE_TRAIN),
        n_test=len(z_eval),
        extra={
            "test_predictions": predictions,
            "within_cluster_predictions": within_predictions,
            "zero_norm_frac_train": zero_norm_frac_train,
            "zero_norm_frac_test": zero_norm_frac_test,
        },
    )

    if verbose:
        print(report)
    return report


def full_breakdown_report(
    z_train: np.ndarray,
    y_train: np.ndarray,
    z_test: np.ndarray,
    y_test: np.ndarray,
    clusters: dict[str, list[str]],
    *,
    seed: int = 0,
) -> dict:
    """Per-language and per-family (cluster) breakdown of the four headline
    metrics, for the visual notebook breakdown (see "Evaluation protocol" in
    docs/METHODOLOGY.md).

    - **`per_language`**: scored from the single OVERALL 32-class probe/k-NN/
      silhouette already fit on the full training set -- "how well does the
      model actually deployed on all 32 languages do on this one language's
      sentences," not a re-fit restricted to that language's family. F1 here
      is one-vs-rest (this language vs. everything else). ARI/NMI are
      intentionally omitted here: they are dataset-level clustering-agreement
      statistics with no standard single-class decomposition, unlike F1,
      k-NN accuracy, and silhouette, which are all well-defined per point/
      per class.
    - **`per_family`**: a *fresh* probe/k-NN/k-means/silhouette fit restricted
      to only that cluster's languages, matching the existing
      `within_cluster_macro_f1` convention -- a method can't inflate its
      within-family score via easy cross-script separation it can't actually
      achieve among confusable, same-script languages.
    """
    z_train = np.asarray(z_train, dtype=np.float64)
    z_test = np.asarray(z_test, dtype=np.float64)
    y_train = np.asarray(y_train)
    y_test = np.asarray(y_test)

    _, _, overall_lp_preds = linear_probe(z_train, y_train, z_test, y_test, seed=seed)
    _, overall_knn_preds = knn_probe(
        z_train, y_train, z_test, y_test, seed=seed, return_predictions=True
    )
    overall_sil_scores = _cosine_silhouette_scores(z_test, y_test)

    per_language: dict[str, dict[str, float]] = {}
    for lang in np.unique(y_test):
        mask = y_test == lang
        n = int(mask.sum())
        if n == 0:
            continue
        f1 = float(
            f1_score(y_test == lang, overall_lp_preds == lang, pos_label=True, zero_division=0.0)
        )
        per_language[str(lang)] = {
            "f1": f1,
            "knn_accuracy": float((overall_knn_preds[mask] == lang).mean()),
            "silhouette": float(overall_sil_scores[mask].mean()),
            "n": n,
        }

    per_family: dict[str, dict[str, float]] = {}
    for cluster_name, langs in clusters.items():
        train_mask = np.isin(y_train, langs)
        test_mask = np.isin(y_test, langs)
        if train_mask.sum() == 0 or test_mask.sum() == 0:
            continue
        cy_train, cy_test = y_train[train_mask], y_test[test_mask]
        if len(np.unique(cy_train)) < 2 or len(np.unique(cy_test)) < 2:
            continue
        cz_train, cz_test = z_train[train_mask], z_test[test_mask]
        macro_f1, _, _ = linear_probe(cz_train, cy_train, cz_test, cy_test, seed=seed)
        knn_acc = knn_probe(cz_train, cy_train, cz_test, cy_test, seed=seed)
        nmi, ari = clustering_metrics(cz_test, cy_test, seed=seed)
        per_family[cluster_name] = {
            "macro_f1": macro_f1,
            "knn_accuracy": knn_acc,
            "silhouette": float(_cosine_silhouette_scores(cz_test, cy_test).mean()),
            "ari": ari,
            "nmi": nmi,
            "n_test": int(test_mask.sum()),
        }

    return {"per_language": per_language, "per_family": per_family}


def compare_reports(reports, sort_by: str | None = "probe_macro_f1"):
    """Turns a list (or name-keyed dict) of reports into a comparison
    DataFrame, same convention as the course's version."""
    import pandas as pd

    if isinstance(reports, dict):
        reports = list(reports.values())

    rows = [r.to_dict() for r in reports]
    df = pd.DataFrame(rows).drop(columns=["extra"], errors="ignore")
    df = df.set_index("name")

    if sort_by is not None and sort_by in df.columns:
        df = df.sort_values(sort_by, ascending=False)
    return df.round(4)
