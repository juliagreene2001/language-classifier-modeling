"""Unit tests for the frozen-probe evaluation suite -- synthetic,
well-separated clusters only (fast, and the ground truth is known), not
real embeddings. Step 10's real evaluation run happens via scripts/
evaluate.py once step 7/8/9 have real checkpoints to score."""

from __future__ import annotations

import numpy as np

from language_classifier_modeling.evaluation import (
    clustering_metrics,
    compare_reports,
    evaluate_representation,
    knn_probe,
    linear_probe,
    silhouette,
    within_cluster_macro_f1,
)


def make_blobs(n_per_class: int = 50, n_classes: int = 4, dim: int = 8, seed: int = 0):
    rng = np.random.default_rng(seed)
    labels = ["eng", "spa", "cmn", "kor"][:n_classes]
    z = []
    y = []
    for i, label in enumerate(labels):
        center = rng.normal(scale=10.0, size=dim) * 0 + np.eye(n_classes, dim)[i] * 20
        z.append(rng.normal(loc=center, scale=0.5, size=(n_per_class, dim)))
        y.extend([label] * n_per_class)
    return np.concatenate(z), np.array(y)


def test_linear_probe_is_near_perfect_on_well_separated_blobs() -> None:
    z, y = make_blobs(seed=0)
    z_train, y_train = z[::2], y[::2]
    z_test, y_test = z[1::2], y[1::2]

    macro_f1, accuracy, predictions = linear_probe(z_train, y_train, z_test, y_test)
    assert macro_f1 > 0.95
    assert accuracy > 0.95
    assert len(predictions) == len(y_test)


def test_knn_probe_is_near_perfect_on_well_separated_blobs() -> None:
    z, y = make_blobs(seed=1)
    z_train, y_train = z[::2], y[::2]
    z_test, y_test = z[1::2], y[1::2]

    assert knn_probe(z_train, y_train, z_test, y_test) > 0.95


def test_clustering_metrics_recover_known_clusters() -> None:
    z, y = make_blobs(seed=2)
    nmi, ari = clustering_metrics(z, y)
    assert nmi > 0.9
    assert ari > 0.9


def test_silhouette_is_positive_for_separated_blobs() -> None:
    z, y = make_blobs(seed=3)
    assert silhouette(z, y) > 0.5


def test_within_cluster_macro_f1_skips_clusters_absent_from_the_data() -> None:
    z, y = make_blobs(n_classes=2, seed=4)  # only eng, spa present
    clusters = {"romance_present": ["spa"], "fake_cluster": ["xx", "yy"]}
    # a cluster needs >=2 of its own languages actually present with both
    # train and test rows to be scored at all
    scores = within_cluster_macro_f1(z, y, z, y, clusters)
    assert "fake_cluster" not in scores
    assert "romance_present" not in scores  # only 1 language present


def test_within_cluster_macro_f1_scores_a_real_two_language_cluster() -> None:
    z, y = make_blobs(n_classes=2, seed=5)  # eng, spa
    clusters = {"pair": ["eng", "spa"]}
    scores = within_cluster_macro_f1(z, y, z, y, clusters)
    assert "pair" in scores
    assert scores["pair"] > 0.9


def test_evaluate_representation_internal_split_runs_end_to_end() -> None:
    z, y = make_blobs(seed=6)
    report = evaluate_representation(z, y, name="test", clusters={"pair": ["eng", "spa"]}, verbose=False)
    assert report.name == "test"
    assert report.dim == z.shape[1]
    assert 0.0 <= report.probe_macro_f1 <= 1.0
    assert "pair" in report.within_cluster_macro_f1


def test_evaluate_representation_explicit_split_matches_given_sizes() -> None:
    z, y = make_blobs(seed=7)
    z_train, y_train = z[::2], y[::2]
    z_test, y_test = z[1::2], y[1::2]
    report = evaluate_representation(z_train, y_train, z_test, y_test, verbose=False)
    assert report.n_train == len(z_train)
    assert report.n_test == len(z_test)


def test_evaluate_representation_rejects_mismatched_lengths() -> None:
    z, y = make_blobs(seed=8)
    try:
        evaluate_representation(z, y[:-1], verbose=False)
        assert False, "expected ValueError for mismatched z/y lengths"
    except ValueError:
        pass


def test_compare_reports_sorts_by_macro_f1_descending() -> None:
    z, y = make_blobs(seed=9)
    report_a = evaluate_representation(z, y, name="a", verbose=False)
    report_b = evaluate_representation(z, y, name="b", verbose=False)
    df = compare_reports([report_a, report_b])
    assert list(df.index) == ["a", "b"] or list(df.index) == ["b", "a"]
    assert df["probe_macro_f1"].is_monotonic_decreasing


def test_linear_probe_guards_near_zero_variance_columns() -> None:
    z, y = make_blobs(seed=10)
    # Add sub-epsilon / zero columns analogous to clamped NMF latent factors
    z[:, -1] = 0.0
    z[:, -2] = 1e-13
    z_train, y_train = z[::2], y[::2]
    z_test, y_test = z[1::2], y[1::2]

    macro_f1, accuracy, _ = linear_probe(z_train, y_train, z_test, y_test)
    assert macro_f1 > 0.9
    assert accuracy > 0.9


def test_evaluate_representation_exposes_test_predictions_in_extra() -> None:
    z, y = make_blobs(seed=11)
    z_train, y_train = z[::2], y[::2]
    z_test, y_test = z[1::2], y[1::2]
    report = evaluate_representation(z_train, y_train, z_test, y_test, clusters={"pair": ["eng", "spa"]}, verbose=False)
    preds = report.extra.get("test_predictions")
    assert preds is not None
    assert len(preds) == len(y_test)
    assert "pair" in report.extra.get("within_cluster_predictions", {})
    assert report.extra.get("zero_norm_frac_train") == 0.0
    assert report.extra.get("zero_norm_frac_test") == 0.0


def test_exact_cosine_silhouette_matches_sklearn_including_zero_vectors() -> None:
    from sklearn.metrics import silhouette_score

    z, y = make_blobs(n_per_class=25, n_classes=4, dim=12, seed=12)
    z[0] = 0.0
    z[30] = 0.0
    expected = float(silhouette_score(z, y, metric="cosine"))
    actual = silhouette(z, y, metric="cosine")
    assert np.isclose(actual, expected, atol=1e-12)


def test_within_cluster_macro_f1_return_predictions_matches_scores() -> None:
    from sklearn.metrics import f1_score

    z, y = make_blobs(n_per_class=25, n_classes=4, dim=8, seed=13)
    z_train, y_train = z[::2], y[::2]
    z_test, y_test = z[1::2], y[1::2]
    scores, cpreds = within_cluster_macro_f1(
        z_train, y_train, z_test, y_test, {"pair": ["eng", "spa"]}, return_predictions=True
    )
    cy, cp = cpreds["pair"]
    recomputed = float(f1_score(cy, cp, average="macro", labels=np.unique(cy), zero_division=0.0))
    assert np.isclose(scores["pair"], recomputed, atol=1e-12)
