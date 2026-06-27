"""Tests for k-medoids clustering and silhouette-based k selection."""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist

from question_clustering.clustering import (
    k_medoids,
    medoid_indices,
    select_k_silhouette,
)


def _well_separated_blobs(
    k: int = 3, per: int = 25, dim: int = 5, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Return embeddings and ground-truth labels for tight, far-apart blobs."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((k, dim)) * 12.0
    points = []
    labels = []
    for c in range(k):
        points.append(centers[c] + rng.standard_normal((per, dim)) * 0.25)
        labels.extend([c] * per)
    x = np.vstack(points)
    return x, np.array(labels)


def _euclidean_distance(x: np.ndarray) -> np.ndarray:
    d = cdist(x, x)
    np.fill_diagonal(d, 0.0)
    return d


def _clusters_match(pred: np.ndarray, truth: np.ndarray) -> bool:
    """True if pred and truth induce the same partition (label-invariant)."""
    # Two items share a predicted cluster iff they share a true cluster.
    same_pred = pred[:, None] == pred[None, :]
    same_true = truth[:, None] == truth[None, :]
    return bool(np.array_equal(same_pred, same_true))


def test_k_medoids_recovers_well_separated_clusters():
    x, truth = _well_separated_blobs(k=3, per=25, seed=1)
    d = _euclidean_distance(x)
    result = k_medoids(d, k=3, random_state=0)
    assert result.k == 3
    assert np.unique(result.labels).size == 3
    assert _clusters_match(result.labels, truth)


def test_k_medoids_medoids_are_real_members():
    x, _ = _well_separated_blobs(k=4, per=15, seed=2)
    d = _euclidean_distance(x)
    result = k_medoids(d, k=4, random_state=0)
    # Each medoid index belongs to its own cluster.
    for c, m in enumerate(result.medoids):
        assert result.labels[m] == c
    assert result.medoids.size == 4
    assert np.unique(result.medoids).size == 4


def test_k_medoids_inertia_nonnegative_and_decreases_with_k():
    x, _ = _well_separated_blobs(k=3, per=30, seed=3)
    d = _euclidean_distance(x)
    inertia_2 = k_medoids(d, k=2, random_state=0).inertia
    inertia_3 = k_medoids(d, k=3, random_state=0).inertia
    assert inertia_3 >= 0.0
    # More clusters cannot increase total distance-to-medoid by much; for
    # well-separated blobs going from 2 to the true 3 should reduce it sharply.
    assert inertia_3 < inertia_2


def test_silhouette_picks_true_k():
    x, _ = _well_separated_blobs(k=3, per=25, seed=4)
    d = _euclidean_distance(x)
    best_k, scores = select_k_silhouette(d, range(2, 7), random_state=0)
    assert best_k == 3
    assert set(scores) <= {2, 3, 4, 5, 6}
    assert scores[3] == max(scores.values())


def test_medoid_indices_from_labels():
    x, truth = _well_separated_blobs(k=3, per=20, seed=5)
    d = _euclidean_distance(x)
    medoids = medoid_indices(d, truth)
    assert medoids.size == 3
    # Recovered medoid of each true cluster belongs to that cluster.
    for c, m in enumerate(np.unique(truth)):
        assert truth[medoids[c]] == m


def test_k_medoids_deterministic_with_seed():
    x, _ = _well_separated_blobs(k=3, per=20, seed=6)
    d = _euclidean_distance(x)
    r1 = k_medoids(d, k=3, random_state=123)
    r2 = k_medoids(d, k=3, random_state=123)
    assert np.array_equal(r1.labels, r2.labels)
    assert np.array_equal(np.sort(r1.medoids), np.sort(r2.medoids))


def test_k_medoids_rejects_bad_k():
    d = _euclidean_distance(_well_separated_blobs(k=2, per=5, seed=7)[0])
    n = d.shape[0]
    import pytest

    with pytest.raises(ValueError):
        k_medoids(d, k=0)
    with pytest.raises(ValueError):
        k_medoids(d, k=n + 1)


def test_k_medoids_rejects_asymmetric_distance():
    import pytest

    asym = np.array([[0.0, 1.0, 2.0], [3.0, 0.0, 1.0], [2.0, 1.0, 0.0]])
    with pytest.raises(ValueError):
        k_medoids(asym, k=2)


def test_k_medoids_keeps_distinct_medoids_with_duplicate_points():
    # Two duplicated locations but k=3 requested: empty-cluster repair must
    # still hand back three distinct medoid indices (it cannot conjure a third
    # populated cluster from two distinct points, but the medoids stay unique).
    pts = np.array(
        [[0, 0], [0, 0], [0, 0], [10, 10], [10, 10], [10, 10]], dtype=float
    )
    d = _euclidean_distance(pts)
    result = k_medoids(d, k=3, random_state=0)
    assert np.unique(result.medoids).size == 3


def test_silhouette_skips_collapsed_k():
    import pytest

    # Only two distinct locations -> k=3 collapses to 2 populated clusters and
    # must be skipped; with no scorable candidate, raise.
    pts = np.array([[0, 0], [0, 0], [10, 10], [10, 10]], dtype=float)
    d = _euclidean_distance(pts)
    with pytest.raises(ValueError):
        select_k_silhouette(d, [3], random_state=0)
