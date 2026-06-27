"""Cluster items from a precomputed distance matrix.

The primary method is **k-medoids** (Partitioning Around Medoids; Kaufman &
Rousseeuw, 1990). Unlike k-means, k-medoids picks actual items as cluster
centers ("medoids"), so each cluster has a representative member -- here, a
representative question. It also works directly on any distance matrix, which
lets it consume the cosine distances produced by :mod:`question_clustering.embeddings`.

The number of clusters ``k`` is chosen by maximizing the mean silhouette score
(Rousseeuw, 1987) over a candidate range. Silhouette is computed from the same
precomputed distance matrix via scikit-learn.

A thin k-means option (on the raw embeddings) is also exposed for comparison.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.metrics import silhouette_score

__all__ = [
    "ClusteringResult",
    "k_medoids",
    "k_means",
    "select_k_silhouette",
    "medoid_indices",
]


@dataclass(frozen=True)
class ClusteringResult:
    """Outcome of a clustering run.

    Attributes
    ----------
    labels : numpy.ndarray
        ``(n,)`` integer cluster id per item, in ``[0, k)``.
    medoids : numpy.ndarray
        ``(k,)`` item indices, one representative ("medoid") per cluster.
    k : int
        Number of clusters.
    inertia : float
        Total within-cluster distance to the assigned medoid (the k-medoids
        objective). Lower is tighter.
    """

    labels: NDArray[np.intp]
    medoids: NDArray[np.intp]
    k: int
    inertia: float


def _as_distance_matrix(distance: NDArray[np.float64]) -> NDArray[np.float64]:
    d = np.asarray(distance, dtype=np.float64)
    if d.ndim != 2 or d.shape[0] != d.shape[1]:
        raise ValueError("distance must be a square 2-D matrix")
    if d.shape[0] > 0 and not np.allclose(d, d.T, atol=1e-8):
        raise ValueError("distance matrix must be symmetric")
    return d


def _assign(distance: NDArray[np.float64], medoids: NDArray[np.intp]) -> tuple[
    NDArray[np.intp], float
]:
    """Assign every item to its nearest medoid; return labels and inertia."""
    # distance[:, medoids] is (n, k): distance from each item to each medoid.
    sub = distance[:, medoids]
    nearest = np.argmin(sub, axis=1)
    inertia = float(sub[np.arange(distance.shape[0]), nearest].sum())
    return nearest.astype(np.intp), inertia


def k_medoids(
    distance: NDArray[np.float64],
    k: int,
    *,
    max_iter: int = 300,
    random_state: int | None = 0,
) -> ClusteringResult:
    """Partition items into ``k`` clusters with k-medoids (PAM-style Voronoi).

    Uses the fast "alternating" / Voronoi-iteration form of PAM: assign each
    item to its nearest medoid, then within each cluster pick the item that
    minimizes total intra-cluster distance as the new medoid. Repeat until
    medoids stop changing. Initialization is k-medoids++ style (distance-
    weighted seeding) for stable, well-spread starts.

    Parameters
    ----------
    distance : numpy.ndarray
        ``(n, n)`` symmetric distance matrix with a zero diagonal.
    k : int
        Number of clusters, ``1 <= k <= n``.
    max_iter : int, default 300
        Maximum assign/update iterations.
    random_state : int or None, default 0
        Seed for the initialization. ``None`` draws fresh randomness.

    Returns
    -------
    ClusteringResult
        Labels, medoid indices, ``k``, and the final inertia.

    Raises
    ------
    ValueError
        If ``k`` is not in ``[1, n]``.

    Notes
    -----
    Empty clusters that arise during iteration are repaired by reassigning the
    medoid to the point currently worst served by its own medoid, so the result
    keeps ``k`` distinct medoids whenever the data contains at least ``k``
    distinct points. If the data has fewer than ``k`` distinct points (e.g.
    duplicates), some clusters are necessarily empty -- ``result.k`` is then the
    requested upper bound, and ``numpy.unique(result.labels).size`` reports how
    many clusters are actually populated.
    """
    d = _as_distance_matrix(distance)
    n = d.shape[0]
    if not 1 <= k <= n:
        raise ValueError(f"k must be in [1, {n}], got {k}")

    rng = np.random.default_rng(random_state)

    # --- k-medoids++ initialization (distance-weighted seeding) ---
    first = int(rng.integers(n))
    medoids = [first]
    closest = d[first].copy()
    for _ in range(1, k):
        # Probability proportional to squared distance to the nearest medoid.
        weights = closest**2
        total = weights.sum()
        if total <= 0.0:
            # Degenerate (e.g. duplicate points); fall back to any unused index.
            remaining = [i for i in range(n) if i not in medoids]
            nxt = int(rng.choice(remaining)) if remaining else medoids[-1]
        else:
            nxt = int(rng.choice(n, p=weights / total))
        medoids.append(nxt)
        closest = np.minimum(closest, d[nxt])
    medoid_arr = np.array(medoids, dtype=np.intp)

    labels, inertia = _assign(d, medoid_arr)

    # --- Voronoi iteration ---
    for _ in range(max_iter):
        new_medoids = medoid_arr.copy()
        for c in range(k):
            members = np.where(labels == c)[0]
            if members.size == 0:
                # Empty-cluster repair: hand this medoid the point currently
                # worst served by its own medoid (and not already a medoid), so
                # k distinct medoids are preserved whenever k distinct points
                # exist. With genuine duplicate points this cannot create a
                # genuinely new cluster -- see the Notes in the docstring.
                used = set(new_medoids.tolist())
                to_medoid = d[np.arange(n), new_medoids[labels]]
                order = np.argsort(-to_medoid)
                steal = next(
                    (int(p) for p in order if int(p) not in used), int(order[0])
                )
                new_medoids[c] = steal
                continue
            # Medoid = member minimizing total distance to the rest of cluster.
            intra = d[np.ix_(members, members)].sum(axis=1)
            new_medoids[c] = members[int(np.argmin(intra))]
        if np.array_equal(np.sort(new_medoids), np.sort(medoid_arr)):
            medoid_arr = new_medoids
            break
        medoid_arr = new_medoids
        labels, inertia = _assign(d, medoid_arr)

    labels, inertia = _assign(d, medoid_arr)
    return ClusteringResult(
        labels=labels, medoids=medoid_arr, k=k, inertia=inertia
    )


def medoid_indices(
    distance: NDArray[np.float64], labels: NDArray[np.intp]
) -> NDArray[np.intp]:
    """Recover one medoid per cluster from labels and a distance matrix.

    The medoid of a cluster is the member with minimum total distance to the
    other members of that cluster.

    Parameters
    ----------
    distance : numpy.ndarray
        ``(n, n)`` distance matrix.
    labels : numpy.ndarray
        ``(n,)`` cluster ids.

    Returns
    -------
    numpy.ndarray
        Medoid item index for each cluster id, ordered by cluster id.
    """
    d = _as_distance_matrix(distance)
    unique = np.unique(labels)
    medoids = np.empty(unique.size, dtype=np.intp)
    for pos, c in enumerate(unique):
        members = np.where(labels == c)[0]
        intra = d[np.ix_(members, members)].sum(axis=1)
        medoids[pos] = members[int(np.argmin(intra))]
    return medoids


def k_means(
    embeddings: NDArray[np.float64],
    k: int,
    *,
    random_state: int | None = 0,
) -> ClusteringResult:
    """K-means on raw embeddings, returned in the common result shape.

    Provided for comparison with :func:`k_medoids`. Cluster centers from k-means
    are not data points, so the reported medoids are the items nearest each
    center (computed in the embedding space).

    Parameters
    ----------
    embeddings : numpy.ndarray
        ``(n, dim)`` array of item vectors.
    k : int
        Number of clusters.
    random_state : int or None, default 0
        Seed forwarded to scikit-learn's ``KMeans``.

    Returns
    -------
    ClusteringResult
        Labels, representative item indices, ``k``, and inertia (the k-means
        objective in embedding space).
    """
    from sklearn.cluster import KMeans

    x = np.asarray(embeddings, dtype=np.float64)
    km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    labels = km.fit_predict(x).astype(np.intp)
    centers = km.cluster_centers_
    reps = np.empty(k, dtype=np.intp)
    for c in range(k):
        members = np.where(labels == c)[0]
        if members.size == 0:
            reps[c] = c
            continue
        d2 = np.linalg.norm(x[members] - centers[c], axis=1)
        reps[c] = members[int(np.argmin(d2))]
    return ClusteringResult(
        labels=labels, medoids=reps, k=k, inertia=float(km.inertia_)
    )


def select_k_silhouette(
    distance: NDArray[np.float64],
    k_range: range | list[int],
    *,
    random_state: int | None = 0,
) -> tuple[int, dict[int, float]]:
    """Choose ``k`` by maximizing the mean silhouette score.

    For each candidate ``k`` the data is clustered with :func:`k_medoids` and
    scored with the silhouette coefficient on the precomputed distance matrix
    (Rousseeuw, 1987). Higher silhouette means tighter, better-separated
    clusters.

    Parameters
    ----------
    distance : numpy.ndarray
        ``(n, n)`` distance matrix.
    k_range : range or list of int
        Candidate cluster counts. Values outside ``[2, n - 1]`` are skipped,
        since the silhouette is undefined for ``k < 2`` or ``k >= n``.
    random_state : int or None, default 0
        Seed forwarded to :func:`k_medoids`.

    Returns
    -------
    best_k : int
        The candidate with the highest mean silhouette.
    scores : dict of int to float
        Mean silhouette per evaluated ``k`` (only the scorable candidates).

    Raises
    ------
    ValueError
        If no candidate in ``k_range`` is scorable (needs ``2 <= k <= n - 1``).
    """
    d = _as_distance_matrix(distance)
    n = d.shape[0]
    scores: dict[int, float] = {}
    for k in k_range:
        if k < 2 or k >= n:
            continue
        result = k_medoids(d, k, random_state=random_state)
        populated = np.unique(result.labels).size
        # Silhouette needs at least 2 groups, and we only trust a candidate
        # whose clustering actually populated all k clusters -- if the data
        # collapsed to fewer (e.g. duplicate points), scoring it as "k" would
        # be dishonest, so skip it.
        if populated < 2 or populated != k:
            continue
        score = float(
            silhouette_score(d, result.labels, metric="precomputed")
        )
        scores[k] = score
    if not scores:
        raise ValueError(
            "no scorable k in k_range; need at least one k with 2 <= k <= n-1"
        )
    best_k = max(scores, key=lambda k: scores[k])
    return best_k, scores
