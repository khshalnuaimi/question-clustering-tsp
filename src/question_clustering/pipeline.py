"""End-to-end pipeline: questions -> embeddings -> clusters -> TSP order.

The pipeline ties the pieces together:

1. Embed the questions (real sentence embeddings if available, hashing fallback
   otherwise).
2. Build the cosine distance matrix ``1 - cosine_similarity``.
3. Cluster with k-medoids, choosing ``k`` by silhouette unless one is fixed.
4. Within each cluster, solve an approximate TSP (nearest-neighbor + 2-opt) on
   the sub-distance-matrix to order the questions along a short semantic tour.

The result is a list of clusters, each with its medoid, its members, and an
ordered reading sequence with the tour length.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from .clustering import ClusteringResult, k_medoids, select_k_silhouette
from .embeddings import Embedder, cosine_distance_matrix, get_embedder
from .tsp import solve_tsp

__all__ = ["Cluster", "PipelineResult", "cluster_and_order"]


@dataclass(frozen=True)
class Cluster:
    """A single cluster with its TSP-ordered reading sequence.

    Attributes
    ----------
    cluster_id : int
        The cluster's label.
    member_indices : numpy.ndarray
        Indices (into the original question list) of the cluster's members.
    medoid_index : int
        Index (into the original list) of the cluster's representative question.
    order : numpy.ndarray
        Member indices reordered along the TSP tour, i.e. a coherent reading
        sequence. Indices refer to the original question list.
    tour_length : float
        Length of the ordered open path under cosine distance.
    nn_tour_length : float
        Length of the nearest-neighbor seed before 2-opt, for comparison.
    """

    cluster_id: int
    member_indices: NDArray[np.intp]
    medoid_index: int
    order: NDArray[np.intp]
    tour_length: float
    nn_tour_length: float


@dataclass(frozen=True)
class PipelineResult:
    """Full pipeline output.

    Attributes
    ----------
    questions : list of str
        The input questions, unchanged.
    embeddings : numpy.ndarray
        ``(n, dim)`` embedding matrix.
    distance : numpy.ndarray
        ``(n, n)`` cosine distance matrix.
    clustering : ClusteringResult
        The raw clustering outcome.
    clusters : list of Cluster
        One :class:`Cluster` per cluster id, each TSP-ordered.
    silhouette_scores : dict of int to float
        Mean silhouette per evaluated ``k`` (empty if ``k`` was fixed).
    medoid_order : numpy.ndarray
        Cluster ids ordered by a TSP tour over the cluster medoids, giving a
        coherent reading order *across* clusters. Refers to the
        ``cluster_id`` field of :attr:`clusters`.
    """

    questions: list[str]
    embeddings: NDArray[np.float64]
    distance: NDArray[np.float64]
    clustering: ClusteringResult
    clusters: list[Cluster]
    silhouette_scores: dict[int, float]
    medoid_order: NDArray[np.intp]


def _order_cluster(
    distance: NDArray[np.float64], members: NDArray[np.intp]
) -> tuple[NDArray[np.intp], float, float]:
    """TSP-order one cluster; return ordered indices and tour lengths."""
    if members.size <= 1:
        return members.copy(), 0.0, 0.0
    sub = distance[np.ix_(members, members)]
    # Nearest-neighbor seed length (for the 2-opt-vs-NN comparison).
    from .tsp import nearest_neighbor_tour, tour_length

    nn = nearest_neighbor_tour(sub, start=0)
    nn_len = tour_length(nn, sub, closed=False)
    local_order, length = solve_tsp(sub, start=0, closed=False)
    ordered = members[np.asarray(local_order, dtype=np.intp)]
    return ordered, float(length), float(nn_len)


def cluster_and_order(
    questions: Sequence[str],
    *,
    embedder: Embedder | None = None,
    k: int | None = None,
    k_range: range | list[int] | None = None,
    random_state: int | None = 0,
) -> PipelineResult:
    """Embed, cluster, and TSP-order a corpus of questions.

    Parameters
    ----------
    questions : sequence of str
        The question corpus.
    embedder : Embedder or None, default None
        Embedding backend. If ``None``, :func:`get_embedder` picks the best
        available backend (real sentence embeddings, else the hashing fallback).
    k : int or None, default None
        Fixed number of clusters. If ``None``, ``k`` is chosen by silhouette
        over ``k_range``.
    k_range : range or list of int or None, default None
        Candidate cluster counts for silhouette selection. Ignored when ``k`` is
        given. Defaults to ``range(2, min(8, n))`` when ``k`` is ``None``.
    random_state : int or None, default 0
        Seed forwarded to clustering for reproducibility.

    Returns
    -------
    PipelineResult
        Embeddings, distance matrix, clustering, and per-cluster TSP orders.

    Raises
    ------
    ValueError
        If ``questions`` is empty.
    """
    items = list(questions)
    n = len(items)
    if n == 0:
        raise ValueError("questions must be non-empty")

    if embedder is None:
        embedder = get_embedder()

    embeddings = embedder.encode(items)
    distance = cosine_distance_matrix(embeddings)

    silhouette_scores: dict[int, float] = {}
    if k is None:
        if n < 3:
            chosen_k = 1
        else:
            if k_range is None:
                k_range = range(2, min(8, n))
            chosen_k, silhouette_scores = select_k_silhouette(
                distance, k_range, random_state=random_state
            )
    else:
        chosen_k = k

    clustering = k_medoids(distance, chosen_k, random_state=random_state)

    clusters: list[Cluster] = []
    for c in range(clustering.k):
        members = np.where(clustering.labels == c)[0].astype(np.intp)
        if members.size == 0:
            continue
        ordered, length, nn_len = _order_cluster(distance, members)
        clusters.append(
            Cluster(
                cluster_id=c,
                member_indices=members,
                medoid_index=int(clustering.medoids[c]),
                order=ordered,
                tour_length=length,
                nn_tour_length=nn_len,
            )
        )

    # Order the clusters against one another by a TSP tour over their medoids,
    # so the clusters themselves read in a coherent sequence.
    cluster_ids = np.array([c.cluster_id for c in clusters], dtype=np.intp)
    if cluster_ids.size <= 1:
        medoid_order = cluster_ids.copy()
    else:
        medoid_idx = np.array([c.medoid_index for c in clusters], dtype=np.intp)
        medoid_sub = distance[np.ix_(medoid_idx, medoid_idx)]
        local_order, _ = solve_tsp(medoid_sub, start=0, closed=False)
        medoid_order = cluster_ids[np.asarray(local_order, dtype=np.intp)]

    return PipelineResult(
        questions=items,
        embeddings=embeddings,
        distance=distance,
        clustering=clustering,
        clusters=clusters,
        silhouette_scores=silhouette_scores,
        medoid_order=medoid_order,
    )
