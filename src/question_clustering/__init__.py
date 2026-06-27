"""Cluster and order questions with embeddings and combinatorial optimization.

A small toolkit for organizing a corpus of questions by semantic similarity:

- **embeddings** -- encode questions into vectors (sentence-transformers when
  installed, a deterministic hashing fallback otherwise) and derive cosine
  distances.
- **clustering** -- k-medoids (PAM-style) and k-means, with silhouette-based
  selection of the number of clusters.
- **tsp** -- a from-scratch traveling-salesman ordering (nearest-neighbor
  construction plus 2-opt improvement) that sequences items along a short tour
  under ``1 - cosine`` distance.
- **relevance** -- cosine-similarity scoring of questions against a query.
- **pipeline** -- the end-to-end run: questions -> embeddings -> clusters ->
  per-cluster TSP order.

The public API is intentionally small::

    from question_clustering import cluster_and_order, get_embedder, solve_tsp

See the README for the method description and a worked example.
"""

from __future__ import annotations

from .clustering import (
    ClusteringResult,
    k_means,
    k_medoids,
    medoid_indices,
    select_k_silhouette,
)
from .embeddings import (
    Embedder,
    HashingEmbedder,
    SentenceTransformerEmbedder,
    cosine_distance_matrix,
    cosine_similarity_matrix,
    get_embedder,
    sentence_transformers_available,
)
from .pipeline import Cluster, PipelineResult, cluster_and_order
from .relevance import rank_by_relevance, relevance_scores
from .tsp import (
    nearest_neighbor_tour,
    solve_tsp,
    tour_length,
    two_opt,
)

__version__ = "0.1.0"

__all__ = [
    # embeddings
    "Embedder",
    "SentenceTransformerEmbedder",
    "HashingEmbedder",
    "get_embedder",
    "sentence_transformers_available",
    "cosine_similarity_matrix",
    "cosine_distance_matrix",
    # clustering
    "ClusteringResult",
    "k_medoids",
    "k_means",
    "select_k_silhouette",
    "medoid_indices",
    # tsp
    "tour_length",
    "nearest_neighbor_tour",
    "two_opt",
    "solve_tsp",
    # relevance
    "relevance_scores",
    "rank_by_relevance",
    # pipeline
    "Cluster",
    "PipelineResult",
    "cluster_and_order",
    "__version__",
]
