"""End-to-end pipeline tests on synthetic questions."""

from __future__ import annotations

import numpy as np

from question_clustering import HashingEmbedder, cluster_and_order
from question_clustering.tsp import tour_length


def _topic_questions() -> list[str]:
    """Synthetic questions in two clearly distinct lexical topics."""
    margins = [
        "How are operating margins trending this year?",
        "What is driving the compression in gross margins?",
        "Where will operating leverage show up in margins?",
        "How much margin pressure comes from cost inflation?",
    ]
    capital = [
        "What is your capital allocation plan for the year?",
        "How fast will you execute the share buyback program?",
        "Will the dividend policy change at all?",
        "How much cash will you return to shareholders?",
    ]
    return margins + capital


def _run():
    embedder = HashingEmbedder(dim=256, seed=0)
    return cluster_and_order(_topic_questions(), embedder=embedder, k=2)


def test_pipeline_returns_valid_clusters():
    result = _run()
    n = len(result.questions)
    # Every question is assigned to exactly one cluster.
    assert result.clustering.labels.shape == (n,)
    all_members = np.concatenate([c.member_indices for c in result.clusters])
    assert sorted(all_members.tolist()) == list(range(n))


def test_pipeline_orders_are_valid_permutations_of_their_clusters():
    result = _run()
    for cluster in result.clusters:
        members = set(cluster.member_indices.tolist())
        order = cluster.order.tolist()
        assert set(order) == members
        assert len(order) == len(members)


def test_pipeline_two_opt_not_worse_than_nearest_neighbor():
    result = _run()
    for cluster in result.clusters:
        assert cluster.tour_length <= cluster.nn_tour_length + 1e-9


def test_pipeline_tour_length_matches_recomputation():
    result = _run()
    for cluster in result.clusters:
        members = cluster.member_indices
        sub = result.distance[np.ix_(members, members)]
        # Map global order indices back to local sub-matrix positions.
        local = [int(np.where(members == g)[0][0]) for g in cluster.order]
        recomputed = tour_length(local, sub, closed=False)
        assert np.isclose(cluster.tour_length, recomputed)


def test_pipeline_distance_matrix_well_formed():
    result = _run()
    d = result.distance
    assert np.allclose(d, d.T)
    assert np.allclose(np.diag(d), 0.0)
    assert d.min() >= 0.0
    assert d.max() <= 2.0 + 1e-12


def test_pipeline_auto_k_selection_runs():
    # No fixed k -> silhouette selection over the default range.
    embedder = HashingEmbedder(dim=256, seed=0)
    result = cluster_and_order(_topic_questions(), embedder=embedder)
    assert result.clustering.k >= 2
    assert result.silhouette_scores  # non-empty when k is auto-selected
    # The clusters still cover every question.
    all_members = np.concatenate([c.member_indices for c in result.clusters])
    assert sorted(all_members.tolist()) == list(range(len(result.questions)))


def test_pipeline_separates_distinct_lexical_topics():
    # The hashing fallback captures lexical overlap only, so this uses two
    # vocabulary-disjoint groups (it would not reliably separate paraphrases
    # that share function words like "what is the" -- that needs real sentence
    # embeddings). With no shared tokens the cross-group cosine is zero, so each
    # group lands cleanly in its own cluster.
    group_a = [
        "gross margin cost inflation pricing input",
        "margin compression cost inflation input pricing",
        "operating margin leverage cost input pricing",
    ]
    group_b = [
        "dividend buyback capital allocation shareholder cash",
        "buyback dividend capital shareholder cash allocation",
        "capital allocation dividend buyback cash shareholder",
    ]
    embedder = HashingEmbedder(dim=256, seed=0)
    result = cluster_and_order(group_a + group_b, embedder=embedder, k=2)
    labels = result.clustering.labels
    a_labels = set(labels[:3].tolist())
    b_labels = set(labels[3:].tolist())
    assert len(a_labels) == 1
    assert len(b_labels) == 1
    assert a_labels != b_labels


def test_pipeline_empty_raises():
    import pytest

    with pytest.raises(ValueError):
        cluster_and_order([], embedder=HashingEmbedder(dim=8))


def test_pipeline_medoid_order_is_permutation_of_cluster_ids():
    result = _run()
    cluster_ids = [c.cluster_id for c in result.clusters]
    assert sorted(result.medoid_order.tolist()) == sorted(cluster_ids)
