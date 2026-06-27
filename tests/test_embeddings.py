"""Tests for embedding backends and cosine distance properties."""

from __future__ import annotations

import numpy as np
import pytest

from question_clustering.embeddings import (
    HashingEmbedder,
    cosine_distance_matrix,
    cosine_similarity_matrix,
    get_embedder,
)


def _sample_questions() -> list[str]:
    return [
        "What is driving the change in operating margins?",
        "How are operating margins trending this year?",
        "What is your capital allocation plan?",
        "How much cash will you return to shareholders?",
    ]


# --- cosine distance matrix properties (work with the offline backend) ---


def _distance() -> np.ndarray:
    embedder = HashingEmbedder(dim=128, seed=0)
    emb = embedder.encode(_sample_questions())
    return cosine_distance_matrix(emb)


def test_distance_symmetric():
    d = _distance()
    assert np.allclose(d, d.T)


def test_distance_zero_diagonal():
    d = _distance()
    assert np.allclose(np.diag(d), 0.0)


def test_distance_in_zero_two_range():
    d = _distance()
    assert d.min() >= 0.0
    assert d.max() <= 2.0 + 1e-12


def test_similarity_in_minus_one_one():
    embedder = HashingEmbedder(dim=128, seed=0)
    emb = embedder.encode(_sample_questions())
    sim = cosine_similarity_matrix(emb)
    assert sim.min() >= -1.0 - 1e-12
    assert sim.max() <= 1.0 + 1e-12
    assert np.allclose(np.diag(sim), 1.0)


def test_distance_is_one_minus_similarity():
    embedder = HashingEmbedder(dim=128, seed=0)
    emb = embedder.encode(_sample_questions())
    sim = cosine_similarity_matrix(emb)
    dist = cosine_distance_matrix(emb)
    off = ~np.eye(len(emb), dtype=bool)
    assert np.allclose(dist[off], (1.0 - sim)[off])


# --- hashing embedder behavior ---


def test_hashing_embedder_deterministic():
    a = HashingEmbedder(dim=64, seed=0).encode(_sample_questions())
    b = HashingEmbedder(dim=64, seed=0).encode(_sample_questions())
    assert np.allclose(a, b)


def test_hashing_embedder_l2_normalized():
    emb = HashingEmbedder(dim=64, seed=0).encode(_sample_questions())
    norms = np.linalg.norm(emb, axis=1)
    assert np.allclose(norms, 1.0)


def test_hashing_embedder_lexical_overlap_is_closer():
    # Two questions sharing many words should be more similar than a pair that
    # shares almost none.
    qs = [
        "operating margins margins cost cost inflation",
        "operating margins margins cost cost pricing",
        "share buyback dividend capital allocation balance sheet",
    ]
    emb = HashingEmbedder(dim=256, seed=0).encode(qs)
    sim = cosine_similarity_matrix(emb)
    assert sim[0, 1] > sim[0, 2]


def test_empty_text_yields_zero_vector_then_safe_distance():
    emb = HashingEmbedder(dim=32, seed=0).encode(["", "hello world"])
    # The empty string has no tokens -> zero vector, left un-normalized.
    assert np.allclose(emb[0], 0.0)
    d = cosine_distance_matrix(emb)
    assert np.isfinite(d).all()


def test_similarity_diagonal_unit_even_for_zero_vector():
    # A zero vector must still report self-similarity 1 (unit diagonal).
    emb = HashingEmbedder(dim=32, seed=0).encode(["", "hello world"])
    sim = cosine_similarity_matrix(emb)
    assert np.allclose(np.diag(sim), 1.0)


def test_get_embedder_auto_returns_something():
    embedder = get_embedder(prefer="hashing", dim=16)
    emb = embedder.encode(["a b c", "d e f"])
    assert emb.shape == (2, 16)


def test_get_embedder_rejects_unknown():
    with pytest.raises(ValueError):
        get_embedder(prefer="nonsense")


# --- real backend: gated on the optional extra ---


def test_sentence_transformer_backend_if_installed():
    st = pytest.importorskip("sentence_transformers")
    assert st is not None
    from question_clustering.embeddings import SentenceTransformerEmbedder

    # The model is fetched from the Hugging Face hub on first use. Skip (don't
    # fail) when it cannot be loaded — e.g. an offline CI runner or reviewer
    # with no cached model and no network — so a clean clone's test suite is
    # green regardless of connectivity.
    try:
        embedder = SentenceTransformerEmbedder()
    except Exception as exc:  # noqa: BLE001 - any load/network error -> skip
        pytest.skip(f"sentence-transformers model unavailable offline: {exc}")
    emb = embedder.encode(_sample_questions())
    assert emb.shape[0] == 4
    d = cosine_distance_matrix(emb)
    assert np.allclose(np.diag(d), 0.0)
    assert d.min() >= 0.0
    assert d.max() <= 2.0 + 1e-9
