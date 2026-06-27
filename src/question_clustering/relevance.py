"""Score how relevant each question is to a free-text query or topic.

Relevance is the cosine similarity between a query embedding and each question
embedding, computed with the same backend used to embed the corpus. The score
is a light add-on used to rank questions within a cluster, or to surface the
questions most related to a topic of interest.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .embeddings import Embedder, cosine_similarity_matrix

__all__ = ["relevance_scores", "rank_by_relevance"]


def relevance_scores(
    query: str,
    questions: Sequence[str],
    embedder: Embedder,
) -> NDArray[np.float64]:
    """Cosine-similarity relevance of each question to ``query``.

    Parameters
    ----------
    query : str
        Topic or question to score against.
    questions : sequence of str
        The corpus of questions.
    embedder : Embedder
        Backend used to embed both the query and the questions. Reuse the same
        embedder that produced the corpus embeddings so the spaces match.

    Returns
    -------
    numpy.ndarray
        ``(len(questions),)`` array of cosine similarities in ``[-1, 1]``;
        higher means more relevant.

    Raises
    ------
    ValueError
        If ``questions`` is empty.
    """
    if len(questions) == 0:
        raise ValueError("questions must be non-empty")
    embeddings = embedder.encode([query, *questions])
    sim = cosine_similarity_matrix(embeddings)
    # Row 0 is the query; columns 1.. are the questions.
    return sim[0, 1:].astype(np.float64)


def rank_by_relevance(
    query: str,
    questions: Sequence[str],
    embedder: Embedder,
    *,
    top_k: int | None = None,
) -> list[tuple[int, float]]:
    """Rank questions by relevance to ``query``, highest first.

    Parameters
    ----------
    query : str
        Topic or question to rank against.
    questions : sequence of str
        The corpus of questions.
    embedder : Embedder
        Embedding backend (shared with the corpus).
    top_k : int or None, default None
        If given, return only the ``top_k`` most relevant questions.

    Returns
    -------
    list of (int, float)
        ``(question_index, score)`` pairs sorted by descending relevance.
    """
    if top_k is not None and top_k < 0:
        raise ValueError(f"top_k must be non-negative, got {top_k}")
    scores = relevance_scores(query, questions, embedder)
    order = np.argsort(-scores, kind="stable")
    if top_k is not None:
        order = order[:top_k]
    return [(int(i), float(scores[i])) for i in order]
