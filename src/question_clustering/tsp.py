"""Traveling-salesman ordering of a set of items, implemented from scratch.

Given a symmetric distance matrix over ``n`` items, the goal is to find a short
*open path* (a Hamiltonian path) that visits every item exactly once. Ordering a
cluster of questions this way places semantically adjacent questions next to one
another, which makes the cluster read as a coherent sequence rather than an
arbitrary list.

The solver has two stages:

1. **Nearest-neighbor construction.** Start from a fixed item and repeatedly
   move to the closest not-yet-visited item. Cheap, but typically leaves a few
   obvious crossings.
2. **2-opt improvement** (Croes, 1958). Repeatedly reverse a path segment
   whenever doing so shortens the tour, until no improving reversal remains.
   2-opt is monotonically non-increasing in tour length, so the returned path is
   never worse than the nearest-neighbor seed.

Tours are scored as *open paths* by default (the cost of the ``n - 1`` edges
along the path, with no return edge to the start). Set ``closed=True`` to score
and optimize a closed tour (a cycle that returns to the start).
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

__all__ = ["tour_length", "nearest_neighbor_tour", "two_opt", "solve_tsp"]


def _as_distance_matrix(
    distance: NDArray[np.float64], *, require_symmetric: bool = True
) -> NDArray[np.float64]:
    """Validate and return a square distance matrix as a float array.

    The 2-opt delta formula assumes the graph is undirected, i.e. the matrix is
    symmetric. A non-symmetric matrix would silently mis-account edge swaps, so
    symmetry is checked (with a numerical tolerance) by default.
    """
    d = np.asarray(distance, dtype=np.float64)
    if d.ndim != 2 or d.shape[0] != d.shape[1]:
        raise ValueError("distance must be a square 2-D matrix")
    if d.shape[0] == 0:
        raise ValueError("distance matrix must contain at least one item")
    if require_symmetric and not np.allclose(d, d.T, atol=1e-8):
        raise ValueError(
            "distance matrix must be symmetric; the 2-opt solver assumes an "
            "undirected graph"
        )
    return d


def tour_length(
    tour: list[int] | NDArray[np.intp],
    distance: NDArray[np.float64],
    *,
    closed: bool = False,
) -> float:
    """Total length of a tour over a distance matrix.

    Parameters
    ----------
    tour : list of int
        Visiting order: a permutation of ``range(n)``.
    distance : numpy.ndarray
        Square ``(n, n)`` symmetric distance matrix.
    closed : bool, default False
        If ``True``, include the edge from the last item back to the first
        (a closed cycle). If ``False``, score the open path of ``n - 1`` edges.

    Returns
    -------
    float
        Sum of edge distances along the tour. ``0.0`` for a tour of length
        ``0`` or ``1`` (no edges), evaluated before the matrix is validated so a
        trivial tour over an empty matrix is also ``0.0``.
    """
    t = np.asarray(tour, dtype=np.intp)
    if t.size < 2:
        return 0.0
    d = _as_distance_matrix(distance)
    starts = t[:-1]
    ends = t[1:]
    total = float(d[starts, ends].sum())
    if closed:
        total += float(d[t[-1], t[0]])
    return total


def nearest_neighbor_tour(
    distance: NDArray[np.float64],
    *,
    start: int = 0,
) -> list[int]:
    """Greedy nearest-neighbor construction of a tour.

    Begins at ``start`` and repeatedly visits the closest item not yet on the
    tour. Already-visited items are masked out, so the result is always a valid
    permutation visiting every item exactly once.

    Parameters
    ----------
    distance : numpy.ndarray
        Square ``(n, n)`` symmetric distance matrix.
    start : int, default 0
        Index of the first item on the tour.

    Returns
    -------
    list of int
        A permutation of ``range(n)`` beginning at ``start``.
    """
    d = _as_distance_matrix(distance)
    n = d.shape[0]
    if not 0 <= start < n:
        raise ValueError(f"start must be in [0, {n}), got {start}")

    visited = np.zeros(n, dtype=bool)
    visited[start] = True
    tour = [start]
    current = start
    for _ in range(n - 1):
        # Mask visited items with +inf so argmin never returns them.
        candidates = np.where(visited, np.inf, d[current])
        nxt = int(np.argmin(candidates))
        visited[nxt] = True
        tour.append(nxt)
        current = nxt
    return tour


def two_opt(
    tour: list[int],
    distance: NDArray[np.float64],
    *,
    closed: bool = False,
    max_passes: int = 1000,
) -> list[int]:
    """Improve a tour with 2-opt segment reversals (Croes, 1958).

    A 2-opt move removes two edges and reconnects the path by reversing the
    segment between them. The move is applied only when it strictly shortens the
    tour (by more than a small tolerance), so tour length is monotonically
    non-increasing and the routine terminates at a 2-opt-local optimum.

    Parameters
    ----------
    tour : list of int
        Initial tour (e.g. from :func:`nearest_neighbor_tour`). Copied, not
        mutated.
    distance : numpy.ndarray
        Square ``(n, n)`` symmetric distance matrix.
    closed : bool, default False
        Optimize a closed cycle if ``True``, otherwise an open path. For an open
        path the two endpoints are free to move; for a closed cycle the wrap-
        around edge is also considered.
    max_passes : int, default 1000
        Safety cap on full improvement sweeps. The loop normally exits earlier,
        when a sweep finds no improving move.

    Returns
    -------
    list of int
        An improved tour, never longer than the input.
    """
    d = _as_distance_matrix(distance)
    route = list(tour)
    n = len(route)
    if n < 3:
        # No non-trivial 2-opt move exists.
        return route

    eps = 1e-12

    # A 2-opt move reverses the segment route[i..j]. For an OPEN path the two
    # endpoints are genuinely free: reversing a prefix (i == 0) or a suffix
    # (j == n-1) is allowed, and only the boundary edges that actually exist
    # contribute to the change in length. For a CLOSED cycle every node has both
    # a predecessor and a successor (the wrap-around edge closes the loop), so
    # the start endpoint is fixed by convention (i >= 1) to avoid enumerating
    # rotations of the same cycle, and the segment end may reach the wrap edge.
    # An open path lets j reach the final index n-1 (reversing a suffix moves
    # the trailing endpoint); the missing outgoing edge there is handled by the
    # has_out guard below. A closed cycle also lets the segment end reach the
    # wrap edge. So j ranges up to n in both cases; only the open start endpoint
    # is free (i_start = 0), while the closed start is pinned (i_start = 1) to
    # avoid enumerating rotations of the same cycle.
    i_start = 0 if not closed else 1

    for _ in range(max_passes):
        improved = False
        for i in range(i_start, n - 1):
            for j in range(i + 1, n):
                b = route[i]  # first node of the segment
                c = route[j]  # last node of the segment
                # Incoming edge (a, b): exists for a closed tour always, and for
                # an open path only when i > 0.
                has_in = closed or i > 0
                # Outgoing edge (c, e): exists for a closed tour always (wrapping
                # to the start), and for an open path only when j < n-1.
                has_out = closed or j < n - 1
                if not has_in and not has_out:
                    continue  # reversing the whole open path changes nothing
                a = route[i - 1]  # valid index; for closed i>=1, for open i>0
                e = route[(j + 1) % n]
                removed = 0.0
                added = 0.0
                if has_in:
                    removed += d[a, b]
                    added += d[a, c]
                if has_out:
                    removed += d[c, e]
                    added += d[b, e]
                delta = added - removed
                if delta < -eps:
                    route[i : j + 1] = route[i : j + 1][::-1]
                    improved = True
        if not improved:
            break
    return route


def solve_tsp(
    distance: NDArray[np.float64],
    *,
    start: int = 0,
    closed: bool = False,
    max_passes: int = 1000,
    restarts: int | None = None,
) -> tuple[list[int], float]:
    """Order items by solving an approximate TSP: nearest-neighbor + 2-opt.

    Constructs one or more nearest-neighbor tours from different starting items,
    refines each with 2-opt, and keeps the shortest. 2-opt only reaches a
    *local* optimum, and that optimum depends on the starting tour; trying
    several starts (multi-start) escapes most poor local optima and, on the
    small instances typical of per-cluster ordering, recovers the global
    optimum on the large majority of cases.

    Parameters
    ----------
    distance : numpy.ndarray
        Square ``(n, n)`` symmetric distance matrix. A natural choice for
        semantic ordering is ``1 - cosine_similarity`` between item embeddings.
    start : int, default 0
        Starting item used when ``restarts`` resolves to a single start.
    closed : bool, default False
        Whether to optimize a closed cycle (``True``) or an open path
        (``False``).
    max_passes : int, default 1000
        Safety cap forwarded to :func:`two_opt`.
    restarts : int or None, default None
        Number of distinct starting items to try. ``None`` (the default) tries
        every item as a start when ``n <= 20`` and otherwise a single start at
        ``start`` -- cheap exhaustive multi-start on the small graphs this
        toolkit produces, and a bounded one-shot on larger graphs. An explicit
        integer caps the number of starts, drawn as ``start, start+1, ...``.

    Returns
    -------
    tour : list of int
        The shortest ordered visiting sequence found (a permutation of
        ``range(n)``).
    length : float
        Length of ``tour`` under ``distance`` and the chosen ``closed`` flag.
    """
    d = _as_distance_matrix(distance)
    n = d.shape[0]
    if n <= 1:
        return list(range(n)), 0.0

    if restarts is None:
        starts = range(n) if n <= 20 else [start % n]
    else:
        count = max(1, min(restarts, n))
        starts = [(start + offset) % n for offset in range(count)]

    best_tour: list[int] | None = None
    best_len = np.inf
    for s in starts:
        seed = nearest_neighbor_tour(d, start=s)
        refined = two_opt(seed, d, closed=closed, max_passes=max_passes)
        length = tour_length(refined, d, closed=closed)
        if length < best_len:
            best_len = length
            best_tour = refined
    assert best_tour is not None  # starts is always non-empty for n >= 1
    return best_tour, float(best_len)
