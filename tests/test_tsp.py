"""Tests for the from-scratch TSP solver."""

from __future__ import annotations

import itertools

import numpy as np

from question_clustering.tsp import (
    nearest_neighbor_tour,
    solve_tsp,
    tour_length,
    two_opt,
)


def _random_distance(n: int, seed: int = 0) -> np.ndarray:
    """A symmetric, zero-diagonal random distance matrix."""
    rng = np.random.default_rng(seed)
    pts = rng.standard_normal((n, 2))
    diff = pts[:, None, :] - pts[None, :, :]
    d = np.sqrt((diff**2).sum(axis=-1))
    np.fill_diagonal(d, 0.0)
    return d


def _is_permutation(tour, n: int) -> bool:
    return sorted(tour) == list(range(n))


def _brute_force_open_optimum(distance: np.ndarray) -> float:
    """Optimal open-path length by exhaustive permutation (small n only)."""
    n = distance.shape[0]
    best = np.inf
    for perm in itertools.permutations(range(n)):
        best = min(best, tour_length(list(perm), distance, closed=False))
    return best


def _brute_force_closed_optimum(distance: np.ndarray) -> float:
    n = distance.shape[0]
    best = np.inf
    # Fix the first node to avoid counting rotations.
    for perm in itertools.permutations(range(1, n)):
        tour = [0, *perm]
        best = min(best, tour_length(tour, distance, closed=True))
    return best


# --- validity of the nearest-neighbor construction ---


def test_nearest_neighbor_is_valid_permutation():
    d = _random_distance(12, seed=1)
    tour = nearest_neighbor_tour(d, start=3)
    assert tour[0] == 3
    assert _is_permutation(tour, 12)


def test_nearest_neighbor_visits_every_node_once():
    d = _random_distance(20, seed=2)
    tour = nearest_neighbor_tour(d)
    assert len(tour) == 20
    assert len(set(tour)) == 20


# --- the key property: 2-opt never increases tour length ---


def test_two_opt_never_increases_length_open():
    for seed in range(8):
        d = _random_distance(15, seed=seed)
        nn = nearest_neighbor_tour(d)
        nn_len = tour_length(nn, d, closed=False)
        improved = two_opt(nn, d, closed=False)
        imp_len = tour_length(improved, d, closed=False)
        assert imp_len <= nn_len + 1e-9
        assert _is_permutation(improved, 15)


def test_two_opt_never_increases_length_closed():
    for seed in range(8):
        d = _random_distance(15, seed=seed)
        nn = nearest_neighbor_tour(d)
        nn_len = tour_length(nn, d, closed=True)
        improved = two_opt(nn, d, closed=True)
        imp_len = tour_length(improved, d, closed=True)
        assert imp_len <= nn_len + 1e-9
        assert _is_permutation(improved, 15)


def test_two_opt_output_is_valid_permutation():
    d = _random_distance(25, seed=42)
    nn = nearest_neighbor_tour(d)
    improved = two_opt(nn, d)
    assert _is_permutation(improved, 25)


def test_solve_tsp_returns_consistent_length():
    d = _random_distance(18, seed=7)
    tour, length = solve_tsp(d)
    assert _is_permutation(tour, 18)
    assert np.isclose(length, tour_length(tour, d, closed=False))


# --- recovering a known optimum on a tiny instance ---


def test_recovers_optimum_small_open():
    # Multi-start 2-opt (the solve_tsp default) reaches the global optimum on
    # the large majority of tiny instances, and is never far from it. 2-opt
    # reaches only a *local* optimum, so a handful of instances stay slightly
    # above the brute-force optimum; that residual is bounded, not exact.
    exact = 0
    total = 15
    for seed in range(total):
        d = _random_distance(7, seed=seed)
        _, length = solve_tsp(d, closed=False)
        opt = _brute_force_open_optimum(d)
        assert length <= opt * (1.0 + 1e-2) + 1e-9, (seed, length, opt)
        if np.isclose(length, opt, atol=1e-9):
            exact += 1
    assert exact >= total - 2  # at most a couple of 2-opt-local optima


def test_recovers_optimum_small_closed():
    exact = 0
    total = 15
    for seed in range(total):
        d = _random_distance(7, seed=seed)
        _, length = solve_tsp(d, closed=True)
        opt = _brute_force_closed_optimum(d)
        assert length <= opt * (1.0 + 1e-2) + 1e-9, (seed, length, opt)
        if np.isclose(length, opt, atol=1e-9):
            exact += 1
    assert exact >= total - 2


def test_recovers_known_square_optimum():
    # Four points on a unit square. The optimal closed tour traverses the
    # perimeter (length 4), never the diagonals.
    d = np.array(
        [
            [0.0, 1.0, np.sqrt(2), 1.0],
            [1.0, 0.0, 1.0, np.sqrt(2)],
            [np.sqrt(2), 1.0, 0.0, 1.0],
            [1.0, np.sqrt(2), 1.0, 0.0],
        ]
    )
    tour, length = solve_tsp(d, closed=True)
    assert np.isclose(length, 4.0)
    assert _is_permutation(tour, 4)


def test_two_opt_fixes_a_crossing():
    # A path with an obvious crossing on the unit square; 2-opt should uncross
    # it. Points: 0=(0,0), 1=(1,0), 2=(1,1), 3=(0,1).
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    diff = pts[:, None, :] - pts[None, :, :]
    d = np.sqrt((diff**2).sum(axis=-1))
    # Crossing closed tour 0->2->1->3->0 has two diagonals.
    crossing = [0, 2, 1, 3]
    crossing_len = tour_length(crossing, d, closed=True)
    fixed = two_opt(crossing, d, closed=True)
    fixed_len = tour_length(fixed, d, closed=True)
    assert fixed_len < crossing_len
    assert np.isclose(fixed_len, 4.0)


# --- edge cases ---


def test_trivial_sizes():
    assert tour_length([0], _random_distance(1), closed=False) == 0.0
    one = np.zeros((1, 1))
    tour, length = solve_tsp(one)
    assert tour == [0]
    assert length == 0.0
    two = np.array([[0.0, 0.5], [0.5, 0.0]])
    tour, length = solve_tsp(two)
    assert _is_permutation(tour, 2)
    assert np.isclose(length, 0.5)


def test_tour_length_empty_is_zero():
    # A trivial tour short-circuits before the matrix is even validated.
    assert tour_length([], np.zeros((0, 0)), closed=False) == 0.0


def test_two_opt_moves_open_path_endpoint():
    # The open-path optimum requires moving the far node (index 1) from the
    # front of the tour to the back -- only possible if endpoints are free.
    xs = np.array([0.0, 10.0, 1.0, 2.0, 3.0])
    d = np.abs(xs[:, None] - xs[None, :])
    tour, length = solve_tsp(d, closed=False)
    assert _is_permutation(tour, 5)
    # The true open optimum places 0..,1 with node 1 at an end, length 10.
    assert np.isclose(length, 10.0)
    assert tour[0] == 1 or tour[-1] == 1


def test_two_opt_moves_trailing_open_endpoint_in_one_run():
    # A single two_opt run (no multi-start) must be able to move BOTH the
    # leading and the trailing endpoint. Here the optimum requires reversing a
    # suffix so the far node (index 3) lands at an end; if the trailing endpoint
    # were pinned, two_opt would stall above the optimum.
    xs = np.array([0.0, 1.0, 2.0, 11.0])
    d = np.abs(xs[:, None] - xs[None, :])
    improved = two_opt([0, 3, 1, 2], d, closed=False)
    assert _is_permutation(improved, 4)
    # Optimal open path is 0-1-2-3 (or its reverse), length 11.
    assert np.isclose(tour_length(improved, d, closed=False), 11.0)


def test_two_opt_matches_bruteforce_open_from_single_start():
    # Without multi-start, single-run two_opt should already reach the brute
    # optimum on most tiny instances now that both endpoints are free.
    exact = 0
    total = 12
    for seed in range(total):
        d = _random_distance(6, seed=seed)
        nn = nearest_neighbor_tour(d, start=0)
        length = tour_length(two_opt(nn, d, closed=False), d, closed=False)
        opt = _brute_force_open_optimum(d)
        # Single-start 2-opt is a heuristic: it reaches a local optimum that can
        # sit a few percent above the global one. The tight guarantee belongs to
        # the multi-start solve_tsp, exercised in test_recovers_optimum_small_*.
        assert length <= opt * (1.0 + 0.1) + 1e-9
        if np.isclose(length, opt, atol=1e-9):
            exact += 1
    assert exact >= total - 3


def test_solve_tsp_rejects_asymmetric():
    import pytest

    asym = np.array([[0.0, 1.0, 5.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    with pytest.raises(ValueError):
        solve_tsp(asym)
