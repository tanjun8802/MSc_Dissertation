"""Tests of finite-graph unit-ball factorisation, independent of fitted models."""

import json
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
PATH = np.array([[0, 1], [0, 2], [1, 2]])


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import audit_goal_kernel

    return audit_goal_kernel


def test_leaves_and_wall_returns(audit):
    # From 1, entering the leaf at 0 is never scored for goal 1.
    # The move into 1 from 2 supplies that dot product by symmetry.
    d = audit.distances(PATH)
    np.testing.assert_array_equal(d, [[0, 1, 2], [1, 0, 1], [2, 1, 0]])
    q = audit.ideal_scores(PATH.tolist(), 0.9**d, -0.1)
    np.testing.assert_allclose(q[0, :, 2], [0.71, 0.9])
    assert q[1, 0, 0] == 1
    fit = audit.feasibility(PATH, 0.9, [0, 1, 2], 3, separation=0.7)
    assert fit["exact"]
    assert fit["min_pair_dot"] == pytest.approx(0.81)
    assert fit["uniform_error_floor"] == 0
    assert fit["min_error_if_one_pair_separated"] > 0
    low = audit.feasibility(PATH, 0.9, [0, 1, 2], 2)
    assert low["psd"] and not low["exact"]
    assert low["uniform_error_floor"] > 0


def test_minimum_norm_rank_deficient_and_outside_span(audit):
    assert audit.minimum_norm(np.ones((2, 2)), [0.25, 0.25]) == pytest.approx(0.25)
    assert np.isinf(audit.minimum_norm(np.ones((2, 2)), [0.25, 0.24]))
    assert np.isinf(audit.minimum_norm(np.array([[1, 2], [2, 1]]), [0, 0]))
    assert audit.completion_floor(np.eye(2), np.array([0.8, 0.8])) > 0
    assert audit.completion_floor(np.eye(2), np.array([0.6, 0.6])) == 0


def test_complete_bipartite_graph_indefinite_in_any_dimension(audit):
    graph = [[2, 3, 4], [2, 3, 4], [0, 1, 2], [0, 1, 3], [0, 1, 4]]
    result = audit.feasibility(graph, 0.99, list(range(5)), 100)
    assert not result["psd"] and not result["exact"]
    assert result["move_violations"] is None
    assert result["uniform_error_floor"] > 0


def test_fixed_grid_bellman_check_and_completion(audit):
    cfg = json.loads((ROOT / "configs/tbtrl_gridworldmaze_dqn_followup.json").read_text())
    states, nxt, d, kernel, targets = audit.verify_graph(cfg)
    assert len(states) == 52 and len(targets) == 12
    res = audit.feasibility(nxt, 0.99, targets, 16, separation=0.7)
    assert res["psd"] and res["positive_rank"] == 12
    assert not res["exact"]
    assert res["move_violations"] == 17
    assert res["move_max_norm"] == pytest.approx(1.024447146)
    assert res["wall_violations"] == 0 and res["uniform_error_floor"] > 0
    assert res["min_error_if_one_pair_separated"] > 0.016
    # Explicit construction with enlarged feature radius. Reproduce all and
    # only the active scores, solving for the unknown move/wall vectors.
    basis = np.linalg.cholesky(kernel[np.ix_(targets, targets)])
    scores = audit.ideal_scores(nxt, kernel, -0.1)
    norms = []
    for s, neighbours in enumerate(nxt):
        keep = np.asarray(targets) != s
        for a, x in enumerate(neighbours):
            u = scores[s, a, targets][keep]
            z = (
                basis[targets.index(x)]
                if x != s and x in targets
                else np.linalg.lstsq(basis[keep], u, rcond=None)[0]
            )
            np.testing.assert_allclose(basis[keep] @ z, u, atol=1e-10)
            norms.append(np.linalg.norm(z))
    assert max(norms) == pytest.approx(res["move_max_norm"])
    stats = audit.agreement(kernel, d, kernel, np.asarray(targets), states)
    assert stats["spearman"] == pytest.approx(1)
    assert stats["rmse"] == 0 and stats["coordinate_spearman"] < 1
    cfg["training"]["bootstrap_on_truncation"] = False
    with pytest.raises(ValueError):
        audit.verify_graph(cfg)


@pytest.mark.parametrize(
    "graph", [[[0], [1]], [[0], [1], [2]], [[1], [2], [0]], [[1], [2], [3]], [[0.5], [1], [2]]]
)
def test_invalid_graph(audit, graph):
    with pytest.raises(ValueError):
        audit.distances(graph)


@pytest.mark.parametrize(
    "kwargs",
    [
        dict(goals=[0, 0]),
        dict(goals=[2, 3]),
        dict(goals=[-1]),
        dict(dimension=True),
        dict(gamma=1.0),
        dict(wall_penalty=0.1),
        dict(separation=1.0),
    ],
)
def test_invalid_problem(audit, kwargs):
    with pytest.raises(ValueError):
        audit.feasibility(PATH, **(dict(goals=[0], gamma=0.8, dimension=2) | kwargs))


def test_invert_perturbation(audit):
    for eps in (0, 1e-20, 1e-10, 0.01, 0.9):
        assert audit.error_floor(eps + np.sqrt(2 * eps)) == pytest.approx(eps, rel=1e-10, abs=1e-23)


@pytest.mark.parametrize("ceiling", [0, 0.2, 0.7, 0.99])
def test_tight_two_score_penalty(audit, ceiling):
    weights = np.linspace(0, 1, 10001)
    upper = np.sqrt(1 - 2 * (1 - ceiling) * weights * (1 - weights))
    for k in np.linspace(0, 1, 51):
        result = audit.separation_floor(k, ceiling)
        assert result == pytest.approx(np.max(weights + (1 - weights) * k - upper), abs=1e-8)
        if k <= ceiling:
            assert result == 0
            continue
        # Construct the equality case in a two-dimensional plane.
        a, b = np.sqrt((1 + ceiling) / 2), np.sqrt((1 - ceiling) / 2)
        y = (1 - k) / (2 * b)
        p = np.array([np.sqrt(1 - y * y), y])
        np.testing.assert_allclose(
            np.array([1, k]) - np.array([[a, b], [a, -b]]) @ p, result, atol=1e-12
        )
