"""Numerical witnesses for retrospective diagnostics. No new model is trained."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_factor_drift

    return audit_factor_drift


def test_outside_inside_and_radius_are_different_quantities(audit):
    row = audit.split_drift([[2], [0]], [4, 3], [0.5], radius=1.0)
    # Current (1,0), projection (4,0), nearest admissible (2,0).
    assert row["drift"] == 18
    assert row["outside"] == row["inside"] == 9
    assert row["norm_cost"] == pytest.approx(4)
    assert row["readout_room"] == pytest.approx(5)
    assert row["min_norm"] == 2


def test_shared_vector_must_match_both_outputs_at_once(audit):
    row = audit.split_drift([[1], [1]], [1, -1], [0])
    assert row["outside"] == pytest.approx(2)
    assert row["readout_room"] == pytest.approx(0, abs=1e-13)
    for y in ([1], [-1]):
        assert audit.split_drift([[1]], y, [0])["outside"] == 0


def test_non_orthogonal_reparameterisation_preserves_unconstrained_drift(audit):
    x = np.array([[1.0, 2.0], [2.0, 1.0], [1.0, -1.0]])
    code = np.array([0.1, -0.7])
    y = np.array([2.0, 3.0, 4.0])
    t = np.array([[3.0, 1.0], [0.0, 1.0]])
    before = audit.split_drift(x, y, code)
    after = audit.split_drift(x @ t, y, np.linalg.solve(t, code))
    for key in ("drift", "outside", "inside"):
        assert before[key] == pytest.approx(after[key])
    assert before["min_norm"] != pytest.approx(after["min_norm"])


def test_radius_solution_matches_dense_two_dimensional_boundary(audit):
    rng = np.random.default_rng(301)
    for _ in range(4):
        x = rng.normal(size=(9, 2))
        y = rng.normal(size=9) * 10
        row = audit.split_drift(x, y, [0, 0], radius=0.3)
        assert row["min_norm"] > 0.3
        t = np.linspace(0, 2 * np.pi, 10001)
        samples = 0.3 * np.vstack([np.cos(t), np.sin(t)])
        grid = np.square(x @ samples - y[:, None]).sum(0)
        assert row["residual_floor"] == pytest.approx(grid.min(), abs=1e-5)


def test_empty_rank_and_invalid_design(audit):
    assert audit.split_drift([[0], [0]], [2, 3], [1], 1.0)["outside"] == 13
    for a, y, w, r in (
        ([[np.nan]], [1], [0], 1),
        ([[1]], [1], [2], 1),
        ([[1]], [1, 2], [1], 1),
        ([[1]], [1], [1], 0),
    ):
        with pytest.raises(ValueError):
            audit.split_drift(a, y, w, r)


def test_max_min_bounds_on_orthogonal_constraints_and_duplicate_actions(audit):
    pytest.importorskip("scipy.optimize")
    x = np.array([[[1.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 1.0]]])
    result = audit.margin_bounds(x, [0, 1], 2)
    assert result["status"] == "attainable"
    assert result["lower"] == pytest.approx(np.sqrt(2))
    # A box-optimal simplex witness can put all mass on one row. Its
    # Euclidean upper bound is valid but need not coincide with the optimum.
    assert np.sqrt(2) - 1e-10 <= result["upper"] <= 2 + 1e-10
    x[0, 0] = x[0, 1]
    assert audit.margin_bounds(x, [0, 1], 1)["status"] == "excluded"


def test_conflicting_choices_admit_no_strict_margin(audit):
    pytest.importorskip("scipy.optimize")
    x = np.array([[[1.0], [0.0]], [[1.0], [0.0]]])
    assert audit.margin_bounds(x, [0, 0], 1.0)["lower"] == pytest.approx(1.0)
    result = audit.margin_bounds(x, [1, 0], 1.0)
    assert result["status"] == "excluded"
    assert result["upper"] == pytest.approx(0.0, abs=1e-10)
    assert result["supporting_constraints"] == 2
    for bad in ([-1, 0], [0, 2], [1], [1.5, 0]):
        with pytest.raises(ValueError):
            audit.margin_bounds(x, bad, 1.0)


def test_identical_decisions_can_survive_unavoidable_score_error(audit):
    pytest.importorskip("scipy.optimize")
    design = np.array([[[1.0], [0.0]], [[0.0], [1.0]]])
    acquired = np.array([[1.0, 0.0], [0.0, 0.5]])
    stats = audit.split_drift(design.reshape(-1, 1), acquired.ravel(), [0.0])
    assert stats["outside"] > 0
    assert audit.margin_bounds(design, acquired.argmax(1), 1.0)["status"] == "attainable"
