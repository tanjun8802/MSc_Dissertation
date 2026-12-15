"""Small algebraic controls for the shared-target, tie-aware action probe."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    pytest.importorskip("scipy.optimize")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_optimal_actions

    return audit_optimal_actions


def test_accepting_a_tied_action_changes_feasibility(audit):
    # First cell needs w>0. At the second either 0 or 1 will do, but
    # forcing the lower-index action 0 would require w<0.
    x = np.array([[[1.0], [0.0], [0.0]], [[-1.0], [1.0], [0.0]]])
    optimum = np.array([[1, 0, 0], [1, 1, 0]], dtype=bool)
    result = audit.optimal_bounds(x, optimum, 1.0)
    assert result["status"] == "attainable"
    assert result["branches"] == 2
    assert result["lower"] == pytest.approx(1.0)
    optimum[1, 1] = False
    assert audit.optimal_bounds(x, optimum, 1.0)["status"] == "excluded"


def test_identical_winners_need_no_gap_between_each_other(audit):
    good = np.array([[True, True, False], [True, True, True]])
    x = np.array([[[1.0], [1.0], [0.0]], [[1.0], [2.0], [3.0]]])
    assert audit.optimal_bounds(x, good, 0.5)["lower"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="cap"):
        audit.optimal_bounds(x, good, 0.5, limit=1)
    with pytest.raises(ValueError, match="optimal set"):
        audit.optimal_bounds(x, ~good, 0.5)
    with pytest.raises(ValueError, match="inferior"):
        audit.optimal_bounds(x, np.ones_like(good), 0.5)


def test_tie_solver_matches_every_one_dimensional_small_problem(audit):
    # A scalar code has only two nonzero directions. Direct enumeration is exact.
    good = np.array([[True, False, True], [True, True, False]])
    for choices in product((-1.0, 1.0), repeat=6):
        x = np.array(choices).reshape(2, 3)
        optimum = 0.0
        for code in (-0.5, 0.5):
            scores = x * code
            gap = np.where(good, scores, -np.inf).max(1) - np.where(~good, scores, -np.inf).max(1)
            optimum = max(optimum, float(gap.min()))
        row = audit.optimal_bounds(x[..., None], good, 0.5)
        assert row["lower"] == pytest.approx(optimum)
        assert row["upper"] + 1e-10 >= optimum
        assert (row["status"] == "attainable") == (optimum > 0)


def test_minimum_norm_refinement_resolves_a_wasteful_box_vertex(audit):
    # An infinity-norm optimum at [1,1] can leave unused attainable margin on
    # the Euclidean ball. The best unit direction is proportional to [1,0.1].
    _, result = audit.gap_witness([[1.0, 0.1]], 1.0, 0.95)
    assert result["status"] == "attainable"
    assert result["lower"] == pytest.approx(np.hypot(1, 0.1), abs=1e-6)


def test_check_labels_against_shortest_paths(audit):
    ref = dict(
        successors=np.array([[0, 1], [2, 1], [2, 2]]),
        goal_index=2,
        horizon=2,
        bellman_residual=0.0,
        q=np.array([[0.3, 0.9], [1.0, 0.3], [0.0, 0.0]]),
    )
    indices, answers = audit.shortest_actions(ref)
    assert indices.tolist() == [0, 1] and answers.tolist() == [[False, True], [True, False]]
    with pytest.raises(ValueError, match="disagrees"):
        audit.shortest_actions(dict(ref, horizon=1))
    ref["q"][0, 0] = 1.0
    with pytest.raises(ValueError, match="disagrees"):
        audit.shortest_actions(ref)


def test_pairing_detects_missing_and_duplicate_targets(audit):
    rows = [
        dict(
            split=split,
            case=case,
            phase=stage,
            seed=42,
            x=1,
            y=j,
            starts=3,
            successes=1,
            exact=0,
            status="excluded",
        )
        for j, split in enumerate(("prior", "unseen", "latest"))
        for case, stage in product(audit.CASES, audit.STAGES)
    ]
    assert len(list(audit.aggregate(rows))) == 27
    for broken in (rows[:-1], rows + [rows[-1]]):
        with pytest.raises(ValueError, match="once"):
            list(audit.aggregate(broken))
