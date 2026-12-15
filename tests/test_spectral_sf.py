"""Independent finite-graph checks for the Online Spectral-SF adaptation."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tbtrl.experiments import spectral_sf as spectral
from tbtrl.experiments.config import load_config

ROOT = Path(__file__).resolve().parents[1]


def _graph(rank):
    # Two cells with two actions each, with all subsequent action choices observed.
    dest = np.array([0, 1, 0, 1])
    links = np.arange(4)[None, :] // 2 == dest[:, None]
    adjacency = links.astype(float) + links.T.astype(float)
    transition = adjacency / adjacency.sum(1, keepdims=True)
    return spectral._basis(links, dest, 2, rank=rank), transition


@pytest.mark.parametrize(
    "terminal", [[False] * 4, [True] * 4, [True, False, True, False], [False, True, False, True]]
)
def test_full_rank_spectral_values_stop_at_goal_on_reference_walk(terminal):
    basis, P = _graph(4)
    terminal = np.array(terminal)
    gamma = 0.91
    psi = basis.successor(terminal, gamma)
    reward = np.array([1.0, -0.1, 0.3, -0.7])
    w = basis.phi.T @ (basis.degree * reward)
    # Solve the original four scalar Bellman equations by iteration.
    value = np.zeros_like(reward)
    for _ in range(500):
        value = reward + gamma * (~terminal) * (P @ value)
    np.testing.assert_allclose(psi @ w, value, atol=1e-10)
    np.testing.assert_allclose(psi[terminal], basis.phi[terminal], atol=1e-10)


def test_truncated_reference_solution_has_orthogonal_residual():
    basis, P = _graph(2)
    terminal = np.array([True, False, False, False])
    gamma = 0.87
    psi = basis.successor(terminal, gamma)
    residual = psi - basis.phi - gamma * (~terminal[:, None]) * (P @ psi)
    np.testing.assert_allclose(basis.phi.T @ (basis.degree[:, None] * residual), 0, atol=1e-10)
    assert np.linalg.norm(residual) > 1e-4


def test_projecting_old_reward_readouts_accounts_for_rotation_and_rank_change():
    old, _ = _graph(4)
    new, _ = _graph(2)
    weights = np.array([[0.2, 1.0, -0.4, 0.8], [0.4, -1.0, -0.1, 0.1]])
    transformed = new.transfer(old, weights)
    errors = weights @ old.phi.T - transformed @ new.phi.T
    np.testing.assert_allclose((errors * new.degree) @ new.phi, 0, atol=1e-10)
    # Changing orthonormal coordinates must leave the represented rewards intact.
    flipped = spectral._Basis(-old.phi, old.degree, old.eigenvalues)
    np.testing.assert_allclose(flipped.transfer(old, weights), -weights, atol=1e-10)


def test_edges_are_observed_consecutive_actions_only_with_no_episode_link():
    learner = spectral._Spectral((4, 2))
    learner.append_task()
    learner.observe(None, 0, 1)
    learner.observe(0, 3, 2)
    learner.observe(None, 4, 0)
    assert np.argwhere(learner.graph).tolist() == [[0, 3]]
    with pytest.raises(ValueError, match="unrelated"):
        learner.observe(0, 4, 0)
    with pytest.raises(ValueError, match="deterministic"):
        learner.observe(None, 4, 1)
    learner.rebuild()
    assert not learner.rebuild()
    assert not learner.basis.phi[6:].any()
    copy = spectral._Spectral.restore(learner.serialize(), 1)
    np.testing.assert_array_equal(copy.graph, learner.graph)
    np.testing.assert_array_equal(copy.weights, learner.weights)
    with pytest.raises(ValueError, match="basis"):
        spectral._Spectral.restore(learner.serialize() | {"basis_sha256": "changed"}, 1)


def test_reward_adam_includes_l2_and_predicts_on_actual_action_node():
    w = np.array([0.2, -0.8, 0.15])
    feature = np.array([0.5, -0.3, 0])
    reward = 1.0
    grad = (feature @ w - reward) * feature + spectral.L2 * w
    expected = w - spectral.LR * grad / (np.abs(grad) + 1e-8)
    spectral._Adam(w).step(w, feature, reward)
    np.testing.assert_allclose(w, expected, atol=1e-14)


def test_new_cell_gets_a_reward_update_before_scheduled_refresh():
    learner = spectral._Spectral((3, 2))
    learner.append_task()
    learner.observe(None, 0, 1)
    learner.rebuild()
    learner.append_task()
    # First step of task two, from a previously unseen cell into its goal.
    learner.observe(None, 2, 2)
    assert learner.basis.degree[2] == 0
    assert learner.refresh_for_update(2, step=1, build=5000, refresh=1000)
    feature = learner.basis.phi[2]
    code = learner.weights[-1]
    spectral._Adam(code).step(code, feature, 1.0)
    assert feature @ code > 0
    assert learner.features(2, 0.99)[1, 0] @ code > 0
    np.testing.assert_array_equal(learner.weights[0], 0)
    # An action at the same cell already has a feature and can wait.
    learner.observe(None, 3, 0)
    assert not learner.refresh_for_update(3, step=2, build=5000, refresh=1000)
    assert learner.refresh_for_update(3, step=1000, build=5000, refresh=1000)


def _config(layout):
    full = load_config(ROOT / f"configs/tbtrl_{layout}.json")
    cfg = full.smoke()
    cfg.goals = full.goals[:4]
    cfg.environment_options.update(exclude_goal_starts=True, mask_terminal_sources=True)
    return cfg


@pytest.mark.parametrize("layout", ["gridworldmaze_dqn_followup", "fourrooms_dqn"])
def test_real_spectral_prefix_pairing_resume_and_nonleakage(tmp_path, monkeypatch, layout):
    cfg = _config(layout)
    acquire = spectral._acquire
    prefixes = []

    def capture(prefix, learner):
        n = len(prefix.goals)
        assert prefix.goals == cfg.goals[:n]
        assert learner is None if n == 1 else len(learner.weights) == n - 1
        prefixes.append(n)
        return acquire(prefix, learner)

    monkeypatch.setattr(spectral, "_acquire", capture)
    run = tmp_path / "trial"
    first = spectral.run_spectral(replace(cfg, goals=cfg.goals[:2]), run)
    assert json.loads((run / "continuation.json").read_text())["tasks"] == cfg.goals[:2]
    rows = spectral.run_spectral(cfg, run)
    assert rows[:2] == first and prefixes == [1, 2, 3, 4]
    assert (
        rows == spectral.run_spectral(cfg, run) == spectral.run_spectral(cfg, tmp_path / "direct")
    )
    assert prefixes == [1, 2, 3, 4] * 2
    for i, row in enumerate(rows):
        assert row["goal"] == cfg.goals[i] and row["readouts"] == i + 1
        assert row["method"] == "spectral-sf" and row["steps"] == 24
        assert row["initial_basis_step"] == (6 if i == 0 else 0)
        assert 0 < row["reward_updates"] <= row["steps"]
        assert 0 < row["observed_edges"] <= (i + 1) * row["steps"]
        assert len(row["routes"]) == i + 1 and all(0 <= p <= 1 for p in row["routes"])
        assert [p[0] for p in row["learning_curve"]] == [8, 16, 24]
        assert row["rank"] <= 128 and row["persistent_table_bytes"] > 0
    with pytest.raises(ValueError, match="mismatch"):
        spectral.run_spectral(replace(cfg, goals=cfg.goals[::-1]), run)
    boundary = run / "boundary.json"
    data = json.loads(boundary.read_text())
    data["records"][0]["routes"] = [123]
    boundary.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Damaged"):
        spectral.run_spectral(cfg, run)


def test_stochastic_environment_is_rejected_before_training(tmp_path):
    cfg = _config("fourrooms_dqn")
    cfg.environment_options["slip_prob"] = 0.1
    with pytest.raises(ValueError, match="deterministic"):
        spectral.run_spectral(cfg, tmp_path / "invalid")
