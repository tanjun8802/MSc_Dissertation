"""Numerical and disclosure checks for the task-stopped tabular SF control."""

import json
from dataclasses import replace
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tbtrl.experiments import sf_control as sf
from tbtrl.experiments.config import load_config

ROOT = Path(__file__).resolve().parents[1]
REWARDS = SimpleNamespace(step_reward=0.0, wall_penalty=-0.1, goal_reward=1.0)


def test_successor_features_stop_at_queried_destination():
    # Under the stored policy, 0 -> 1 -> 2. A goal of 1 eliminates step 2.
    edges = np.array([[1, -1], [2, 1], [2, 0]])
    policy = np.zeros(3, dtype=int)
    near = sf._policy_sf(edges, policy, 1, 0.8)
    far = sf._policy_sf(edges, policy, 2, 0.8)
    np.testing.assert_allclose(near[0, 0], [0, 1, 0, 0, 0, 0])
    np.testing.assert_allclose(far[0, 0], [0, 1, 0.8, 0, 0, 0])
    assert near[0, 0] @ sf._weights(3, 2, REWARDS) == 0
    assert far[0, 0] @ sf._weights(3, 2, REWARDS) == pytest.approx(0.8)
    # Blocked while already at the requested goal. Reward still has precedence.
    assert far[2, 0] @ sf._weights(3, 2, REWARDS) == 1
    # Infinite discounted wall loop for a different goal.
    assert near[2, 0] @ sf._weights(3, 1, REWARDS) == pytest.approx(-0.5)


def test_every_policy_and_first_action_matches_independent_scalar_bellman_updates():
    edges = np.array([[1, -1], [2, 1], [0, 1]])
    rewards = SimpleNamespace(step_reward=0.07, wall_penalty=-0.17, goal_reward=1.3)
    gamma = 0.75
    for actions, goal in product(product(range(2), repeat=3), range(3)):
        policy = np.array(actions)
        table = np.zeros_like(edges, dtype=float)
        for _ in range(120):
            future = table[np.arange(3), policy]
            for s, a in zip(*np.nonzero(edges >= 0), strict=True):
                x = edges[s, a]
                if x == goal:
                    table[s, a] = rewards.goal_reward
                else:
                    r = rewards.wall_penalty if x == s else rewards.step_reward
                    table[s, a] = r + gamma * future[x]
        psi = sf._policy_sf(edges, policy, goal, gamma)
        np.testing.assert_allclose(psi @ sf._weights(3, goal, rewards), table, atol=1e-12)


def test_gpi_takes_maximum_after_reward_projection_and_never_invents_an_edge():
    edges = np.array([[1, -1], [2, 1], [2, 1]])
    good = np.zeros(3, dtype=int)
    bad = np.ones(3, dtype=int)
    weights = sf._weights(3, 2, REWARDS)
    best = sf._transfer(edges, [good, bad], 2, 0.8, weights)
    assert best[0, 0] == pytest.approx(0.8)
    assert np.isneginf(best[0, 1])
    assert sf._transfer(edges, [bad], 2, 0.8, weights)[0, 0] == pytest.approx(-0.4)
    assert np.isneginf(sf._transfer(edges, [], 2, 0.8, weights)).all()


def test_sf_td_equals_q_learning_with_repeated_state_and_terminal():
    vectors = np.zeros((3, 2, 6))
    q = np.zeros((3, 2))
    w = sf._weights(3, 2, REWARDS)
    for s, a, x in [(1, 1, 1), (1, 0, 1), (1, 0, 1), (1, 1, 2), (0, 0, 1), (2, 0, 2)]:
        expected = 1 if x == 2 else (-0.1 if x == s else 0) + 0.9 * q[x].max()
        sf._update(vectors, q, w, s, a, x, x == 2, 0.9)
        assert q[s, a] == pytest.approx(expected)
        np.testing.assert_allclose(vectors @ w, q)


def _config(layout="gridworldmaze_dqn_followup"):
    cfg = load_config(ROOT / f"configs/tbtrl_{layout}.json").smoke()
    cfg.environment_options.update(exclude_goal_starts=True, mask_terminal_sources=True)
    return cfg


@pytest.mark.parametrize("layout", ["gridworldmaze_dqn_followup", "fourrooms_dqn"])
def test_real_stream_prefix_resume_and_costs(tmp_path, monkeypatch, layout):
    cfg = _config(layout)
    acquire = sf._acquire
    revealed = []

    def observe(prefix, edges, policies, gpi):
        assert prefix.goals == cfg.goals[: len(policies) + 1]
        assert prefix is not cfg
        revealed.append(len(prefix.goals))
        return acquire(prefix, edges, policies, gpi)

    monkeypatch.setattr(sf, "_acquire", observe)
    run = tmp_path / "sf-gpi"
    first = sf.run_sf(replace(cfg, goals=cfg.goals[:1]), run)
    assert json.loads((run / "continuation.json").read_text())["tasks"] == cfg.goals[:1]
    full = sf.run_sf(cfg, run)
    assert first == full[:1]
    assert json.loads((run / "summary.json").read_text()) == full
    (run / "summary.json").unlink()
    assert sf.run_sf(cfg, run) == full
    assert json.loads((run / "summary.json").read_text()) == full
    assert revealed == [1, 2]
    assert sf.run_sf(cfg, tmp_path / "uninterrupted") == full
    for task, row in enumerate(full):
        assert row["policy_solves"] == row["task_id"] == task
        assert row["observed_goal_count"] == row["policy_count"] == len(row["routes"]) == task + 1
        assert all(0 <= r <= 1 for r in row["routes"])
        assert row["steps"] == row["online_backups"] == 24
        assert 0 < row["observed_edges"] <= (task + 1) * 24
        assert [t for t, _ in row["learning_curve"]] == [8, 16, 24]
        assert row["steps_to_threshold"] is None or row["steps_to_threshold"] == 24
    assert full[1]["routes"][0] == first[0]["routes"][0]
    assert full[1]["persistent_table_bytes"] > full[0]["persistent_table_bytes"]
    control = sf.run_sf(cfg, tmp_path / "sf", gpi=False)
    assert all(r["policy_solves"] == 0 for r in control)
    assert control[0] | {"method": "sf-gpi"} == first[0]


def test_threshold_and_no_early_stopping_are_distinct(tmp_path):
    cfg = _config()
    cfg.goals = cfg.goals[:1]
    cfg.training.update(early_stop_patience=2, early_stop_reward=-100.0)
    (row,) = sf.run_sf(cfg, tmp_path / "fixed")
    assert row["steps_to_threshold"] == 16 and row["steps"] == 24
    cfg.training["enable_early_stop"] = True
    (row,) = sf.run_sf(cfg, tmp_path / "early")
    assert row["steps_to_threshold"] == row["steps"] == 16


def test_reject_stale_run_and_corrupt_policy_bank(tmp_path):
    cfg = _config()
    sf.run_sf(cfg, tmp_path)
    with pytest.raises(ValueError, match="Source/config changed"):
        sf.run_sf(cfg, tmp_path, gpi=False)
    with pytest.raises(ValueError, match="goal order"):
        sf.run_sf(replace(cfg, goals=cfg.goals[::-1]), tmp_path)
    path = tmp_path / "boundary.json"
    data = json.loads(path.read_text())
    data["policies"][0][0] = 100
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Damaged"):
        sf.run_sf(cfg, tmp_path)


@pytest.mark.parametrize("field, value", [("slip_prob", 0.1), ("reward_mode", "shaped")])
def test_reject_invalid_assumptions_before_collection(tmp_path, field, value):
    cfg = _config()
    cfg.environment_options[field] = value
    with pytest.raises(ValueError, match="deterministic"):
        sf.run_sf(cfg, tmp_path)
    assert not list(tmp_path.iterdir())
