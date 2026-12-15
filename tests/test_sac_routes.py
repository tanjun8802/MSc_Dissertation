"""Regression checks for the retrospective continuous Maze failure audit."""

from pathlib import Path

import numpy as np
import pytest
import torch

from tbtrl.environments.registry import make_environment


@pytest.fixture
def routes(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_sac_routes

    return audit_sac_routes


class Twin(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.tensor(0.0))

    def q1_forward(self, s, a, g):
        assert s.dtype == a.dtype == g.dtype == torch.float32
        assert s.device == a.device == g.device == self.anchor.device
        assert s.shape == a.shape == g.shape == (8, 2)
        return a[:, :1]

    def q2_forward(self, s, a, g):
        return a[:, 1:]


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="Native Apple MPS unavailable"
            ),
        ),
    ],
)
def test_compass_uses_minimum_of_both_heads(routes, device):
    np.testing.assert_allclose(np.linalg.norm(routes.compass(), axis=1), 1, rtol=1e-6)
    # Q1 alone chooses east. Q2 alone chooses south. Their lower envelope chooses southeast.
    assert routes.rank_actions(Twin().to(device), np.array([2.0, 1.0]), [3.0, 2.0]) == 1


def test_repeat_requires_exact_recurrence_and_an_unused_decision(routes):
    def classify(xs, hit=False):
        return routes.classify(
            [[x, 1] for x in xs], np.zeros((len(xs) - 1, 2)), np.ones(len(xs) - 1), hit, 0.5
        )

    assert classify([0, 1, 0])["outcome"] == "no_repeat"
    assert classify([0, 1, 0, 1])["outcome"] == "two"
    assert classify([0, 1, 2, 0, 1])["period"] == 3
    assert classify([0, 1, 1, 1])["discounted_return"] == 1.75
    assert classify([0, 1, 1 + 1e-10, 1])["outcome"] == "no_repeat"
    for xs, hit in [([0, 1, 1, 2], False), ([0, 1, 1, 1], True)]:
        with pytest.raises(ValueError, match="deterministic"):
            classify(xs, hit)


def test_branch_keeps_original_time_and_wall_position(routes):
    env = make_environment("maze-continuous", [2.1, 1.5], max_horizon=2)
    try:
        start = np.array([1.01, 1.5], dtype=np.float32)
        left = np.array([-1.0, 0.0], dtype=np.float32)
        right = -left

        def policy(s):
            return right

        env.reset(options={"start_position": start})
        pos = env.unwrapped.agent_pos.copy()
        assert routes.branch(env, policy, pos, right) == (True, True)
        assert env.unwrapped.t == 0
        # With one step left, moving off the wall on the last decision cannot buy more time.
        s, *_ = env.step(left)
        np.testing.assert_array_equal(s, start)
        assert routes.fixed_cause(env, s, left) == "blocked"
        assert routes.fixed_cause(env, s, left * 1e-10) == "rounding"
        assert routes.fixed_cause(env, s, left * 0) == "zero_action"
        with pytest.raises(ValueError, match="free move"):
            routes.fixed_cause(env, s, right)
        assert routes.branch(env, policy, s, right) == (True, False)
        np.testing.assert_array_equal(env.unwrapped.agent_pos, start)
        assert env.unwrapped.t == 1
    finally:
        env.close()


def test_trace_has_one_intervention_and_preserves_base_episode(routes):
    env = make_environment("maze-continuous", [1.7, 1.5], max_horizon=4)
    try:

        def policy(s):
            return np.asarray([-1.0, 0.0], dtype=np.float32)

        row = routes.trace(env, policy, np.array([1.01, 1.5], dtype=np.float32), 0, 0.98, Twin())
        assert row["outcome"] == "fixed" and row["fixed_cause"] == "blocked"
        assert row["episode_return"] == pytest.approx(-0.4)
        assert row["first_repeat"] == 1 and row["steps"] == env.unwrapped.t == 4
        assert row["ranked_action"] == 1 and row["ranked_move"] == 1
        assert row["ranked_hit"] == 0 and row["best_hit"] == 1 and row["uniform_hit"] == 1 / 8
    finally:
        env.close()
