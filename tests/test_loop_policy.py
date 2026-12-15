"""The loop intervention changes at most one action per deterministic episode."""

from itertools import product
from pathlib import Path

import numpy as np
import pytest
import torch

from tbtrl.evaluation import evaluate_policy_metrics
from tbtrl.experiments.loop_policy import OneDeviationDQN, closest_alternative


@pytest.fixture
def loops(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_policy_loops

    return audit_policy_loops


class TwoCycle:
    def reset(self, *, seed, options):
        self.state = int(options["start_position"][0])
        self.steps = 0
        return np.array([self.state], dtype=float), {}

    def step(self, action):
        self.steps += 1
        self.state = int(TRANSITIONS[self.state, action])
        hit = self.state == 2
        return (
            np.array([self.state], dtype=float),
            float(hit),
            hit,
            self.steps == 4,
            dict(success=hit),
        )


TRANSITIONS = np.array([[1, 0, 0], [0, 2, 1], [2, 2, 2]])
SCORES = np.array([[1.0, 0.5, 0.2], [1.0, 0.95, 0.2], [0.0, 0.0, 0.0]])


class Critic(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = torch.nn.Parameter(torch.tensor(0.0))
        self.register_buffer("values", torch.tensor(SCORES, dtype=torch.float32))

    def q_val_for_argmax_action(self, states, goal):
        assert states.dtype == goal.dtype == torch.float32
        assert states.device == goal.device == self.values.device
        return self.values.index_select(0, states[:, 0].long())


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
def test_runner_up_after_wait_and_reset(device):
    policy = OneDeviationDQN(Critic().to(device), [2.0])
    result = evaluate_policy_metrics(
        TwoCycle(),
        policy,
        episodes=3,
        start_positions=[[0], [1], [0]],
        on_episode_start=policy.reset,
    )
    assert result["success_by_start"] == [True] * 3
    assert result["mean_length"] == pytest.approx(11 / 3)
    policy.reset()
    assert [policy([s]) for s in [0, 1, 0, 1, 0, 1, 0, 1]] == [0, 0, 0, 1, 0, 0, 0, 0]
    policy.reset()
    assert [policy([s]) for s in [1.0, 1.0 + 1e-9]] == [0, 0]
    assert not policy.triggered


def test_tie_and_invalid_inputs():
    location, runners = closest_alternative([[0, 1, 1], [1, 1, 1]])
    assert location == 0 and runners.tolist() == [2, 1]
    for scores in ([], [[1]], [[3, np.nan]]):
        with pytest.raises(ValueError, match="finite"):
            closest_alternative(scores)


def test_exact_uniform_controls_and_horizon(loops):
    ref = dict(successors=TRANSITIONS, goal_index=2, horizon=4)
    observed = {(0, 0), (1, 0)}
    rows = loops.score_deviations(ref, SCORES, {(0, 0)}, observed)
    for row in rows:
        assert row["loop"] == 2 and row["elapsed"] == 2
        assert row["assigned_cycle"] == 0 and row["pooled_cycle"] == 1
        assert row["greedy"] == 0 and row["min_gap"] == 1
        assert row["uniform"] == 0.25 and row["runner_up"] == 0.5 and row["min_gap_uniform"] == 0.5
    shorter = loops.score_deviations(dict(ref, horizon=3), SCORES)
    assert [r["min_gap"] for r in shorter] == [0, 1]
    assert [r["intervened"] for r in shorter] == [0, 1]
    assert [r["steps_min_gap"] for r in shorter] == [3, 3]
    assert [r["steps_min_gap"] for r in rows] == [4, 3]
    assert [r["steps_greedy"] for r in rows] == [4, 4]
    assert [r["min_gap"] for r in loops.score_deviations(dict(ref, horizon=2), SCORES)] == [0, 0]


def test_real_rollout_crosscheck_rejects_wrong_counts(loops):
    ref = dict(states=np.arange(3)[:, None], successors=TRANSITIONS, goal_index=2, horizon=4)
    records = loops.score_deviations(ref, SCORES)
    loops.check_rollouts(TwoCycle(), Critic(), [2], ref, records)
    records[0]["steps_min_gap"] -= 1
    with pytest.raises(ValueError, match="episode lengths"):
        loops.check_rollouts(TwoCycle(), Critic(), [2], ref, records)


def test_query_pairings_and_bounds(loops):
    from probe_unseen_goals import METHODS, aggregate_loops

    rows = [
        dict(
            case="one",
            seed=2,
            x=x,
            y=0,
            start=method,
            starts=2,
            greedy=0,
            uniform=0.25,
            runner_up=0.5,
            min_gap_uniform=1,
            min_gap=x,
            best_possible=1,
        )
        for method in METHODS
        for x in (0, 1)
    ]
    observed = list(aggregate_loops(rows))
    assert len(observed) == len(METHODS)
    assert observed[0]["min_gap"] == 0.25 and observed[0]["uniform"] == 0.125
    for invalid in (rows[:-1], rows + [rows[0]], [*rows[:-1], dict(rows[-1], min_gap=2)]):
        with pytest.raises(ValueError, match="loop comparisons"):
            list(aggregate_loops(invalid))


def test_exact_oracle_bound_and_no_guarantee_of_escape(loops):
    ref = dict(successors=np.array([[0, 0, 1], [1, 1, 1]]), goal_index=1, horizon=5)
    (row,) = loops.score_deviations(ref, np.array([[3, 2, 1], [0, 0, 0]]))
    assert row["greedy"] == row["min_gap"] == 0
    assert row["best_possible"] == 1 and row["uniform"] == 0.5


def test_all_small_greedy_graphs_respect_monotonicity(loops):
    # All mappings from three nonterminal states to four possible successors.
    scores = np.array([[3, 2, 1], [3, 2.9, 1], [3, 2.95, 1], [0, 0, 0]], dtype=float)
    for graph in product(range(4), repeat=3):
        successors = np.column_stack([[*graph, 3], [2, 3, 3, 3], [3, 0, 1, 3]])
        for horizon in (1, 2, 4, 10):
            ref = dict(successors=successors, goal_index=3, horizon=horizon)
            for row in loops.score_deviations(ref, scores):
                assert row["greedy"] <= row["min_gap"] <= row["best_possible"]
                assert row["greedy"] <= row["uniform"] <= row["best_possible"]
                if row["loop"] > 2:
                    assert not row["min_gap"]


def test_route_history_is_exhaustive(loops):
    masks = loops.histories([[1, 1, 0, 1, 0, 0], [1, 0, 1, 1, 1, 0], [1, 1, 1, 0, 0, 0]])
    assert masks == dict(always=1, regained=1, late=1, lost=1, transient=1, never=1)
    with pytest.raises(ValueError, match="two checkpoints"):
        loops.histories([[1, 0]])
