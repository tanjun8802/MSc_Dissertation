"""Query-time transfer must use distinct observed arrivals without fitting or a map."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import torch

from tbtrl.environments.registry import make_environment
from tbtrl.experiments.phi_probe import maze_reference
from tbtrl.models.dqn import FactorisedQNetwork
from tbtrl.random import preserve_rng_state

ROOT = Path(__file__).resolve().parents[1]
BACKENDS = [
    "cpu",
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="Native Apple MPS unavailable"
        ),
    ),
]
ARCHIVE = [[0, 1, 1, 1, 1], [0, 1, 1, 1, 1], [1, 1, 1, 1, 1], [1, 2, 2, 1, 1], [1, 1, 0, 1, 2]]


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import probe_terminal_readout

    return probe_terminal_readout


@pytest.fixture
def cfg():
    return json.loads((ROOT / "configs/tbtrl_gridworldmaze_dqn_followup.json").read_text())


@pytest.mark.parametrize("device", BACKENDS)
def test_unweighted_arrivals_no_update_and_no_normalisation(probe, cfg, device):
    with preserve_rng_state():
        torch.manual_seed(8)
        model = FactorisedQNetwork(2, 4, **cfg["model"]).to(device)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    w, n = probe.arrival_readout(model, np.asarray(ARCHIVE, dtype=np.float64), [1, 1])
    assert n == 2 and not w.requires_grad and w.device.type == device
    obs = torch.tensor([[0.0, 1.0], [1.0, 2.0]], device=device)
    act = torch.eye(4, device=device)[1:3]
    with torch.no_grad():
        p = model.encode_state_action(obs, act)
        direct = probe.descriptor(model, [1.0, 1.0])
    torch.testing.assert_close(w, p.mean(0))
    error, dist = probe.alignment(p, direct)
    assert dist**2 <= 2 * error + 1e-5
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    for data in ([], [[1, 1, 0, 1, 1]], [[1, 1, 0, 1, 2]]):
        missing, count = probe.arrival_readout(model, data, [1, 1])
        torch.testing.assert_close(missing, direct)
        assert count == 0


@pytest.mark.parametrize("device", BACKENDS)
@torch.inference_mode()
def test_real_maze_matches_step_rollouts(probe, cfg, device):
    with preserve_rng_state():
        torch.manual_seed(17)
        model = FactorisedQNetwork(2, 4, **cfg["model"]).to(device).eval()
    goal = cfg["goals"][0]
    env = make_environment(cfg["environment"], goal, **cfg["environment_options"])
    try:
        ref = maze_reference(env, cfg["training"]["gamma"])
        states = ref["states"]
        moves = probe.distinct_moves(
            [
                [*s, a, *states[x]]
                for s, successors in zip(states, ref["successors"], strict=True)
                for a, x in enumerate(successors)
            ]
        )
        result = probe.evaluate_query(model, model, cfg["goals"], moves, goal, ref)
        repeats = np.vstack([moves, moves])
        assert probe.evaluate_query(model, model, cfg["goals"], repeats, goal, ref) == result
        code, n = probe.arrival_readout(model, moves, goal)
        assert n == result["arrival_count"] and n > 0
        assert result["keep_0"] == result["direct"]
        assert result["keep_100"] == result["arrivals"] == result["fresh"]
        actions = probe.predictions(model, states, code).argmax(1)
        policy = {tuple(s): int(a) for s, a in zip(states, actions, strict=True)}
        hits = 0
        for start in states:
            if np.array_equal(goal, start):
                continue
            obs, _ = env.reset(seed=42, options={"start_position": start})
            for _ in range(ref["horizon"]):
                obs, _, terminated, truncated, _ = env.step(policy[tuple(obs)])
                if terminated or truncated:
                    hits += int(terminated)
                    break
        assert result["arrivals"] == hits / (len(states) - 1)
        fallback = probe.evaluate_query(
            model, model, cfg["goals"], probe.distinct_moves([]), goal, ref
        )
        assert fallback["fallback"] and fallback["terminal_error"] is None
        assert fallback["direct"] == fallback["arrivals"] == fallback["single"]
    finally:
        env.close()


def test_reject_stochastic_archive_wrong_shape_or_invalid_action(probe):
    for data in (
        [[0, 1, 2, 1, 1], [0, 1, 2, 0, 0]],
        [[0, 0, 4, 1, 1]],
        [[np.nan, 0, 1, 0, 0]],
        [[0, 0.5, 1, 0, 1]],
        [[1, 2, 3]],
    ):
        with pytest.raises(ValueError):
            probe.distinct_moves(data)
    for goal in ([1], [1, 1.1], [np.nan, 1]):
        with pytest.raises(ValueError):
            probe.arriving(probe.distinct_moves(ARCHIVE), goal)
    with pytest.raises(ValueError):
        probe.nearest_other([[0, 1]], (0, 1))
    assert probe.nearest_other([[0, 0], [0, 2], [1, 1]], (0, 1)) == [0, 0]


def test_check_assumptions(probe, cfg):
    model = FactorisedQNetwork(2, 4, **cfg["model"])
    probe.check_config(model, cfg)
    cfg["training"]["advantage_alpha"] = 0.1
    with pytest.raises(ValueError):
        probe.check_config(model, cfg)
    model.embedding_constraint = "soft"
    with pytest.raises(ValueError):
        probe.arrival_readout(model, ARCHIVE, [1, 1])
    for val in (1.1, float("nan")):
        with pytest.raises(ArithmeticError):
            probe.alignment(torch.tensor([[val]]), torch.ones(1))


@pytest.mark.parametrize("n", range(5))
def test_random_subsets_exact_probabilities(probe, n):
    rates = np.linspace(0.3, 0.8, n + 1) ** 2
    row = probe.retention_curve(rates)
    for percent in probe.KEEP:
        p = percent / 100
        brute = sum(
            rates[sum(mask)] * np.prod([p if x else 1 - p for x in mask])
            for mask in product([0, 1], repeat=n)
        )
        assert row[f"keep_{percent}"] == pytest.approx(brute)
        assert row[f"missing_{percent}"] == (1 - p) ** n
    with pytest.raises(ValueError):
        probe.retention_curve([np.nan])


def test_archive_planner_never_invents_reverse_edge(probe):
    moves = probe.distinct_moves(
        [[0, 0, 0, 0, 1], [0, 1, 0, 0, 2], [0, 2, 0, 0, 3], [0, 1, 1, 0, 0]]
    )
    policy = probe.archive_routes(moves, [0, 2])
    assert policy == {(0, 0): (0, (0, 1), 2), (0, 1): (0, (0, 2), 1)}
    ref = dict(
        states=np.asarray([[0, i] for i in range(4)]),
        successors=np.asarray([[1, 0], [2, 0], [3, 2], [3, 3]]),
        horizon=1,
    )
    assert probe.score_routes(policy, ref) == pytest.approx(1 / 3)
    ref["horizon"] = 5
    assert probe.score_routes(policy, ref) == pytest.approx(2 / 3)
    ref["successors"][0, 0] = 0
    with pytest.raises(ValueError, match="planner"):
        probe.score_routes(policy, ref)
