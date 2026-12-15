"""Check balanced exposure, invariances and real global replay on both backends."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from tbtrl.experiments.config import load_config
from tbtrl.experiments.continuation import load_sequence
from tbtrl.experiments.runner import run_experiment
from tbtrl.models.dqn import FactorisedQNetwork
from tbtrl.models.sac import FactorisedTwinCritic
from tbtrl.training.contrasts import continuous_contrasts, discrete_contrasts
from tbtrl.training.task_selection import TaskSelector

ROOT = Path(__file__).resolve().parents[1]
DEVICES = [
    "cpu",
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="Native Apple MPS unavailable"
        ),
    ),
]


@pytest.mark.parametrize("mode", ["balanced", "contrast"])
def test_prefix_exposure_and_resume(mode):
    selector = TaskSelector(
        dict(selector=mode, max_tasks=4, sample_budget=11, candidate_capacity=11)
    )
    rng = np.random.default_rng(12)
    for n in [11, 7, 3, 8]:
        counts = np.zeros(n, dtype=int)
        for t in range(45):
            vectors = dict(enumerate(rng.normal(size=(n, 5))))
            vectors[1] = vectors[0] * -1
            vectors[2] = np.zeros(5)
            state = selector.state_dict()
            selected, metrics = selector.select(vectors)
            restored = TaskSelector(selector.options, state)
            assert restored.select(vectors)[0] == selected
            assert len(set(selected)) == min(n, 4)
            counts[selected] += 1
            assert max(counts) - min(counts) <= 1
            assert counts.sum() == min(n, 4) * (t + 1)
            assert metrics["refresh_exposures"] == counts.tolist()
            assert sum(selector.sample_counts(selected)) == 11


def test_diversity_when_exposures_tie():
    selector = TaskSelector(dict(selector="contrast", max_tasks=2, sample_budget=9))
    vectors = {0: [1, 0], 1: [-1, 0], 2: [0, 1], 3: [0, 1]}
    for _ in range(10):
        selected, metrics = selector.select(vectors)
        assert metrics["rank"] == 2
        assert len(set(selected) & {0, 1}) == 1


@pytest.mark.parametrize("device", DEVICES)
def test_profiles_match_actual_action_differences(device):
    states = torch.randn(5, 2, device=device)
    goals = torch.randn(3, 2, device=device)
    network = FactorisedQNetwork(2, 4, hidden_dim=8, rep_dim=4).to(device)
    profiles = discrete_contrasts(network, states, network.encode_goal(goals))
    expected = torch.stack([network.q_val_for_argmax_action(states, g) for g in goals])
    torch.testing.assert_close(
        profiles, (expected - expected.mean(2, keepdim=True)).flatten(1), atol=1e-6, rtol=1e-5
    )
    assert not profiles.requires_grad
    critic = FactorisedTwinCritic(2, 2, 2, latent_dim=4, hidden_dim=8).to(device)
    a = torch.randn_like(states).tanh()
    actual = continuous_contrasts(
        critic, states, a, critic.psi1_forward(goals), critic.psi2_forward(goals)
    )

    def minimum(action, g):
        return torch.minimum(*critic(states, action, g.expand(len(states), -1))).squeeze(-1)

    expected = torch.stack([minimum(a, g) - minimum(-a, g) for g in goals])
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    assert not actual.requires_grad


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("algo", ["dqn", "sac"])
def test_real_bounded_training_and_restore(tmp_path, device, algo):
    tmp_path = tmp_path / "run"
    name = "sac_factorised_actor" if algo == "sac" else "dqn_followup"
    base = load_config(ROOT / f"configs/tbtrl_gridworldmaze_{name}.json")
    base.replay_mode = "global"
    base.similarity_threshold = 0.8
    cfg = base.smoke()
    cfg.goals = deepcopy(base.goals[:4])
    cfg.training.update(
        replay_ratio=0,
        k_replay=dict(
            max_tasks=2,
            sample_budget=7,
            selector="contrast",
            candidate_capacity=3,
            refresh_updates=3,
        ),
    )
    if algo == "sac":
        cfg.training.update(
            early_stop_success_rate=0.0,
            early_stop_patience=1,
            actor_lr_ramp=dict(start_factor=0.2, hold_updates=2, rise_updates=6),
            transfer_probe_steps=[0, 4, 5, 7, 11],
        )
        cfg.entropy_transfer = "carry"
    full = deepcopy(cfg)
    cfg.goals = cfg.goals[:3]
    run_experiment(cfg, tmp_path, device=device, modes=("sequential",), verbose=False)
    rows = run_experiment(
        full, tmp_path, device=device, modes=("sequential", "recovery"), verbose=False, resume=True
    )
    recovery = [r for r in rows if r["mode"] == "recovery"]
    assert len(recovery) == 4
    assert all(r["bounded_replay"]["completed"] == 4 for r in recovery)
    rows = [r for r in rows if r["mode"] == "sequential"]
    assert len(rows) == 4
    if algo == "sac":
        assert all(r["steps"] == 24 and r["steps_to_threshold"] == 8 for r in rows)
        assert all("actor_lr" not in p for r in [rows[0], *recovery] for p in r["transfer_probes"])
        for row in rows[1:]:
            rates = {p["updates"]: p.get("actor_lr") for p in row["transfer_probes"]}
            assert rates[0] is None
            assert [rates[i] for i in [1, 2, 4, 8]] == pytest.approx(
                [1e-4, 1e-4, 5e-4 * (0.2 + 0.8 / 3), 5e-4]
            )
    for row in rows:
        for d in row["replay_diagnostics"]:
            assert len(d["selected_tasks"]) == min(2, row["task_id"])
            assert all(i < row["task_id"] for i in d["selected_tasks"])
            assert d["replay_samples"] == (7 if row["task_id"] else 0)
            assert d["regularised_goals"] == 1 + len(d["selected_tasks"])
            if row["task_id"]:
                assert d["contrast_state_actions"] == (16 if algo == "dqn" else 8)
    result = load_sequence(tmp_path / "seed_42/sequential/boundary.pt", device)["result"]
    assert result.selector_state["completed"] == 4
    assert result.replay_diagnostics
    if algo == "sac":
        assert result.losses[-1]["actor_replay_tasks"] == 2
    for model in [result.network] if algo == "dqn" else [result.actor, result.critic]:
        assert all(torch.isfinite(p).all() for p in model.parameters())


def test_matched_replay_has_identical_sampling_order_and_rotates_remainder():
    outcomes = []
    for mode in ("basis", "random", "balanced", "contrast"):
        selector = TaskSelector(
            dict(selector=mode, canonical_order=True, max_tasks=3, sample_budget=7)
        )
        counts = []
        for _ in range(3):
            ids, _ = selector.select({9: [0, 1], 3: [1, 0], 7: [1, 1]})
            assert ids == [3, 7, 9]
            counts.append(selector.sample_counts(ids))
        outcomes.append(counts)
    assert all(x == [[3, 2, 2], [2, 3, 2], [2, 2, 3]] for x in outcomes)
    old = TaskSelector({}).state_dict()
    del old["options"]["canonical_order"]
    assert not TaskSelector({}, old).options.canonical_order
    with pytest.raises(ValueError, match="Incompatible"):
        TaskSelector({"canonical_order": True}, old)


@pytest.mark.parametrize("device", DEVICES)
def test_negative_slope_recovers_goal_gradients_in_an_inactive_hidden_layer(device):
    original = FactorisedQNetwork(2, 4, hidden_dim=2, rep_dim=2, embedding_constraint="soft").to(
        device
    )
    with torch.no_grad():
        original.goal_encoder[0].weight.copy_(-torch.eye(2, device=device))
        original.goal_encoder[0].bias.zero_()
        original.goal_encoder[-1].weight.copy_(torch.eye(2, device=device))
        original.goal_encoder[-1].bias.zero_()
    leaky = FactorisedQNetwork(
        2, 4, hidden_dim=2, rep_dim=2, embedding_constraint="soft", goal_negative_slope=0.01
    ).to(device)
    leaky.load_state_dict(original.state_dict())
    g = torch.tensor([[1.0, 1.0], [1.0, 2.0]], device=device)
    for net, slope in [(original, 0), (leaky, 0.01)]:
        psi = net.encode_goal(g)
        torch.testing.assert_close(psi, -slope * g)
        psi.sum().backward()
        expected = slope * g.sum(0).expand(2, -1)
        torch.testing.assert_close(net.goal_encoder[0].weight.grad, expected)
        assert torch.equal(psi[0], psi[1]) == (slope == 0)
    for value in (-1, 1.1, float("nan"), True):
        with pytest.raises(ValueError, match="goal_negative_slope"):
            FactorisedQNetwork(2, 4, goal_negative_slope=value)
