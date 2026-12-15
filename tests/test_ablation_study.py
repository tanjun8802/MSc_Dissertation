"""Matched streams, modelling assumptions and offline scoring of experiment panels."""

import json
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tbtrl.environments.registry import make_environment
from tbtrl.evaluation import evaluate_policy_metrics
from tbtrl.experiments.ablation_plots import export_plots
from tbtrl.experiments.ablation_study import Study, _check_curve, _score, analyse_study, run_study
from tbtrl.experiments.checkpoints import load_policy
from tbtrl.experiments.dqn_ablation import DQN_MODES, dqn_config
from tbtrl.experiments.figure_style import FigureStyle
from tbtrl.experiments.goal_stream import run_goal_stream
from tbtrl.experiments.sac_ablation import sac_config
from tbtrl.losses import CovarianceRegularizer, decision_mean
from tbtrl.models.goal_control import GoalQControl
from tbtrl.random import preserve_rng_state
from tbtrl.training.common import terminal_source_count

DEVICES = [
    "cpu",
    pytest.param(
        "mps",
        marks=pytest.mark.skipif(
            not torch.backends.mps.is_available(), reason="Native Apple MPS unavailable"
        ),
    ),
]


@pytest.mark.parametrize("device", DEVICES)
def test_covariance_target_and_masked_gradient(device):
    # Four points on the axes have C=2r²/3 I, including centring.
    x = (
        torch.tensor([[1.0, 0], [-1.0, 0], [0, 1], [0, -1]], device=device) * (3 / 16) ** 0.5
    ).requires_grad_()
    loss = CovarianceRegularizer(target_variance=0.125, eps=0)(x)
    assert loss.item() == pytest.approx(0, abs=1e-12)
    assert CovarianceRegularizer(eps=0)(x).item() == pytest.approx(0.875**2, abs=1e-5)
    losses = torch.tensor([1.0, 5.0, 9.0], device=device, requires_grad=True)
    valid = torch.tensor([True, False, True], device=device)
    result = decision_mean(losses[:, None], valid) + loss + decision_mean(losses, valid & ~valid)
    result.backward()
    assert result.item() == pytest.approx(5.0)
    torch.testing.assert_close(losses.grad.cpu(), torch.tensor([0.5, 0, 0.5]))
    assert torch.isfinite(x.grad).all()
    with pytest.raises(ValueError, match="scalar"):
        decision_mean(losses[:, None].expand(3, 3), valid)


@pytest.mark.parametrize("which", ["sac", "dqn"])
@pytest.mark.parametrize("device", DEVICES)
def test_relabel_mask_keeps_incoming_edges_and_excludes_goal_resets(which, device):
    cfg = (dqn_config if which == "dqn" else sac_config)("maze", "tbtrl", 7, smoke=True)
    goal = cfg.goals[0]
    with closing(make_environment(cfg.environment, goal, **cfg.environment_options)) as env:
        assert np.array_equal(env.reset(options={"start_position": goal})[0], goal)
        for seed in range(96):
            x = env.reset(seed=seed)[0]
            assert np.array_equal(x, env.reset(seed=seed)[0])
            assert env.goal_distance(x, goal) > getattr(env, "goal_radius", 0)
        g = torch.tensor(goal, dtype=torch.float32, device=device)
        states = torch.stack((g, g + torch.tensor([1.0, 0.0], device=device)))
        batch = SimpleNamespace(
            obs=states, next_obs=states.flip([0]), actions=torch.zeros((2, 1), device=device)
        )
        assert terminal_source_count(env, [(goal, batch)]) == {"terminal_sources": 1}
        assert env.decision_mask(states, g).tolist() == [False, True]
        rewards, terminal = env.relabel_transitions(batch, g)
        assert terminal.flatten().tolist() == [0, 1]
        assert decision_mean(rewards, env.decision_mask(states, g)) == rewards[1].item()


@pytest.mark.parametrize("device", DEVICES)
def test_separate_simple_sf_gradient_paths(device):
    net = GoalQControl(2, 4, 2, kind="simple-sf", rep_dim=4, hidden_dim=8).to(device)
    obs = torch.tensor([[2.0, 3.0], [4.0, 2.0]], device=device)
    goals = obs.flip([0])
    net.q_val_for_argmax_action(obs, goals).square().mean().backward()
    assert all(p.grad is None for p in net.goal_encoder.parameters())
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in net.sa_encoder.parameters()
    )
    net.zero_grad(set_to_none=True)
    net.reward_prediction(obs, goals).sum().backward()
    assert all(p.grad is None for p in net.sa_encoder.parameters())
    assert all(
        p.grad is not None and torch.isfinite(p.grad).all() for p in net.goal_encoder.parameters()
    )


@pytest.mark.parametrize("layout", ["maze", "fourrooms"])
def test_matched_horizons_and_independent_arms(layout):
    base = dqn_config(layout, "tbtrl", 42)
    for arm in DQN_MODES:
        cfg = dqn_config(layout, arm, 42, reverse=True)
        assert cfg.goals == base.goals[::-1]
        assert cfg.training["total_steps"] == 100000 and not cfg.training["enable_early_stop"]
        assert cfg.training["k_replay"]["sample_budget"] == (
            0 if arm in ("scratch", "fine-tune") or arm.endswith("-ft") else 256
        )
        assert cfg.environment_options["exclude_goal_starts"]
        assert cfg.environment_options["mask_terminal_sources"] != arm.endswith("unmasked")
    for key in ("phi", "psi"):
        dropped = dqn_config(layout, "no-" + key, 42)
        assert dropped.training == base.training | {key + "_raw_norm_coef": 0.0}
    assert dqn_config(layout, "scaled", 42).training == dqn_config(
        layout, "identity", 42
    ).training | {"covariance_target_variance": 1 / 32}
    assert base.model["embedding_constraint"] == "soft"
    sac = sac_config(layout, "scaled-both", 42)
    assert (
        sac.training["covariance_target_variance"]
        == sac.training["actor_tbtrl"]["covariance_target_variance"]
        == 0.125
    )
    cfg = sac_config(layout, "mlp-sac", 42)
    cfg.training["k_replay"]["selector"] = "basis"
    with pytest.raises(ValueError, match="random"):
        cfg.validate()


def test_budget_and_censoring(tmp_path):
    study = Study(tmp_path, "maze", "dqn", ("main", "main"), steps=9000)
    assert study.workload()["training_interactions"] == 4 * 12 * 9000
    cfg = study.config("tbtrl", 731)
    row = dict(
        learning_curve=[[3000, 1.0], [6000, 1.0], [9000, 0.98]],
        steps=9000,
        steps_to_threshold=None,
        solved=False,
    )
    _check_curve(row, cfg, "sequential", 0)
    row["learning_curve"][-1][1] = 1.0
    with pytest.raises(ValueError, match="Threshold"):
        _check_curve(row, cfg, "sequential", 0)
    row.update(steps_to_threshold=9000, solved=True)
    _check_curve(row, cfg, "sequential", 0)
    with pytest.raises(FileNotFoundError):
        analyse_study(study)
    with pytest.raises(ValueError, match="distinct seeds"):
        Study(tmp_path, "maze", "dqn", seeds=(1, 1))


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "algorithm,arm",
    [("dqn", "simple-sf"), ("sac", "mlp-sac"), ("sac", "scaled-both"), ("sac", "policy-kl")],
)
def test_four_goals_historical_replay_and_fresh_checkpoint_load(tmp_path, algorithm, arm, device):
    study = Study(tmp_path, "fourrooms", algorithm, smoke=True)
    cfg = study.config(arm, 731)
    rows = run_goal_stream(cfg, tmp_path, device=device, verbose=False)
    assert [r["observed_goal_count"] for r in rows] == [1, 2, 3, 4]
    assert all(
        len(x["selected_tasks"]) == 2 and x["replay_samples"] == 8 and x["terminal_sources"] == 0
        for x in rows[-1]["replay_diagnostics"]
    )
    checkpoint = tmp_path / "seed_731/sequential/task_3/checkpoint.pt"
    with preserve_rng_state():
        torch.manual_seed(2**52 + 777)
        policy = load_policy(checkpoint, device=device)
        assert np.isfinite(policy([2.0, 3.0])).all()


def test_discrete_panel_restore_export_and_tamper(tmp_path, monkeypatch):
    study = Study(tmp_path, "maze", "dqn", ("main",), smoke=True)
    run_study(study)
    result = analyse_study(study)
    assert len(result["paired"]) == 3
    scratch = next(r for r in result["summary"] if r["arm"] == "scratch")
    assert scratch["old_final"] is None and scratch["forgetting"] is None
    run_study(study)
    assert result == analyse_study(study)
    assert result == analyse_study(study, refresh=True)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from audit_policy_loops import audit_ablation_panel

    cases = audit_ablation_panel(study, result, rollouts=True)
    assert len(cases) == 3
    for row in cases:
        assert (
            sum(row[k] for k in ("greedy", "wall", "two_cycle", "long_cycle", "timeout"))
            == row["starts"]
        )
        assert row["runner_rescues"] <= row["two_cycle"] + row["wall"]
    paths = export_plots(result, study.report, style=FigureStyle(formats=("png",), dpi=75))
    assert len(paths) == 3 and all(p.stat().st_size > 1000 for p in paths)
    folder = study.directory / "seed_731/tbtrl"
    cfg = study.config("tbtrl", 731)
    checkpoint = folder / "seed_731/sequential/task_2/checkpoint.pt"
    goal = cfg.goals[0]
    with closing(make_environment(cfg.environment, goal, **cfg.environment_options)) as env:
        starts = [s for s in env.unwrapped._free_cells if tuple(s) != tuple(goal)]
        measured = evaluate_policy_metrics(
            env,
            load_policy(checkpoint, goal=goal),
            goal,
            episodes=len(starts),
            start_positions=starts,
        )
    assert _score(cfg, checkpoint, goal, {}) == measured["success_rate"]
    path = folder / "summary.json"
    rows = json.loads(path.read_text())
    rows[-1]["replay_diagnostics"][0]["selected_tasks"] = [3]
    path.write_text(json.dumps(rows))
    (folder / "seed_731/sequential/task_3/metrics.json").write_text(json.dumps(rows[-1]))
    with pytest.raises(ValueError, match="K/R"):
        analyse_study(study)


@pytest.mark.parametrize("algorithm", ["dqn", "sac"])
def test_each_group_has_reference_and_full_cadence(tmp_path, algorithm):
    study = Study(tmp_path, "maze", algorithm)
    for key in study.menu:
        single = Study(tmp_path, "maze", algorithm, (key,))
        assert single.arms[0] == "tbtrl"
        for arm in single.arms:
            cfg = single.config(arm, 731)
            if algorithm == "dqn":
                assert cfg.training["independent_exploration"]
            row = dict(solved=False, steps=100000, steps_to_threshold=None)
            interval = 3000 if algorithm == "dqn" else 10000
            row["learning_curve" if algorithm == "dqn" else "success_curve"] = [
                [x, 0.0] for x in range(interval, 100001, interval)
            ]
            _check_curve(row, cfg, single.mode(arm), 0)


def test_layout_cannot_change_under_scores(tmp_path):
    from tbtrl.experiments.ablation_study import _layout_signature

    s = Study(tmp_path, "maze", "sac")
    _layout_signature(s, create=True)
    (s.directory / "layout.json").write_text("{}")
    with pytest.raises(ValueError, match="layout"):
        analyse_study(s)
    with pytest.raises(ValueError, match="layout"):
        run_study(s)
