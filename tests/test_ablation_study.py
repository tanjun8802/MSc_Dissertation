"""Matched streams, modelling assumptions and offline scoring of experiment panels."""

import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tbtrl.environments.registry import make_environment
from tbtrl.evaluation import evaluate_policy_metrics
from tbtrl.experiments.ablation_plots import export_plots
from tbtrl.experiments.ablation_study import Study, _check_curve, analyse_study, run_study
from tbtrl.experiments.checkpoints import load_policy
from tbtrl.experiments.config import load_config
from tbtrl.experiments.dqn_ablation import DQN_MODES, dqn_config
from tbtrl.experiments.dqn_followup import configure_followup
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


def test_maze_main_reproduces_fixed_budget_followup(tmp_path):
    config_dir = Path(__file__).resolve().parents[1] / "configs"
    previous = configure_followup(
        load_config(config_dir / "tbtrl_gridworldmaze_dqn_followup.json"), k_values=(4,)
    )
    study = Study(tmp_path, "maze", "dqn", seeds=(42, 123, 456))
    cases = {
        "tbtrl": "random-k4",
        "fine-tune": "fine-tuning",
        "scratch": "scratch",
        "basis": "basis-k4",
    }
    for arm, case in cases.items():
        for seed in study.seeds:
            expected = previous[case].to_dict()
            actual = study.config(arm, seed).to_dict()
            assert actual == expected | {"seeds": [seed], "name": actual["name"]}
    assert set(study.arms) == set(cases)
    reference = study.config("tbtrl", 42)
    assert reference.training["k_replay"] == dict(
        max_tasks=4,
        sample_budget=256,
        selector="random",
        weighting="uniform",
        candidate_capacity=32,
        refresh_updates=100,
        seed=0,
    )
    assert not reference.environment_options.get("exclude_goal_starts", False)
    assert not reference.environment_options.get("mask_terminal_sources", False)
    assert reference.eval_episodes == reference.post_eval_episodes == 8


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
    cfg = (
        dqn_config("maze", "live-only", 7, smoke=True)
        if which == "dqn"
        else sac_config("maze", "tbtrl", 7, smoke=True)
    )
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
    assert base.model["embedding_constraint"] == "projected"
    assert base.archive_compression == "similarity"
    assert base.task_seed_stride == 0
    assert base.training["sigreg_coef"] == 0.01
    assert base.training["goal_separation_coef"] == 0.04
    assert base.training["phi_raw_norm_coef"] == base.training["psi_raw_norm_coef"] == 0.0002
    configs = []
    for arm in DQN_MODES:
        cfg = dqn_config(layout, arm, 42, reverse=True)
        assert cfg.goals == base.goals[::-1]
        assert cfg.training["total_steps"] == 100000 and not cfg.training["enable_early_stop"]
        assert cfg.training["k_replay"]["sample_budget"] == (
            0 if arm in ("scratch", "fine-tune") or arm.endswith("-ft") else 256
        )
        assert cfg.environment_options.get("exclude_goal_starts", False) == (
            arm in {"exclude-starts", "live-only"}
        )
        assert cfg.environment_options.get("mask_terminal_sources", False) == (
            arm in {"masked", "per-goal-masked", "live-only"}
        )
        if arm not in ("sf", "sf-gpi", "spectral-sf"):
            options = cfg.to_dict()
            options.pop("name")
            assert (DQN_MODES[arm], options) not in configs, arm
            configs.append((DQN_MODES[arm], options))
    for arm, change in {
        "no-phi": {"phi_raw_norm_coef": 0.0},
        "no-psi": {"psi_raw_norm_coef": 0.0},
        "no-sigreg": {"sigreg_coef": 0.0},
        "no-separation": {"goal_separation_coef": 0.0},
        "scaled": {"covariance_target_variance": 1 / 32},
        "gap": {"advantage_alpha": 0.5},
        "independent": {"independent_exploration": True},
    }.items():
        variant = dqn_config(layout, arm, 42)
        assert variant.to_dict() == base.to_dict() | dict(
            name=variant.name, training=base.training | change
        )
    per_goal = dqn_config(layout, "per-goal", 42)
    assert per_goal.to_dict() == base.to_dict() | dict(
        name=per_goal.name, archive_compression="per_goal"
    )
    projected = dqn_config(layout, "no-regularisers", 42)
    raw = dqn_config(layout, "soft-bare", 42)
    assert raw.to_dict() == projected.to_dict() | dict(
        name=raw.name, model=projected.model | {"embedding_constraint": "soft"}
    )
    for key in ("phi_raw_norm_coef", "psi_raw_norm_coef", "goal_separation_coef", "sigreg_coef"):
        assert raw.training[key] == 0
    for arm in ("uvfa", "simple-sf", "usf", "slow-sf"):
        for suffix in ("", "-ft"):
            matched = dqn_config(layout, "factorised-bare" + suffix, 42)
            control = dqn_config(layout, arm + suffix, 42)
            assert control.to_dict() == matched.to_dict() | dict(
                name=control.name, model=control.model, critic_type=arm
            )
            assert control.archive_compression == "per_goal"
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


def test_dqn_pilot_extends_into_main_without_retraining(tmp_path):
    pilot = Study(tmp_path, "maze", "dqn", ("baseline",), seeds=(42,), smoke=True, goal_limit=3)
    main = replace(pilot, groups=("main",), goal_limit=None)
    assert pilot.directory == main.directory
    assert pilot.report != replace(pilot, goal_limit=None).report
    assert pilot.workload()["training_interactions"] == 3 * 24
    for invalid in (True, 1, 5):
        with pytest.raises(ValueError, match="goal_limit"):
            replace(pilot, goal_limit=invalid)
    run_study(pilot)
    before = analyse_study(pilot)
    assert before["summary"][0]["post_first"] == 2
    first = pilot.directory / "seed_42/tbtrl/seed_42/sequential/task_0/checkpoint.pt"
    mtime = first.stat().st_mtime_ns
    run_study(main)
    after = analyse_study(main)
    assert after["records"][0]["tasks"][:3] == before["records"][0]["tasks"]
    assert first.stat().st_mtime_ns == mtime
    assert len(after["records"][0]["tasks"]) == 4
    assert (pilot.report / "report.json").exists()


def test_projection_panel_reports_matched_controls(tmp_path):
    study = Study(tmp_path, "maze", "dqn", ("projection",), smoke=True, goal_limit=2)
    run_study(study)
    report = analyse_study(study)
    rows = {r["control"]: r for r in report["paired"]}
    assert rows["soft-bare"]["reference"] == "no-regularisers"
    assert rows["soft"]["reference"] == "soft-bare"
    summary = {r["arm"]: r for r in report["summary"]}
    assert rows["soft-bare"]["retention_difference"] == (
        summary["no-regularisers"]["old_final"] - summary["soft-bare"]["old_final"]
    )


def test_combining_panels_reuses_training_and_keeps_each_comparison(tmp_path):
    study = Study(tmp_path, "maze", "dqn", ("architecture", "successors"), smoke=True, goal_limit=2)
    run_study(study)
    combined = analyse_study(study)
    assert sum(r["arm"] == "simple-sf" for r in combined["records"]) == 1
    for group in study.groups:
        individual = analyse_study(replace(study, groups=(group,)))
        assert all(row in combined["paired"] for row in individual["paired"])


def test_sf_panels_and_pause_resume(tmp_path):
    study = Study(tmp_path / "resumed", "maze", "dqn", ("usf", "continual", "neural"), smoke=True)
    assert ("simple-sf", "slow-sf") in study.comparisons
    assert ("simple-sf-ft", "slow-sf-ft") in study.comparisons
    assert ("usf", "usf-ft") in study.comparisons
    assert ("per-goal", "usf") in study.comparisons
    assert ("tbtrl", "usf") in study.comparisons
    run_study(replace(study, goal_limit=2))
    run_study(study)
    results = analyse_study(study)
    assert len(results["records"]) == len(set(study.arms))
    arms = {r["arm"]: r["tasks"][-1] for r in results["records"]}
    assert arms["slow-sf"]["online_state_bytes"] > arms["simple-sf"]["online_state_bytes"]
    for arm in ("usf", "slow-sf"):
        assert arms[arm]["refresh_draws"] > 0 and arms[arm + "-ft"]["refresh_draws"] == 0
        uninterrupted = tmp_path / "uninterrupted" / arm
        run_goal_stream(study.config(arm, 731), uninterrupted, verbose=False)
        tail = "seed_731/sequential/task_3/checkpoint.pt"
        expected = torch.load(uninterrupted / tail, map_location="cpu", weights_only=True)
        saved = torch.load(study.arm_folder(arm, 731) / tail, map_location="cpu", weights_only=True)
        if arm == "slow-sf":
            assert saved["network"]["consolidation.slow"].shape[0] == 8
        for key in ("network", "target"):
            torch.testing.assert_close(saved[key], expected[key], rtol=0, atol=0)


def test_selector_ablation_preserves_the_common_prefix(tmp_path):
    study = Study(tmp_path, "maze", "dqn", ("replay",), seeds=(42,), smoke=True)
    arms = ("canonical", "canonical-basis", "balanced", "contrast")
    assert set(arms) <= set(study.arms)
    run_study(study)
    pairs = analyse_study(study)["paired"]
    assert all(p["reference"] == "canonical" for p in pairs if p["control"] in arms[1:])
    # Smoke K=2. All four selectors must replay the same IDs in the same order
    # for the first three goals, before the cap can exclude an objective.
    for i in range(3):
        checkpoints = [
            torch.load(
                study.directory / f"seed_42/{arm}/seed_42/sequential/task_{i}/checkpoint.pt",
                map_location="cpu",
                weights_only=True,
            )
            for arm in arms
        ]
        for key in ("network", "target"):
            for name, value in checkpoints[0][key].items():
                assert all(torch.equal(value, c[key][name]) for c in checkpoints[1:])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "algorithm,arm",
    [
        ("dqn", "tbtrl"),
        ("dqn", "simple-sf"),
        ("dqn", "usf"),
        ("dqn", "slow-sf"),
        ("sac", "mlp-sac"),
        ("sac", "scaled-both"),
        ("sac", "policy-kl"),
    ],
)
def test_four_goals_historical_replay_and_fresh_checkpoint_load(tmp_path, algorithm, arm, device):
    study = Study(tmp_path, "fourrooms", algorithm, smoke=True)
    cfg = study.config(arm, 731)
    rows = run_goal_stream(cfg, tmp_path, device=device, verbose=False)
    assert [r["observed_goal_count"] for r in rows] == [1, 2, 3, 4]
    assert all(
        len(x["selected_tasks"]) == 2
        and x["replay_samples"] == 8
        and 0 <= x["terminal_sources"] <= 8
        for x in rows[-1]["replay_diagnostics"]
    )
    if algorithm == "sac":
        assert all(x["terminal_sources"] == 0 for x in rows[-1]["replay_diagnostics"])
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
    for record, summary in zip(result["records"], result["summary"], strict=True):
        assert summary["first_success"] == record["tasks"][0]["routes"][0]
        assert summary["peak_abs_q"] == max(t["max_abs_q"] for t in record["tasks"])
        assert 0 < summary["peak_abs_q"] <= 1.00001
    scratch = next(r for r in result["summary"] if r["arm"] == "scratch")
    assert scratch["old_final"] is None and scratch["forgetting"] is None
    run_study(study)
    assert result == analyse_study(study)
    assert result == analyse_study(study, refresh=True)
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from audit_policy_loops import audit_ablation_panel, audit_first_goal

    first = audit_first_goal(study, result)
    assert len(first) == 4 and all(row["above_one"] == 0 and row["starts"] == 51 for row in first)
    assert (study.report / "first-goal.csv").exists()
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
    assert result["records"][0]["tasks"][2]["routes"][0] == measured["success_rate"]
    path = folder / "summary.json"
    rows = json.loads(path.read_text())
    # Incomplete selection, then a full selection that includes the current goal.
    for ids in ([1], [1, 3]):
        rows[-1]["replay_diagnostics"][0]["selected_tasks"] = ids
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
                assert cfg.training.get("independent_exploration", False) == (arm == "independent")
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
