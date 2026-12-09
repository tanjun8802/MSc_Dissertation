"""Target semantics, bounded CPU/MPS updates, and saved-critic audit contracts."""

import json
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
import torch

from tbtrl.experiments.config import load_config
from tbtrl.experiments.dqn_gap_plots import (
    audit_tables,
    factorial_contrasts,
    plot_gap_factorial,
    plot_margin_audit,
)
from tbtrl.experiments.dqn_gap_study import (
    GAP_CASES,
    action_margin_metrics,
    audit_action_margins,
    configure_gap_study,
)
from tbtrl.experiments.figure_style import FigureStyle
from tbtrl.experiments.runner import run_experiment
from tbtrl.training.action_gap import advantage_target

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


def base_config():
    return load_config(ROOT / "configs/tbtrl_gridworldmaze_dqn_followup.json")


@pytest.mark.parametrize("device", DEVICES)
def test_target_detached_and_terminal_current_state_correction(device):
    scores = torch.tensor([[0.8, 0.79], [1.0, 0.4]], device=device, requires_grad=True)
    # Second transition terminates: its ordinary target is its reward, 1.
    td = torch.tensor([[0.9], [1.0]], device=device, requires_grad=True)
    actions = torch.tensor([0, 1], device=device)
    corrected = advantage_target(td, scores, actions, 0.5)
    torch.testing.assert_close(corrected.cpu(), torch.tensor([[0.9], [0.7]]))
    assert not corrected.requires_grad
    assert torch.equal(advantage_target(td, scores, actions, 0), td)
    prediction = torch.zeros_like(corrected, requires_grad=True)
    (prediction - corrected).square().mean().backward()
    assert torch.isfinite(prediction.grad).all()
    assert scores.grad is None and td.grad is None


@pytest.mark.parametrize("alpha", [-0.1, 1, float("nan"), float("inf")])
def test_invalid_gap_coefficient_rejected_before_training(alpha):
    config = base_config()
    config.training["advantage_alpha"] = alpha
    with pytest.raises(ValueError, match="advantage_alpha"):
        config.validate()


def test_factorial_changes_only_two_factors_and_preserves_other_regularisers():
    base = base_config()
    baseline = asdict(base)
    cases = configure_gap_study(base)
    normalised = []
    for name, config in cases.items():
        assert config.model == base.model
        assert config.training["k_replay"] == base.training["k_replay"]
        assert config.training["advantage_alpha"] == (0.5 if name.endswith("gap-on") else 0)
        assert config.training["sigreg_coef"] == (0.01 if name.startswith("sigreg-on") else 0)
        values = asdict(config)
        values.pop("name")
        for factor in ("sigreg_coef", "advantage_alpha"):
            values["training"].pop(factor)
        normalised.append(values)
    assert all(value == normalised[0] for value in normalised)
    assert asdict(base) == baseline


def test_oracle_ties_and_zero_cohort_are_not_false_forgetting():
    result = action_margin_metrics(
        [[0, 2, 1], [2, 1, 0], [1, 1, 1]], [[1, 1, 0], [0, 1, 0], [1, 1, 1]]
    )
    assert result["correct"] == [True, False, True]
    assert result["good_margin"] == [1, -1, None]


def test_paired_interaction_uses_same_seed_and_complete_cases():
    table = [
        dict(case=name, seed=42, complete=True, old_success=value)
        for name, value in zip(GAP_CASES, [0.2, 0.3, 0.4, 0.8])
    ]
    result = factorial_contrasts(table)[0]
    assert result["gap_effect_sigreg_on"] == pytest.approx(0.2)
    assert result["gap_effect_sigreg_off"] == pytest.approx(0.5)
    assert result["interaction"] == pytest.approx(0.3)
    table[-1]["complete"] = False
    assert factorial_contrasts(table) == []


def test_empty_correct_cohort_stays_missing_and_wrong_confidence_is_measured(tmp_path):
    jobs = [dict(case="case", seed=42, task_id=t) for t in (0, 1)]
    (tmp_path / "manifest.json").write_text(json.dumps(dict(jobs=jobs)))
    folder = tmp_path / "case/seed_42"
    folder.mkdir(parents=True)
    for job in jobs:
        goals = [
            dict(
                goal_id=g,
                correct=[False],
                initial_correct=[False],
                good_margin=[-0.3],
                initial_margin=[-0.2],
                initial_correct_count=0,
                lost_initial_count=0,
                route_success=0,
            )
            for g in range(job["task_id"] + 1)
        ]
        (folder / f"task_{job['task_id']}.json").write_text(
            json.dumps(dict(job=job, goals=goals, health={}))
        )
    _, bins, endpoints = audit_tables(tmp_path)
    assert bins == []
    assert endpoints[0]["lost_fraction"] is None
    assert endpoints[0]["acquisition_margin_median"] is None
    assert endpoints[0]["incorrect_lead_median"] == pytest.approx(0.3)


@pytest.mark.parametrize("device", DEVICES)
def test_real_factorial_replay_audit_and_exports(tmp_path, device):
    cases = configure_gap_study(base_config(), smoke=True)
    paths = {name: tmp_path / "runs" / name for name in cases}
    for name, config in cases.items():
        rows = run_experiment(
            config, paths[name], device=device, modes=("sequential",), verbose=False
        )
        assert len(rows) == 3 and all(r["steps"] == 24 for r in rows)
        diagnostics = rows[-1]["replay_diagnostics"]
        assert diagnostics and any(d["replay_samples"] > 0 for d in diagnostics)
        for d in diagnostics:
            assert len(d["selected_tasks"]) <= 2 and d["replay_samples"] <= 8
            expected = 4 * (4 + d["replay_samples"]) if name.endswith("gap-on") else 0
            assert d["gap_target_action_values"] == expected
        saved = torch.load(
            paths[name] / "seed_42/sequential/task_2/checkpoint.pt", weights_only=True
        )
        assert all(torch.isfinite(t).all() for t in saved["network"].values())
    sources = {p: p.read_bytes() for path in paths.values() for p in path.rglob("checkpoint.pt")}
    audit = tmp_path / "audit"
    rng = torch.get_rng_state().clone()
    result = audit_action_margins(paths, audit, device=device)
    assert torch.equal(torch.get_rng_state(), rng)
    assert len(result) == 4 * 6  # 1 + 2 + 3 goals for each condition.
    assert all(r["lost_initial_count"] == 0 for r in result if r["after_task"] == r["goal_id"])
    assert all(0 <= r["route_success"] <= 1 for r in result)
    assert all(p.read_bytes() == value for p, value in sources.items())
    snapshots = {p: p.stat().st_mtime_ns for p in audit.glob("*/seed_*/*.json")}
    assert audit_action_margins(paths, audit, device=device) == result
    assert all(p.stat().st_mtime_ns == modified for p, modified in snapshots.items())
    trajectories, _, endpoints = audit_tables(audit)
    assert len(trajectories) == 12 and len(endpoints) == 4
    style = FigureStyle(formats=("png",), dpi=60)
    plt.close(plot_margin_audit(audit, tmp_path / "plots/audit", style=style))
    plt.close(plot_gap_factorial(paths, audit, tmp_path / "plots/factorial", style=style))
    assert len(list((tmp_path / "plots").rglob("*.png"))) == 2
    assert (tmp_path / "plots/factorial/paired-contrasts.csv").exists()
    # A partially completed audit must not acquire an apparently final endpoint.
    next(iter(snapshots)).unlink()
    assert len(audit_tables(audit)[2]) == 3
    # Analysis of incomplete runs must also work when an entire case is missing.
    paths[GAP_CASES[0]] = tmp_path / "missing"
    plt.close(plot_gap_factorial(paths, audit, tmp_path / "partial", style=style))


def test_zero_alpha_preserves_legacy_training_and_source_guard(tmp_path):
    explicit = configure_gap_study(base_config(), smoke=True)[GAP_CASES[0]]
    default = deepcopy(explicit)
    default.training.pop("advantage_alpha")
    for name, config in (("explicit", explicit), ("default", default)):
        run_experiment(config, tmp_path / name, modes=("sequential",), verbose=False)
    states = [
        torch.load(tmp_path / name / "seed_42/sequential/task_2/checkpoint.pt", weights_only=True)[
            "network"
        ]
        for name in ("explicit", "default")
    ]
    assert all(torch.equal(states[0][k], states[1][k]) for k in states[0])
    source = tmp_path / "explicit"
    audit_action_margins({"case": source}, tmp_path / "audit")
    with pytest.raises(ValueError, match="separate"):
        audit_action_margins({"case": source}, source / "audit")
    manifest = source / "manifest.json"
    value = json.loads(manifest.read_text())
    value["config"]["training"]["sigreg_coef"] = 0.02
    manifest.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="Source/config changed"):
        audit_action_margins({"case": source}, tmp_path / "audit")
