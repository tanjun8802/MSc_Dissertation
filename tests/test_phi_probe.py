"""Oracle semantics, leakage boundaries, persistence and real CPU/MPS probe paths."""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from tbtrl.environments.maze_discrete import MazeGoalWrapper, MazeGridWorld
from tbtrl.experiments.config import load_config
from tbtrl.experiments.figure_style import FigureStyle
from tbtrl.experiments.phi_probe import (
    ProbeOptions,
    decision_metrics,
    features,
    fit_joint,
    fit_readout,
    maze_reference,
    probe_checkpoint,
    run_phi_study,
    state_split,
)
from tbtrl.experiments.phi_probe_plots import (
    export_probe_table,
    plot_phi_decisions,
    plot_phi_learning,
)
from tbtrl.models.dqn import FactorisedQNetwork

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


def corridor():
    env = MazeGoalWrapper(
        MazeGridWorld([[0, 0, 0]], max_episode_steps=4),
        goal_position=(2, 0),
        reward_mode="simple",
        wall_penalty=-0.1,
    )
    return maze_reference(env, 0.9)


def test_oracle_matches_hand_solved_corridor_and_tie_aware_actions():
    ref = corridor()
    np.testing.assert_allclose(
        ref["q"], [[0.71, 0.71, 0.71, 0.9], [0.8, 0.8, 0.81, 1], [0, 0, 0, 0]], atol=1e-10
    )
    assert ref["bellman_residual"] < 1e-10
    assert decision_metrics(ref["q"], ref, [0, 1])["test_start_success"] == 1
    tied = dict(ref, q=np.array([[1.0, 1, 0, 0], [1, 1, 0, 0], [0, 0, 0, 0]]))
    prediction = np.zeros((3, 4))
    prediction[:, 1] = 2  # Different from oracle argmax, but equally optimal.
    assert decision_metrics(prediction, tied, [0, 1])["optimal_action_fraction"] == 1
    env = MazeGoalWrapper(MazeGridWorld([[0, 0, 0]]), goal_position=(2, 0), slip_prob=0.1)
    with pytest.raises(ValueError, match="deterministic"):
        maze_reference(env, 0.9)


def test_ridge_ignores_test_labels_and_recovers_known_linear_signal():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(30, 4, 3))
    q = x @ np.array([0.3, -0.8, 0.7])
    train, valid = np.arange(15), np.arange(15, 20)
    prediction, _ = fit_readout(x, q, train, valid, (1e-9, 1e-3))
    np.testing.assert_allclose(prediction, q, atol=1e-7)
    q[20:] = 9999
    changed, _ = fit_readout(x, q, train, valid, (1e-9, 1e-3))
    np.testing.assert_array_equal(prediction, changed)


def source_run(tmp_path):
    config = load_config(ROOT / "configs/tbtrl_gridworldmaze_dqn_followup.json")
    config.goals = config.goals[:2]
    config.seeds = [42]
    config.model.update(hidden_dim=8, rep_dim=4)
    source = tmp_path / "source"
    source.mkdir()
    (source / "manifest.json").write_text(json.dumps(dict(config=asdict(config))))
    torch.manual_seed(7)
    model = FactorisedQNetwork(2, 4, **config.model)
    for task in range(2):
        path = source / f"seed_42/sequential/task_{task}/checkpoint.pt"
        path.parent.mkdir(parents=True)
        torch.save(
            dict(
                format_version=1,
                config=asdict(config),
                network=model.state_dict(),
                seed=42,
                task_id=task,
                mode="sequential",
            ),
            path,
        )
    return source


@pytest.mark.parametrize("device", DEVICES)
def test_actual_checkpoint_probe_fit_and_mps_boundaries(tmp_path, device):
    source = source_run(tmp_path)
    path = source / "seed_42/sequential/task_0/checkpoint.pt"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    rng = torch.get_rng_state().clone()
    options = ProbeOptions(train_states=(4, 8), joint_steps=3)
    trial = probe_checkpoint(path, 1, options, device=device)
    assert len(trial["rows"]) == 12
    assert all(r["kind"] == "next-task" for r in trial["rows"])
    assert all(np.isfinite(r["test_mse"]) for r in trial["rows"])
    assert all(0 <= r["test_start_success"] <= 1 for r in trial["rows"])
    splits = [set(trial["splits"][key]) for key in ("train", "validation", "test")]
    assert not (splits[0] & splits[1] or splits[0] & splits[2] or splits[1] & splits[2])
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
    assert torch.equal(rng, torch.get_rng_state())

    model = FactorisedQNetwork(2, 4, hidden_dim=8, rep_dim=4).to(device)
    before = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    reference = corridor()
    x = features(model, reference["states"], device)
    assert x.dtype == np.float64  # CPU-only linalg, never MPS float64.
    prediction, info = fit_joint(model, reference, [0], [1], options, 3, device)
    assert info["gradient_updates"] == 3
    assert np.isfinite(prediction).all()
    changed_reference = dict(reference, q=reference["q"].copy())
    changed_reference["q"][2] = 10000  # Excluded from training and validation.
    changed, _ = fit_joint(model, changed_reference, [0], [1], options, 3, device)
    np.testing.assert_allclose(prediction, changed, atol=1e-6)
    for k, value in model.state_dict().items():
        torch.testing.assert_close(before[k], value.detach().cpu(), rtol=0, atol=0)


def test_resume_fingerprints_exports_and_analysis_only(tmp_path):
    source = source_run(tmp_path)
    output = tmp_path / "probe"
    options = ProbeOptions(train_states=(4,), joint_steps=2)
    kwargs = dict(options=options, source_tasks=(0,), seeds=(42,))
    rows = run_phi_study({"basis-k4": source}, output, **kwargs)
    assert {r["kind"] for r in rows} == {"next-task", "old-task"}
    trial_path = output / "basis-k4/seed_42/after_1/goal_1.json"
    stamp = trial_path.stat().st_mtime_ns
    assert rows == run_phi_study({"basis-k4": source}, output, **kwargs)
    assert trial_path.stat().st_mtime_ns == stamp
    old_summary = (output / "summary.json").read_bytes()
    table = export_probe_table(output)
    style = FigureStyle(dpi=50, formats=("png",))
    plt.close(plot_phi_learning(table, output, case="basis-k4", kind="next-task", style=style))
    plt.close(plot_phi_decisions(trial_path, output, style=style))
    assert (output / "summary.json").read_bytes() == old_summary
    assert len(list((output / "figures").glob("*.png"))) == 2
    with pytest.raises(ValueError, match="Source/config changed"):
        run_phi_study(
            {"basis-k4": source},
            output,
            **dict(kwargs, options=ProbeOptions(train_states=(4,), joint_steps=3)),
        )
    source_path = source / "seed_42/sequential/task_0/checkpoint.pt"
    with source_path.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="Source/config changed"):
        run_phi_study({"basis-k4": source}, output, **kwargs)


def test_split_rejects_oversized_training_budget():
    with pytest.raises(ValueError, match="exceed"):
        state_split(corridor(), ProbeOptions(train_states=(32,)), 1)
