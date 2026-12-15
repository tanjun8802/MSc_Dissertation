import json
from pathlib import Path

import nbformat
import numpy as np
import pytest

from tbtrl.environments.registry import make_environment
from tbtrl.experiments.checkpoints import load_policy
from tbtrl.experiments.config import load_config
from tbtrl.experiments.runner import run_experiment

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("path", sorted((ROOT / "configs").glob("*.json")), ids=lambda p: p.stem)
def test_supported_experiment_runs_all_phases_and_saves_loadable_checkpoints(path, tmp_path):
    config = load_config(path).smoke()
    if config.environment.startswith("fetch-"):
        pytest.importorskip("gymnasium_robotics")
    records = run_experiment(config, tmp_path / "run")
    assert len(records) == 6
    assert {record["mode"] for record in records} == {"scratch", "sequential", "recovery"}
    assert all(len(record["evaluation"]) == 2 for record in records)
    assert all(record["steps"] > 0 for record in records)
    assert (tmp_path / "run" / "manifest.json").is_file()
    env = make_environment(config.environment, config.goals[0], **config.environment_options)
    try:
        observation, _ = env.reset(seed=42)
        for checkpoint in (tmp_path / "run").rglob("checkpoint.pt"):
            policy = load_policy(checkpoint)
            action = policy(observation)
            assert np.isfinite(action).all()
    finally:
        env.close()
    with pytest.raises(FileExistsError):
        run_experiment(config, tmp_path / "run")


def test_same_seed_reproduces_metrics_and_losses(tmp_path):
    config = load_config(ROOT / "configs/tbtrl_gridworldmaze_dqn.json").smoke()
    runs = [run_experiment(config, tmp_path / str(i), modes=("sequential",)) for i in range(2)]
    for first, second in zip(*runs):
        assert first["learning_curve"] == second["learning_curve"]
        assert first["evaluation"] == second["evaluation"]
    for task_id in (0, 1):
        relative = f"seed_42/sequential/task_{task_id}/losses.jsonl"
        assert (tmp_path / "0" / relative).read_text() == (tmp_path / "1" / relative).read_text()


def test_unknown_config_option_fails_before_training():
    config = load_config(ROOT / "configs/tbtrl_gridworldmaze_sac.json")
    config.training["typo_learning_rate"] = 1e-3
    with pytest.raises(ValueError, match="typo_learning_rate"):
        config.validate()


def test_working_notebooks_compile_and_new_experiment_has_no_saved_outputs():
    notebooks = list((ROOT / "experiments/working").glob("*.ipynb"))
    assert len(notebooks) >= 10
    for path in notebooks:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        for cell in notebook.cells:
            if cell.cell_type == "code":
                compile(cell.source, str(path), "exec")
                if path.stem.endswith("Baseline_Study") or path.stem == "TBTRL_MADE_Transfer_Study":
                    assert cell.execution_count is None and cell.outputs == []
        assert any(
            name in json.dumps(notebook)
            for name in (
                "run_experiment",
                "run_baselines",
                "run_discovery",
                "run_study",
                "run_phi_study",
            )
        )


@pytest.mark.parametrize("actor_type", ["mlp", "factorised"])
def test_new_environment_dimensions_and_normalized_checkpoint(tmp_path, actor_type):
    import gymnasium as gym
    import torch

    from tbtrl.environments.registry import register_environment
    from tbtrl.experiments.config import ExperimentConfig
    from tbtrl.models.sac import FactorisedGaussianActor, GaussianActor

    class VectorGoalEnv(gym.Env):
        observation_space = gym.spaces.Box(-10, 10, shape=(3,), dtype=np.float32)
        action_space = gym.spaces.Box(-1, 1, shape=(1,), dtype=np.float32)

        def __init__(self, goal):
            self.goal = goal

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            self.steps = 0
            return np.array([1, 2, 3], dtype=np.float32), {}

        def step(self, action):
            self.steps += 1
            return np.array([1, 2, 3], dtype=np.float32), 0.0, False, self.steps >= 2, {}

    register_environment(f"test-vector-goal-{actor_type}", VectorGoalEnv)
    config = ExperimentConfig(
        name="different-dimensions",
        actor_type=actor_type,
        actor_model={"hidden_dim": 8, "latent_dim": 4} if actor_type == "factorised" else {},
        algorithm="sac",
        environment=f"test-vector-goal-{actor_type}",
        goals=[[1], [2]],
        model={"hidden_dim": 8, "latent_dim": 4},
        training={
            "total_steps": 6,
            "warmup_steps": 2,
            "buffer_capacity": 16,
            "batch_size": 2,
            "eval_freq": 2,
            "normalize_state_inputs": True,
            "normalize_goal_inputs": True,
            "enable_early_stop": False,
            "replay_ratio": 1,
        },
        eval_episodes=1,
    )
    run_experiment(config, tmp_path / "run", modes=("sequential",))
    path = tmp_path / "run/seed_42/sequential/task_1/checkpoint.pt"
    checkpoint = torch.load(path, weights_only=True)
    actor = (
        GaussianActor(3, 1, 1, net_arch=(8, 8))
        if actor_type == "mlp"
        else FactorisedGaussianActor(3, 1, 1, hidden_dim=8, latent_dim=4)
    )
    actor.load_state_dict(checkpoint["actor"])
    observation = np.array([2, 3, 4], dtype=np.float32)

    def normalize(value, key):
        state = checkpoint[key]
        return (
            ((torch.tensor(value) - state["mean"]) / (state["var"] + 1e-8).sqrt())
            .clamp(-10, 10)
            .view(1, -1)
        )

    with torch.no_grad():
        expected = (
            actor.deterministic(
                normalize(observation, "state_normalizer"),
                normalize([2.0], "goal_normalizer"),
            )
            .numpy()
            .squeeze(0)
        )
    np.testing.assert_allclose(load_policy(path)(observation), expected, atol=1e-7)


@pytest.mark.parametrize("algorithm", ["dqn", "sac", "sac_factorised_actor", "sac_global"])
def test_diagnostics_are_per_goal_visible_saved_and_do_not_change_training(
    algorithm, tmp_path, capsys, monkeypatch
):
    import torch

    from tbtrl.experiments.diagnostics import NotebookDiagnostics
    from tbtrl.experiments.figure_style import FigureStyle

    name = "sac_factorised_actor" if algorithm == "sac_global" else algorithm
    config = load_config(ROOT / f"configs/tbtrl_gridworldmaze_{name}.json")
    if algorithm == "sac_global":
        from tbtrl.experiments.transfer import configure_transfer

        config = configure_transfer(config, "global_replay")
    config = config.smoke()
    baseline = tmp_path / "without"
    observed = tmp_path / "with"
    run_experiment(config, baseline, modes=("sequential",), verbose=False)
    callback = NotebookDiagnostics(
        display=False, rollout_episodes=1, style=FigureStyle(dpi=80, formats=("png",))
    )
    completed = []
    as_tensor = torch.as_tensor

    def reject_double_device_transfer(data, *args, **kwargs):
        # Exercise MPS's dtype constraint in CPU CI too. NumPy uniform probes
        # are float64 unless the diagnostic explicitly casts before transfer.
        if kwargs.get("device") is not None:
            host = as_tensor(data, dtype=kwargs.get("dtype"))
            assert host.dtype != torch.float64, "MPS does not support float64 transfers"
        return as_tensor(data, *args, **kwargs)

    def on_task_end(**kwargs):
        task_id = kwargs["record"]["task_id"]
        assert not (observed / f"seed_42/sequential/task_{task_id + 1}").exists()
        with monkeypatch.context() as patch:
            patch.setattr(torch, "as_tensor", reject_double_device_transfer)
            callback(**kwargs)
        completed.append(task_id)

    run_experiment(config, observed, modes=("sequential",), on_task_end=on_task_end)
    assert completed == [0, 1]
    stdout = capsys.readouterr().out
    assert "Training task=0" in stdout and "step=8" in stdout and "Goal cosine matrix" in stdout
    assert "step=8" in (observed / "training.log").read_text()
    for task_id in completed:
        relative = f"seed_42/sequential/task_{task_id}"
        actual = torch.load(observed / relative / "checkpoint.pt", weights_only=True)
        expected = torch.load(baseline / relative / "checkpoint.pt", weights_only=True)
        for group in ("network", "target") if algorithm == "dqn" else ("actor", "critic", "target"):
            for key in actual[group]:
                torch.testing.assert_close(actual[group][key], expected[group][key], rtol=0, atol=0)
        data = json.loads((observed / relative / "diagnostics.json").read_text())
        assert data["task_ids"] == list(range(task_id + 1))
        assert data["weight_changes"]
        if config.actor_type == "factorised":
            assert {"actor_mu", "actor_log_std"} <= data["branches"].keys()
            assert (observed / relative / "actor-losses.png").stat().st_size > 1000
        assert (observed / relative / "rollouts.png").stat().st_size > 1000
        assert (observed / relative / "q-policy.png").stat().st_size > 1000
        assert (observed / relative / "critic-losses.png").stat().st_size > 1000


def test_notebook_defaults_and_explicit_diagnostic_entrypoints():
    for path in (ROOT / "experiments/working").glob("*.ipynb"):
        notebook = nbformat.read(path, as_version=4)
        source = "\n".join(c.source for c in notebook.cells if c.cell_type == "code")
        if path.stem == "TBTRL_GridworldMaze_DQN_GapRegularisation":
            # The committed result notebook was executed with the full budget.
            assert "SMOKE = False" in source and "RUN_AUDIT = True" in source
            assert "audit_action_margins(" in source and "plot_gap_factorial(" in source
        elif path.stem == "TBTRL_GridworldMaze_DQN_PhiProbe":
            assert "SMOKE = False" in source and "run_phi_study(" in source
        elif path.stem == "TBTRL_GridworldMaze_DecisionReplay":
            for flag in (
                "SMOKE",
                "RUN_DQN",
                "RUN_BOUNDED_SAC",
                "RUN_ARRIVAL_PAIR",
                "RUN_SWITCH",
                "RUN_TEMPERATURE",
                "REBUILD_HISTORICAL_AUDITS",
            ):
                assert f"{flag} = False" in source
            assert "run_goal_stream(" in source and "export_seed(" in source
            assert all(not c.outputs for c in notebook.cells if c.cell_type == "code")
        elif path.stem.endswith("_Ablations"):
            assert "SMOKE = False" in source and "RUN_EXPERIMENTS = False" in source
            assert (
                "run_study(" in source and "analyse_study(" in source and "export_plots(" in source
            )
            assert all(
                c.execution_count is None and not c.outputs
                for c in notebook.cells
                if c.cell_type == "code"
            )
        elif path.stem.endswith("Baseline_Study"):
            assert "SMOKE = True" in source and "on_task_end=DIAGNOSTICS" in source
        elif "MADE" not in path.stem and "PMO" not in path.stem:
            assert "SMOKE = False" in source and "on_task_end=diagnostics" in source
    from tbtrl.experiments.config import training_seed, training_settings

    config = load_config(ROOT / "configs/tbtrl_fourrooms_dqn.json")
    assert config.seeds == [42, 123, 456]
    assert config.scratch_seen_goals
    assert training_seed(config, 123, "scratch", 5) == 123
    assert training_settings(config, "scratch", 5)["replay_loss_coef"] == 0
    assert training_settings(config, "recovery", 5)["replay_ratio"] == 6
