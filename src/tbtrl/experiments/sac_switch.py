"""Paired Maze SAC transfer interventions and independent full-grid evaluation."""

from types import SimpleNamespace

import numpy as np

from tbtrl.evaluation import evaluate_policy_metrics, make_policy
from tbtrl.random import preserve_rng_state

PILOT_ARMS = ("baseline", "critic", "actor", "both")
ARMS = {
    "baseline": {},
    "critic": {"replay_loss_coef": 1.0},
    "actor": {"lr_actor": 1e-4},
    "both": {"lr_actor": 1e-4, "replay_loss_coef": 1.0},
    "ramp": {"actor_lr_ramp": dict(start_factor=0.2, hold_updates=101, rise_updates=900)},
}


def evaluate_centres(factory, actor, goals):
    """Deterministic, unnormalised Maze actors only. Keep the natural action batch size."""
    results = []
    with preserve_rng_state():
        for task, goal in goals.items():
            env = factory(goal=goal)
            try:
                if env.slip_prob != 0:
                    raise ValueError("Centre audit requires deterministic dynamics.")
                centres = np.asarray(env.unwrapped._free_cells, dtype=np.float32) + 0.5
                starts = centres[np.linalg.norm(centres - goal, axis=1) > env.goal_radius]
                policy = make_policy(SimpleNamespace(actor=actor), goal, "sac")
                metrics = evaluate_policy_metrics(
                    env, policy, goal, episodes=len(starts), start_positions=starts
                )
                results.append(dict(task_id=task, starts=starts.tolist(), **metrics))
            finally:
                env.close()
    return results


def audit_saved_sequence(source, seed):
    """Re-evaluate each acquired goal and the final policy on the same cell centres."""
    import json
    from functools import partial

    import torch

    from tbtrl.environments.registry import make_environment
    from tbtrl.experiments.config import ExperimentConfig
    from tbtrl.experiments.runner import _models

    cfg = ExperimentConfig(
        **json.loads((source / "manifest.json").read_text())["config"]
    ).validate()
    if cfg.algorithm != "sac" or cfg.environment != "maze-continuous" or seed not in cfg.seeds:
        raise ValueError("Expected a recorded continuous Maze SAC seed")
    factory = partial(make_environment, cfg.environment, **cfg.environment_options)
    checkpoints = source / f"seed_{seed}/sequential"
    acquired = []
    goals = {}
    with preserve_rng_state():
        actor, _, _ = _models(cfg, factory, "cpu")
        actor.eval()
        for i, g in enumerate(cfg.goals):
            saved = torch.load(
                checkpoints / f"task_{i}/checkpoint.pt", map_location="cpu", weights_only=True
            )
            settings = saved["config"]["training"]
            if (
                (saved["mode"], saved["seed"], saved["task_id"]) != ("sequential", seed, i)
                or saved["config"]["goals"][: i + 1] != cfg.goals[: i + 1]
                or saved["config"]["environment_options"] != cfg.environment_options
                or settings.get("normalize_state_inputs")
                or settings.get("normalize_goal_inputs")
            ):
                raise ValueError("Expected a matching unnormalised sequential actor")
            goals[i] = np.asarray(g, dtype=np.float32)
            actor.load_state_dict(saved["actor"])
            acquired.extend(evaluate_centres(factory, actor, {i: goals[i]}))
        final = evaluate_centres(factory, actor, goals)
    if acquired[-1] != final[-1]:
        raise ValueError("Last goal evaluation is not deterministic")
    return dict(seed=seed, acquired=acquired, final=final)


def temperature_controls(source, seed, task, steps):
    """Cold weights in both arms. Only the incoming temperature differs.

    Isolate one task with its original training seed. The trainer uses that seed
    for its threshold evaluations, independent of the runner's local task index.
    """
    import json
    from dataclasses import replace

    from tbtrl.experiments.config import ExperimentConfig, training_seed, training_settings

    cfg = ExperimentConfig(
        **json.loads((source / "manifest.json").read_text())["config"]
    ).validate()
    if (
        cfg.algorithm != "sac"
        or cfg.environment != "maze-continuous"
        or cfg.entropy_transfer != "carry"
        or cfg.replay_mode != "per_task"
        or seed not in cfg.seeds
        or not 0 < task < len(cfg.goals)
    ):
        raise ValueError("Expected a recorded Maze SAC switch with temperature carry")
    before = source / f"seed_{seed}/sequential/task_{task - 1}/metrics.json"
    row = json.loads(before.read_text())
    alpha = row["final_alpha"]
    if (
        (row["seed"], row["task_id"], row["mode"], row["goal"])
        != (seed, task - 1, "sequential", cfg.goals[task - 1])
        or not np.isfinite(alpha)
        or alpha <= 0
    ):
        raise ValueError("Unexpected incoming temperature or task")
    settings = training_settings(cfg, "scratch", task)
    if (
        settings.get("ent_coef", "auto") != "auto"
        or settings.get("replay_ratio", 0) != 0
        or not settings["warmup_steps"] < steps <= settings["buffer_capacity"]
    ):
        raise ValueError("Need automatic entropy, no replay and a post-warmup budget")
    # A one-goal run should have identical settings in scratch and first-task mode.
    # Resolve the original scratch overrides once, then remove stale phase overrides.
    settings.pop("eval_episodes")
    training = dict(settings, total_steps=steps, buffer_capacity=steps, enable_early_stop=False)
    base = replace(
        cfg,
        goals=[cfg.goals[task]],
        seeds=[training_seed(cfg, seed, "scratch", task)],
        training=training,
        scratch={},
        first_task={},
        entropy_transfer="reset",
    )
    return {
        "reset": base.validate(),
        "carried": replace(base, training=dict(training, initial_alpha=alpha)).validate(),
    }


def plot_saved_retention(sequences, destination):
    """Paired outcomes at acquisition and at the last checkpoint, per start."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    from tbtrl.experiments.figure_style import COLORS, DEFAULT_STYLE, save_figure

    with plt.rc_context(DEFAULT_STYLE.rc_params()):
        fig, axes = plt.subplots(1, len(sequences), figsize=(7.2, 3.6), squeeze=False, sharey=True)
        for ax, sequence in zip(axes[0], sequences, strict=True):
            categories = []
            for i, (a, b) in enumerate(zip(sequence["acquired"], sequence["final"], strict=True)):
                if a["task_id"] != i or b["task_id"] != i or a["starts"] != b["starts"]:
                    raise ValueError("Unmatched goals or starts")
                x, y = (np.asarray(row["success_by_start"], dtype=bool) for row in (a, b))
                if len(x) != len(y) or len(x) != len(a["starts"]):
                    raise ValueError("Missing centre outcomes")
                categories.append([np.mean(m) for m in (x & y, x & ~y, ~x & y, ~x & ~y)])
            goals = np.arange(len(categories)) + 1
            left = np.zeros_like(goals, dtype=float)
            for rates, label, color in zip(
                np.asarray(categories).T,
                ["Retained", "Lost", "Gained", "Failed both times"],
                [COLORS[0], COLORS[1], COLORS[2], "#cccccc"],
                strict=True,
            ):
                ax.barh(goals, rates, left=left, color=color, label=label, height=0.68)
                left += rates
            ax.set_title(f"Seed {sequence['seed']}")
            ax.set_xlim(0, 1)
            ax.set_yticks(goals)
            ax.set_xticks(np.arange(5) / 4)
            ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
            ax.axhline(len(goals) - 0.5, color="#34495e", lw=0.7, ls="--")
        axes[0, 0].invert_yaxis()
        axes[0, 0].set_ylabel("Training order")
        fig.legend(
            *axes[0, 0].get_legend_handles_labels(),
            loc="lower center",
            ncol=4,
            bbox_to_anchor=(0.5, 0.055),
        )
        fig.suptitle(
            "Continuous Maze   /   Same starts at acquisition and final evaluation",
            fontsize=10.5,
            weight="bold",
        )
        fig.text(
            0.5,
            0.025,
            "Each bar covers all non-goal cell centres. The last row shows the most recently trained goal.",
            fontsize=7.5,
            ha="center",
        )
        fig.tight_layout(rect=(0, 0.14, 1, 0.98))
        save_figure(fig, destination)
        return fig
