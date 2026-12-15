"""Paired direct transfer to new continuous Maze destinations. Evaluation only."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path
from statistics import mean
from types import SimpleNamespace

import numpy as np
import torch
from plot_matched_dqn import write_rows
from probe_unseen_goals import METHODS, references, unseen_cells

from tbtrl.environments.registry import make_environment
from tbtrl.evaluation import evaluate_policy_metrics, make_policy
from tbtrl.experiments.config import ExperimentConfig
from tbtrl.experiments.figure_style import COLORS, save_figure, styled
from tbtrl.experiments.runner import _models
from tbtrl.random import preserve_rng_state

ARMS = ("requested", "nearest_xy", "nearest_psi", "latest")
START_SEED = 20261213


def centres(factory, goals, starts):
    env = factory(goal=goals[0])
    try:
        if env.slip_prob != 0 or not 0 < env.goal_radius < 1:
            raise ValueError("Expected deterministic Maze and distinct unit-spaced centres")
        cells = np.asarray(env.unwrapped._free_cells, dtype=np.float32) + 0.5
        if not 1 <= starts < len(cells):
            raise ValueError("Choose a positive count up to all non-goal centres")
        rng = np.random.default_rng(START_SEED)
        for target in unseen_cells(cells.tolist(), goals):
            eligible = cells[np.linalg.norm(cells - target, axis=1) > env.goal_radius]
            chosen = sorted(rng.choice(len(eligible), size=starts, replace=False))
            yield target, eligible[chosen]
    finally:
        env.close()


@torch.inference_mode()
def outcomes(factory, actor, goals, target, starts):
    """The actor sees the candidate descriptor. Success is always judged at target."""
    device = next(actor.parameters()).device
    descriptors = torch.tensor([*goals, target], dtype=torch.float32, device=device)
    # Distances and tie breaking use the same detached CPU diagnostic as DQN.
    factors = actor.goal_factors(descriptors).detach().cpu().numpy().astype(float)
    ids = references(goals, target, factors)
    env = factory(goal=target)
    try:
        scored = {}
        for arm in ARMS:
            idx = ids[arm]
            if idx not in scored:
                policy = make_policy(SimpleNamespace(actor=actor), descriptors[idx], "sac")
                report = evaluate_policy_metrics(
                    env, policy, target, episodes=len(starts), start_positions=starts
                )
                scored[idx] = report["success_by_start"]
            yield arm, idx, scored[idx]
    finally:
        env.close()


def audit(source, seeds, starts):
    cfg = ExperimentConfig(
        **json.loads((source / "manifest.json").read_text())["config"]
    ).validate()
    if (
        cfg.environment != "maze-continuous"
        or cfg.algorithm != "sac"
        or cfg.actor_type != "factorised"
        or len(set(seeds)) != len(seeds)
        or not seeds
        or not set(seeds) <= set(cfg.seeds)
    ):
        raise ValueError("Expected unique saved factorised Maze SAC seeds")
    factory = partial(make_environment, cfg.environment, **cfg.environment_options)
    queries = list(centres(factory, cfg.goals, starts))
    with preserve_rng_state():
        actor, _, _ = _models(cfg, factory, "cpu")
        for seed in seeds:
            last = len(cfg.goals) - 1
            path = source / f"seed_{seed}/sequential/task_{last}/checkpoint.pt"
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            data = torch.load(path, map_location="cpu", weights_only=True)
            settings = data["config"]["training"]
            if (
                (data["seed"], data["mode"], data["task_id"]) != (seed, "sequential", last)
                or data["config"]["goals"] != cfg.goals
                or data["config"]["environment_options"] != cfg.environment_options
                or settings.get("normalize_state_inputs")
                or settings.get("normalize_goal_inputs")
            ):
                raise ValueError("Expected matching unnormalised final actor")
            actor.load_state_dict(data["actor"])
            actor.eval()
            print(
                f"Scoring {len(queries)} queries for seed {seed} with {starts} starts", flush=True
            )
            for goal, positions in queries:
                scores = list(outcomes(factory, actor, cfg.goals, goal, positions))
                for i, (sx, sy) in enumerate(positions):
                    row = dict(
                        seed=seed,
                        x=goal[0],
                        y=goal[1],
                        sx=sx,
                        sy=sy,
                        start_seed=START_SEED,
                        checkpoint_sha256=digest,
                    )
                    for name, idx, result in scores:
                        row[name] = int(result[i])
                        if name != "requested":
                            row[f"{name}_task"] = idx
                    yield row


@styled
def plot(rows, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    seeds = sorted({r["seed"] for r in rows})
    fig, axes = plt.subplots(
        1,
        len(seeds),
        figsize=(7.2, 3.2),
        squeeze=False,
        sharex=True,
        sharey=True,
        layout="constrained",
    )
    for ax, seed in zip(axes[0], seeds, strict=True):
        subset = [r for r in rows if r["seed"] == seed]
        rates = [mean(r[arm] for r in subset) for arm in ARMS]
        pos = np.arange(len(rates))
        ax.barh(pos, rates, height=0.58, color=COLORS[:4])
        ax.set_yticks(pos, [METHODS[arm] for arm in ARMS])
        ax.set_title(f"Seed {seed}")
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_xlim(0, 1.16)
        ax.set_xticks(np.arange(5) / 4)
        ax.grid(axis="x", lw=0.65, color="#dce2e7")
        for i, x in enumerate(rates):
            ax.text(x + 0.02, i, f"{x:.1%}", va="center", fontsize=8)
        gains = sum(r["requested"] and not r["nearest_xy"] for r in subset)
        losses = sum(r["nearest_xy"] and not r["requested"] for r in subset)
        print(seed, len(subset), dict(zip(ARMS, rates)), "paired wins/losses", gains, losses)
    axes[0, 0].invert_yaxis()
    n = len({(r["x"], r["y"]) for r in rows})
    fig.suptitle(
        f"Continuous Maze   /   Direct transfer to {n} unseen destinations",
        fontsize=11,
        weight="bold",
    )
    fig.supxlabel(
        f"Success over {len(rows) // len(seeds) // n} paired starts per destination. Only the actor's goal input changes.",
        fontsize=8,
    )
    save_figure(fig, path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--starts", type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(1)
    rows = list(audit(args.source, args.seeds, args.starts))
    target = args.out / f"sac-unseen-{args.starts}"
    write_rows(rows, target.with_suffix(".csv"))
    plot(rows, target)


if __name__ == "__main__":
    main()
