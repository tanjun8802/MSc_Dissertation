"""Classify continuous Maze failures under the final deterministic historical actor."""

import argparse
import hashlib
import json
from copy import deepcopy
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from plot_matched_dqn import write_rows

from tbtrl.environments.registry import make_environment
from tbtrl.evaluation import make_policy
from tbtrl.experiments.config import ExperimentConfig
from tbtrl.experiments.figure_style import COLORS, save_figure, styled
from tbtrl.experiments.runner import _models
from tbtrl.random import preserve_rng_state


def classify(states, actions, rewards, hit, discount):
    """Exclude the final observation from recurrence, as there is no decision left."""
    s, a, r = map(np.asarray, (states, actions, rewards))
    if (
        s.shape != (len(r) + 1, 2)
        or a.shape != (len(r), 2)
        or r.ndim != 1
        or not len(r)
        or not all(np.isfinite(x).all() for x in (s, a, r))
        or not 0 < discount < 1
    ):
        raise ValueError("Expected finite Maze trajectory with one action and reward per step")
    visited = {}
    period = 0
    first_repeat = None
    for i, obs in enumerate(s[:-1]):
        key = tuple(obs)
        if key in visited:
            period = i - visited[key]
            first_repeat = i
            # The policy and transition should generate a periodic suffix, including
            # the final observation, irrespective of the time-limit truncation.
            if hit or not np.array_equal(s[i:], s[i - period : -period]):
                raise ValueError("Repeat inconsistent with deterministic Markov dynamics")
            break
        visited[key] = i
    kind = "hit" if hit else {0: "no_repeat", 1: "fixed", 2: "two"}.get(period, "longer")
    tail = s[-21:].astype(float)
    travel = np.linalg.norm(np.diff(tail, axis=0), axis=1)
    return dict(
        outcome=kind,
        steps=len(r),
        period=period,
        first_repeat=first_repeat,
        episode_return=float(r.sum()),
        discounted_return=float(r @ (discount ** np.arange(len(r)))),
        tail_travel=float(travel.sum()),
        tail_box=float(np.linalg.norm(np.ptp(tail, axis=0))),
        tail_saturation=float((np.abs(a[-20:]) >= 0.99).any(1).mean()),
    )


def compass():
    axes = np.array(
        [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)], dtype=np.float32
    )
    return axes / np.linalg.norm(axes, axis=1, keepdims=True)


@torch.no_grad()
def rank_actions(critic, state, goal):
    """One batched clipped twin Q call. No environment information enters the ranking."""
    device = next(critic.parameters()).device
    candidates = torch.as_tensor(compass(), device=device)

    def repeat(x):
        return (
            torch.as_tensor(np.asarray(x, dtype=np.float32), device=device)
            .reshape(1, -1)
            .repeat(len(candidates), 1)
        )

    s, g = repeat(state), repeat(goal)
    scores = torch.minimum(critic.q1_forward(s, candidates, g), critic.q2_forward(s, candidates, g))
    scores = scores.detach().cpu().numpy()
    if scores.shape != (8, 1) or not np.isfinite(scores).all():
        raise ValueError("Expected eight finite clipped Q values")
    return int(scores.argmax())


def branch(env, policy, state, alternative):
    """Diagnostic branch from the current time and position, including the step limit."""
    replica = deepcopy(env)
    try:
        obs, _, term, trunc, info = replica.step(alternative)
        moved = not np.array_equal(obs, state)
        visited = set()
        while not (term or trunc):
            key = tuple(obs)
            if key in visited:
                return moved, False
            visited.add(key)
            obs, _, term, trunc, info = replica.step(policy(obs))
        return moved, bool(info["success"])
    finally:
        replica.close()


def fixed_cause(env, state, action):
    """Inspect the first axis-wise substep of an observed fixed point.

    Each coordinate is monotone within the step. An accepted, representable
    displacement could not have returned to the original position.
    """
    base = env.unwrapped
    delta = base._action_to_delta(action)
    trial = state + delta / float(base.substeps)
    blocked = 0
    for axis in range(2):
        candidate = state.copy()
        candidate[axis] = trial[axis]
        if np.array_equal(candidate, state):
            continue
        if base._is_valid_pos(candidate):
            raise ValueError("A representable free move contradicts an exact fixed point")
        blocked += 1
    if blocked:
        return "blocked"
    return "rounding" if np.any(action) else "zero_action"


def trace(env, policy, start, seed, discount, critic=None):
    s, _ = env.reset(seed=seed, options={"start_position": start})
    if not np.array_equal(s, start):
        raise ValueError("Environment changed the fixed start")
    states, actions, rewards, bonuses = [s.copy()], [], [], []
    intervention = dict(
        fixed_cause=None,
        actor_norm=None,
        ranked_action=None,
        uniform_move=None,
        ranked_move=None,
        uniform_hit=None,
        ranked_hit=None,
        best_hit=None,
    )
    while True:
        action = policy(s)
        s, reward, term, trunc, info = env.step(action)
        bonuses.append(env._movement_bonus(states[-1], s))
        states.append(s.copy())
        actions.append(action)
        rewards.append(reward)
        if term or trunc:
            break
        if intervention["fixed_cause"] is None and np.array_equal(s, states[-2]):
            intervention["fixed_cause"] = fixed_cause(env, s, action)
            intervention["actor_norm"] = float(np.linalg.norm(action))
            if critic is None:
                continue
            chosen = rank_actions(critic, s, env.goal_position)
            moves, hits = zip(*(branch(env, policy, s, candidate) for candidate in compass()))
            intervention.update(
                ranked_action=chosen,
                uniform_move=float(np.mean(moves)),
                ranked_move=int(moves[chosen]),
                uniform_hit=float(np.mean(hits)),
                ranked_hit=int(hits[chosen]),
                best_hit=int(any(hits)),
            )
    return dict(
        **classify(states, actions, rewards, info["success"], discount),
        movement_bonus=sum(bonuses),
        discounted_bonus=float(np.dot(bonuses, discount ** np.arange(len(bonuses)))),
        closest=float(np.linalg.norm(np.asarray(states) - env.goal_position, axis=1).min()),
        **intervention,
    )


@torch.inference_mode()
def audit(source, reference, *, alternatives=False):
    cfg = ExperimentConfig(
        **json.loads((source / "manifest.json").read_text())["config"]
    ).validate()
    if (
        cfg.environment != "maze-continuous"
        or cfg.algorithm != "sac"
        or cfg.actor_type != "factorised"
    ):
        raise ValueError("Expected the factorised continuous Maze study")
    factory = partial(make_environment, cfg.environment, **cfg.environment_options)
    seen = set()
    with preserve_rng_state():
        actor, critic, _ = _models(cfg, factory, "cpu")
        actor.eval()
        critic.eval()
        for record in reference:
            seed = record["seed"]
            last = len(cfg.goals) - 1
            if seed in seen or seed not in cfg.seeds or len(record["final"]) != last + 1:
                raise ValueError("Need unique seeds and complete final evaluations")
            seen.add(seed)
            path = source / f"seed_{seed}/sequential/task_{last}/checkpoint.pt"
            fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
            saved = torch.load(path, map_location="cpu", weights_only=True)
            settings = saved["config"]["training"]
            if (
                (saved["mode"], saved["seed"], saved["task_id"]) != ("sequential", seed, last)
                or saved["config"]["goals"] != cfg.goals
                or saved["config"]["environment_options"] != cfg.environment_options
                or settings.get("normalize_state_inputs")
                or settings.get("normalize_goal_inputs")
            ):
                raise ValueError("Need matching unnormalised final actor")
            actor.load_state_dict(saved["actor"])
            if alternatives:
                critic.load_state_dict(saved["critic"])
            for i, g in enumerate(cfg.goals[:-1]):
                goal = np.asarray(g, dtype=np.float32)
                env = factory(goal=goal)
                try:
                    if env.slip_prob != 0 or env.reward_mode != "simple":
                        raise ValueError("Need deterministic Maze with simple rewards")
                    centres = np.asarray(env.unwrapped._free_cells, dtype=np.float32) + 0.5
                    starts = centres[np.linalg.norm(centres - goal, axis=1) > env.goal_radius]
                    ref = record["final"][i]
                    if ref["task_id"] != i or not np.array_equal(ref["starts"], starts):
                        raise ValueError("Centre reference does not match this task")
                    policy = make_policy(SimpleNamespace(actor=actor), goal, "sac")
                    routes = [
                        trace(
                            env,
                            policy,
                            s,
                            j,
                            settings.get("gamma", 0.99),
                            critic if alternatives else None,
                        )
                        for j, s in enumerate(starts)
                    ]
                    if (
                        [r["outcome"] == "hit" for r in routes] != ref["success_by_start"]
                        or np.mean([r["steps"] for r in routes]) != ref["mean_length"]
                        or not np.isclose(
                            np.mean([r["episode_return"] for r in routes]), ref["mean_return"]
                        )
                    ):
                        raise ValueError("Saved successes, lengths or returns changed")
                    for start, row in zip(starts, routes, strict=True):
                        if alternatives and (
                            (row["outcome"] == "fixed") != (row["ranked_action"] is not None)
                        ):
                            raise ValueError("Fixed point intervention count mismatch")
                        yield dict(
                            seed=seed,
                            goal_id=i,
                            sx=start[0],
                            sy=start[1],
                            checkpoint_sha256=fingerprint,
                            **row,
                        )
                finally:
                    env.close()


@styled
def plot(rows, destination):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    seeds = sorted({r["seed"] for r in rows})
    fig, axes = plt.subplots(
        len(seeds), 1, figsize=(7.2, 1.9 * len(seeds) + 0.8), squeeze=False, sharex=True
    )
    for seed, ax in zip(seeds, axes[:, 0], strict=True):
        details = [r for r in rows if r["seed"] == seed]
        ids = sorted({r["goal_id"] for r in details})
        bottom = np.zeros(len(ids))
        for j, (key, name) in enumerate(
            [
                ("hit", "Reached goal"),
                ("fixed", "Fixed point"),
                ("two", "Two steps"),
                ("longer", "Longer cycle"),
                ("no_repeat", "No exact repeat"),
            ]
        ):
            frac = np.array(
                [np.mean([r["outcome"] == key for r in details if r["goal_id"] == i]) for i in ids]
            )
            ax.bar(
                np.arange(len(ids)), frac, bottom=bottom, color=COLORS[j], label=name, width=0.72
            )
            bottom += frac
        ax.set_title(f"Seed {seed}", loc="left")
        ax.set_ylim(0, 1.02)
        ax.set_yticks([0, 0.5, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_xticks(np.arange(len(ids)), [i + 1 for i in ids])
    axes[-1, 0].set_xlabel("Earlier task in training order")
    fig.suptitle(
        "Continuous Maze    /    Where does the final actor get stuck?", fontsize=11, weight="bold"
    )
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=5)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    save_figure(fig, destination)
    plt.close(fig)


@styled
def plot_alternatives(rows, destination):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.05), sharey=True)
    seeds = sorted({r["seed"] for r in rows})
    y = np.arange(len(seeds))
    labels = []
    for i, seed in enumerate(seeds):
        fixed = [r for r in rows if r["seed"] == seed and r["outcome"] == "fixed"]
        labels.append(f"Seed {seed}\n{len(fixed)} starts")
        if not fixed:
            continue
        for ax, metric in zip(axes, ("move", "hit"), strict=True):
            for j, (key, label) in enumerate(
                [("uniform", "Uniform"), ("ranked", "Twin critic"), ("best", "Oracle")]
            ):
                if key == "best" and metric == "move":
                    continue
                value = np.mean([r[f"{key}_{metric}"] for r in fixed])
                height = i + (j - (0.5 if metric == "move" else 1)) * 0.23
                ax.barh(
                    height, value, height=0.19, color=COLORS[j], label=label if i == 0 else None
                )
                ax.annotate(
                    f"{value:.1%}",
                    (value, height),
                    xytext=(3, 0),
                    textcoords="offset points",
                    fontsize=8,
                    va="center",
                )
    for ax, name, limit in zip(
        axes, ("A. Moves immediately", "B. Reaches goal by horizon"), (1.0, 0.15), strict=True
    ):
        ax.set_title(name, loc="left")
        ax.set_xlim(0, limit)
        ax.set_xticks(np.linspace(0, limit, 5 if limit == 1 else 4))
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_yticks(y, labels)
        ax.grid(axis="x", color="#dce2e7", lw=0.6)
    axes[0].invert_yaxis()
    fig.suptitle(
        "Continuous Maze    /    One action at an exact fixed point", weight="bold", fontsize=11
    )
    fig.legend(*axes[1].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save_figure(fig, destination)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("runs/maze-transfer-10goals-3seeds-temperature-carry-v1/full"),
    )
    parser.add_argument(
        "--reference",
        type=Path,
        nargs="+",
        required=True,
        help="One paired-routes JSON file or individual centre audits",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--alternatives",
        action="store_true",
        help="Test one compass action at an exact fixed point",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    records = []
    for path in args.reference:
        data = json.loads(path.read_text())
        records.extend(data if isinstance(data, list) else [data])
    rows = list(audit(args.source, records, alternatives=args.alternatives))
    if not rows:
        parser.error("No previous routes")
    write_rows(rows, args.out / ("sac-alternatives.csv" if args.alternatives else "sac-routes.csv"))
    plot(rows, args.out / "sac-routes")
    if args.alternatives:
        plot_alternatives(rows, args.out / "sac-alternatives")


if __name__ == "__main__":
    main()
