"""Evaluate unseen Maze goals independently using one frozen final DQN and its archive."""

import argparse
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from audit_archive_recovery import SWEEPS, final_cases, replay_tables
from audit_policy_loops import score_deviations
from audit_tbtrl_retention import successful_starts
from plot_matched_dqn import write_rows

from tbtrl.environments.registry import make_environment
from tbtrl.experiments.figure_style import COLORS, save_figure, styled
from tbtrl.experiments.phi_probe import maze_reference

METHODS = {
    "requested": "New goal",
    "nearest_xy": "Nearest coordinate",
    "nearest_psi": "Nearest ψ",
    "latest": "Last trained goal",
    "zero": "Zero scores",
}
LOOP_METHODS = ("greedy", "uniform", "runner_up", "min_gap_uniform", "min_gap", "best_possible")


def unseen_cells(cells, goals):
    trained = set(map(tuple, goals))
    free = set(map(tuple, cells))
    if len(trained) != len(goals) or len(free) != len(cells) or not trained < free:
        raise ValueError("Need unique training goals forming a proper subset of the free cells")
    return sorted(free - trained)


def references(goals, goal, embedding):
    """One query only. Ties, including exact collisions, go to the earliest goal."""
    xy = np.array([*goals, goal], dtype=float)
    if tuple(goal) in set(map(tuple, goals)):
        raise ValueError("The queried goal has already been trained")

    def nearest(x):
        if len(x) != len(xy) or x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError("Invalid descriptors")
        return int(np.argmin(np.linalg.norm(x[:-1] - x[-1], axis=1)))

    return dict(
        requested=len(goals),
        nearest_xy=nearest(xy),
        nearest_psi=nearest(embedding),
        latest=len(goals) - 1,
        zero=None,
    )


def audit(root, cases, *, zero_boundary=False, loops_only=False):
    if loops_only and zero_boundary:
        raise ValueError("Loop scoring uses the original critic with no backups")
    common = None
    for case, seed, config, _, net, _, _, archive in final_cases(root, cases):
        goals = config["goals"]
        gamma = config["training"]["gamma"]
        env = make_environment("maze-discrete", goals[0], **config["environment_options"])
        try:
            queries = unseen_cells(env.unwrapped._free_cells, goals)
        finally:
            env.close()
        protocol = (queries, goals, gamma, config["environment_options"])
        if common is None:
            common = protocol
        if common != protocol:
            raise ValueError("Mismatched goals, order, discount or dynamics")
        for goal in queries:
            distances = np.square(np.array(goals, dtype=float) - goal).sum(axis=1)
            nearest_count = int(np.count_nonzero(distances == distances.min()))
            env = make_environment("maze-discrete", goal, **config["environment_options"])
            try:
                ref = maze_reference(env, gamma)
                with torch.inference_mode():
                    points = torch.tensor(ref["states"], dtype=torch.float32)
                    inputs = torch.tensor([*goals, goal], dtype=torch.float32)
                    embedding = net.encode_goal(inputs).numpy().astype(float)
                    choices = references(goals, goal, embedding)
                    values = {
                        j: net.q_val_for_argmax_action(points, inputs[j]).numpy()
                        for j in set(choices.values())
                        if j is not None
                    }
                    values[None] = np.zeros_like(values[len(goals)])
                for start, j in choices.items():
                    if loops_only:
                        rows = score_deviations(ref, values[j])
                        yield dict(
                            case=case,
                            seed=seed,
                            x=goal[0],
                            y=goal[1],
                            start=start,
                            nearest_count=nearest_count,
                            copied_task=j if j is not None and j < len(goals) else None,
                            starts=len(rows),
                            **{
                                k: sum(row[k] for row in rows)
                                for k in (
                                    *LOOP_METHODS,
                                    "intervened",
                                    "steps_greedy",
                                    "steps_min_gap",
                                )
                            },
                        )
                        continue
                    for depth, count, q in replay_tables(
                        values[j],
                        ref["states"],
                        goal,
                        archive,
                        env.compute_simple_reward,
                        gamma,
                        SWEEPS,
                        zero_boundary=zero_boundary,
                    ):
                        hits = successful_starts(ref, q.argmax(-1))
                        yield dict(
                            case=case,
                            seed=seed,
                            x=goal[0],
                            y=goal[1],
                            start=start,
                            nearest_count=nearest_count,
                            zero_boundary=zero_boundary,
                            copied_task=j if j is not None and j < len(goals) else None,
                            sweeps=depth,
                            pairs=count,
                            starts=len(hits),
                            successes=int(hits.sum()),
                            success=float(hits.mean()),
                        )
            finally:
                env.close()


def aggregate_loops(rows):
    """Compare the same queried goals, starts and policy variants within each seed."""
    cases = sorted({r["case"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    queries = sorted({(r["x"], r["y"]) for r in rows})
    indexed = {(r["case"], r["seed"], r["x"], r["y"], r["start"]): r for r in rows}
    if (
        not rows
        or len(indexed) != len(rows)
        or len(rows) != len(cases) * len(seeds) * len(queries) * len(METHODS)
        or {r["start"] for r in rows} != set(METHODS)
        or len({r["starts"] for r in rows}) != 1
        or any(
            not 0 <= r["greedy"] <= r[key] <= r["best_possible"] <= r["starts"]
            for r in rows
            for key in LOOP_METHODS
        )
        or rows[0]["starts"] < 1
    ):
        raise ValueError("Expected complete, unique and feasible loop comparisons")
    for case in cases:
        for seed in seeds:
            for method in METHODS:
                q = [indexed[case, seed, x, y, method] for x, y in queries]
                n = sum(r["starts"] for r in q)
                yield dict(
                    case=case,
                    seed=seed,
                    start=method,
                    queries=len(queries),
                    starts=n,
                    **{key: sum(r[key] for r in q) / n for key in LOOP_METHODS},
                )


@styled
def plot_loops(rows, destination):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    cases = sorted({r["case"] for r in rows})
    fig, axes = plt.subplots(
        1, len(cases), squeeze=False, sharey=True, sharex=True, figsize=(7.2, 3.45)
    )
    keys = ("greedy", "uniform", "runner_up", "min_gap")
    variants = ("Greedy", "Uniform action", "Runner-up", "Smallest gap")
    for ax, case in zip(axes[0], cases, strict=True):
        for i, method in enumerate(("requested", "nearest_xy", "latest")):
            subset = [r for r in rows if r["case"] == case and r["start"] == method]
            means = [mean(r[key] for r in subset) for key in keys]
            for r in subset:
                ax.plot(
                    [r[key] for key in keys],
                    np.arange(len(keys)) + (i - 1) * 0.21,
                    ls="",
                    marker="|",
                    ms=4,
                    color=COLORS[i],
                    alpha=0.6,
                )
            ax.plot(
                means,
                np.arange(len(keys)) + (i - 1) * 0.21,
                ls="",
                marker=("o", "s", "^")[i],
                ms=5,
                color=COLORS[i],
                label=METHODS[method],
            )
        ax.set_title(case.replace("-k4", " K=4").capitalize())
        ax.set_yticks(range(len(keys)), variants)
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_xlim(-0.02, 1.02)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
        ax.grid(axis="x", color="#dce2e7", lw=0.6)
    axes[0, 0].invert_yaxis()
    fig.suptitle(
        f"One alternative action    /    {rows[0]['queries']} untrained destinations",
        weight="bold",
        fontsize=11,
    )
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.text(
        0.5,
        0.105,
        "Ticks show individual training seeds. Symbols show mean route success.",
        fontsize=7.5,
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    save_figure(fig, destination)
    plt.close(fig)


def aggregate(rows):
    cases = sorted({r["case"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    queries = {(r["x"], r["y"]) for r in rows}
    indexed = {(r["case"], r["seed"], r["x"], r["y"], r["start"], r["sweeps"]): r for r in rows}
    if (
        not rows
        or len(indexed) != len(rows)
        or len(rows) != len(cases) * len(seeds) * len(queries) * len(METHODS) * len(SWEEPS)
        or len({r["zero_boundary"] for r in rows}) != 1
    ):
        raise ValueError("Expected complete, unique method pairs")
    for case in cases:
        for seed in seeds:
            for depth in SWEEPS:
                scores = {
                    method: [
                        indexed[(case, seed, x, y, method, depth)]["success"]
                        for x, y in sorted(queries)
                    ]
                    for method in METHODS
                }
                diff = np.array(scores["requested"]) - scores["nearest_xy"]
                unique = np.array(
                    [
                        indexed[case, seed, x, y, "nearest_xy", depth]["nearest_count"] == 1
                        for x, y in sorted(queries)
                    ]
                )
                yield dict(
                    case=case,
                    seed=seed,
                    sweeps=depth,
                    zero_boundary=rows[0]["zero_boundary"],
                    queries=len(queries),
                    **{k: mean(v) for k, v in scores.items()},
                    requested_minus_xy=diff.mean(),
                    unique_queries=int(unique.sum()),
                    unique_requested_minus_xy=diff[unique].mean() if unique.any() else None,
                    wins=int((diff > 0).sum()),
                    ties=int((diff == 0).sum()),
                    losses=int((diff < 0).sum()),
                )


@styled
def plot(summary, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    cases = sorted({r["case"] for r in summary})
    fig, axes = plt.subplots(1, len(cases), squeeze=False, sharey=True, figsize=(7.2, 3.85))
    for ax, case in zip(axes[0], cases, strict=True):
        group = [r for r in summary if r["case"] == case]
        for idx, (key, label) in enumerate(METHODS.items()):
            rates = [mean(r[key] for r in group if r["sweeps"] == step) for step in SWEEPS]
            print(case, key, *[round(x, 4) for x in rates])
            ax.plot(
                range(len(SWEEPS)),
                rates,
                marker=("o", "s", "^", "D", "v")[idx],
                label=label,
                color=COLORS[idx],
                ls=("-", "--", "-.", ":", "--")[idx],
                lw=1.5 if idx == 0 else 1.2,
            )
        ax.set_title(
            {"basis-k4": "Basis K=4", "random-k4": "Random K=4", "fine-tuning": "Fine-tuning"}.get(
                case, case
            )
        )
        ax.set_xticks(range(len(SWEEPS)), SWEEPS)
        ax.set_ylim(-0.03, 1.04)
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_xlabel("Backup sweeps")
        ax.grid(axis="y", color="#dce2e7", lw=0.6)
    axes[0, 0].set_ylabel("Success on new destinations")
    n = summary[0]["queries"]
    title = f"Transfer to {n} untrained goals in the same Maze"
    if summary[0]["zero_boundary"]:
        title = f"{n} new goals   /   Missing scores set to zero before sweep one"
    fig.suptitle(title, fontsize=11, weight="bold")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.015),
    )
    fig.tight_layout(rect=(0, 0.21, 1, 0.99))
    fig.text(
        0.5,
        0.16,
        "The archive is identical within each checkpoint. Sweep intervals use categorical spacing.",
        fontsize=7.5,
        ha="center",
    )
    save_figure(fig, path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path, help="Trusted local data only. Loads pickled replay.")
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--zero-boundary", action="store_true")
    group.add_argument("--loops-only", action="store_true")
    parser.add_argument("--cases", nargs="+", default=["basis-k4", "random-k4", "fine-tuning"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.loops_only:
        rows = list(audit(args.audit, args.cases, loops_only=True))
        summary = list(aggregate_loops(rows))
        write_rows(rows, args.out / "unseen-loops.csv")
        write_rows(summary, args.out / "unseen-loops-summary.csv")
        plot_loops(summary, args.out / "unseen-loops")
        return
    if args.zero_boundary:
        args.out = args.out / "zero-boundary"
    rows = list(audit(args.audit, args.cases, zero_boundary=args.zero_boundary))
    summary = list(aggregate(rows))
    write_rows(rows, args.out / "unseen-goals.csv")
    write_rows(summary, args.out / "paired.csv")
    plot(summary, args.out / "unseen-goals")


if __name__ == "__main__":
    main()
