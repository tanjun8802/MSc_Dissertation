"""Reconstruct old routes and replay exposure using saved Maze critics only."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from tbtrl.environments.registry import make_environment
from tbtrl.experiments.dqn_gap_study import audit_action_margins
from tbtrl.experiments.figure_style import save_figure, styled
from tbtrl.experiments.phi_probe import maze_reference


def successful_starts(reference, actions):
    """Evaluate the deterministic policy from every non-goal cell in parallel."""
    goal = reference["goal_index"]
    successor = reference["successors"][np.arange(len(actions)), actions].copy()
    successor[goal] = goal
    positions = np.delete(np.arange(len(actions)), goal)
    for _ in range(reference["horizon"]):
        updated = successor[positions]
        if np.array_equal(updated, positions):
            break
        positions = updated
    return positions == goal


def restore_one(reference, original, final):
    """Best single switch back to the acquisition policy, for diagnosis only."""
    goal = reference["goal_index"]
    active = np.delete(np.arange(len(reference["states"])), goal)
    for row in (original, final):
        if not np.array_equal(reference["states"][active], row["states"]):
            raise ValueError("State order mismatch")
    actions = np.zeros(len(active) + 1, dtype=int)
    actions[active] = np.argmax(final["q_values"], axis=1)
    acquired = np.argmax(original["q_values"], axis=1)
    before = successful_starts(reference, actions)
    lost = np.flatnonzero(np.asarray(original["correct"]) & ~np.asarray(final["correct"]))
    best_gain, best_at, rescued, harmed = 0, None, 0, 0
    for i in lost:
        patched = actions.copy()
        patched[active[i]] = acquired[i]
        after = successful_starts(reference, patched)
        gain = int(after.sum() - before.sum())
        if gain > best_gain:
            best_gain, best_at = gain, original["states"][i]
            rescued = int((after & ~before).sum())
            harmed = int((before & ~after).sum())
    if not np.isclose(before.mean(), final["route_success"]):
        raise ValueError("Replay disagrees with audited routes")
    return dict(
        start_count=len(before),
        successes=int(before.sum()),
        lost=len(lost),
        best_net_gain=best_gain,
        switch_cell=best_at,
        rescued=rescued,
        harmed=harmed,
    )


def analyse(source, case, directory):
    config = json.loads((source / "manifest.json").read_text())["config"]
    records = json.loads((source / "summary.json").read_text())
    count = len(config["goals"])
    result = []
    for seed in config["seeds"]:
        rows = sorted(
            (r for r in records if r["seed"] == seed and r["mode"] == "sequential"),
            key=lambda r: r["task_id"],
        )
        if [r["task_id"] for r in rows] != list(range(count)):
            raise ValueError(f"Incomplete {case} seed {seed}")
        folder = directory / case / f"seed_{seed}"
        final = json.loads((folder / f"task_{count - 1}.json").read_text())
        for i, detail in enumerate(final["goals"][:-1]):
            initial = json.loads((folder / f"task_{i}.json").read_text())["goals"][i]
            env = make_environment(
                config["environment"], detail["goal"], **config["environment_options"]
            )
            try:
                reference = maze_reference(env, config["training"]["gamma"])
            finally:
                env.close()
            switches = restore_one(reference, initial, detail)
            diagnostics = rows[-1]["replay_diagnostics"]
            exposures = sum(i in d["selected_tasks"] for d in diagnostics)
            result.append(
                dict(
                    case=case,
                    seed=seed,
                    goal_id=i,
                    goal=detail["goal"],
                    initial_success=initial["route_success"],
                    final_success=detail["route_success"],
                    refreshes=len(diagnostics),
                    selected=exposures,
                    **switches,
                )
            )
    return result


@styled
def plot_largest_repair(table, cases, directory, destination):
    """Visualise the most affected goal, explicitly selected after evaluation."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch, Rectangle

    row = max(table, key=lambda r: r["best_net_gain"])
    if not row["best_net_gain"]:
        return
    case, seed, i = row["case"], row["seed"], row["goal_id"]
    cfg = json.loads((cases[case] / "manifest.json").read_text())["config"]
    folder = directory / case / f"seed_{seed}"
    initial = json.loads((folder / f"task_{i}.json").read_text())["goals"][i]
    last = len(cfg["goals"]) - 1
    final = json.loads((folder / f"task_{last}.json").read_text())["goals"][i]
    env = make_environment(cfg["environment"], row["goal"], **cfg["environment_options"])
    try:
        reference = maze_reference(env, cfg["training"]["gamma"])
        shape = env.unwrapped.maze.shape
    finally:
        env.close()
    states = reference["states"].astype(int)
    goal = reference["goal_index"]
    active = np.delete(np.arange(len(states)), goal)
    pivot = final["states"].index(row["switch_cell"])
    actions = np.zeros(len(states), dtype=int)
    actions[active] = np.argmax(final["q_values"], axis=1)
    patched = actions.copy()
    patched[active[pivot]] = np.argmax(initial["q_values"][pivot])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 4.15))
    palette = ["#23344c", "#f2d1ba", "#94d9cf"]
    totals = []
    for ax, policy, label in zip(axes, (actions, patched), ("Final policy", "One action restored")):
        success = successful_starts(reference, policy)
        totals.append(int(success.sum()))
        grid = np.zeros(shape, dtype=int)
        grid[tuple(states[active].T[::-1])] = 1 + success.astype(int)
        grid[tuple(states[goal, ::-1])] = 2
        ax.imshow(grid, cmap=ListedColormap(palette), vmin=0, vmax=2, origin="lower")
        for idx in active:
            x, y = states[idx]
            dx, dy = states[reference["successors"][idx, policy[idx]]] - states[idx]
            if dx or dy:
                ax.arrow(
                    x - 0.25 * dx,
                    y - 0.25 * dy,
                    0.5 * dx,
                    0.5 * dy,
                    width=0.035,
                    head_width=0.22,
                    head_length=0.18,
                    length_includes_head=True,
                    color="#152940",
                )
            else:
                ax.plot(x, y, "x", color="#152940")
        x, y = states[active[pivot]]
        ax.add_patch(
            Rectangle((x - 0.46, y - 0.46), 0.92, 0.92, fill=False, lw=2, edgecolor="#b21a5b")
        )
        ax.text(*states[goal], "G", weight="bold", ha="center", va="center", color="#152940")
        ax.set_title(f"{label}   ·   {totals[-1]}/{len(active)} starts succeed")
        ax.set_xticks([])
        ax.set_yticks([])
    if totals != [row["successes"], row["successes"] + row["best_net_gain"]]:
        raise ValueError("Displayed policies disagree with the audit")
    fig.subplots_adjust(left=0.02, right=0.98, wspace=0.06, top=0.84, bottom=0.16)
    fig.suptitle(
        f"Largest post hoc repair   /   {case}   /   seed {seed}   /   goal {i + 1}",
        fontsize=11,
        weight="bold",
        y=0.97,
    )
    fig.legend(
        handles=[
            Patch(color=c, label=s)
            for c, s in [
                (palette[2], "Reaches goal"),
                (palette[1], "Fails"),
                (palette[0], "Wall"),
                ("#b21a5b", "Changed cell"),
            ]
        ],
        ncol=4,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.062),
    )
    fig.text(
        0.5,
        0.022,
        "Arrows show greedy moves. × marks a blocked move. The highlighted cell was chosen using the maze solution.",
        ha="center",
        fontsize=7.5,
    )
    save_figure(fig, destination)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("runs/maze-dqn-fixed-budget-recovery-v1/full/acquisition"),
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--cases", nargs="+", default=["basis-k4", "random-k4", "fine-tuning"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    cases = {case: args.source / case for case in args.cases}
    directory = args.out / "audit"
    audit_action_margins(cases, directory)
    table = []
    for case, path in cases.items():
        table.extend(analyse(path, case, directory))
    with (args.out / "route-repairs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    if args.plot:
        plot_largest_repair(table, cases, directory, args.out / "route-repair")
    for name in cases:
        for seed in sorted({r["seed"] for r in table if r["case"] == name}):
            group = [r for r in table if r["case"] == name and r["seed"] == seed]
            starts = sum(r["start_count"] for r in group)
            print(
                name,
                seed,
                "all starts",
                sum(r["successes"] for r in group) / starts,
                "one-switch gain",
                sum(r["best_net_gain"] for r in group) / starts,
                "min/max refreshes",
                min(r["selected"] for r in group),
                max(r["selected"] for r in group),
            )


if __name__ == "__main__":
    main()
