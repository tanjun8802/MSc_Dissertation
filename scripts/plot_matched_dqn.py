"""Render one audited comparison per seed without pooling partial experiments."""

import csv
from pathlib import Path

from verify_matched_dqn import SELECTORS, check, read, verify_seed

from tbtrl.experiments.figure_style import COLORS, DEFAULT_STYLE, save_figure, styled


def completed_selectors(root, seed, selectors=SELECTORS):
    """Don't consume an incremental audit until the last task has been written."""
    ready = []
    for name in selectors:
        run = root / f"seed_{seed}" / f"{name}_sigreg-on_gap-off"
        audit = run / "audit/summary.json"
        if audit.exists():
            n = len(read(run / "acquisition/manifest.json")["config"]["goals"])
            if len(read(audit)) >= n * (n + 1) // 2:
                ready.append(name)
    return ready


def write_rows(rows, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


@styled
def plot_comparison(results, stages, destination, *, style=DEFAULT_STYLE):
    """Use the same selector encoding for each seed, including interim plots."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import EngFormatter, PercentFormatter

    seed = results[0]["seed"]
    n = results[0]["completed"]
    shared = results[0]["matched_checkpoints"]
    colors = [COLORS[SELECTORS.index(r["selector"])] for r in results]
    names = [r["selector"].title() for r in results]
    fig = plt.figure(figsize=(style.width, 4.8), layout="constrained")
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.4), hspace=0.14)
    cost, success, timeline = [fig.add_subplot(p) for p in (grid[0, 0], grid[0, 1], grid[1, :])]
    positions = list(range(len(names)))
    for ax in (cost, success, timeline):
        ax.grid(axis="y" if ax is timeline else "x", color="#dce2e7", linewidth=0.6)
    for ax in (cost, success):
        ax.set_yticks(positions, names)
        ax.invert_yaxis()
    cost.set_title("Interactions to threshold  ↓")
    values = [r["capped_steps_mean"] for r in results]
    cost.barh(positions, values, height=0.55, color=colors)
    cost.set_xlim(0, 1.42 * max(values))
    cost.xaxis.set_major_formatter(EngFormatter(sep=""))
    success.set_title("Final success on old goals  ↑")
    success.set_xlim(-0.02, 1.24)
    success.set_xticks([0, 0.25, 0.50, 0.75, 1])
    success.xaxis.set_major_formatter(PercentFormatter(1, 0))
    success.barh(positions, [r["old_routes_final"] for r in results], height=0.55, color=colors)
    for i, (r, color) in enumerate(zip(results, colors, strict=True)):
        steps = r["capped_steps_mean"]
        rate = r["old_routes_final"]
        cost.text(steps + 0.025 * max(values), i, f"{steps:,.0f}", va="center", fontsize=8)
        success.text(rate + 0.025, i, f"{rate:.1%}", va="center", fontsize=8)
        subset = [s for s in stages if s["selector"] == r["selector"]]
        check([s["task_id"] for s in subset] == list(range(1, n)), "Missing switch")
        timeline.plot(
            range(2, n + 1),
            [s["old_routes"] for s in subset],
            marker=("o", "s", "^", "D")[SELECTORS.index(r["selector"])],
            color=color,
            label=names[i],
            lw=1.3,
        )
    timeline.set_title("Success across all earlier goals after each task")
    timeline.set_xlim(1.7, n + 0.3)
    timeline.set_xticks(range(2, n + 1))
    timeline.set_ylim(-0.035, 1.065)
    timeline.set_yticks([0, 0.25, 0.5, 0.75, 1])
    timeline.yaxis.set_major_formatter(PercentFormatter(1, 0))
    timeline.axvspan(1.7, min(n + 0.3, shared + 0.5), color="#eef1f4", zorder=-2)
    timeline.set_xlabel("Completed tasks")
    timeline.legend(loc="upper center", bbox_to_anchor=(0.5, -0.30), ncol=len(names))
    fig.suptitle(
        f"Discrete Maze    /    Replay selection    /    Seed {seed}", weight="bold", fontsize=11
    )
    fig.supxlabel(
        f"Mean interactions over tasks 2–{n}. Misses count at the budget. Shading marks identical checkpoints.",
        fontsize=7.5,
        color="#465364",
    )
    try:
        return save_figure(fig, destination, style=style)
    finally:
        plt.close(fig)


def export_seed(root, seed, selectors, destination, *, style=DEFAULT_STYLE, allow_bulk=False):
    """Write only after all requested methods pass the paired-run checks."""
    stages = []
    rows = verify_seed(root, seed, selectors, stages=stages, allow_bulk=allow_bulk)
    path = Path(destination) / f"seed_{seed}"
    write_rows(rows, path / "endpoints.csv")
    write_rows(stages, path / "switches.csv")
    paths = plot_comparison(rows, stages, path / "replay", style=style)
    return rows, paths
