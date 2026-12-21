"""Seed-level comparisons and fixed-start retention from verified study reports."""

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter

from .figure_style import (
    COLORS,
    DEFAULT_STYLE,
    annotate_matrix,
    finish,
    save_figure,
    styled,
    subplots,
)


def _heading(report, title):
    layout = "FourRooms" if report["layout"] == "fourrooms" else "Maze"
    label = "SMOKE ONLY" if report["smoke"] else f"{len(report['plan']['seeds'])} seed(s)"
    reward = " · zero wall cost" if report["zero_wall"] else ""
    if report["plan"].get("historical_arms"):
        label += " · mixed protocols" if len(report["cohorts"]) > 1 else " · historical"
    return f"{layout} {report['algorithm'].upper()}{reward}   /   {title}   /   {label}"


def _name(report, arm):
    if arm in report["plan"].get("historical_arms", ()) and len(report["cohorts"]) > 1:
        return f"{arm} (historical)"
    return arm


@styled
def comparisons(report, *, style=DEFAULT_STYLE):
    arms = report["plan"]["arms"]
    rows = report["summary"]
    fig, axes = subplots(cols=3, style=style, height=max(2.9, 1.6 + 0.36 * len(arms)), sharey=True)
    for col, (key, label) in enumerate(
        [
            ("capped_steps", "Steps to criterion ↓"),
            ("hits", "Criterion reached ↑"),
            ("old_final", "Old goals at end ↑"),
        ]
    ):
        ax = axes[col]
        horizon = report["records"][0]["tasks"][0]["steps"]
        scale = horizon if col == 0 else 1
        ax.set_title(label, pad=10)
        ax.set_xlim(-0.05, 1.05)
        ax.set_ylim(len(arms) - 0.45, -0.55)
        ax.set_yticks(range(len(arms)), [_name(report, arm) for arm in arms])
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x", color="#dee5eb", linewidth=0.7)
        ax.axhspan(-0.5, 0.5, color="#e6f3f9", zorder=-1)
        ax.set_xticks([0, 0.5, 1])
        if col == 0:
            ax.set_xticklabels([f"{int(t * scale):,}" for t in (0, 0.5, 1)])
        else:
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        for i, arm in enumerate(arms):
            values = [
                r[key] / (r["post_first"] if key == "hits" else scale)
                for r in rows
                if r["arm"] == arm and r[key] is not None
            ]
            if not values:
                ax.text(0.5, i, "n/a", ha="center", va="center", color="#65747f")
                continue
            hue = COLORS[0] if arm == "tbtrl" else "#455866"
            ax.plot([min(values), max(values)], [i, i], color=hue, lw=1.3)
            ax.scatter(
                values, [i] * len(values), s=16, facecolors="white", edgecolors=hue, zorder=3
            )
            ax.scatter(np.mean(values), i, s=28, marker="D", color=hue, zorder=4)
    finish(
        fig,
        title=_heading(report, "Acquisition and retention"),
        note="Diamonds show means and circles show seeds. Acquisition excludes goal 1. Misses cost the full budget. Old goals exclude the last goal.",
    )
    return fig


@styled
def curves(report, *, style=DEFAULT_STYLE):
    """Small multiples use one common time grid, with no interpolation of missed checks."""
    arms = report["plan"]["arms"]
    nrows = (len(arms) + 1) // 2
    fig, axes = subplots(
        rows=nrows,
        cols=2,
        height=1.1 + 1.72 * nrows,
        style=style,
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    sac = report["algorithm"] == "sac"
    for i, ax in enumerate(axes.flat):
        if i >= len(arms):
            ax.remove()
            continue
        arm = arms[i]
        series = []
        for entry in report["records"]:
            if entry["arm"] != arm:
                continue
            curves = np.asarray([t["curve"] for t in entry["tasks"][1:]])
            x = curves[0, :, 0]
            series.append(curves[:, :, 1].mean(0))
        color = COLORS[0] if arm == "tbtrl" else COLORS[2]
        ax.set_title(_name(report, arm), loc="left")
        ax.grid(color="#e5eaee", lw=0.6)
        ax.plot(x, np.array(series).T, color=color, alpha=0.27, lw=0.8)
        ax.plot(x, np.mean(series, 0), color=color, lw=1.7, marker="o", ms=2.6)
        ax.set_xlim(0, entry["tasks"][0]["steps"])
        if sac:
            ax.set_ylim(-0.05, 1.05)
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.ticklabel_format(axis="x", style="plain")
        ax.locator_params(axis="x", nbins=4)
        if i >= len(arms) - 2:
            ax.tick_params(labelbottom=True)
    fig.supylabel("Success probability" if sac else "Mean return", fontsize=style.font_size)
    finish(
        fig,
        title=_heading(report, "Learning after goal 1"),
        note="Environment steps on each new goal. Thin lines show seeds and bold lines show the mean of the within-seed averages.",
    )
    return fig


@styled
def retention(report, *, style=DEFAULT_STYLE):
    arms = ["tbtrl"] + [a for a in report["plan"]["arms"] if a not in ("scratch", "tbtrl")][:1]
    n = report["plan"]["tasks_per_stream"]
    # Stack larger panels to keep percentages legible in a single-column export.
    stacked = n > 6
    fig, axes = subplots(
        rows=len(arms) if stacked else 1,
        cols=1 if stacked else len(arms),
        style=style,
        height=(0.34 * n + 1.1) * len(arms) + 1 if stacked else 3.6,
        squeeze=False,
    )
    for arm, ax in zip(arms, axes.flat, strict=True):
        data = [r["tasks"] for r in report["records"] if r["arm"] == arm]
        matrix = np.full((n, n), np.nan)
        for i in range(n):
            matrix[i, : i + 1] = np.mean([t[i]["routes"] for t in data], axis=0)
        ax.imshow(matrix, vmin=0, vmax=1, cmap="Blues", interpolation="nearest", aspect="auto")
        annotate_matrix(ax, matrix, percent=True)
        ax.set_xticks(range(n), range(1, n + 1))
        ax.set_yticks(range(n), range(1, n + 1))
        ax.set_title(_name(report, arm), loc="left")
        ax.set_ylabel("After task")
        ax.set_xlabel("Goal tested")
        for i in range(n):
            ax.add_patch(
                plt.Rectangle((i - 0.48, i - 0.48), 0.96, 0.96, fill=False, ec=COLORS[1], lw=1)
            )
    finish(
        fig,
        title=_heading(report, "Fixed-start success"),
        note="Orange outlines mark acquisition. Read down each column to follow a learned goal. Blank cells belong to future tasks.",
    )
    return fig


@styled
def temperature(report, *, style=DEFAULT_STYLE):
    rows = report["temperature"]
    fig, axes = subplots(cols=2, height=3.5, style=style)
    for ax, key, title in zip(
        axes, ["mean_success", "centre_success"], ["Mean check success", "Final centre success"]
    ):
        a = np.array(
            [
                [
                    np.mean([r[key] for r in rows if r["condition"] == f"{network}-{temp}"])
                    for temp in ("reset", "carried")
                ]
                for network in ("fresh", "transferred")
            ]
        )
        ax.imshow(a, cmap="Blues", vmin=0, vmax=1)
        annotate_matrix(ax, a, percent=True)
        ax.set_title(title)
        ax.set_xticks([0, 1], ["Reset α", "Carried α"])
        ax.set_yticks([0, 1], ["Fresh", "Transferred"])
    finish(
        fig,
        title=_heading(report, "Goal 2 without replay"),
        note="Rows change the initial networks. Columns change only the starting entropy temperature within each row.",
    )
    return fig


def export_plots(report, directory, *, style=DEFAULT_STYLE):
    plots = [comparisons, curves, retention]
    if report["temperature"]:
        plots.append(temperature)
    paths = []
    for plot in plots:
        fig = plot(report, style=style)
        try:
            paths.extend(save_figure(fig, directory / plot.__name__, style=style))
        finally:
            plt.close(fig)
    return paths
