"""Saved-only figures for the margin audit and the SIGReg x action-gap study."""

import csv
import json
from pathlib import Path

import numpy as np

from .dqn_followup_plots import followup_table
from .dqn_gap_study import GAP_CASES
from .figure_style import COLORS, DEFAULT_STYLE, finish, panel_grid, save_figure, styled


def export_rows(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(set().union(*(r.keys() for r in rows)))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def audit_tables(directory):
    """Aggregate within seed; exclude incomplete sequences from endpoint comparisons.

    Margin bins are within-seed/case quartiles, so score scale differences cannot
    masquerade as robustness. Tied quantiles can leave empty bins; keep them absent.
    """
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    groups = {}
    for job in manifest["jobs"]:
        groups.setdefault((job["case"], job["seed"]), []).append(job)
    trajectories, bins, endpoints = [], [], []
    for (case, seed), jobs in groups.items():
        snapshots = []
        for job in sorted(jobs, key=lambda j: j["task_id"]):
            path = directory / case / f"seed_{seed}" / f"task_{job['task_id']}.json"
            if path.exists():
                snapshots.append(json.loads(path.read_text()))
        complete = len(snapshots) == len(jobs)
        for snapshot in snapshots:
            task = snapshot["job"]["task_id"]
            old = [g for g in snapshot["goals"] if g["goal_id"] < task]
            denominator = sum(g["initial_correct_count"] for g in old)
            acquired_margins = [
                m
                for g in snapshot["goals"]
                if g["goal_id"] == task
                for m, correct in zip(g["good_margin"], g["correct"])
                if correct and m is not None
            ]
            wrong_leads = [
                -m
                for g in old
                for m, correct in zip(g["good_margin"], g["correct"])
                if not correct and m is not None
            ]
            trajectories.append(
                dict(
                    case=case,
                    seed=seed,
                    after_task=task + 1,
                    complete=complete,
                    initially_correct_states=denominator,
                    acquisition_correct_count=len(acquired_margins),
                    acquisition_margin_median=float(np.median(acquired_margins))
                    if acquired_margins
                    else None,
                    incorrect_old_count=len(wrong_leads),
                    incorrect_lead_median=float(np.median(wrong_leads)) if wrong_leads else None,
                    lost_fraction=sum(g["lost_initial_count"] for g in old) / denominator
                    if denominator
                    else None,
                    route_success=float(np.mean([g["route_success"] for g in old]))
                    if old
                    else None,
                    **snapshot["health"],
                )
            )
        if not complete:
            print(f"Incomplete audit: {case}, seed {seed}; omitted from endpoint comparisons.")
            continue
        endpoints.append(trajectories[-1])
        final = snapshots[-1]
        cohort = [
            (margin, not correct)
            for goal in final["goals"]
            if goal["goal_id"] < final["job"]["task_id"]
            for margin, initially_correct, correct in zip(
                goal["initial_margin"], goal["initial_correct"], goal["correct"]
            )
            if initially_correct and margin is not None
        ]
        if not cohort:
            continue
        margins, lost = np.asarray(cohort).T
        boundaries = np.quantile(margins, [0.25, 0.5, 0.75])
        assignments = np.searchsorted(boundaries, margins, side="right")
        for quartile in range(4):
            keep = assignments == quartile
            if keep.any():
                bins.append(
                    dict(
                        case=case,
                        seed=seed,
                        quartile=quartile + 1,
                        states=int(keep.sum()),
                        lost_fraction=float(lost[keep].mean()),
                        margin_min=float(margins[keep].min()),
                        margin_max=float(margins[keep].max()),
                    )
                )
    return trajectories, bins, endpoints


def _curve(ax, rows, x, y, label, color, scale=1):
    points = {}
    for row in rows:
        if row.get(y) is not None:
            points.setdefault(row[x], []).append(row[y] * scale)
    if not points:
        return
    xs = sorted(points)
    ax.errorbar(
        xs,
        [np.mean(points[k]) for k in xs],
        yerr=[np.std(points[k], ddof=1) if len(points[k]) > 1 else 0 for k in xs],
        marker="o",
        capsize=3,
        label=label,
        color=color,
    )


@styled
def plot_margin_audit(directory, destination, *, style=DEFAULT_STYLE):
    trajectories, bins, endpoints = audit_tables(directory)
    destination = Path(destination)
    for name, rows in (
        ("trajectories", trajectories),
        ("margin-quartiles", bins),
        ("endpoints", endpoints),
    ):
        export_rows(rows, destination / f"{name}.csv")
    fig, axes = panel_grid(6, style=style, panel_height=3.4)
    panels = (
        (
            bins,
            "quartile",
            "lost_fraction",
            "Do smaller initial margins predict loss?",
            "Initial margin quartile (1 = smallest)",
            "Initially correct choices lost (%)",
            100,
        ),
        (
            trajectories,
            "after_task",
            "route_success",
            "Old-task routes from every free cell",
            "Tasks learned",
            "Successful routes (%)",
            100,
        ),
        (
            trajectories,
            "after_task",
            "phi_effective_rank",
            "How many feature directions are used?",
            "Tasks learned",
            "Effective covariance rank",
            1,
        ),
        (
            trajectories,
            "after_task",
            "phi_covariance_trace",
            "Total feature variation",
            "Tasks learned",
            "Covariance trace",
            1,
        ),
        (
            trajectories,
            "after_task",
            "acquisition_margin_median",
            "Correct-action margins at acquisition",
            "Tasks learned",
            "Median score margin",
            1,
        ),
        (
            trajectories,
            "after_task",
            "incorrect_lead_median",
            "Are wrong old-task choices confident?",
            "Tasks learned",
            "Median inferior-action lead",
            1,
        ),
    )
    cases = list(dict.fromkeys(row["case"] for row in trajectories))
    for ax, (rows, x, y, title, xlabel, ylabel, scale) in zip(axes, panels):
        for case, color in zip(cases, COLORS):
            _curve(
                ax,
                [r for r in rows if r["case"] == case and r.get("complete", True)],
                x,
                y,
                case,
                color,
                scale,
            )
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        from matplotlib.ticker import MaxNLocator

        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        if scale == 100:
            ax.set_ylim(-3, 103)
        ax.grid(alpha=0.18)
    # Keep the legend inside a panel, separate from the explanatory figure footer.
    axes[2].legend(loc="best", fontsize=style.font_size - 2)
    finish(
        fig,
        title="Saved critics · action robustness and representation health",
        note="Complete sequences only. Error bars: seed SD; states are not independent seeds. "
        "Quartiles pool initially correct old-task states within each seed. Association does not establish causation.",
    )
    save_figure(fig, destination / "margin-audit", style=style)
    return fig


def factorial_contrasts(table):
    """Paired contrasts; interaction is (D-B)-(C-A) in GAP_CASES order."""
    rows = []
    for seed in sorted({r["seed"] for r in table}):
        cases = {r["case"]: r for r in table if r["seed"] == seed and r["complete"]}
        if not set(GAP_CASES).issubset(cases):
            continue
        for metric in ("threshold_cost", "old_success", "lost_fraction", "hours"):
            values = [cases[name].get(metric) for name in GAP_CASES]
            if any(v is None for v in values):
                continue
            a, b, c, d = values
            rows.append(
                dict(
                    seed=seed,
                    metric=metric,
                    sigreg_off_effect_gap_off=b - a,
                    gap_effect_sigreg_on=c - a,
                    gap_effect_sigreg_off=d - b,
                    interaction=d - b - c + a,
                )
            )
    return rows


@styled
def plot_gap_factorial(paths, audit_directory, destination, *, style=DEFAULT_STYLE):
    destination = Path(destination)
    available = {
        name: path
        for name, path in paths.items()
        if (Path(path) / "summary.json").exists() and (Path(path) / "manifest.json").exists()
    }
    missing = set(paths) - set(available)
    if missing:
        print("Missing factorial results (not plotted):", ", ".join(sorted(missing)))
    table = followup_table(available)
    endpoints = (
        audit_tables(audit_directory)[2]
        if (Path(audit_directory) / "manifest.json").exists()
        else []
    )
    lookup = {(r["case"], r["seed"]): r for r in endpoints}
    for row in table:
        row["lost_fraction"] = lookup.get((row["case"], row["seed"]), {}).get("lost_fraction")
    export_rows(table, destination / "outcomes.csv")
    export_rows(factorial_contrasts(table), destination / "paired-contrasts.csv")
    fig, axes = panel_grid(4, style=style, panel_height=3.5)
    panels = (
        ("threshold_cost", "Acquisition cost", "Interactions (failure = full budget)", 1),
        ("old_success", "Final old-task retention", "Episode success (%)", 100),
        ("lost_fraction", "Previously correct choices lost", "Old-task state choices (%)", 100),
        ("hours", "Recorded training time", "Hours / seed", 1),
    )
    labels = ["SIG on\ngap off", "SIG off\ngap off", "SIG on\ngap on", "SIG off\ngap on"]
    for ax, (metric, title, ylabel, scale) in zip(axes, panels):
        for index, case in enumerate(GAP_CASES):
            values = [
                r[metric] * scale
                for r in table
                if r["case"] == case and r["complete"] and r.get(metric) is not None
            ]
            if values:
                ax.bar(
                    index,
                    np.mean(values),
                    color=COLORS[index],
                    alpha=0.8,
                    yerr=np.std(values, ddof=1) if len(values) > 1 else 0,
                    capsize=3,
                )
                ax.scatter(
                    index + np.linspace(-0.12, 0.12, len(values)),
                    values,
                    color="#222222",
                    s=16,
                    zorder=3,
                )
        ax.set(xticks=range(4), xticklabels=labels, title=title, ylabel=ylabel)
        if scale == 100:
            ax.set_ylim(0, 105)
        ax.grid(axis="y", alpha=0.18)
    finish(
        fig,
        title="Fixed-budget Maze DQN · SIGReg × action-gap intervention",
        note="Dots: individual seeds; bars: mean ± seed SD. Complete sequences only. "
        "Gap correction adds target-network work; equal replay samples do not imply equal compute.",
    )
    save_figure(fig, destination / "gap-factorial", style=style)
    return fig
