"""Saved-only plots for the offline phi probe, with seed-level aggregation."""

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

from .figure_style import DEFAULT_STYLE, finish, numeric_axis, save_figure, styled, subplots

METHODS = {
    "learned-frozen": ("Learned φ · fresh vector", "#0072B2", "-"),
    "random-frozen": ("Random φ · fresh vector", "#D55E00", "-"),
    "learned-joint": ("Learned φ · joint fit", "#009E73", "--"),
    "random-joint": ("Random φ · joint fit", "#CC79A7", "--"),
    "raw-linear": ("Raw inputs · linear fit", "#888888", ":"),
    "original": ("Original φ and ψ", "#222222", ":"),
}


def export_probe_table(output):
    """Read completed trials, including an interrupted study, without touching results."""
    output = Path(output)
    paths = sorted(output.glob("*/seed_*/after_*/goal_*.json"))
    rows = [row for path in paths for row in json.loads(path.read_text())["rows"]]
    if not rows:
        raise ValueError(f"No saved phi probes in {output}; run experiments first")
    destination = output / "figures"
    destination.mkdir(exist_ok=True)
    with (destination / "outcomes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted({k for r in rows for k in r}))
        writer.writeheader()
        writer.writerows(rows)
    expected = json.loads((output / "manifest.json").read_text())["jobs"]
    print(f"Saved probe trials: {len(paths)}/{len(expected)}. Curves use completed trials only.")
    return rows


def _seed_points(rows, metric):
    # Tasks share a trained model: average within each seed before showing SD.
    groups = defaultdict(list)
    for row in rows:
        groups[(row["train_states"], row["seed"])].append(row[metric])
    by_count = defaultdict(list)
    for (count, _), values in groups.items():
        by_count[count].append(np.mean(values))
    x = sorted(by_count)
    mean = np.array([np.mean(by_count[n]) for n in x])
    sd = np.array([np.std(by_count[n], ddof=1) if len(by_count[n]) > 1 else 0 for n in x])
    return x, mean, sd


@styled
def plot_phi_learning(rows, output, *, case, kind, style=DEFAULT_STYLE):
    chosen = [r for r in rows if r["case"] == case and r["kind"] == kind]
    if not chosen:
        raise ValueError(f"No {kind} probes for {case}")
    fig, axes = subplots(1, 3, style=style, height=4.5)
    metrics = [
        ("test_mse", "Held-out Q error ↓"),
        ("optimal_action_fraction", "Optimal action fraction ↑"),
        ("test_start_success", "Success from held-out starts ↑"),
    ]
    for ax, (metric, title) in zip(axes, metrics):
        for method, (label, color, line) in METHODS.items():
            data = [r for r in chosen if r["method"] == method]
            if not data:
                continue
            x, mean, sd = _seed_points(data, metric)
            ax.plot(x, mean, marker="o", color=color, linestyle=line, label=label)
            if metric != "test_mse":
                ax.fill_between(x, np.maximum(0, mean - sd), mean + sd, color=color, alpha=0.09)
        ax.set(title=title, xlabel="Training cells (4 labels/cell)")
        numeric_axis(ax, percent=metric != "test_mse")
        if metric == "test_mse":
            ax.set_yscale("log")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[1].legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.3), ncol=3)
    seeds = len({r["seed"] for r in chosen})
    finish(
        fig,
        title=f"{case} · {kind} representation probe",
        note=f"Offline oracle labels; not RL interaction efficiency. Mean over tasks within "
        f"each seed, then seed mean (n={seeds}); shaded seed SD on fractions. Validation labels are additional. "
        "Joint fits use gradient updates; frozen fits use ridge. Rollouts may traverse fitted cells.",
    )
    save_figure(fig, Path(output) / "figures" / f"{case}-{kind}", style=style)
    return fig


@styled
def plot_phi_decisions(trial_path, output, *, style=DEFAULT_STYLE):
    """Show actual oracle-relative decision errors, marking held-out test cells."""
    trial = json.loads(Path(trial_path).read_text())
    states = np.asarray(trial["states"], dtype=int)
    oracle = np.asarray(trial["q_star"])
    count = max(r["train_states"] for r in trial["rows"])
    methods = ("original", "learned-frozen", "random-frozen", "learned-joint")
    fig, axes = subplots(1, 4, style=style, height=3.5)
    regret_maps = []
    for method in methods:
        record = next(
            p for p in trial["predictions"] if p["method"] == method and p["train_states"] == count
        )
        action = np.asarray(record["q"]).argmax(axis=1)
        regret_maps.append(oracle.max(1) - oracle[np.arange(len(oracle)), action])
    vmax = max(1e-6, max(float(v.max()) for v in regret_maps))
    for ax, method, regret in zip(axes, methods, regret_maps):
        grid = np.full((states[:, 1].max() + 2, states[:, 0].max() + 2), np.nan)
        grid[states[:, 1], states[:, 0]] = regret
        image = ax.imshow(grid, origin="lower", cmap="magma_r", vmin=0, vmax=vmax)
        ax.set_facecolor("#dddddd")
        test = states[trial["splits"]["test"]]
        ax.scatter(
            test[:, 0],
            test[:, 1],
            marker="s",
            s=35,
            facecolors="none",
            edgecolors="#00A6A6",
            linewidths=0.7,
        )
        ax.scatter(*trial["goal"], marker="*", c="#009E73", s=70, edgecolor="white")
        ax.set(title=METHODS[method][0].replace(" · ", "\n"), xticks=[], yticks=[])
    fig.colorbar(image, ax=axes, fraction=0.025, label="Optimal Q − Q of chosen action")
    finish(
        fig,
        title=f"Decision detail · {trial['job']['case']} · goal {trial['job']['goal_id']}",
        note=f"{count} fitted cells. Cyan outlines: held-out test cells. Green star: goal. "
        "Dark cells lose more oracle value through the chosen action. "
        "All equally optimal actions count as correct.",
    )
    save_figure(fig, Path(output) / "figures" / "decision-detail", style=style)
    return fig
