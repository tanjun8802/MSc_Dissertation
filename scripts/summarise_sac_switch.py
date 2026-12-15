"""Validate paired SAC interventions and export switch-level outcomes."""

import argparse
import csv
import json
import re
from pathlib import Path
from statistics import mean

import numpy as np

from tbtrl.experiments.figure_style import COLORS, save_figure, styled
from tbtrl.experiments.sac_switch import ARMS, PILOT_ARMS
from tbtrl.training.actor import ActorLRRamp

LABELS = dict(
    baseline="Original",
    critic="More critic replay",
    actor="Slower actor",
    both="Both",
    ramp="Ramped actor",
)


def study_identity(data):
    """Compare every switch to one runtime and one source experiment."""
    runtime = data.get("runtime")
    if "launcher_sha256" not in data and "manifest_sha256" not in data:
        return ("legacy", runtime, None, None)
    hashes = (
        data.get("launcher_sha256"),
        data.get("manifest_sha256"),
        data.get("input_sha256"),
        runtime.get("source_sha256") if isinstance(runtime, dict) else None,
    )
    if not isinstance(data.get("settings"), dict) or any(
        not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value) for value in hashes
    ):
        raise ValueError("Incomplete SAC switch provenance.")
    # The input digest varies by seed and switch. matched_inputs checks it within each pair.
    return ("stamped", runtime, data["launcher_sha256"], data["manifest_sha256"])


def matched_inputs(data):
    """Remove only the planned differences. Legacy pilot files lack source hashes."""
    arm = data["arm"]
    settings = data.get("settings", {}).copy()
    expected = dict(lr_actor=5e-4, replay_loss_coef=0.05, actor_lr_ramp=None) | ARMS[arm]
    for name, value in expected.items():
        if name != "actor_lr_ramp" and data[name] != value:
            raise ValueError(f"Wrong {name} for {arm}")
        if "settings" in data and settings.pop(name, None) != value:
            raise ValueError(f"Wrong {name} for {arm}")
    grid = [(p["step"], p["updates"]) for p in data["probes"]]
    expected_tasks = list(range(data["task_id"] + 1))
    if any([r["task_id"] for r in p["evaluation"]] != expected_tasks for p in data["probes"]):
        raise ValueError("Wrong sampled task prefix.")
    warmup = data["steps"] - data["updates"] + 1
    if (
        grid[:3] != [(0, 0), (warmup - 1, 0), (warmup, 1)]
        or grid[-1] != (data["steps"], data["updates"])
        or data["probes"][0]["evaluation"] != data["probes"][1]["evaluation"]
        or grid != sorted(set(grid))
        or any(u != max(0, s - warmup + 1) for s, u in grid)
    ):
        raise ValueError("Invalid update grid")
    if "settings" in data:
        if (
            settings["warmup_steps"] != warmup
            or settings["total_steps"] != data["steps"]
            or settings.get("initial_alpha", data["initial_alpha"]) != data["initial_alpha"]
            or (
                "transfer_probe_steps" in settings
                and settings["transfer_probe_steps"] != [s for s, _ in grid]
            )
            or not data["input_sha256"]
            or not data["runtime"]["source_sha256"]
        ):
            raise ValueError("Invalid paired inputs")
    if arm == "ramp":
        ramp = ActorLRRamp.from_dict(expected["actor_lr_ramp"])
        if any(
            p.get("actor_lr") != ramp.rate(data["lr_actor"], p["updates"])
            for p in data["probes"]
            if p["updates"]
        ):
            raise ValueError("Observed actor rates disagree with the ramp")
    return (
        settings,
        grid,
        data.get("runtime"),
        data.get("input_sha256"),
        data["initial_alpha"],
        data["probes"][0],
    )


def endpoint_centres(data):
    centres = data.get("centres")
    if not centres:
        raise ValueError("No centre data. Training needs --all-centres for this output.")
    for i, (start, end) in enumerate(zip(centres["before"], centres["after"], strict=True)):
        if start["starts"] != end["starts"] or len(set(map(tuple, end["starts"]))) != len(
            end["starts"]
        ):
            raise ValueError("Unmatched centre starts")
        for row in (start, end):
            if (
                row["task_id"] != i
                or len(row["success_by_start"]) != len(row["starts"])
                or row["success_rate"] != mean(row["success_by_start"])
            ):
                raise ValueError("Centre outcomes disagree with recorded success")
    return [
        dict(step=0, updates=0, evaluation=centres["before"]),
        dict(
            step=data["steps"],
            updates=data["updates"],
            evaluation=centres["after"],
            actor_lr=data["probes"][-1].get("actor_lr", data["lr_actor"]),
        ),
    ]


def paired_rows(directory, seeds, tasks, arms, updates, *, all_centres=False):
    if any(not seq or len(set(seq)) != len(seq) for seq in (seeds, tasks, arms)):
        raise ValueError("Supply unique seeds, tasks and arms")
    if updates < 1 or min(tasks) < 1:
        raise ValueError("Supply positive updates and non-initial task indices.")
    rows = []
    study = None
    for seed in seeds:
        for task in tasks:
            start = None
            matched = None
            slow_prefix = None
            for arm in arms:
                path = directory / f"seed_{seed}/task_{task}/{arm}-{updates}.json"
                data = json.loads(path.read_text())
                if (seed, task, arm, updates) != tuple(
                    data[k] for k in ("seed", "task_id", "arm", "updates")
                ):
                    raise ValueError(f"Incorrect provenance in {path}")
                identity = study_identity(data)
                if study is None:
                    study = identity
                elif identity[0] != study[0]:
                    raise ValueError("Cannot mix legacy and stamped SAC switch results.")
                elif identity != study:
                    raise ValueError(f"Different runtime, launcher or source manifest in {path}")
                probes = data["probes"]
                controls = matched_inputs(data)
                if matched is None:
                    matched = controls
                if matched != controls:
                    raise ValueError(f"Unmatched settings, checkpoint or probe grid in {path}")
                if arm in ("actor", "ramp"):
                    # Both use exactly 1e-4 during the hold. Require identical
                    # sampled evaluation, temperature and gradient diagnostics.
                    hold = ARMS["ramp"]["actor_lr_ramp"]["hold_updates"]
                    prefix = [
                        {k: v for k, v in p.items() if k != "actor_lr"}
                        for p in probes
                        if p["updates"] <= hold
                    ]
                    if slow_prefix is not None and prefix != slow_prefix:
                        raise ValueError(
                            f"Different early outcomes at the same actor rate in {path}"
                        )
                    slow_prefix = prefix
                if all_centres:
                    probes = endpoint_centres(data)
                if start is None:
                    start = probes[0]
                if (
                    probes[0] != start
                    or start["step"] != 0
                    or probes[-1]["updates"] != updates
                    or probes[-1]["step"] != data["steps"]
                ):
                    raise ValueError(f"Unmatched start or budget in {path}")
                for probe in probes:
                    values = probe["evaluation"]
                    if [x["task_id"] for x in values] != list(range(task + 1)):
                        raise ValueError(f"Wrong task prefix in {path}")
                    rates = [x["success_rate"] for x in values]
                    if not all(0 <= x <= 1 for x in rates):
                        raise ValueError(f"Invalid success rate in {path}")
                    rows.append(
                        dict(
                            seed=seed,
                            task_id=task,
                            arm=arm,
                            protocol="centres" if all_centres else "sampled",
                            provenance=identity[0],
                            episodes=len(values[-1]["starts"])
                            if all_centres
                            else data.get("settings", {}).get("eval_episodes"),
                            step=probe["step"],
                            updates=probe["updates"],
                            previous=rates[-2],
                            old_mean=mean(rates[:-1]),
                            incoming=rates[-1],
                            incoming_return=values[-1]["mean_return"],
                            actor_lr=probe.get("actor_lr", data["lr_actor"])
                            if probe["updates"]
                            else None,
                            replay_coef=data["replay_loss_coef"],
                        )
                    )
    return rows


@styled
def plot(rows, arms, updates, destination):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    end = [r for r in rows if r["updates"] == updates]
    pairs = list(dict.fromkeys((r["seed"], r["task_id"]) for r in end))
    labels = [f"{s} / {t}→{t + 1}" for s, t in pairs]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, max(3.4, 1.8 + 0.27 * len(pairs))), sharey=True)
    for ax, metric, title in zip(
        axes, ("previous", "incoming"), ("Previous goal", "Incoming goal")
    ):
        for index, arm in enumerate(arms):
            values = [r[metric] for r in end if r["arm"] == arm]
            y = np.arange(len(values)) + (index - (len(arms) - 1) / 2) * 0.17
            ax.scatter(
                values,
                y,
                marker=("o", "s", "^", "D", "v")[index],
                color=COLORS[index],
                label=LABELS[arm],
                s=20,
                zorder=3,
            )
        ax.set_title(title)
        ax.set_xlim(-0.06, 1.06)
        ax.set_xticks(np.arange(5) / 4)
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_yticks(np.arange(len(labels)), labels)
        ax.grid(axis="x", color="#d9e0e6", linewidth=0.65)
        if end[0]["protocol"] == "centres":
            ax.set_xlabel("Success from non-goal cell centres")
        else:
            n = end[0]["episodes"]
            ax.set_xlabel(
                f"Success over {n} sampled episodes" if n else "Success over sampled episodes"
            )
    axes[0].invert_yaxis()
    axes[0].set_ylabel("Seed / task switch")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=len(arms),
        bbox_to_anchor=(0.5, 0.02),
    )
    fig.suptitle(f"Continuous Maze after {updates:,} updates", fontweight="semibold", fontsize=11)
    fig.tight_layout(rect=(0, 0.10, 1, 0.97))
    save_figure(fig, destination)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--out", type=Path, help="Fresh directory for a separate summary.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43])
    parser.add_argument("--tasks", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--arms", nargs="+", choices=list(LABELS), default=PILOT_ARMS)
    parser.add_argument("--all-centres", action="store_true")
    parser.add_argument("--updates", type=int, default=101)
    args = parser.parse_args()
    rows = paired_rows(
        args.directory,
        args.seeds,
        args.tasks,
        args.arms,
        args.updates,
        all_centres=args.all_centres,
    )
    for arm in args.arms:
        end = [r for r in rows if r["arm"] == arm and r["updates"] == args.updates]
        print(
            arm,
            {
                k: round(mean(r[k] for r in end), 5)
                for k in ("previous", "old_mean", "incoming", "incoming_return")
            },
        )
    suffix = "-centres" if args.all_centres else ""
    output = (args.out or args.directory) / f"switches-{args.updates}{suffix}"
    if any(output.with_suffix(ext).exists() for ext in (".csv", ".png", ".svg", ".pdf")):
        print(f"Preserving existing files at {output}. Use --out to export a fresh summary.")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".csv").open("x", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot(rows, args.arms, args.updates, output)


if __name__ == "__main__":
    main()
