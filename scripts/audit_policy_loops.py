"""Decompose paired Maze route retention and test one alternative action per episode.

The policy reads only the current scores and two recent observations. The simulator
uses true dynamics to score interventions after the action choice has been specified.
"""

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from audit_archive_recovery import final_cases
from audit_tbtrl_retention import successful_starts
from plot_matched_dqn import write_rows
from verify_matched_dqn import SELECTORS, check, read, verify_seed

from tbtrl.environments.registry import make_environment
from tbtrl.evaluation import evaluate_policy_metrics, make_policy
from tbtrl.experiments.figure_style import COLORS, save_figure, styled
from tbtrl.experiments.loop_policy import OneDeviationDQN, closest_alternative
from tbtrl.experiments.phi_probe import maze_reference


def histories(trajectories):
    """A partition of starts using every checkpoint from acquisition to the end."""
    hits = np.asarray(trajectories, dtype=bool)
    if hits.ndim != 2 or len(hits) < 2 or not hits.shape[1]:
        raise ValueError("Need a nonempty set of starts and at least two checkpoints")
    a, b = hits[0], hits[-1]
    always = hits.all(0)
    ever = hits.any(0)
    masks = dict(
        always=always,
        regained=a & b & ~always,
        late=~a & b,
        lost=a & ~b,
        transient=~a & ~b & ever,
        never=~ever,
    )
    if not np.all(np.sum(list(masks.values()), axis=0) == 1):
        raise ArithmeticError("Non-exhaustive route partition")
    return {k: int(v.sum()) for k, v in masks.items()}


def walk(start, successor, terminal, horizon):
    """Return the number of elapsed steps and any cycle in first-encounter order."""
    visited = {}
    state = start
    while state != terminal and len(visited) < horizon:
        if state in visited:
            return len(visited), list(visited)[visited[state] :]
        visited[state] = len(visited)
        state = int(successor[state])
    return len(visited), [] if state == terminal else None


def score_deviations(ref, values, assigned=frozenset(), pooled=frozenset()):
    """Exact success and expectations over uniform position/action alternatives.

    Include time spent closing the cycle, waiting for the chosen position, and
    taking the alternative action. Once spent, resume greedy even if it loops.
    """
    transitions = ref["successors"]
    goal = ref["goal_index"]
    horizon = ref["horizon"]
    if (
        values.shape != transitions.shape
        or values.ndim != 2
        or values.shape[1] < 2
        or not np.isfinite(values).all()
        or horizon < 1
    ):
        raise ValueError("Expected finite scores at each state and action and a positive horizon")
    greedy = values.argmax(1)
    successor = transitions[np.arange(len(values)), greedy]
    paths = [walk(i, successor, goal, horizon) for i in range(len(values))]
    distances = np.array([steps if cycle == [] else np.inf for steps, cycle in paths])
    answers = []
    for start, (steps, cycle) in enumerate(paths):
        if start == goal:
            continue
        n = len(cycle) if cycle else 0
        success = float(cycle == [])
        row = dict(
            start=start,
            greedy=success,
            timeout=int(cycle is None),
            loop=n,
            elapsed=steps,
            steps_greedy=steps if success else horizon,
            steps_min_gap=steps if success else horizon,
            intervened=0,
            assigned_cycle=int(bool(cycle) and all((i, greedy[i]) in assigned for i in cycle)),
            pooled_cycle=int(bool(cycle) and all((i, greedy[i]) in pooled for i in cycle)),
            uniform=success,
            runner_up=success,
            min_gap_uniform=success,
            min_gap=success,
            best_possible=success,
        )
        if n in (1, 2):
            pos, runners = closest_alternative(values[cycle])
            # An infeasible location has zero success. The policy cannot try a
            # different position just because the episode horizon is too short.
            remaining = horizon - steps - np.arange(n) - 1
            outcomes = distances[transitions[cycle]] <= remaining[:, None]
            outcomes[np.arange(n), greedy[cycle]] = False
            per_position = outcomes.sum(1) / (values.shape[1] - 1)
            runner_success = outcomes[np.arange(n), runners]
            if runner_success[pos]:
                after = transitions[cycle[pos], runners[pos]]
                row["steps_min_gap"] = steps + pos + 1 + int(distances[after])
            row.update(
                intervened=int(remaining[pos] >= 0),
                uniform=float(per_position.mean()),
                runner_up=float(runner_success.mean()),
                min_gap_uniform=float(per_position[pos]),
                min_gap=float(runner_success[pos]),
                best_possible=float(outcomes.any()),
            )
        answers.append(row)
    check(
        np.array_equal([r["greedy"] for r in answers], successful_starts(ref, greedy)),
        "Route trace disagrees with simultaneous greedy rollout",
    )
    return answers


def checked_actions(ref, detail):
    active = np.delete(np.arange(len(ref["states"])), ref["goal_index"])
    check(np.array_equal(ref["states"][active], detail["states"]), "State order changed")
    values = np.zeros(ref["successors"].shape)
    values[active] = detail["q_values"]
    actions = values.argmax(-1)
    optimal = np.array(detail["oracle_optimal_actions"], dtype=bool)
    correct = optimal[np.arange(len(active)), actions[active]]
    check(np.array_equal(correct, detail["correct"]), "Audit disagrees with argmax")
    hits = successful_starts(ref, actions)
    check(np.isclose(hits.mean(), detail["route_success"]), "Route audit mismatch")
    return values, correct, hits


def check_rollouts(env, network, goal, ref, records):
    """Check graph predictions against model calls and env.step, including timeouts."""
    starts = ref["states"][[r["start"] for r in records]]
    greedy = make_policy(SimpleNamespace(network=network), goal, "dqn")
    modified = OneDeviationDQN(network, goal)
    for key, policy, reset in (("greedy", greedy, None), ("min_gap", modified, modified.reset)):
        result = evaluate_policy_metrics(
            env, policy, start_positions=starts, episodes=len(starts), on_episode_start=reset
        )
        check(
            np.array_equal([r[key] for r in records], result["success_by_start"]),
            f"Mismatch with {key} environment rollouts for {goal}",
        )
        check(
            np.mean([r[f"steps_{key}"] for r in records]) == result["mean_length"],
            f"Mismatch with {key} episode lengths for {goal}",
        )


def _check_panel(study, report):
    plan = report["plan"]
    if (
        study.algorithm != "dqn"
        or plan["directory"] != str(study.directory)
        or tuple(plan.get("historical_arms", ())) != study.historical_arms
        or tuple(plan["arms"]) != study.arms
        or tuple(plan["seeds"]) != study.seeds
        or plan["tasks_per_stream"] != len(study.config("tbtrl", study.seeds[0]).goals)
    ):
        raise ValueError("Use a matching verified DQN panel")


def audit_first_goal(study, report):
    """Check signed greedy Q against the single terminal reward before any switch."""
    from contextlib import closing
    from functools import partial

    from tbtrl.experiments.dqn_ablation import TABULAR
    from tbtrl.experiments.runner import _models
    from tbtrl.random import preserve_rng_state

    _check_panel(study, report)
    rows = []
    with preserve_rng_state(), torch.no_grad():
        for record in report["records"]:
            arm, seed = record["arm"], record["seed"]
            if arm in TABULAR:
                continue
            cfg = study.config(arm, seed)
            goal = cfg.goals[0]
            path = (
                study.arm_folder(arm, seed) / f"seed_{seed}/{study.mode(arm)}/task_0/checkpoint.pt"
            )
            factory = partial(make_environment, cfg.environment, **cfg.environment_options)
            network, _ = _models(cfg, factory, "cpu")
            network.load_state_dict(
                torch.load(path, map_location="cpu", weights_only=True)["network"]
            )
            network.eval()
            with closing(factory(goal=goal)) as env:
                if (
                    env.reward_mode != "simple"
                    or env.step_reward > 0
                    or env.wall_penalty > 0
                    or env.goal_reward != 1
                ):
                    raise ValueError(
                        "The unit return bound requires a single positive terminal reward"
                    )
                ref = maze_reference(env, cfg.training["gamma"])
            g = torch.tensor([goal], dtype=torch.float32)
            q = np.stack(
                [
                    network.q_val_for_argmax_action(torch.as_tensor(s).view(1, -1), g)[0].numpy()
                    for s in ref["states"]
                ]
            )
            success = float(successful_starts(ref, q.argmax(1)).mean())
            check(success == record["tasks"][0]["routes"][0], "First-goal score mismatch")
            values = np.delete(q.max(axis=1), ref["goal_index"])
            rows.append(
                dict(
                    seed=seed,
                    arm=arm,
                    origin=record.get("origin", "sequential"),
                    first_success=success,
                    starts=len(values),
                    above_one=int((values > 1.00001).sum()),
                    max_greedy_q=float(values.max()),
                )
            )
    write_rows(rows, study.report / "first-goal.csv")
    return rows


def audit_ablation_panel(study, report, *, rollouts=False):
    """Decompose old-goal failures of the final shared DQN. Never alter training."""
    from contextlib import closing

    from tbtrl.experiments.dqn_ablation import TABULAR
    from tbtrl.experiments.runner import _models
    from tbtrl.random import preserve_rng_state

    _check_panel(study, report)
    output = []
    details = []
    with preserve_rng_state(), torch.no_grad():
        for record in report["records"]:
            arm, seed = record["arm"], record["seed"]
            origin = record.get("origin", "sequential")
            if arm in TABULAR or arm == "scratch":
                continue
            cfg = study.config(arm, seed)
            last = len(cfg.goals) - 1
            path = study.arm_folder(arm, seed) / f"seed_{seed}/sequential/task_{last}/checkpoint.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=True)

            def factory(goal):
                return make_environment(cfg.environment, goal, **cfg.environment_options)

            net, _ = _models(cfg, factory, "cpu")
            net.load_state_dict(checkpoint["network"])
            net.eval()
            counts = dict(
                starts=0, greedy=0, wall=0, two_cycle=0, long_cycle=0, timeout=0, runner_rescues=0
            )
            for i, goal in enumerate(cfg.goals[:-1]):
                with closing(factory(goal)) as env:
                    ref = maze_reference(env, cfg.training["gamma"])
                    g = torch.tensor([goal], dtype=torch.float32)
                    scores = np.stack(
                        [
                            net.q_val_for_argmax_action(torch.as_tensor(s).view(1, -1), g)[
                                0
                            ].numpy()
                            for s in ref["states"]
                        ]
                    )
                    cases = score_deviations(ref, scores)
                    if rollouts:
                        check_rollouts(env, net, goal, ref, cases)
                hits = sum(int(c["greedy"]) for c in cases)
                check(
                    hits / len(cases) == record["tasks"][-1]["routes"][i],
                    "Mismatch with verified routes",
                )
                for c in cases:
                    outcome = (
                        "greedy"
                        if c["greedy"]
                        else "timeout"
                        if c["timeout"]
                        else "wall"
                        if c["loop"] == 1
                        else "two_cycle"
                        if c["loop"] == 2
                        else "long_cycle"
                    )
                    counts["starts"] += 1
                    counts[outcome] += 1
                    rescued = int(c["min_gap"] - c["greedy"])
                    check(rescued in (0, 1), "Deviation lost a greedy success")
                    counts["runner_rescues"] += rescued
                    details.append(
                        dict(
                            seed=seed,
                            arm=arm,
                            origin=origin,
                            goal_index=i + 1,
                            start=c["start"],
                            outcome=outcome,
                            rescued=rescued,
                        )
                    )
            output.append(dict(seed=seed, arm=arm, origin=origin, **counts))
    write_rows(details, study.report / "route-outcomes.csv")
    write_rows(output, study.report / "loops.csv")
    return output


@styled
def plot_ablation_outcomes(rows, study, *, style):
    """Plot start counts for the final shared neural policies, separated by seed."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    labels = [
        r["arm"]
        + (" (saved)" if r["arm"] in study.historical_arms else "")
        + (f" · {r['seed']}" if len(study.seeds) > 1 else "")
        for r in rows
    ]
    scale = np.array([r["starts"] for r in rows])
    xpos = np.arange(len(rows))
    fig, ax = plt.subplots(
        figsize=(style.width, max(3, 2.05 + len(rows) * 0.44)), layout="constrained"
    )
    left = np.zeros(len(rows))
    for key, label, color, txt in [
        ("greedy", "Goal reached", "#007E76", "white"),
        ("wall", "Wall", "#D97732", "#171c22"),
        ("two_cycle", "Two-cell loop", "#385589", "white"),
        ("long_cycle", "Longer loop", "#8B68AB", "white"),
        ("timeout", "Time limit", "#ccd3db", "#171c22"),
    ]:
        values = np.array([r[key] for r in rows]) / scale
        ax.barh(xpos, values, left=left, color=color, label=label, height=0.72)
        for i, x in enumerate(values):
            if x >= 0.088:
                ax.text(
                    left[i] + x / 2, i, f"{x:.1%}", ha="center", va="center", color=txt, fontsize=8
                )
        left += values
    if not np.allclose(left, 1):
        raise ValueError("Route outcomes do not partition the starts")
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_yticks(xpos, labels)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.set_xlabel("Share of old-goal routes")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.01), borderaxespad=0)
    layout = "FourRooms" if study.layout == "fourrooms" else "Maze"
    budget = "SMOKE ONLY" if study.smoke else f"{study.steps:,} steps per goal"
    fig.suptitle(
        f"{layout} DQN    /    Final greedy routes    /    {budget}",
        fontweight="semibold",
        fontsize=11,
    )
    try:
        return save_figure(fig, study.report / "diagnostics/outcomes", style=style)
    finally:
        plt.close(fig)


def case_rows(audit, name, seed, *, rollouts=False):
    selected = list(final_cases(audit, [name]))
    check(len(selected) == 1 and selected[0][1] == seed, "Expected a single matched seed")
    _, _, cfg, memory, network, final, tables, union = selected[0]
    folder = audit / name / f"seed_{seed}"
    n = len(cfg["goals"])
    jobs = read(audit / "manifest.json")["jobs"]
    snapshots = [read(folder / f"task_{j}.json") for j in range(n)]
    check(
        all(
            snap["job"] == job and len(snap["goals"]) == j + 1
            for j, (snap, job) in enumerate(zip(snapshots, jobs, strict=True))
        ),
        "Mismatched snapshot sequence",
    )
    for i, g in enumerate(cfg["goals"][:-1]):
        env = make_environment("maze-discrete", g, **cfg["environment_options"])
        try:
            ref = maze_reference(env, cfg["training"]["gamma"])
        finally:
            env.close()
        entries = [s["goals"][i] for s in snapshots[i:]]
        check(all(e["goal"] == g and e["goal_id"] == i for e in entries), "Changed goal")
        history = [checked_actions(ref, e) for e in entries]
        start, old, _ = history[0]
        values, new, hits = history[-1]
        active = np.delete(np.arange(len(values)), ref["goal_index"])
        changed = start[active].argmax(-1) != values[active].argmax(-1)
        index = {tuple(s): j for j, s in enumerate(ref["states"])}

        def support(tuples):
            known = set()
            for x, y, a, u, v in tuples:
                s = index[(x, y)]
                if s == ref["goal_index"]:
                    continue
                check(ref["successors"][s, int(a)] == index[(u, v)], "Archive transition mismatch")
                known.add((s, int(a)))
            return known

        records = score_deviations(
            ref, values, support(tables[memory.task_groups[i]]), support(union)
        )
        if rollouts:
            env = make_environment("maze-discrete", g, **cfg["environment_options"])
            try:
                check_rollouts(env, network, g, ref, records)
            finally:
                env.close()
        summary = dict(
            goal_id=i,
            starts=len(records),
            successes=int(hits.sum()),
            **histories([h[2] for h in history]),
            changed=int(changed.sum()),
            changed_optimal=int((old & new & changed).sum()),
            lost_decisions=int((old & ~new).sum()),
            gained_decisions=int((~old & new).sum()),
            changed_inferior=int((~old & ~new & changed).sum()),
            one_step=sum(r["loop"] == 1 for r in records),
            two_step=sum(r["loop"] == 2 for r in records),
            longer=sum(r["loop"] > 2 for r in records),
        )
        for key in (
            "timeout",
            "steps_greedy",
            "steps_min_gap",
            "intervened",
            "assigned_cycle",
            "pooled_cycle",
            "uniform",
            "runner_up",
            "min_gap_uniform",
            "min_gap",
            "best_possible",
        ):
            summary[key] = sum(r[key] for r in records)
        check(
            summary["changed"]
            == sum(
                summary[k]
                for k in (
                    "changed_optimal",
                    "lost_decisions",
                    "gained_decisions",
                    "changed_inferior",
                )
            ),
            "Changed decision partition failed",
        )
        check(
            summary["successes"]
            + sum(summary[k] for k in ("one_step", "two_step", "longer", "timeout"))
            == len(records),
            "Missing routes",
        )
        check(
            summary["lost_decisions"] == final["goals"][i]["lost_initial_count"],
            "Choice loss mismatch",
        )
        yield summary, records


def export(root, seed, selectors, destination, *, allow_bulk=False, rollouts=False):
    checked = verify_seed(root, seed, selectors, allow_bulk=allow_bulk)
    summary, goals, starts = [], [], []
    for endpoint in checked:
        selector = endpoint["selector"]
        name = f"{selector}_sigreg-on_gap-off"
        path = root / f"seed_{seed}" / name / "audit"
        rows = []
        for goal, records in case_rows(path, name, seed, rollouts=rollouts):
            rows.append(goal)
            goals.append(dict(seed=seed, selector=selector, **goal))
            starts.extend(
                dict(seed=seed, selector=selector, goal_id=goal["goal_id"], **r) for r in records
            )
        totals = {k: sum(r[k] for r in rows) for k in rows[0] if k != "goal_id"}
        check(
            np.isclose(totals["successes"] / totals["starts"], endpoint["old_routes_final"]),
            "Old policy rate changed",
        )
        check(
            np.isclose(
                (totals["always"] + totals["regained"] + totals["lost"]) / totals["starts"],
                endpoint["old_routes_acquired"],
            ),
            "Acquisition rate changed",
        )
        summary.append(dict(seed=seed, selector=selector, rollouts_checked=rollouts, **totals))
    path = destination / f"seed_{seed}"
    for table, name in ((summary, "loop-summary"), (goals, "loop-goals"), (starts, "loop-starts")):
        write_rows(table, path / f"{name}.csv")
    plot(summary, path / "loops")
    return summary


@styled
def plot(rows, destination):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2))
    names = [r["selector"].title() for r in rows]
    positions = np.arange(len(rows))
    offset = np.zeros(len(rows))
    for key, label, color in [
        ("always", "Always successful", COLORS[0]),
        ("regained", "Regained", COLORS[5]),
        ("late", "Learned later", COLORS[2]),
        ("lost", "Lost", COLORS[1]),
        ("transient", "Temporary", COLORS[4]),
        ("never", "Never", "#c6cdd2"),
    ]:
        rates = np.array([r[key] / r["starts"] for r in rows])
        axes[0].barh(positions, rates, left=offset, color=color, height=0.62, label=label)
        offset += rates
    axes[0].set_title("A. Route history from acquisition to the final checkpoint", loc="left")
    for i, (key, label) in enumerate(
        [
            ("successes", "Greedy"),
            ("uniform", "Uniform alternative"),
            ("min_gap", "Smallest gap"),
            ("best_possible", "Oracle choice"),
        ]
    ):
        rates = np.array([r[key] / r["starts"] for r in rows])
        axes[1].scatter(
            rates,
            positions + (i - 1.5) * 0.18,
            marker=("o", "s", "D", "^")[i],
            color=COLORS[i],
            s=22,
            label=label,
            zorder=3,
        )
    axes[1].set_title("B. Success after at most one deviation on a short loop", loc="left")
    for ax in axes:
        ax.set_yticks(positions, names)
        ax.invert_yaxis()
        ax.set_xlim(-0.015, 1.015)
        ax.set_xticks(np.arange(6) / 5)
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis="x", color="#dce2e7", linewidth=0.6)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3 if ax is axes[0] else 4)
    fig.suptitle(
        f"Discrete Maze    /    {rows[0]['starts']} old routes    /    Seed {rows[0]['seed']}",
        weight="bold",
        fontsize=11,
    )
    fig.tight_layout(h_pad=1.4)
    save_figure(fig, destination)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--selectors", nargs="+", choices=SELECTORS, default=SELECTORS)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--allow-bulk-evaluation", action="store_true")
    parser.add_argument("--rollouts", action="store_true", help="Check both policies with env.step")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Use distinct seeds")
    for seed in args.seeds:
        for row in export(
            args.root,
            seed,
            args.selectors,
            args.out,
            allow_bulk=args.allow_bulk_evaluation,
            rollouts=args.rollouts,
        ):
            print(row)


if __name__ == "__main__":
    main()
