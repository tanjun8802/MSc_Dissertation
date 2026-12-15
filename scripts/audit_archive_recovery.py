"""Offline planning test on trusted local deterministic Maze replay archives.

Measure if the current critic improves recovery over starting value iteration
from zero. Only observed (state, action, successor) tuples enter the backups.
"""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from audit_tbtrl_retention import successful_starts
from plot_matched_dqn import write_rows

from tbtrl.continuation import load_boundary
from tbtrl.environments.registry import make_environment
from tbtrl.experiments.continuation import unpack_memory
from tbtrl.experiments.figure_style import COLORS, save_figure, styled
from tbtrl.experiments.phi_probe import maze_reference
from tbtrl.global_replay import GlobalReplayMemory

SWEEPS = (0, 1, 3, 10, 32)


def observed_transitions(buffer):
    """Collapse repeats. Historical rewards and terminal flags refer to other goals."""
    count = len(buffer)
    if not buffer.discrete or not count or buffer.obs_dim != 2 or buffer.action_dim != 1:
        raise ValueError("Need nonempty discrete Maze data")
    data = np.column_stack([buffer.obs[:count], buffer.actions[:count], buffer.next_obs[:count]])
    rows = np.unique(data, axis=0)
    if not np.isfinite(rows).all() or len(np.unique(rows[:, :3], axis=0)) != len(rows):
        raise ValueError("Expected finite deterministic transitions")
    return rows


def replay_tables(initial, states, goal, tuples, reward, gamma, sweeps, *, zero_boundary=False):
    """Back up observed entries. Optionally fix missing scores to zero after the raw readout."""
    if (
        initial.ndim != 2
        or len(states) != len(initial)
        or not np.isfinite(initial).all()
        or not 0 < gamma < 1
        or not sweeps
        or min(sweeps) < 0
    ):
        raise ValueError("Expected finite scores, a discount in (0,1) and nonnegative sweeps")
    index = {tuple(s): i for i, s in enumerate(states)}
    if len(index) != len(states) or tuple(goal) not in index:
        raise ValueError("Expected distinct cells including the goal")
    terminal = index[tuple(goal)]
    edges = {}
    for x, y, action, u, v in tuples:
        start = index[(x, y)]
        if start == terminal:
            continue
        if not 0 <= action < initial.shape[1] or action != int(action):
            raise ValueError("Invalid recorded action")
        pair = start, int(action)
        end = index[(u, v)]
        if edges.setdefault(pair, end) != end:
            raise ValueError("Non-deterministic successors")
    if not edges:
        raise ValueError("No nonterminal observations")
    s, a = np.array(list(edges)).T
    sp = np.asarray(list(edges.values()))
    r = np.array(
        [reward(states[i], int(j), states[end], goal) for i, j, end in zip(s, a, sp, strict=True)],
        dtype=float,
    )
    if not np.isfinite(r).all():
        raise ValueError("Non-finite relabelled reward")
    current = np.array(initial, dtype=float, copy=True)
    for depth in range(max(sweeps) + 1):
        if depth in sweeps:
            yield depth, len(edges), current.copy()
        if depth < max(sweeps):
            if zero_boundary and depth == 0:
                observed = current[s, a]
                current.fill(0.0)
                current[s, a] = observed
            current[s, a] = r + gamma * (sp != terminal) * current.max(axis=1)[sp]


def load_archive(job, manifest):
    """Check that the trusted local boundary is the same policy as the route audit."""
    path = Path(job["checkpoint"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["provenance"][str(path)]:
        raise ValueError("Stale checkpoint audit")
    saved = torch.load(path, weights_only=True, map_location="cpu")
    boundary = load_boundary(path.parent.parent / "boundary.pt", device="cpu")
    memory = unpack_memory(boundary["memory"])
    config = saved["config"]
    n = job["task_id"] + 1
    params = boundary["result"].network.state_dict()
    if (
        config["environment"] != "maze-discrete"
        or config["algorithm"] != "dqn"
        or config["environment_options"]["reward_mode"] != "simple"
        or not config["training"].get("bootstrap_on_truncation", True)
        or not isinstance(memory, GlobalReplayMemory)
        or saved["mode"] != "sequential"
        or saved["seed"] != job["seed"]
        or saved["task_id"] != n - 1
        or len(config["goals"]) != n
        or boundary["completed"] != n
        or set(memory.buffers) != set(range(n))
        or any(not np.array_equal(boundary["goals"][i], g) for i, g in enumerate(config["goals"]))
        or params.keys() != saved["network"].keys()
        or not all(torch.equal(x, saved["network"][k]) for k, x in params.items())
    ):
        raise ValueError("Expected matching completed global Maze checkpoint, boundary and goals")
    return config, memory, boundary["result"].network.eval()


def final_cases(root, cases):
    manifest = json.loads((root / "manifest.json").read_text())
    groups = {}
    for job in manifest["jobs"]:
        if job["case"] in cases:
            groups.setdefault((job["case"], job["seed"]), []).append(job)
    if not groups or len(groups) != len(cases) * len({s for _, s in groups}):
        raise ValueError("Need all requested cases in every seed")
    for (case, seed), jobs in sorted(groups.items()):
        if [j["task_id"] for j in jobs] != list(range(len(jobs))) or len(jobs) < 2:
            raise ValueError("Missing task boundary")
        job = jobs[-1]
        snap = json.loads(
            (root / case / f"seed_{seed}" / f"task_{job['task_id']}.json").read_text()
        )
        if snap["job"] != job or len(snap["goals"]) != len(jobs):
            raise ValueError("Incomplete final audit")
        config, memory, network = load_archive(job, manifest)
        tables = {i: observed_transitions(memory.buffers[i]) for i in memory.representatives}
        union = np.unique(np.concatenate(list(tables.values())), axis=0)
        yield case, seed, config, memory, network, snap, tables, union


def audit(root, cases, *, zero_boundary=False):
    for case, seed, config, memory, network, snap, tables, union in final_cases(root, cases):
        gamma = config["training"]["gamma"]
        for i, entry in enumerate(snap["goals"][:-1]):
            goal = config["goals"][i]
            if entry["goal"] != goal or entry["goal_id"] != i:
                raise ValueError("Unexpected audited goal")
            env = make_environment("maze-discrete", goal, **config["environment_options"])
            try:
                # The reference indexes cached logits and scores policies. Its Q-values
                # and transitions never enter replay_tables, even for missing actions.
                ref = maze_reference(env, gamma)
                active = np.delete(np.arange(len(ref["states"])), ref["goal_index"])
                if not np.array_equal(ref["states"][active], entry["states"]):
                    raise ValueError("Mismatched state coordinates")
                critic = np.zeros((len(active) + 1, env.action_space.n))
                critic[active] = entry["q_values"]
                baseline = successful_starts(ref, critic.argmax(-1))
                with torch.no_grad():
                    positions = torch.tensor(ref["states"], dtype=torch.float32)

                    def scores_for(g):
                        return network.q_val_for_argmax_action(
                            positions, torch.tensor(g, dtype=torch.float32)
                        ).numpy()

                    latest = scores_for(config["goals"][-1])
                    if not np.allclose(
                        critic[active], scores_for(goal)[active], atol=1e-6, rtol=1e-5
                    ):
                        raise ValueError("Cached scores do not match the final critic")
                for source, tuples in (
                    ("assigned", tables[memory.task_groups[i]]),
                    ("pooled", union),
                ):
                    for start, initial in (
                        ("critic", critic),
                        ("latest", latest),
                        ("zero", np.zeros_like(critic)),
                    ):
                        for depth, count, scores in replay_tables(
                            initial,
                            ref["states"],
                            goal,
                            tuples,
                            env.compute_simple_reward,
                            gamma,
                            SWEEPS,
                            zero_boundary=zero_boundary,
                        ):
                            hits = successful_starts(ref, scores.argmax(-1))
                            if (
                                depth == 0
                                and start == "critic"
                                and not np.isclose(hits.mean(), entry["route_success"])
                            ):
                                raise ValueError("Greedy policy does not reproduce the audit")
                            yield dict(
                                case=case,
                                seed=seed,
                                goal_id=i,
                                source=source,
                                zero_boundary=zero_boundary,
                                start=start,
                                sweeps=depth,
                                pairs=count,
                                coverage=count / (len(active) * env.action_space.n),
                                starts=len(hits),
                                initially_failed=int((~baseline).sum()),
                                rescued=int((hits & ~baseline).sum()),
                                damaged=int((~hits & baseline).sum()),
                                successes=int(hits.sum()),
                                success=float(hits.mean()),
                            )
            finally:
                env.close()


@styled
def plot(rows, destination):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    cases = sorted({r["case"] for r in rows})
    fig, axes = plt.subplots(
        2,
        len(cases),
        squeeze=False,
        sharey=True,
        sharex=True,
        figsize=(7.2, 4.65),
        layout="constrained",
    )
    for i, source in enumerate(("assigned", "pooled")):
        for ax, case in zip(axes[i], cases, strict=True):
            for start, color, mark, ls, label in (
                ("critic", COLORS[0], "o", "-", "Requested goal"),
                ("latest", COLORS[1], "^", "-.", "Last trained goal"),
                ("zero", COLORS[2], "s", "--", "Zero scores"),
            ):
                subset = [
                    r for r in rows if (r["case"], r["source"], r["start"]) == (case, source, start)
                ]
                rates = [
                    mean(r["success"] for r in subset if r["sweeps"] == step) for step in SWEEPS
                ]
                print(
                    case,
                    source,
                    start,
                    "coverage",
                    round(mean(r["coverage"] for r in subset), 3),
                    "routes",
                    *[round(rate, 3) for rate in rates],
                )
                ax.plot(
                    range(len(SWEEPS)),
                    rates,
                    color=color,
                    marker=mark,
                    label=label,
                    linestyle=ls,
                    linewidth=1.3,
                )
            if i == 0:
                ax.set_title(
                    {
                        "basis-k4": "Basis K=4",
                        "random-k4": "Random K=4",
                        "fine-tuning": "Fine-tuning",
                    }.get(case, case)
                )
            ax.set_xticks(range(len(SWEEPS)), SWEEPS)
            ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
            ax.set_ylim(-0.035, 1.04)
            ax.grid(axis="y", lw=0.6, color="#dce2e7")
        axes[i, 0].set_ylabel("Assigned group" if i == 0 else "All groups")
    title = (
        "Old routes   /   Missing scores set to zero before sweep one"
        if rows[0]["zero_boundary"]
        else "Recovery from stored transitions   /   Old route success"
    )
    fig.suptitle(title, fontsize=11, weight="bold")
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.01),
    )
    fig.supxlabel(
        "Backup sweeps over all observed state–action pairs (categorical spacing)\n\n", fontsize=8.5
    )
    save_figure(fig, destination)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path, help="Trusted local runs only. Loads pickled replay.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--zero-boundary", action="store_true")
    parser.add_argument("--cases", nargs="+", default=["basis-k4", "random-k4", "fine-tuning"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.zero_boundary:
        args.out = args.out / "zero-boundary"
    rows = list(audit(args.audit, args.cases, zero_boundary=args.zero_boundary))
    write_rows(rows, args.out / "archive-recovery.csv")
    plot(rows, args.out / "archive-recovery")


if __name__ == "__main__":
    main()
