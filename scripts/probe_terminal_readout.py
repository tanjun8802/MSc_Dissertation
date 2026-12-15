"""Read a Maze goal direction from the archive's successful arrivals.

This retrospective test has no gradient updates, Bellman backups or per-task
teachers. The simulator supplies its transitions only to the scoring function.
"""

import argparse
import hashlib
from collections import defaultdict, deque
from itertools import combinations
from math import comb
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from audit_archive_recovery import final_cases
from audit_tbtrl_retention import successful_starts
from plot_matched_dqn import write_rows
from probe_unseen_goals import unseen_cells
from verify_matched_dqn import SELECTORS, verify_seed

from tbtrl.environments.registry import make_environment
from tbtrl.experiments.figure_style import COLORS, save_figure, styled
from tbtrl.experiments.phi_probe import maze_reference
from tbtrl.models.dqn import FactorisedQNetwork
from tbtrl.random import preserve_rng_state

CASES = ("fine-tuning", "basis-k4", "random-k4")
KEEP = (0, 25, 50, 75, 100)
METHODS = (
    "direct",
    "nearest",
    "arrivals",
    "single",
    "blend",
    "nearest_arrivals",
    "all_moves",
    "fresh",
    "at_goal",
    "graph",
)


def distinct_moves(tuples):
    """Keep real moves only, without occurrence weighting or old task labels."""
    raw = np.asarray(tuples)
    if raw.shape == (0,):
        return np.empty((0, 5), dtype=np.float32)
    if (
        raw.ndim != 2
        or raw.shape[1] != 5
        or not np.isfinite(raw).all()
        or not np.equal(raw, np.floor(raw)).all()
    ):
        raise ValueError("Need finite integer (x,y,action,next_x,next_y) tuples")
    unique = np.unique(raw, axis=0)
    if (
        len(unique) != len(np.unique(unique[:, :3], axis=0))
        or not np.isin(unique[:, 2], range(4)).all()
    ):
        raise ValueError("Only consistent deterministic four-action archives are supported")
    return unique[(unique[:, :2] != unique[:, 3:]).any(1)]


def arriving(moves, goal):
    g = np.asarray(goal)
    if g.shape != (2,) or not np.isfinite(g).all() or not np.equal(g, np.floor(g)).all():
        raise ValueError("Expected a finite destination in the Maze")
    return moves[np.all(moves[:, 3:] == g, axis=1)]


def nearest_other(goals, goal):
    others = [g for g in goals if not np.array_equal(goal, g)]
    if not others:
        raise ValueError("Need at least one distinct previous goal")
    return min(others, key=lambda g: float(np.square(np.asarray(goal, dtype=float) - g).sum()))


def archive_routes(moves, goal):
    """Reverse BFS from the goal using only recorded directed edges.

    Each source maps to (action, successor, number of steps). An absent
    source is an abstention and counts as a failed route in evaluation.
    """
    incoming = defaultdict(list)
    for x, y, a, u, v in moves:
        incoming[(u, v)].append(((x, y), int(a)))
    destination = tuple(goal)
    queue = deque([(destination, 0)])
    policy = {}
    while queue:
        cell, depth = queue.popleft()
        for source, action in incoming[cell]:
            if source != destination and source not in policy:
                policy[source] = (action, cell, depth + 1)
                queue.append((source, depth + 1))
    return policy


def score_routes(policy, ref):
    """Verify each selected move against the live simulator's cached transitions."""
    states = ref["states"]
    index = {tuple(s): i for i, s in enumerate(states)}
    if any(
        start not in index
        or end not in index
        or ref["successors"][index[start], action] != index[end]
        for start, (action, end, _) in policy.items()
    ):
        raise ValueError("Archive planner disagrees with environment dynamics")
    return sum(depth <= ref["horizon"] for _, _, depth in policy.values()) / (len(states) - 1)


def codes_for(model, tuples):
    device = next(model.parameters()).device
    obs = torch.as_tensor(np.asarray(tuples[:, :2], dtype=np.float32), device=device)
    idx = torch.as_tensor(tuples[:, 2].astype(np.int64), dtype=torch.long, device=device)
    actions = torch.eye(model.num_actions, dtype=obs.dtype, device=device)[idx]
    return model.encode_state_action(obs, actions)


def descriptor(model, goal):
    device = next(model.parameters()).device
    return model.encode_goal(torch.as_tensor(np.asarray(goal, dtype=np.float32), device=device))


def terminal_code(model, arrivals, goal):
    if not len(arrivals):
        return descriptor(model, goal)
    return codes_for(model, arrivals).mean(0)


@torch.inference_mode()
def arrival_readout(model, archive, goal):
    """Return a task vector and support count from recorded Maze transitions.

    Each archive row holds (x,y,action,next_x,next_y). A query with no
    evidence uses the normal goal encoder. No stored embeddings or gradients.
    """
    if not model.uses_projection or (model.phi_max_norm, model.psi_max_norm) != (1.0, 1.0):
        raise ValueError("The arrival readout assumes projected unit balls")
    entries = arriving(distinct_moves(archive), goal)
    code = terminal_code(model, entries, goal)
    if not torch.isfinite(code).all():
        raise ValueError("Nonfinite task code")
    return code, len(entries)


def predictions(model, states, code):
    device = next(model.parameters()).device
    obs = torch.as_tensor(np.asarray(states, dtype=np.float32), device=device)
    values = model.q_val_for_argmax_action_from_embedding(obs, code, normalize_embedding=False)
    table = values.detach().cpu().numpy()
    if not np.isfinite(table).all():
        raise ValueError("Nonfinite action scores")
    return table


def scores(ref, values):
    mask = np.delete(np.arange(len(values)), ref["goal_index"])
    greedy = values.argmax(1)
    opt = ref["q"][mask]
    correct = opt[np.arange(len(mask)), greedy[mask]] >= opt.max(1) - 1e-8
    hits = successful_starts(ref, greedy)
    return float(hits.mean()), float(correct.mean())


def alignment(keys, task):
    """Check the Cauchy–Schwarz bound on actual incoming features."""
    if not len(keys):
        return None, None
    p = keys.detach().cpu().numpy().astype(float)
    w = task.detach().cpu().numpy().astype(float)
    error = 1 - p @ w
    dist = np.square(p - w).sum(1)
    if (
        not np.isfinite(p).all()
        or not np.isfinite(w).all()
        or (np.linalg.norm(p, axis=1) > 1 + 1e-6).any()
        or np.linalg.norm(w) > 1 + 1e-6
        or (dist > 2 * error + 5e-6).any()
    ):
        raise ArithmeticError("The unit-ball inequality failed")
    return float(error.mean()), float(np.linalg.norm(p.mean(0) - w))


def retention_curve(success_by_size):
    """Average over independent inclusion of each *distinct* observed move.

    The k-th input is the mean score across all size-k subsets. Index zero
    uses the goal encoder. The same sampled code is used throughout a route.
    """
    rates = np.asarray(success_by_size, dtype=float)
    if rates.ndim != 1 or not 1 <= len(rates) <= 5 or not ((rates >= 0) & (rates <= 1)).all():
        raise ValueError("Need finite success rates for zero through at most four arrivals")
    n = len(rates) - 1
    curve = {}
    for percent in KEEP:
        p = percent / 100
        curve[f"keep_{percent}"] = sum(
            comb(n, k) * p**k * (1 - p) ** (n - k) * rate for k, rate in enumerate(rates)
        )
        curve[f"missing_{percent}"] = (1 - p) ** n
    return curve


@torch.inference_mode()
def evaluate_query(model, fresh, goals, moves, goal, ref):
    """Policy inputs come from the queried descriptor and the archive only."""
    moves = distinct_moves(moves)
    other = nearest_other(goals, goal)
    entries = arriving(moves, goal)
    alternatives = arriving(moves, other)
    task = descriptor(model, goal)
    nearest = descriptor(model, other)
    vectors = codes_for(model, entries) if len(entries) else task.new_empty((0, len(task)))
    current, count = arrival_readout(model, moves, goal)
    # Controls share the same archive and true destination in the evaluator.
    goal_actions = np.column_stack(
        [np.tile(goal, (model.num_actions, 1)), np.arange(model.num_actions)]
    )
    controls = {
        "direct": (model, task),
        "nearest": (model, nearest),
        "arrivals": (model, current),
        "blend": (model, (current + task) * 0.5),
        "nearest_arrivals": (model, terminal_code(model, alternatives, other)),
        "all_moves": (model, codes_for(model, moves).mean(0) if len(moves) else task),
        "fresh": (fresh, terminal_code(fresh, entries, goal)),
        "at_goal": (model, codes_for(model, goal_actions).mean(0)),
    }
    error, distance = alignment(vectors, task)
    result = dict(
        arrival_count=count,
        graph=score_routes(archive_routes(moves, goal), ref),
        fallback=int(not count),
        terminal_error=error,
        code_distance=distance,
        nearest_x=other[0],
        nearest_y=other[1],
        nearest_count=len(alternatives),
    )
    for method, (net, code) in controls.items():
        values = predictions(net, ref["states"], code)
        result[method], result[method + "_accuracy"] = scores(ref, values)
    if count > 4:
        raise ValueError("Unexpected number of distinct incoming Maze moves")
    # The empty and full subsets were evaluated above. At most 14 extra
    # policies for the four-neighbour Maze. No random sampling error.
    rates = [result["direct"]]
    result["single"], result["single_accuracy"] = result["arrivals"], result["arrivals_accuracy"]
    for k in range(1, count):
        outcomes = [
            scores(ref, predictions(model, ref["states"], torch.stack(subset).mean(0)))
            for subset in combinations(vectors.unbind(), k)
        ]
        rate, accuracy = map(float, np.mean(outcomes, axis=0))
        rates.append(rate)
        if k == 1:
            result["single"], result["single_accuracy"] = rate, accuracy
    if count:
        rates.append(result["arrivals"])
    result.update(retention_curve(rates))
    return result


def check_config(model, cfg):
    if (
        cfg["environment"] != "maze-discrete"
        or cfg["algorithm"] != "dqn"
        or not model.uses_projection
        or (model.phi_max_norm, model.psi_max_norm) != (1.0, 1.0)
        or cfg["training"].get("advantage_alpha", 0.0) != 0
        or cfg["environment_options"]["reward_mode"] != "simple"
        or cfg["environment_options"].get("goal_reward", 1.0) != 1.0
        or cfg["environment_options"].get("slip_prob", 0.0) != 0.0
    ):
        raise ValueError("Only deterministic unit-ball DQN with terminal target 1 is supported")


def sources(audit, seeds, allow_bulk):
    if seeds is None:
        yield from final_cases(audit, CASES)
        return
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Supply distinct matched seeds")
    for seed in seeds:
        endpoints = verify_seed(audit, seed, SELECTORS, allow_bulk=allow_bulk)
        for endpoint in endpoints:
            selector = endpoint["selector"]
            case = f"{selector}_sigreg-on_gap-off"
            root = audit / f"seed_{seed}" / case / "audit"
            [row] = final_cases(root, [case])
            if row[1] != seed:
                raise ValueError("Mismatched archive seed")
            yield (selector, *row[1:])


def audit_rows(audit, *, seeds=None, allow_bulk=False):
    common = None
    for case, seed, cfg, _, net, snap, _, archive in sources(audit, seeds, allow_bulk):
        check_config(net, cfg)
        goals = cfg["goals"]
        protocol = (goals, cfg["model"], cfg["environment_options"], cfg["training"]["gamma"])
        if common is None:
            common = protocol
            env = make_environment("maze-discrete", goals[0], **cfg["environment_options"])
            try:
                unseen = unseen_cells(env.unwrapped._free_cells, goals)
            finally:
                env.close()
            refs = {}
            for goal in [*goals[:-1], *unseen]:
                env = make_environment("maze-discrete", goal, **cfg["environment_options"])
                try:
                    refs[tuple(goal)] = maze_reference(env, cfg["training"]["gamma"])
                finally:
                    env.close()
        if common != protocol:
            raise ValueError("Mismatched workloads")
        with preserve_rng_state():
            torch.manual_seed(seed)
            fresh = FactorisedQNetwork(2, 4, **cfg["model"]).eval()
        moves = distinct_moves(archive)
        digest = hashlib.sha256(moves.tobytes()).hexdigest()
        for goal, ref in refs.items():
            result = evaluate_query(net, fresh, goals, moves, goal, ref)
            if goal not in unseen:
                entry = snap["goals"][goals.index(list(goal))]
                if tuple(entry["goal"]) != goal or not np.isclose(
                    entry["route_success"], result["direct"]
                ):
                    raise ValueError("Direct policy no longer matches the original audit")
            yield dict(
                case=case,
                seed=seed,
                x=goal[0],
                y=goal[1],
                split="unseen" if goal in unseen else "prior",
                moves=len(moves),
                archive_sha256=digest,
                **result,
            )


def aggregate(rows, cases=CASES):
    if (
        not rows
        or {r["case"] for r in rows} != set(cases)
        or {r["split"] for r in rows} != {"prior", "unseen"}
    ):
        raise ValueError("Expected matched workloads and both query sets")
    seeds = sorted({r["seed"] for r in rows})
    for split in ("prior", "unseen"):
        targets = {(r["x"], r["y"]) for r in rows if r["split"] == split}
        for case in cases:
            for seed in seeds:
                group = [
                    r for r in rows if (r["split"], r["case"], r["seed"]) == (split, case, seed)
                ]
                if (
                    not targets
                    or len(group) != len(targets)
                    or {(r["x"], r["y"]) for r in group} != targets
                    or any(not 0 <= r[m] <= 1 for r in group for m in METHODS)
                ):
                    raise ValueError("Missing or invalid matched destinations")
                diff = [r["arrivals"] - r["direct"] for r in group]
                yield dict(
                    case=case,
                    seed=seed,
                    split=split,
                    queries=len(group),
                    missing=sum(r["fallback"] for r in group),
                    mean_keys=mean(r["arrival_count"] for r in group),
                    **{m: mean(r[m] for r in group) for m in METHODS},
                    **{
                        k: mean(r[k] for r in group)
                        for p in KEEP
                        for k in (f"keep_{p}", f"missing_{p}")
                    },
                    paired_gain=mean(diff),
                    wins=sum(d > 0 for d in diff),
                    ties=sum(d == 0 for d in diff),
                    losses=sum(d < 0 for d in diff),
                )


@styled
def plot(rows, destination, cases=CASES):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.2, 3.9))
    for ax, split, title in zip(
        axes, ("prior", "unseen"), ("Prior goals", "Untrained destinations"), strict=True
    ):
        for j, (method, label) in enumerate(
            [
                ("direct", "Learned ψ"),
                ("nearest", "Nearest goal"),
                ("single", "One arrival"),
                ("arrivals", "Mean of arrivals"),
                ("blend", "Equal blend"),
            ]
        ):
            for i, case in enumerate(cases):
                values = [r[method] for r in rows if r["split"] == split and r["case"] == case]
                y = i + (j - 2) * 0.16
                ax.plot([min(values), max(values)], [y, y], color=COLORS[j], lw=0.9)
                ax.scatter(
                    mean(values),
                    y,
                    color=COLORS[j],
                    marker=("o", "s", "v", "D", "^")[j],
                    label=label if i == 0 else None,
                    s=23,
                    zorder=3,
                )
        ax.set_title(title, loc="left")
        labels = {"fine-tuning": "Fine-tuning", "basis-k4": "Basis K=4", "random-k4": "Random K=4"}
        ax.set_yticks(range(len(cases)), [labels.get(c, c.title()) for c in cases])
        ax.set_xlim(-0.025, 1.025)
        ax.set_xticks(np.arange(5) / 4)
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis="x", color="#dce2e7", lw=0.6)
    axes[0].invert_yaxis()
    fig.suptitle(
        "Maze route success using recorded arrivals to identify a goal", weight="bold", fontsize=11
    )
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=5)
    fig.text(
        0.5,
        0.10,
        "Markers show mean success. Lines span training seeds. No backups or parameter updates.",
        ha="center",
        fontsize=7.5,
    )
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save_figure(fig, destination)
    plt.close(fig)


@styled
def plot_coverage(rows, destination, cases=CASES):
    from matplotlib import pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.2, 3.55))
    labels = {"fine-tuning": "Fine-tuning", "basis-k4": "Basis K=4", "random-k4": "Random K=4"}
    for ax, split, title in zip(
        axes, ("prior", "unseen"), ("Prior goals", "Untrained destinations"), strict=True
    ):
        for i, case in enumerate(cases):
            group = [r for r in rows if r["case"] == case and r["split"] == split]
            values = np.asarray([[r[f"keep_{p}"] - r["direct"] for p in KEEP] for r in group])
            ax.plot(KEEP, values.T, color=COLORS[i], lw=0.75, alpha=0.3)
            ax.plot(
                KEEP,
                values.mean(0),
                color=COLORS[i],
                marker=("o", "s", "v", "D")[i],
                label=labels.get(case, case.title()),
                markersize=4,
            )
        ax.axhline(0, color="#6a7887", lw=0.7, linestyle="--")
        ax.set_xticks(KEEP)
        ax.xaxis.set_major_formatter(PercentFormatter(100, 0))
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_title(title, loc="left")
        ax.set_xlabel("Probability of keeping each move")
        ax.grid(axis="y", color="#dce2e7", lw=0.6)
    axes[0].set_ylabel("Success change from direct ψ")
    fig.suptitle("How much recorded evidence does the readout need?", weight="bold", fontsize=11)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=len(cases))
    fig.text(
        0.5,
        0.102,
        "Thin lines show individual seeds. Missing arrivals use ψ. Training data stay fixed.",
        ha="center",
        fontsize=7.5,
    )
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save_figure(fig, destination)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path, help="Trusted local boundaries only")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--matched-seeds", type=int, nargs="+", help="Use canonical matched selector root"
    )
    parser.add_argument("--allow-bulk-evaluation", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    with preserve_rng_state():
        rows = list(
            audit_rows(args.audit, seeds=args.matched_seeds, allow_bulk=args.allow_bulk_evaluation)
        )
    cases = SELECTORS if args.matched_seeds else CASES
    summary = list(aggregate(rows, cases))
    write_rows(rows, args.out / "terminal-readout.csv")
    write_rows(summary, args.out / "paired.csv")
    plot(summary, args.out / "terminal-readout", cases)
    plot_coverage(summary, args.out / "coverage", cases)


if __name__ == "__main__":
    main()
