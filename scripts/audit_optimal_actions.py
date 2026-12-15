"""Can one bounded task vector express a shortest-path policy on common goals?

Offline ceiling only. This numerical diagnostic uses privileged transitions for
every action. All comparisons, including held-out goals, use identical labels.
"""

import argparse
import hashlib
import json
import math
from itertools import product
from pathlib import Path

import numpy as np
import torch
from audit_archive_recovery import final_cases
from audit_factor_drift import gap_witness
from audit_tbtrl_retention import successful_starts
from plot_matched_dqn import write_rows

from tbtrl.environments.registry import make_environment
from tbtrl.experiments.figure_style import COLORS, save_figure, styled
from tbtrl.experiments.phi_probe import features, maze_reference
from tbtrl.models.dqn import FactorisedQNetwork
from tbtrl.random import preserve_rng_state

CASES = ("fine-tuning", "basis-k4", "random-k4")
STAGES = ("untrained", "first", "final")


def optimal_bounds(phi, optimal, radius, threshold=1e-5, *, limit=64):
    """Enumerate which acceptable action beats every inferior one at each cell.

    No comparisons inside the acceptable set. Maxima over branches preserve
    lower and upper bounds. Stop with an explicit error on larger tie products.
    """
    x = np.asarray(phi, dtype=float)
    good = np.asarray(optimal)
    if (
        x.ndim != 3
        or min(x.shape) < 1
        or good.shape != x.shape[:2]
        or good.dtype != bool
        or not good.any(1).all()
        or not np.isfinite(x).all()
    ):
        raise ValueError(
            "Expected finite state-action features and a nonempty optimal set per state"
        )
    cells = np.flatnonzero(~good.all(1))
    if not len(cells):
        raise ValueError("No inferior action at any state")
    choices = [np.flatnonzero(good[i]) for i in cells]
    combinations = math.prod(map(len, choices))
    if combinations > limit:
        raise ValueError(f"{combinations} tie combinations exceed the declared cap of {limit}")
    bad = ~good[cells]
    best = -np.inf
    upper = -np.inf
    witness = None
    for actions in product(*choices):
        gaps = (x[cells, actions][:, None] - x[cells])[bad]
        code, result = gap_witness(gaps, radius, threshold)
        if result["lower"] > best:
            best = result["lower"]
            witness = code
        upper = max(upper, result["upper"])
    # A concrete witness can improve on its chosen branch via a different
    # acceptable action. Evaluate the actual max over acceptable scores.
    scores = x[cells] @ witness
    separation = np.where(bad, -np.inf, scores).max(1) - np.where(bad, scores, -np.inf).max(1)
    lower = max(0.0, float(separation.min()))
    if lower + 1e-10 < best or lower > upper + 1e-10:
        raise ArithmeticError("Tie-aware bounds do not enclose the attained margin")
    status = (
        "attainable" if lower >= threshold else ("excluded" if upper < threshold else "unresolved")
    )
    if status == "attainable":
        greedy = (x.astype(np.float32) @ witness.astype(np.float32)).argmax(1)
        if not np.all(good[np.arange(len(x)), greedy]):
            raise ArithmeticError("Float32 witness did not select an optimal action")
    return dict(lower=lower, upper=upper, status=status, threshold=threshold, branches=combinations)


def shortest_actions(ref):
    """Independently validate discounted-optimal sets by graph distance."""
    successors = ref["successors"]
    goal = ref["goal_index"]
    distance = np.full(len(successors), len(successors) + 1, dtype=int)
    distance[goal] = 0
    for _ in range(len(successors)):
        distance = np.minimum(distance, 1 + distance[successors].min(1))
    active = np.delete(np.arange(len(distance)), goal)
    best = (distance[successors] + 1 == distance[:, None])[active]
    scores = ref["q"][active]
    optimal = scores >= scores.max(1, keepdims=True) - 1e-8
    if (
        ref["bellman_residual"] > 1e-9
        or distance.max() > ref["horizon"]
        or not best.any(1).all()
        or not np.array_equal(best, optimal)
    ):
        raise ValueError("Reference disagrees with shortest paths or horizon")
    return active, best


def references(cfg):
    env = make_environment("maze-discrete", cfg["goals"][0], **cfg["environment_options"])
    try:
        cells = np.asarray(env.unwrapped._free_cells).tolist()
    finally:
        env.close()
    if len(set(map(tuple, cfg["goals"]))) != len(cfg["goals"]) or any(
        g not in cells for g in cfg["goals"]
    ):
        raise ValueError("Need distinct, valid training destinations")
    refs = []
    for g in cells:
        env = make_environment("maze-discrete", g, **cfg["environment_options"])
        try:
            ref = maze_reference(env, cfg["training"]["gamma"])
        finally:
            env.close()
        if not np.array_equal(ref["states"], cells):
            raise ValueError("State ordering changed across goals")
        active, good = shortest_actions(ref)
        split = (
            "unseen" if g not in cfg["goals"] else ("latest" if g == cfg["goals"][-1] else "prior")
        )
        refs.append((g, split, ref, active, good))
    return refs


def read_models(manifest, case, seed, cfg, final):
    job = next(
        job
        for job in manifest["jobs"]
        if (job["case"], job["seed"], job["task_id"]) == (case, seed, 0)
    )
    path = Path(job["checkpoint"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["provenance"][str(path)]:
        raise ValueError("First checkpoint changed")
    data = torch.load(path, map_location="cpu", weights_only=True)
    if (
        data["seed"] != seed
        or data["mode"] != "sequential"
        or data["task_id"] != 0
        or data["config"]["goals"][0] != cfg["goals"][0]
        or data["config"]["model"] != cfg["model"]
        or not final.uses_projection
    ):
        raise ValueError("Expected matching projected sequential models")
    with preserve_rng_state():
        torch.manual_seed(seed)
        fresh = FactorisedQNetwork(2, 4, **cfg["model"]).eval()
        first = FactorisedQNetwork(2, 4, **cfg["model"]).eval()
    first.load_state_dict(data["network"])
    return (fresh, first, final)


def audit_rows(audit):
    manifest = json.loads((audit / "manifest.json").read_text())
    shared = None
    refs = None
    cache = {}
    for case, seed, cfg, _, net, snap, _, _ in final_cases(audit, CASES):
        protocol = (
            cfg["model"],
            cfg["goals"],
            cfg["environment_options"],
            cfg["training"]["gamma"],
        )
        if shared is None:
            shared = protocol
            refs = references(cfg)
        if shared != protocol:
            raise ValueError("Comparisons must share model, tasks, dynamics and discount")
        for phase, model in zip(STAGES, read_models(manifest, case, seed, cfg, net), strict=True):
            states = refs[0][2]["states"]
            phi = features(model, states, "cpu")
            digest = hashlib.sha256(phi.tobytes()).hexdigest()
            for goal, split, ref, active, good in refs:
                key = (digest, tuple(goal), model.psi_max_norm)
                if key not in cache:
                    cache[key] = optimal_bounds(phi[active], good, model.psi_max_norm)
                scores = (
                    model.q_val_for_argmax_action(
                        torch.as_tensor(states, dtype=torch.float32),
                        torch.tensor(goal, dtype=torch.float32),
                    )
                    .detach()
                    .cpu()
                    .numpy()
                )
                if not np.isfinite(scores).all():
                    raise ValueError("Nonfinite direct predictions")
                policy = scores.argmax(1)
                correct = good[np.arange(len(active)), policy[active]]
                success = successful_starts(ref, policy)
                if correct.all() and not success.all():
                    raise ArithmeticError("An optimal policy failed to reach the goal")
                if phase == "final" and split != "unseen":
                    saved = snap["goals"][cfg["goals"].index(goal)]
                    if not np.allclose(
                        scores[active], saved["q_values"], rtol=1e-5, atol=1e-6
                    ) or not np.isclose(success.mean(), saved["route_success"]):
                        raise ValueError("Final predictions disagree with saved evaluation")
                yield dict(
                    case=case,
                    seed=seed,
                    phase=phase,
                    split=split,
                    x=goal[0],
                    y=goal[1],
                    feature_sha256=digest,
                    starts=len(active),
                    correct=int(correct.sum()),
                    successes=int(success.sum()),
                    exact=int(correct.all()),
                    **cache[key],
                )


def aggregate(rows):
    seeds = sorted({r["seed"] for r in rows})
    for split in ("prior", "unseen", "latest"):
        group = [r for r in rows if r["split"] == split]
        cells = {(r["x"], r["y"]) for r in group}
        keys = {(r["case"], r["seed"], r["phase"], r["x"], r["y"]) for r in group}
        if (
            not group
            or len(keys) != len(group)
            or keys
            != {(c, s, p, x, y) for c, s, p in product(CASES, seeds, STAGES) for x, y in cells}
        ):
            raise ValueError("Expected each common destination once per stage, seed and learner")
        for case, seed, phase in product(CASES, seeds, STAGES):
            q = [r for r in group if (r["case"], r["seed"], r["phase"]) == (case, seed, phase)]
            yield dict(
                case=case,
                seed=seed,
                phase=phase,
                split=split,
                goals=len(q),
                direct_exact=sum(r["exact"] for r in q),
                direct_success=sum(r["successes"] for r in q) / sum(r["starts"] for r in q),
                attainable=sum(r["status"] == "attainable" for r in q),
                excluded=sum(r["status"] == "excluded" for r in q),
                unresolved=sum(r["status"] == "unresolved" for r in q),
            )


@styled
def plot(rows, destination):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(7.2, 3.55))
    for ax, split in zip(axes, ("prior", "unseen"), strict=True):
        for j, (label, phase, key) in enumerate(
            [
                ("Fresh φ", "untrained", "attainable"),
                ("After one task", "first", "attainable"),
                ("Final φ", "final", "attainable"),
                ("Actual final policy", "final", "direct_exact"),
            ]
        ):
            for i, case in enumerate(CASES):
                values = [
                    r[key] / r["goals"]
                    for r in rows
                    if (r["case"], r["phase"], r["split"]) == (case, phase, split)
                ]
                y = i + (j - 1.5) * 0.185
                ax.plot([min(values), max(values)], [y, y], color=COLORS[j], lw=1.1)
                ax.scatter(
                    np.mean(values),
                    y,
                    marker=("o", "^", "D", "s")[j],
                    s=23,
                    color=COLORS[j],
                    label=label if i == 0 else None,
                    zorder=3,
                )
        n = next(r["goals"] for r in rows if r["split"] == split)
        ax.set_title(
            f"{n} " + ("prior goals" if split == "prior" else "untrained destinations"), loc="left"
        )
        ax.set_yticks(range(3), ["Fine-tuning", "Basis K=4", "Random K=4"])
        ax.set_xlim(-0.04, 1.04)
        ax.set_xticks(np.arange(5) / 4)
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis="x", color="#dce2e7", lw=0.6)
    axes[0].invert_yaxis()
    fig.suptitle("Which goals admit optimal actions at every cell?", weight="bold", fontsize=11)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4)
    fig.text(
        0.5,
        0.105,
        "Markers show means. Lines span training seeds. Only the final policy uses the learned goal code.",
        fontsize=7.6,
        ha="center",
    )
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    save_figure(fig, destination)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path, help="Trusted local boundary files only")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with preserve_rng_state(), torch.inference_mode():
        rows = list(audit_rows(args.audit))
    summary = list(aggregate(rows))
    write_rows(rows, args.out / "common-actions.csv")
    write_rows(summary, args.out / "by-seed.csv")
    plot(summary, args.out / "common-actions")


if __name__ == "__main__":
    main()
