"""Finite-grid output drift that a replacement goal code could or could not remove.

Only reads existing actors, critic outputs and feature matrices on CPU. The SVD
is a retrospective geometric diagnostic. No optimiser, environment rollouts or
new model parameters enter training.
"""

import argparse
import hashlib
import json
import warnings
from functools import partial
from pathlib import Path

import numpy as np
import torch
from audit_archive_recovery import final_cases
from plot_matched_dqn import write_rows

from tbtrl.environments.registry import make_environment
from tbtrl.experiments.config import ExperimentConfig
from tbtrl.experiments.figure_style import COLORS, save_figure, styled
from tbtrl.experiments.phi_probe import features
from tbtrl.experiments.runner import _models
from tbtrl.models.dqn import FactorisedQNetwork
from tbtrl.random import preserve_rng_state


def split_drift(design, acquired, current_code, radius=None):
    """Pythagorean decomposition plus optional Euclidean-ball residual floor."""
    a, y, w = [np.asarray(x, dtype=np.float64) for x in (design, acquired, current_code)]
    if (
        a.ndim != 2
        or min(a.shape) < 1
        or y.shape != (len(a),)
        or w.shape != (a.shape[1],)
        or not all(np.isfinite(x).all() for x in (a, y, w))
    ):
        raise ValueError("Need a finite output-by-feature matrix and compatible vectors")
    if radius is not None:
        if not np.isfinite(radius) or radius <= 0 or np.linalg.norm(w) > radius * (1 + 1e-6):
            raise ValueError("Invalid radius or current task code outside its declared ball")
        # Permit only float32 roundoff in the original checkpoint projection.
        w = w / max(1, np.linalg.norm(w) / radius)
    u, s, _ = np.linalg.svd(a, full_matrices=False)
    keep = s > max(a.shape) * np.finfo(float).eps * s[0]
    u, s = u[:, keep], s[keep]
    coords = u.T @ y
    now = a @ w
    residual = y - u @ coords
    outside = float(residual @ residual)
    inside = float(np.square(u @ coords - now).sum())
    drift = float(np.square(y - now).sum())
    if not np.allclose(u @ (u.T @ now), now, atol=1e-11, rtol=1e-10):
        raise ArithmeticError("Current output lies outside retained column space")
    if not np.isclose(outside + inside, drift, rtol=1e-9, atol=1e-13):
        raise ArithmeticError("Drift does not split orthogonally")
    norm = float(np.linalg.norm(coords / s))
    floor = outside
    if radius is not None and norm > radius:
        # Solve ||diag(s/(s²+lambda)) U^T y||=R via monotone bisection.
        numer = s * coords
        lower, upper = 0.0, np.linalg.norm(numer) / radius
        for _ in range(90):
            middle = (lower + upper) / 2
            if np.linalg.norm(numer / (s * s + middle)) > radius:
                lower = middle
            else:
                upper = middle
        floor += float(np.square(coords * upper / (s * s + upper)).sum())
    if floor > drift + 1e-10 * max(1, drift):
        raise ArithmeticError("The actual task vector beats the computed optimum")
    return dict(
        outputs=len(y),
        latent=len(w),
        rank=len(s),
        radius=radius,
        original_energy=float(y @ y),
        drift=drift,
        outside=outside,
        inside=inside,
        norm_cost=floor - outside,
        residual_floor=floor,
        readout_room=max(0.0, drift - floor),
        min_norm=norm,
        current_norm=float(np.linalg.norm(w)),
    )


def margin_bounds(phi, chosen, radius, threshold=1e-5):
    """Primal and dual witnesses for retaining all preferred actions with one vector.

    The box LP is a way to *find* witnesses. Both returned bounds are evaluated
    directly for the Euclidean ball, including the dual's residual norm.
    """
    x, chosen = np.asarray(phi, dtype=float), np.asarray(chosen)
    if (
        x.ndim != 3
        or min(x.shape) < 1
        or x.shape[1] < 2
        or not np.isfinite(x).all()
        or chosen.shape != (len(x),)
        or not np.issubdtype(chosen.dtype, np.integer)
        or (chosen < 0).any()
        or (chosen >= x.shape[1]).any()
        or not np.isfinite(radius)
        or not np.isfinite(threshold)
        or min(radius, threshold) <= 0
    ):
        raise ValueError("Need a finite design, one selected action per cell and positive bounds")
    n, k, _ = x.shape
    rows = np.arange(n)
    gaps = (x[rows, chosen][:, None] - x)[np.arange(k)[None, :] != chosen[:, None]]
    witness, result = gap_witness(gaps, radius, threshold)
    if result["status"] == "attainable" and not np.array_equal(
        (x.astype(np.float32) @ witness.astype(np.float32)).argmax(axis=1), chosen
    ):
        raise ArithmeticError("Positive certificate did not reproduce choices in float32")
    return result


def gap_witness(gaps, radius, threshold):
    """Bound the best minimum gap attainable by one vector on the given rows."""
    from scipy.optimize import OptimizeWarning, linprog, minimize

    gaps = np.asarray(gaps, dtype=np.float64)
    if (
        gaps.ndim != 2
        or min(gaps.shape) < 1
        or not np.isfinite(gaps).all()
        or not np.isfinite([radius, threshold]).all()
        or min(radius, threshold) <= 0
    ):
        raise ValueError("Need finite gap rows and positive bounds")
    d = gaps.shape[1]
    # HiGHS accepts the one-thread option directly. SciPy warns that it
    # forwards it. Suppress only that message to keep the laptop limit.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message="Unrecognized options detected.*threads.*", category=OptimizeWarning
        )
        lp = linprog(
            np.r_[np.zeros(d), -1.0],
            A_ub=np.c_[-gaps, np.ones(len(gaps))],
            b_ub=np.zeros(len(gaps)),
            bounds=[(-1.0, 1.0)] * d + [(None, None)],
            method="highs-ds",
            options={
                "threads": 1,
                "primal_feasibility_tolerance": 1e-9,
                "dual_feasibility_tolerance": 1e-9,
            },
        )
    if not lp.success:
        raise ArithmeticError(lp.message)
    direction = lp.x[:-1]
    norm = np.linalg.norm(direction)
    witness = direction * (radius / norm) if norm else np.zeros_like(direction)
    lower = max(0.0, float(np.min(gaps @ witness)))
    simplex = np.maximum(0.0, -lp.ineqlin.marginals)
    if not np.isfinite(simplex).all() or simplex.sum() <= 0:
        raise ArithmeticError("No dual simplex witness")
    simplex /= simplex.sum()
    upper = float(radius * np.linalg.norm(simplex @ gaps))
    if lower < threshold <= upper:
        # A box maximiser can waste L2 norm. For inconclusive cases seek
        # the minimum-norm point satisfying the fixed margin. Never use a
        # solver status as a certificate. Recheck both witnesses directly.
        result = minimize(
            lambda w: 0.5 * (w @ w),
            witness,
            jac=lambda w: w,
            constraints=dict(type="ineq", fun=lambda w: gaps @ w - threshold, jac=lambda w: gaps),
            method="SLSQP",
            options=dict(ftol=1e-12, maxiter=200),
        )
        length = np.linalg.norm(result.x)
        if np.isfinite(length) and length > 0:
            candidate = result.x * (radius / length)
            margin = float(np.min(gaps @ candidate))
            if margin > lower:
                witness, lower = candidate, margin
        if hasattr(result, "multipliers"):
            weights = np.maximum(0.0, result.multipliers)
            if np.isfinite(weights.sum()) and weights.sum() > 0:
                weights /= weights.sum()
                refined = float(radius * np.linalg.norm(weights @ gaps))
                if refined < upper:
                    simplex, upper = weights, refined
    if lower > upper + 1e-10:
        raise ArithmeticError("Inconsistent margin bounds")
    outcome = (
        "attainable" if lower >= threshold else ("excluded" if upper < threshold else "unresolved")
    )
    return witness, dict(
        lower=lower,
        upper=upper,
        threshold=threshold,
        status=outcome,
        supporting_constraints=int((simplex > 1e-10).sum()),
    )


def dqn(audit, margins=None):
    manifest = json.loads((audit / "manifest.json").read_text())
    for case, seed, cfg, _, net, snapshot, _, _ in final_cases(
        audit, ["basis-k4", "random-k4", "fine-tuning"]
    ):
        folder = audit / case / f"seed_{seed}"
        if margins is not None:
            with preserve_rng_state():
                torch.manual_seed(seed)
                random_net = FactorisedQNetwork(2, 4, **cfg["model"]).eval()
        for i, entry in enumerate(snapshot["goals"][:-1]):
            earlier = json.loads((folder / f"task_{i}.json").read_text())
            old = earlier["goals"][i]
            if (
                earlier["job"]["task_id"] != i
                or earlier["job"]["seed"] != seed
                or earlier["job"]["case"] != case
                or old["goal"] != cfg["goals"][i]
                or entry["goal"] != old["goal"]
                or entry["states"] != old["states"]
            ):
                raise ValueError("Acquisition and final DQN cells differ")
            original = np.array(old["q_values"], dtype=float)
            states = np.array(entry["states"], dtype=np.float32)
            code = (
                net.encode_goal(torch.tensor(entry["goal"], dtype=torch.float32))
                .detach()
                .cpu()
                .numpy()
                .astype(float)
            )
            a = features(net, states, "cpu")
            if not np.allclose(a @ code, entry["q_values"], rtol=1e-5, atol=1e-6):
                raise ValueError("Final DQN score reconstruction mismatch")
            if margins is not None:
                job = earlier["job"]
                path = Path(job["checkpoint"])
                if (
                    job not in manifest["jobs"]
                    or hashlib.sha256(path.read_bytes()).hexdigest()
                    != manifest["provenance"][str(path)]
                    or not net.uses_projection
                ):
                    raise ValueError("Need a verified projected acquisition checkpoint")
                initial = FactorisedQNetwork(2, 4, **cfg["model"]).eval()
                data = torch.load(path, map_location="cpu", weights_only=True)
                initial.load_state_dict(data["network"])
                acquired = features(initial, states, "cpu")
                old_code = (
                    initial.encode_goal(torch.tensor(entry["goal"], dtype=torch.float32))
                    .detach()
                    .cpu()
                    .numpy()
                    .astype(float)
                )
                if not np.allclose(acquired @ old_code, original, rtol=1e-5, atol=1e-6):
                    raise ValueError("Acquired DQN score reconstruction mismatch")
                if i == 0:
                    first = initial
                designs = [("acquired", acquired), ("final", a)]
                if i > 0:
                    designs.extend(
                        [
                            ("untrained", features(random_net, states, "cpu")),
                            ("first", features(first, states, "cpu")),
                        ]
                    )
                for phase, x in designs:
                    margins.append(
                        dict(
                            case=case,
                            seed=seed,
                            goal_id=i,
                            phase=phase,
                            changed_cells=int(
                                np.sum(
                                    original.argmax(1) != np.asarray(entry["q_values"]).argmax(1)
                                )
                            )
                            if phase == "final"
                            else (0 if phase == "acquired" else None),
                            acquired_success=old["route_success"],
                            final_success=entry["route_success"],
                            **margin_bounds(x, original.argmax(1), net.psi_max_norm),
                        )
                    )
            for metric in ("all_scores", "action_contrasts"):
                x, y = a, original
                if metric == "action_contrasts":
                    x = a - a.mean(axis=1, keepdims=True)
                    y = original - original.mean(axis=1, keepdims=True)
                stats = split_drift(
                    x.reshape(-1, len(code)),
                    y.ravel(),
                    code,
                    net.psi_max_norm if net.uses_projection else None,
                )
                yield dict(
                    case=case,
                    seed=seed,
                    goal_id=i,
                    metric=metric,
                    reference_sha256=hashlib.sha256(
                        (folder / f"task_{i}.json").read_bytes()
                    ).hexdigest(),
                    **stats,
                )


def sac(source, seeds):
    cfg = ExperimentConfig(
        **json.loads((source / "manifest.json").read_text())["config"]
    ).validate()
    if (
        cfg.environment != "maze-continuous"
        or cfg.algorithm != "sac"
        or cfg.actor_type != "factorised"
        or not set(seeds) <= set(cfg.seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Need distinct factorised Maze SAC seeds")
    factory = partial(make_environment, cfg.environment, **cfg.environment_options)
    actor, _, _ = _models(cfg, factory, "cpu")
    actor.eval()
    for seed in seeds:
        targets = []
        for i, g in enumerate(cfg.goals):
            path = source / f"seed_{seed}/sequential/task_{i}/checkpoint.pt"
            data = torch.load(path, map_location="cpu", weights_only=True)
            config = data["config"]
            if (
                (data["mode"], data["seed"], data["task_id"]) != ("sequential", seed, i)
                or config["goals"][: i + 1] != cfg.goals[: i + 1]
                or config["environment_options"] != cfg.environment_options
                or config["training"].get("normalize_state_inputs")
                or config["training"].get("normalize_goal_inputs")
            ):
                raise ValueError("Expected matching unnormalised actor")
            actor.load_state_dict(data["actor"])
            if i == len(cfg.goals) - 1:
                break
            env = factory(goal=g)
            try:
                cells = np.asarray(env.unwrapped._free_cells, dtype=np.float32) + 0.5
                states = torch.from_numpy(
                    cells[np.linalg.norm(cells - g, axis=1) > env.goal_radius]
                )
            finally:
                env.close()
            goal = torch.tensor(g, dtype=torch.float32).view(1, -1)
            mean, _ = actor(states, goal.expand(len(states), -1))
            targets.append(
                (
                    states,
                    goal,
                    mean.detach().cpu().numpy().astype(float),
                    hashlib.sha256(path.read_bytes()).hexdigest(),
                )
            )
        for i, (states, goal, earlier, digest) in enumerate(targets):
            phi = actor.state_factors(states)[0].detach().cpu().numpy().astype(float)
            code = actor.goal_factors(goal)[0].detach().cpu().numpy().astype(float)
            final = actor(states, goal.expand(len(states), -1))[0].detach().cpu().numpy()
            if not np.allclose(phi @ code, final, rtol=1e-5, atol=2e-6):
                raise ValueError("Final actor mean reconstruction mismatch")
            yield dict(
                case="SAC",
                seed=seed,
                goal_id=i,
                metric="actor_mean",
                reference_sha256=digest,
                **split_drift(phi.reshape(-1, len(code)), earlier.ravel(), code),
            )


def aggregate(rows):
    keys = sorted({(r["case"], r["seed"], r["metric"]) for r in rows})
    for case, seed, metric in keys:
        group = [r for r in rows if (r["case"], r["seed"], r["metric"]) == (case, seed, metric)]
        if sorted(r["goal_id"] for r in group) != list(range(len(group))):
            raise ValueError("Missing or duplicate old goals")
        energy = sum(r["original_energy"] for r in group)
        total = sum(r["drift"] for r in group)
        if total <= 0 or energy <= 0:
            raise ValueError("No drift or acquisition signal to normalise")
        yield dict(
            case=case,
            seed=seed,
            metric=metric,
            goals=len(group),
            relative_drift=total / energy,
            **{
                key: sum(r[key] for r in group) / total
                for key in ("outside", "norm_cost", "readout_room")
            },
        )


@styled
def plot(rows, destination):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.7), gridspec_kw={"width_ratios": [3, 3, 1.5]})
    for ax, metric, label in zip(
        axes,
        ("all_scores", "action_contrasts", "actor_mean"),
        ("DQN · scores", "DQN · centred", "SAC · μ"),
        strict=True,
    ):
        values = sorted(
            [r for r in rows if r["metric"] == metric], key=lambda r: (r["case"], r["seed"])
        )
        offset = np.zeros(len(values))
        for key, name, color in [
            ("outside", "Outside final span", COLORS[1]),
            ("norm_cost", "Radius cost", COLORS[4]),
            ("readout_room", "Within reach of a new vector", COLORS[0]),
        ]:
            x = np.asarray([r[key] for r in values])
            ax.barh(np.arange(len(values)), x, left=offset, label=name, color=color, height=0.65)
            offset += x
        ax.set_title(label)
        tags = {"basis-k4": "Basis", "fine-tuning": "FT", "random-k4": "Random", "SAC": "SAC"}
        ax.set_yticks(
            np.arange(len(values)),
            [f"{tags[r['case']]} {r['seed']}" if ax is axes[0] else str(r["seed"]) for r in values],
        )
        ax.invert_yaxis()
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1] if ax is not axes[2] else [0, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
    fig.suptitle(
        "How much squared drift could a new task vector remove?", fontsize=11, weight="bold"
    )
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save_figure(fig, destination)
    plt.close(fig)


@styled
def plot_margins(rows, destination):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    cases = ["fine-tuning", "basis-k4", "random-k4"]
    seeds = sorted({r["seed"] for r in rows})
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.1), sharey=True)
    for ax, case, title in zip(
        axes, cases, ("Fine-tuning", "Basis K=4", "Random K=4"), strict=True
    ):
        y = np.arange(len(seeds))
        for i, (name, measure) in enumerate(
            [
                ("Current code", lambda r: r["phase"] == "final" and r["changed_cells"] == 0),
                (
                    "New code · final features",
                    lambda r: r["phase"] == "final" and r["status"] == "attainable",
                ),
                (
                    "New code · original features",
                    lambda r: r["phase"] == "acquired" and r["status"] == "attainable",
                ),
            ]
        ):
            shares = []
            for seed in seeds:
                group = [r for r in rows if r["case"] == case and r["seed"] == seed]
                n = sum(r["phase"] == "final" for r in group)
                shares.append(sum(map(measure, group)) / n)
            ax.scatter(
                shares,
                y + (i - 1) * 0.17,
                label=name,
                marker=("o", "D", "^")[i],
                s=22,
                color=COLORS[i],
            )
        ax.set_title(title)
        ax.set_yticks(y, [f"Seed {s}" for s in seeds])
        ax.set_xlim(-0.05, 1.05)
        ax.set_xticks([0, 0.5, 1])
        ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.grid(axis="x", color="#dce2e7", lw=0.6)
    axes[0].invert_yaxis()
    fig.suptitle("Share of old goals matching every acquired action", fontsize=11, weight="bold")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=3)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    save_figure(fig, destination)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dqn-audit", type=Path, required=True, help="Trusted local replay boundaries only."
    )
    parser.add_argument("--sac-source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--margins", action="store_true", help="Include optional SciPy choice-feasibility bounds"
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    margins = [] if args.margins else None
    with preserve_rng_state(), torch.inference_mode():
        rows = [*dqn(args.dqn_audit, margins), *sac(args.sac_source, [42, 43])]
    if margins is not None:
        write_rows(margins, args.out / "margins.csv")
        plot_margins(margins, args.out / "margins")
    summary = list(aggregate(rows))
    write_rows(rows, args.out / "drift.csv")
    write_rows(summary, args.out / "fractions.csv")
    plot(summary, args.out / "drift")


if __name__ == "__main__":
    main()
