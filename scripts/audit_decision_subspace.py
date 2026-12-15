"""Offline test of whether preserving the leading decision directions is sufficient.

Only already-revealed goals enter the decomposition. The original oracle action
sets are used for scoring only. A rank-k linear subspace can use mixtures of
all tasks, so this is a diagnostic, never an executable k-task replay selector.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean

import numpy as np
import torch

from tbtrl.experiments.figure_style import COLORS, save_figure, styled
from tbtrl.models.dqn import FactorisedQNetwork


def aligned_scores(before, after):
    """Keep only cells that are valid nonterminal states for every earlier goal."""
    old = before["goals"]
    new = after["goals"][: len(old)]
    if len(after["goals"]) != len(old) + 1:
        raise ValueError("Expected one task switch")
    common = sorted(set.intersection(*[set(map(tuple, g["states"])) for g in old]))
    if not common:
        raise ValueError("No shared states")
    previous, current, masks = [], [], []
    for i, (a, b) in enumerate(zip(old, new, strict=True)):
        if a["goal_id"] != i or b["goal_id"] != i or a["goal"] != b["goal"]:
            raise ValueError("Goal order changed")

        def gather(row, field):
            indices = {tuple(s): j for j, s in enumerate(row["states"])}
            if len(indices) != len(row["states"]):
                raise ValueError("Repeated state in audit")
            return np.asarray([row[field][indices[s]] for s in common])

        previous.append(gather(a, "q_values"))
        current.append(gather(b, "q_values"))
        masks.append(gather(a, "oracle_optimal_actions"))
        if not np.array_equal(masks[-1], gather(b, "oracle_optimal_actions")):
            raise ValueError("The oracle changed across tasks")
    return np.asarray(previous, dtype=float), np.asarray(current, dtype=float), np.asarray(masks)


def decision_curve(q0, q1, optimal):
    """Split the change in action-centred scores along the original left singular vectors."""
    if (
        q0.ndim != 3
        or q1.shape != q0.shape
        or optimal.shape != q0.shape
        or optimal.dtype != bool
        or not optimal.any(-1).all()
        or not np.isfinite(q0).all()
        or not np.isfinite(q1).all()
    ):
        raise ValueError("Expected matching finite goal x state x action arrays and valid masks")
    goals, states, _ = q0.shape
    d0 = q0 - q0.mean(axis=2, keepdims=True)
    d1 = q1 - q1.mean(axis=2, keepdims=True)
    delta = d1 - d0
    u, s, _ = np.linalg.svd(d0.reshape(goals, -1), full_matrices=False)
    energy = float(s @ s)
    if not energy:
        raise ValueError("The original task scores have no action contrast")
    # The checkpoint scores were computed in float32. Never "restore" arbitrary
    # singular vectors from a numerically null direction in the original task set.
    tol = max(goals, states * q0.shape[2]) * np.finfo(np.float32).eps * s[0]
    rank = int((s > tol).sum())
    drift_energy = float(np.square(delta).sum())

    def correct(q):
        return np.take_along_axis(optimal, q.argmax(-1)[..., None], axis=-1)[..., 0]

    correct0 = correct(q0)
    valid = correct0 & ~optimal.all(-1)
    margin = q0.max(-1) - np.where(optimal, -np.inf, q0).max(-1)
    if not valid.any():
        raise ValueError("No initially correct decisions with a suboptimal alternative")

    def score(q, change):
        lost = valid & ~correct(q)
        bound = np.sqrt(2) * np.linalg.norm(change, axis=-1)
        certified = valid & (margin > bound + 1e-12)
        if np.any(lost & certified):
            raise ArithmeticError("A certified decision became incorrect")
        return int(lost.sum()), int(certified.sum())

    observed, _ = score(q1, delta)
    rows = []
    for requested in range(goals + 1):
        k = min(requested, rank)
        basis = u[:, :k]
        head = (basis @ (basis.T @ delta.reshape(goals, -1))).reshape(q0.shape)
        if k == goals:
            head = delta.copy()
        tail = delta - head
        if not np.isclose(np.square(head).sum() + np.square(tail).sum(), drift_energy):
            raise ArithmeticError("Projection did not conserve drift energy")
        # Use original raw scores at the exact endpoints to preserve argmax tie behaviour.
        keep_top, certified = score(q1 if k == 0 else q0 + tail, tail)
        keep_tail, _ = score(q1 if k == goals else q0 + head, head)
        rows.append(
            dict(
                rank=requested,
                retained_rank=k,
                numerical_rank=rank,
                goals=goals,
                states=states,
                eligible=int(valid.sum()),
                original_energy=float(s[:k] @ s[:k] / energy),
                drift_energy=float(np.square(head).sum() / drift_energy) if drift_energy else None,
                observed_losses=observed,
                losses_if_top_restored=keep_top,
                losses_if_tail_restored=keep_tail,
                certified_if_top_restored=certified,
            )
        )
    return rows


def rank_agreement(target, distances):
    """Spearman correlation with midranks. Constant profiles have no defined rank."""

    def ranks(values):
        _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
        mid = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
        return mid - mid.mean()

    x, y = ranks(target), ranks(distances)
    scale = np.linalg.norm(x) * np.linalg.norm(y)
    return float(x @ y / scale) if scale else None


def similarity_metrics(goals, untrained, encoded, q, optimal):
    """Compare earlier-goal distances to disagreement of optimal action sets."""
    n = len(q)
    i, j = np.triu_indices(n, 1)
    union = (optimal[i] | optimal[j]).sum(axis=-1)
    intersection = (optimal[i] & optimal[j]).sum(axis=-1)
    disagreement = (1 - intersection / union).mean(axis=-1).round(12)
    contrast = (q - q.mean(axis=-1, keepdims=True)).reshape(n, -1)
    # For a fixed anchor, which of two equidistant goals behaves more similarly?
    # Construct triples only from pairs that share that anchor.
    g = np.asarray(goals[:n], dtype=float)
    xy = np.linalg.norm(g[i] - g[j], axis=-1)
    a, b = np.triu_indices(len(i), 1)
    triples = (
        ((i[a] == i[b]) | (j[a] == i[b]) | (j[a] == j[b]))
        & (xy[a] == xy[b])
        & (disagreement[a] != disagreement[b])
    )
    a, b = a[triples], b[triples]
    desired = np.sign(disagreement[a] - disagreement[b])
    metrics = {"equidistant_triples": len(a)}
    for name, values in [
        ("coordinates", goals),
        ("random_psi", untrained),
        ("psi", encoded),
        ("contrast", contrast),
    ]:
        values = np.asarray(values[:n], dtype=float)
        if name in ("random_psi", "psi"):
            raw = np.linalg.norm(values[i] - values[j], axis=-1)
            metrics[f"rho_{name}_l2"] = rank_agreement(disagreement, raw)
            agreement = desired * np.sign(raw[a] - raw[b])
            metrics[f"equidistant_{name}_l2"] = (
                float((1 + agreement.mean()) / 2) if len(a) else None
            )
        if name != "coordinates":
            norms = np.linalg.norm(values, axis=1, keepdims=True)
            if np.any(norms == 0):
                metrics[f"rho_{name}"] = None
                continue
            values = values / norms
        distances = np.linalg.norm(values[i] - values[j], axis=-1)
        metrics[f"rho_{name}"] = rank_agreement(disagreement, distances)
    return metrics


@torch.no_grad()
def goal_health(job, provenance, scores, optimal):
    """Diagnose exact collisions and inactive hidden features on observed descriptors."""
    path = Path(job["checkpoint"])
    if hashlib.sha256(path.read_bytes()).hexdigest() != provenance[str(path)]:
        raise ValueError(f"Checkpoint has changed since audit: {path}")
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (
        saved["seed"] != job["seed"]
        or saved["task_id"] != job["task_id"]
        or saved["mode"] != "sequential"
    ):
        raise ValueError("Mismatched sequential checkpoint")
    goals = torch.tensor(saved["config"]["goals"][: job["task_id"] + 1], dtype=torch.float32)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(job["seed"])
        net = FactorisedQNetwork(2, 4, **saved["config"]["model"])
        untrained = net.encode_goal(goals)
    net.load_state_dict(saved["network"])
    hidden = net.goal_encoder[:-1](goals)
    encoded = net.encode_goal(goals)
    if not torch.isfinite(encoded).all():
        raise ValueError("Non-finite goal embedding")
    return dict(
        unique_psi=len(torch.unique(encoded, dim=0)),
        zero_hidden_goals=int((hidden.count_nonzero(dim=1) == 0).sum()),
        active_hidden_units=int((hidden != 0).any(dim=0).sum()),
        **similarity_metrics(goals, untrained, encoded, scores, optimal),
    )


def last_switches(root):
    manifest = json.loads((root / "manifest.json").read_text())
    groups = {}
    for job in manifest["jobs"]:
        groups.setdefault((job["case"], job["seed"]), []).append(job)
    for (case, seed), jobs in sorted(groups.items()):
        if [j["task_id"] for j in jobs] != list(range(len(jobs))) or len(jobs) < 2:
            raise ValueError("Incomplete sequence")
        pair = []
        for job in jobs[-2:]:
            path = Path(job["checkpoint"])
            if hashlib.sha256(path.read_bytes()).hexdigest() != manifest["provenance"][str(path)]:
                raise ValueError(f"Stale checkpoint audit at {path}")
            snapshot = json.loads(
                (root / case / f"seed_{seed}" / f"task_{job['task_id']}.json").read_text()
            )
            if snapshot["job"] != job or len(snapshot["goals"]) != job["task_id"] + 1:
                raise ValueError("Inconsistent checkpoint audit")
            pair.append(snapshot)
        yield jobs[-1], manifest["provenance"], aligned_scores(*pair)


def audit(root):
    rows = []
    for job, provenance, (previous, current, optimal) in last_switches(root):
        health = goal_health(job, provenance, current, optimal)
        for row in decision_curve(previous, current, optimal):
            rows.append(dict(case=job["case"], seed=job["seed"], **row, **health))
    return rows


@styled
def plot(rows, output):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.45))
    for color, name in zip(COLORS, sorted({r["case"] for r in rows})):
        case = [r for r in rows if r["case"] == name]
        by_seed = [
            [r for r in case if r["seed"] == seed] for seed in sorted({r["seed"] for r in case})
        ]
        ranks = [r["rank"] for r in by_seed[0]]
        for i, ax in enumerate(axes):
            values = np.asarray(
                [
                    [
                        r["original_energy"]
                        if i == 0
                        else r["losses_if_top_restored"] / r["eligible"]
                        for r in seed
                    ]
                    for seed in by_seed
                ]
            )
            ax.plot(ranks, values.T, color=color, alpha=0.2, lw=0.8)
            ax.plot(ranks, values.mean(0), color=color, marker="o", markersize=3, label=name)
    for ax, title in zip(
        axes, ("Initial contrast energy captured", "Wrong turns after restoring top ranks")
    ):
        ax.axvline(4, color="#596674", lw=0.9, ls="--")
        ax.set_title(title)
        ax.set_xlabel("Maximum retained rank")
        ax.yaxis.set_major_formatter(PercentFormatter(1, 0))
        ax.set_ylim(bottom=0)
        ax.grid(axis="y", alpha=0.2)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=3,
        bbox_to_anchor=(0.5, 0.055),
    )
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    fig.text(
        0.5,
        0.025,
        "Final task switch   ·   Thin lines show seeds   ·   Thick lines show means   ·   Dashed line marks rank 4",
        ha="center",
        fontsize=7.5,
    )
    save_figure(fig, output)
    plt.close(fig)


def main():
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = audit(args.audit)
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "decision-subspace"
    with path.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for case in sorted({r["case"] for r in rows}):
        group = [r for r in rows if r["case"] == case and r["rank"] == 4]
        if group:
            print(
                case,
                mean(r["original_energy"] for r in group),
                {
                    k: mean(r[k] / r["eligible"] for r in group)
                    for k in (
                        "observed_losses",
                        "losses_if_top_restored",
                        "losses_if_tail_restored",
                    )
                },
            )
    plot(rows, path)


if __name__ == "__main__":
    main()
