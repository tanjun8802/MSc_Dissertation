"""Test the geometric restrictions of a unit-ball DQN on a deterministic goal graph.

Privileged offline diagnostic. The target graph and its spectra are never read
by the trainer or the arrival-based decoder.
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from audit_archive_recovery import final_cases
from audit_decision_subspace import rank_agreement
from audit_optimal_actions import references
from plot_matched_dqn import write_rows
from probe_terminal_readout import (
    CASES,
    arriving,
    check_config,
    descriptor,
    distinct_moves,
    terminal_code,
)

from tbtrl.experiments.figure_style import save_figure, styled
from tbtrl.random import preserve_rng_state


def distances(successors):
    """All-pairs shortest paths, counting only transitions between different cells."""
    nxt = np.asarray(successors)
    if (
        nxt.ndim != 2
        or len(nxt) < 3
        or not nxt.shape[1]
        or not np.issubdtype(nxt.dtype, np.integer)
        or nxt.min() < 0
        or nxt.max() >= len(nxt)
    ):
        raise ValueError("Need a finite graph with at least three states")
    n = len(nxt)
    d = np.full((n, n), n, dtype=int)
    d[np.arange(n)[:, None], nxt] = 1
    np.fill_diagonal(d, 0)
    if not np.array_equal(d, d.T):
        raise ValueError("Requires reversible moves between states")
    for j in range(n):
        d = np.minimum(d, d[:, j, None] + d[None, j, :])
    if d.max() >= n:
        raise ValueError("Unreachable state pair")
    return d


def ideal_scores(successors, kernel, wall_penalty):
    state = np.arange(len(kernel))[:, None]
    successors = np.asarray(successors)
    return kernel[successors] + wall_penalty * (successors == state)[..., None]


def minimum_norm(gram, targets, tol=1e-10):
    """Find minimum norm of a feature with specified dot products, or infinity."""
    eigenvalues, vectors = np.linalg.eigh(gram)
    keep = eigenvalues > tol
    coeff = vectors.T @ targets
    if eigenvalues.min() < -tol or np.linalg.norm(coeff[~keep]) > tol:
        return np.inf
    return float(np.sqrt(np.sum(coeff[keep] ** 2 / eigenvalues[keep])))


def error_floor(delta):
    """Invert delta <= epsilon + sqrt(2 epsilon), without cancellation."""
    return 0.5 * (2 * delta / (np.sqrt(1 + 2 * delta) + 1)) ** 2


def completion_floor(gram, scores):
    """A necessary PSD condition even with approximate predictions.

    The additional diagonal can be padded up to one without harming PSD.
    For a unit eigenvector v, entrywise perturbation delta changes the
    quadratic form by at most delta * ||v||_1^2.
    """
    block = np.block([[gram, scores[:, None]], [scores[None, :], np.ones((1, 1))]])
    eig, vectors = np.linalg.eigh(block)
    delta = max(0.0, -eig[0]) / np.abs(vectors[:, 0]).sum() ** 2
    return float(error_floor(delta))


def separation_floor(pair_dot, ceiling):
    """Tight minimax error for the two scores (1, pair_dot) on one incoming move.

    Upper bound each convex combination by the length of the same combination
    of two unit vectors of cosine ceiling. The optimal weight is interior if
    pair_dot > ceiling. Rationalise the difference to avoid cancellation.
    """
    if not 0 <= ceiling < 1 or not 0 <= pair_dot <= 1:
        raise ValueError("Expected a nonnegative cosine ceiling < 1 and a score in [0, 1]")
    if pair_dot <= ceiling:
        return 0.0
    scale = (1 - pair_dot) ** 2 / (2 * (1 - ceiling))
    projection = np.sqrt((1 + ceiling) / 2 * (1 - scale))
    return float((pair_dot - ceiling) ** 2 / ((1 - ceiling) * (1 + pair_dot + 2 * projection)))


def feasibility(successors, gamma, goals, dimension, wall_penalty=-0.1, *, separation=None):
    """Exact factorisation test with one free unit-ball vector per state-action.

    A code for a move into a target must equal the corresponding goal code.
    Other rows use minimum-norm completion against the constrained goals only.
    """
    d = distances(successors)
    targets = np.asarray(goals)
    if (
        targets.ndim != 1
        or not len(targets)
        or len(set(targets)) != len(targets)
        or not np.issubdtype(targets.dtype, np.integer)
        or min(targets) < 0
        or max(targets) >= len(d)
        or not 0 < gamma < 1
        or not np.isfinite(wall_penalty)
        or wall_penalty > 0
        or type(dimension) is not int
        or dimension < 1
        or (separation is not None and not 0 <= separation < 1)
    ):
        raise ValueError("Invalid goal graph, latent dimension or reward")
    kernel = gamma**d
    gram = kernel[np.ix_(targets, targets)]
    eig = np.linalg.eigvalsh(gram)
    rank = int((eig > 1e-10).sum())
    psd = eig.min() >= -1e-10
    # Best Frobenius residual to a PSD matrix of rank at most dimension.
    correction = eig.copy()
    correction[-dimension:] = np.minimum(0.0, correction[-dimension:])
    spectral_error = float(np.linalg.norm(correction))
    eps_floor = error_floor(spectral_error / len(targets))
    off_diagonal = gram[np.triu_indices(len(targets), 1)]
    completion = 0.0
    maxima = [0.0, 0.0]
    violations = [0, 0]
    target_set = set(targets)
    if psd:
        q = ideal_scores(successors, kernel, wall_penalty)
        for s, neighbours in enumerate(successors):
            active = targets[targets != s]
            if not len(active):
                continue
            for a, x in enumerate(neighbours):
                if x != s and x in target_set:
                    continue
                which = int(x == s)
                subgram = kernel[np.ix_(active, active)]
                row = q[s, a, active]
                norm = minimum_norm(subgram, row)
                if norm > 1 + 1e-9:
                    completion = max(completion, completion_floor(subgram, row))
                maxima[which] = max(maxima[which], norm)
                violations[which] += int(norm > 1 + 1e-9)
    return dict(
        goals=len(goals),
        dimension=dimension,
        min_eigenvalue=float(eig.min()),
        psd=bool(psd),
        positive_rank=rank,
        spectral_error=spectral_error,
        uniform_error_floor=max(eps_floor, completion),
        min_pair_dot=float(off_diagonal.min()) if len(off_diagonal) else None,
        max_pair_dot=float(off_diagonal.max()) if len(off_diagonal) else None,
        separation_target=separation,
        min_error_if_one_pair_separated=(
            separation_floor(off_diagonal.min(), separation)
            if len(off_diagonal) and separation is not None
            else None
        ),
        move_max_norm=maxima[0] if psd else None,
        wall_max_norm=maxima[1] if psd else None,
        move_violations=violations[0] if psd else None,
        wall_violations=violations[1] if psd else None,
        exact=bool(psd and rank <= dimension and not any(violations)),
    )


def verify_graph(cfg):
    options = cfg["environment_options"]
    gamma = cfg["training"]["gamma"]
    if (
        options["step_reward"] != 0
        or options["wall_penalty"] > 0
        or options["goal_reward"] != 1
        or not cfg["training"]["bootstrap_on_truncation"]
    ):
        raise ValueError("Requires zero step reward, nonpositive wall penalty and unit success")
    refs = references(cfg)
    first = refs[0][2]
    d = distances(first["successors"])
    kernel = gamma**d
    expected = ideal_scores(first["successors"], kernel, options["wall_penalty"])
    for j, (_, _, ref, active, _) in enumerate(refs):
        if (
            ref["goal_index"] != j
            or not np.array_equal(first["successors"], ref["successors"])
            or not np.allclose(expected[active, :, j], ref["q"][active], atol=1e-10, rtol=0)
        ):
            raise ValueError("Graph formula disagrees with the environment's Bellman solution")
    lookup = {tuple(x): i for i, x in enumerate(first["states"])}
    trained = [lookup[tuple(g)] for g in cfg["goals"]]
    return first["states"], first["successors"], d, kernel, trained


def agreement(kernel, dist, actual, indices, states):
    i, j = np.triu_indices(len(indices), 1)
    a, b = indices[i], indices[j]
    error = actual[a, b] - kernel[a, b]
    return dict(
        pairs=len(i),
        rmse=float(np.sqrt(np.mean(error**2))),
        max_error=float(np.abs(error).max()),
        spearman=rank_agreement(dist[a, b], -actual[a, b]),
        coordinate_spearman=rank_agreement(dist[a, b], np.square(states[a] - states[b]).sum(1)),
        norm_error=float(np.mean(np.abs(1 - actual[indices, indices]))),
    )


def audit(root):
    constraints, stats = [], []
    matrices = {}
    common = None
    for case, seed, cfg, _, model, _, _, archive in final_cases(root, CASES):
        check_config(model, cfg)
        separation = cfg["training"].get("goal_separation_target_cosine")
        protocol = (
            cfg["goals"],
            cfg["environment_options"],
            cfg["training"]["gamma"],
            cfg["model"],
            separation,
        )
        if common is None:
            common = protocol
            states, nxt, d, kernel, trained = verify_graph(cfg)
            others = [j for j in range(len(states)) if j not in trained]
            for count in [*range(1, len(trained) + 1), len(states)]:
                chosen = trained[:count] if count <= len(trained) else list(range(len(states)))
                constraints.append(
                    feasibility(
                        nxt,
                        cfg["training"]["gamma"],
                        chosen,
                        model.rep_dim,
                        cfg["environment_options"]["wall_penalty"],
                        separation=separation,
                    )
                )
            matrices["ideal"] = kernel
            matrices["order"] = np.asarray(trained + others)
            matrices["states"] = states
        if common != protocol:
            raise ValueError("Mismatched protocols")
        moves = distinct_moves(archive)
        incoming = [arriving(moves, g) for g in states]
        if any(not len(rows) for rows in incoming):
            raise ValueError("Full geometry comparison requires at least one arrival for each cell")
        direct = (
            torch.stack([descriptor(model, g) for g in states]).detach().cpu().numpy().astype(float)
        )
        derived = (
            torch.stack(
                [terminal_code(model, rows, g) for rows, g in zip(incoming, states, strict=True)]
            )
            .detach()
            .cpu()
            .numpy()
            .astype(float)
        )
        for name, code in (
            ("direct", direct),
            ("arrival", derived),
            ("blend", (direct + derived) / 2),
        ):
            matrix = code @ code.T
            matrices[f"{case}_{seed}_{name}"] = matrix
            for subset, ids in (
                ("trained", trained),
                ("unseen", others),
                ("all", range(len(states))),
            ):
                stats.append(
                    dict(
                        case=case,
                        seed=seed,
                        method=name,
                        subset=subset,
                        **agreement(kernel, d, matrix, np.asarray(ids), states),
                    )
                )
    return constraints, stats, matrices


@styled
def plot(matrices, rows, destination):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(7.2, 5.2), layout="constrained")
    for j, (case, title) in enumerate(
        zip(CASES, ("Fine-tuning", "Basis K=4", "Random K=4"), strict=True)
    ):
        seeds = sorted({r["seed"] for r in rows if r["case"] == case})
        for i, method in enumerate(("direct", "arrival")):
            ax = axes[i, j]
            errors = np.asarray(
                [matrices[f"{case}_{seed}_{method}"] - matrices["ideal"] for seed in seeds]
            )
            order = matrices["order"]
            error = np.sqrt(np.mean(errors**2, axis=0))[np.ix_(order, order)]
            m = ax.imshow(error, cmap="magma_r", vmin=0, vmax=0.35, interpolation="nearest")
            split = next(r for r in rows if r["subset"] == "trained")["pairs"]
            end = int((1 + np.sqrt(1 + 8 * split)) / 2)
            for rule in (ax.axvline, ax.axhline):
                rule(end - 0.5, lw=0.5, c="#61c4d6")
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(title)
            if j == 0:
                ax.set_ylabel("Goal encoder" if i == 0 else "Arrival mean")
    fig.colorbar(m, ax=axes, shrink=0.74, label="RMS error in pairwise dot products", extend="max")
    fig.suptitle(
        "Maze goal geometry    /    Training goals first, then untrained cells",
        fontsize=10.5,
        weight="bold",
    )
    save_figure(fig, destination)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path, help="Trusted replay checkpoints only")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with preserve_rng_state(), torch.inference_mode():
        checks, stats, matrices = audit(args.audit)
    write_rows(checks, args.out / "feasibility.csv")
    write_rows(stats, args.out / "geometry.csv")
    np.savez_compressed(args.out / "geometry.npz", **matrices)
    plot(matrices, stats, args.out / "geometry")


if __name__ == "__main__":
    main()
