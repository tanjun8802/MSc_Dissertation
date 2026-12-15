"""Can pre-switch task coefficients predict how to undo observed score drift?

Use only for small offline audits. No edits to training, replay, or checkpoints.
"""

import argparse
import math
from itertools import combinations
from pathlib import Path
from statistics import mean

import numpy as np
from audit_decision_subspace import last_switches, rank_agreement
from plot_matched_dqn import write_rows

from tbtrl.experiments.figure_style import COLORS, save_figure, styled


def subset_corrections(q0, q1, optimal, k):
    """Compare two oracle edits on the same previously correct decisions.

    For a selected set S, estimate C by projecting the old centred scores on
    the rows indexed by S. Impose C[S] = I, even if the anchor rows are singular.
    Edit only S, or additionally extend its *observed* change via C. This gives
    both oracles identical anchor decisions and isolates the omitted tasks.
    """
    if (
        q0.ndim != 3
        or q0.shape != q1.shape
        or q0.shape != optimal.shape
        or optimal.dtype != bool
        or not optimal.any(-1).all()
        or not np.isfinite(q0).all()
        or not np.isfinite(q1).all()
    ):
        raise ValueError("Expected finite [goal, state, action] scores and valid optimal masks")
    n = len(q0)
    if not 0 < k < n or math.comb(n, k) > 10_000:
        raise ValueError("Choose 0 < k < goals and at most 10,000 subsets per checkpoint")
    old = (q0 - q0.mean(-1, keepdims=True)).reshape(n, -1)
    new = (q1 - q1.mean(-1, keepdims=True)).reshape(n, -1)
    drift = new - old
    energy = np.square(old).sum()
    if not energy:
        raise ValueError("No pre-switch action contrast")

    def good(scores):
        return np.take_along_axis(optimal, scores.argmax(-1)[..., None], axis=-1)[..., 0]

    eligible = good(q0) & ~optimal.all(-1)
    if not eligible.any():
        raise ValueError("No eligible decisions")
    lost = eligible & ~good(q1)
    rows = []
    for subset in combinations(range(n), k):
        anchors = list(subset)
        a = old[anchors]
        coeff = np.linalg.lstsq(a.T, old.T, rcond=max(a.shape) * np.finfo(np.float32).eps)[0].T
        coeff[anchors] = np.eye(k)
        residual = old - coeff @ a
        remaining = drift - coeff @ drift[anchors]
        patched = q0 + remaining.reshape(q0.shape)
        # Retain exact logits for decisions untouched by the edit (including ties).
        unchanged = (coeff @ drift[anchors] == 0).reshape(q0.shape).all(-1)
        patched[unchanged] = q1[unchanged]
        patched[anchors] = q0[anchors]
        anchor_only = lost.copy()
        anchor_only[anchors] = False
        after = eligible & ~good(patched)
        if after[anchors].any() or not np.isfinite(patched).all():
            raise ArithmeticError("Correction violated the exact anchor condition")
        rows.append(
            dict(
                anchors=" ".join(map(str, anchors)),
                eligible=int(eligible.sum()),
                observed_losses=int(lost.sum()),
                coverage=float(1 - np.square(residual).sum() / energy),
                max_abs_coefficient=float(np.abs(coeff).max()),
                anchor_losses=int(anchor_only.sum()),
                extended_losses=int(after.sum()),
                helped=int((anchor_only & ~after).sum()),
                hurt=int((after & ~anchor_only).sum()),
            )
        )
    return rows


def summarise(rows):
    def pct(row, key):
        return 100 * row[key] / row["eligible"]

    def benefit(row):
        return 100 * (row["anchor_losses"] - row["extended_losses"]) / row["eligible"]

    best = max(rows, key=lambda r: r["coverage"])  # lexicographic subset on identical scores
    return dict(
        subsets=len(rows),
        decisions=rows[0]["eligible"],
        observed_loss_pct=pct(best, "observed_losses"),
        mean_anchor_loss_pct=mean(pct(r, "anchor_losses") for r in rows),
        mean_extended_loss_pct=mean(pct(r, "extended_losses") for r in rows),
        mean_gain_pp=mean(map(benefit, rows)),
        fraction_helped=mean(r["helped"] > r["hurt"] for r in rows),
        highest_coverage=best["coverage"],
        highest_coverage_subset=best["anchors"],
        highest_coverage_gain_pp=benefit(best),
        coverage_gain_spearman=rank_agreement(
            [r["coverage"] for r in rows], [r["anchor_losses"] - r["extended_losses"] for r in rows]
        ),
    )


@styled
def plot(groups, path):
    import matplotlib.pyplot as plt

    cases = sorted({key[0] for key in groups})
    seeds = sorted({key[1] for key in groups})
    fig, axes = plt.subplots(
        len(cases),
        len(seeds),
        squeeze=False,
        sharey=True,
        figsize=(7.2, 2.05 * len(cases) + 0.95),
        layout="constrained",
    )
    for i, case in enumerate(cases):
        for j, seed in enumerate(seeds):
            ax = axes[i, j]
            rows = groups[(case, seed)]
            x = np.array([r["coverage"] * 100 for r in rows])
            y = [100 * (r["anchor_losses"] - r["extended_losses"]) / r["eligible"] for r in rows]
            best = int(x.argmax())
            ax.axhline(0, lw=0.7, color="#414b53")
            ax.scatter(x, y, s=6, alpha=0.35, color=COLORS[0], linewidths=0)
            ax.scatter(x[best], y[best], s=55, marker="*", color=COLORS[1], zorder=5)
            ax.set_title(f"{case}   ·   {seed}", fontsize=9)
            ax.grid(color="#dce2e7", lw=0.5)
    fig.suptitle("Can a correction on selected goals help the others?", fontsize=11, weight="bold")
    fig.supylabel("Fewer wrong decisions (percentage points)", fontsize=8)
    fig.supxlabel(
        "Pre-switch contrast explained (%)\nEach dot is one subset. The star maximises coverage. Below zero means more errors.",
        fontsize=8,
    )
    save_figure(fig, path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--k", type=int, default=4)
    parser.add_argument("--cases", nargs="+", default=["basis-k4", "random-k4"])
    args = parser.parse_args()
    groups = {}
    summaries = []
    for job, _, scores in last_switches(args.audit):
        case, seed = job["case"], job["seed"]
        if case not in args.cases:
            continue
        rows = subset_corrections(*scores, args.k)
        groups[case, seed] = rows
        summary = dict(case=case, seed=seed, k=args.k, **summarise(rows))
        summaries.append(summary)
        print(case, seed, {k: round(v, 3) for k, v in summary.items() if isinstance(v, float)})
    if not groups or len(groups) != len(args.cases) * len({s for _, s in groups}):
        raise ValueError("Need every requested case for each seed")
    table = [dict(case=c, seed=s, k=args.k, **r) for (c, s), rows in groups.items() for r in rows]
    write_rows(table, args.out / "subsets.csv")
    write_rows(summaries, args.out / "summary.csv")
    plot(groups, args.out / "correction")


if __name__ == "__main__":
    main()
