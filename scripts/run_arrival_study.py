"""Evaluate an incoming Maze task from the exact archive before training it.

Each prefix publishes a small audit receipt after the runner has committed its
boundary. Neither audit vectors nor goal-specific scores enter the learner.
"""

import argparse
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from audit_archive_recovery import load_archive, observed_transitions
from probe_terminal_readout import METHODS, check_config, distinct_moves, evaluate_query
from verify_matched_dqn import check, old_routes, read, verify_checkpoints, verify_task

from tbtrl.continuation import atomic_json, run_lock
from tbtrl.environments.registry import make_environment
from tbtrl.experiments.config import load_config, training_settings
from tbtrl.experiments.dqn_gap_study import audit_action_margins, configure_gap_study
from tbtrl.experiments.phi_probe import maze_reference
from tbtrl.experiments.runner import run_experiment
from tbtrl.models.dqn import FactorisedQNetwork
from tbtrl.random import preserve_rng_state

BASE = Path(__file__).resolve().parents[1] / "configs/tbtrl_gridworldmaze_dqn_followup.json"
ARMS = ("original", "no-separation")


def configure(seed, arm, *, smoke=False):
    if arm not in ARMS:
        raise ValueError("Unknown separation arm")
    base = load_config(BASE)
    base.seeds = [seed]
    base.goals.reverse()
    base.training["k_replay"].update(selector="random", canonical_order=True, seed=seed + 1000)
    cfg = configure_gap_study(base, smoke=smoke)["sigreg-on_gap-off"]
    if smoke:
        cfg.goals = base.goals[:4]
    if arm == "no-separation":
        cfg.training["goal_separation_coef"] = 0.0
    return cfg.validate()


def location(root, seed, arm):
    return Path(root) / f"seed_{seed}" / arm


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def checkpoint(run, seed, n):
    return run / "acquisition" / f"seed_{seed}/sequential/task_{n - 1}/checkpoint.pt"


def receipt_path(run, n):
    return run / "evidence" / f"after_{n}.json"


def receipt(run, prefix):
    """Capture physical archive groups once each. Exclude the recent window."""
    n = len(prefix.goals)
    (seed,) = prefix.seeds
    path = checkpoint(run, seed, n)
    sha = digest(path)
    cfg, memory, net = load_archive(
        dict(checkpoint=str(path), seed=seed, task_id=n - 1),
        dict(provenance={str(path): sha}),
    )
    check(
        cfg == prefix.to_dict() | {"training": training_settings(prefix, "sequential", n - 1)},
        "Unexpected prefix in source checkpoint",
    )
    check_config(net, cfg)
    moves = distinct_moves(
        np.concatenate([observed_transitions(memory.buffers[g]) for g in memory.representatives])
    )
    data = dict(
        after=n,
        seed=seed,
        goals=prefix.goals,
        checkpoint=sha,
        boundary=digest(path.parent.parent / "boundary.pt"),
        moves=moves.astype(int).tolist(),
    )
    target = receipt_path(run, n)
    if target.exists():
        check(read(target) == data, "Saved archive receipt disagrees with live prefix")
    else:
        atomic_json(target, data)
    return data


def validate_receipt(data, run, prefix):
    (seed,) = prefix.seeds
    n = len(prefix.goals)
    check(
        data["goals"] == prefix.goals
        and data["seed"] == seed
        and data["after"] == n
        and data["checkpoint"] == digest(checkpoint(run, seed, n)),
        "Wrong archive receipt, checkpoint or task order",
    )
    moves = distinct_moves(data["moves"])
    check(moves.tolist() == data["moves"], "Noncanonical archive receipt")
    return moves


@torch.inference_mode()
def evaluate(run, prefix, goals):
    """CPU-only diagnostics from the immutable archive receipt and matching model."""
    (seed,) = prefix.seeds
    n = len(prefix.goals)
    path = receipt_path(run, n)
    data = read(path)
    moves = validate_receipt(data, run, prefix)
    saved = torch.load(checkpoint(run, seed, n), map_location="cpu", weights_only=True)
    check(
        saved["config"]
        == prefix.to_dict() | {"training": training_settings(prefix, "sequential", n - 1)},
        "Unexpected model configuration",
    )
    with preserve_rng_state():
        net = FactorisedQNetwork(2, 4, **prefix.model).eval()
        net.load_state_dict(saved["network"])
        check_config(net, saved["config"])
        torch.manual_seed(seed)
        fresh = FactorisedQNetwork(2, 4, **prefix.model).eval()
        output = []
        for goal in goals:
            env = make_environment(prefix.environment, goal, **prefix.environment_options)
            try:
                ref = maze_reference(env, prefix.training["gamma"])
            finally:
                env.close()
            result = evaluate_query(net, fresh, prefix.goals, moves, goal, ref)
            output.append(
                dict(goal=goal, after=n, receipt=digest(path), moves=len(moves), **result)
            )
        return output


def train(cfg, run, *, device="cpu", verbose=False):
    """Resume from a committed boundary without backfilling evidence from later tasks."""
    run.mkdir(parents=True, exist_ok=True)
    output = run / "acquisition"
    manifest = output / "continuation.json"
    (seed,) = cfg.seeds
    with run_lock(run):
        previous = read(manifest)["tasks"] if manifest.exists() else []
        check(previous == cfg.goals[: len(previous)], "Existing task order differs")
        for i in range(1, len(previous)):
            prefix = replace(cfg, goals=previous[:i])
            validate_receipt(read(receipt_path(run, i)), run, prefix)
        for n in range(max(1, len(previous)), len(cfg.goals) + 1):
            prefix = replace(cfg, goals=cfg.goals[:n])
            if n > 1:
                past = replace(prefix, goals=prefix.goals[:-1])
                incoming = prefix.goals[-1]
                check(incoming not in past.goals, "Repeated incoming destination")
                (row,) = evaluate(run, past, [incoming])
                dest = run / "incoming" / f"task_{n - 1}.json"
                if dest.exists():
                    check(read(dest) == row, "Incoming readout differs from earlier receipt")
                else:
                    check(n > len(previous), "Missing incoming score for an already revealed task")
                    atomic_json(dest, row)
            records = run_experiment(
                prefix, output, device=device, modes=("sequential",), resume=True, verbose=verbose
            )
            check(
                len(records) == n and records[-1]["observed_goal_count"] == n,
                "Unexpected evaluation disclosure",
            )
            receipt(run, prefix)
            print(
                seed,
                run.name,
                "completed",
                n,
                "threshold",
                records[-1]["steps_to_threshold"],
                flush=True,
            )
        prior = evaluate(run, cfg, cfg.goals[:-1])
        atomic_json(run / "prior.json", prior)
        audit_action_margins({run.name: output}, run / "audit")


def validate_arm(cfg, run):
    """Check prefix, provenance, budgets and reproduce all query scores from the receipts."""
    (seed,) = cfg.seeds
    output = run / "acquisition"
    spec = read(output / "continuation.json")
    check(
        spec["config"] | {"goals": spec["tasks"]} == cfg.to_dict()
        and spec["modes"] == ["sequential"]
        and read(output / "manifest.json")["config"] == cfg.to_dict(),
        "Wrong protocol for separation pilot",
    )
    records = read(output / "summary.json")
    n = len(cfg.goals)
    check(len(records) == n, "Incomplete pilot")
    for i, row in enumerate(records):
        verify_task(row, cfg.to_dict(), i, seed)
    paths = verify_checkpoints(run, seed, cfg.to_dict(), records, {}, compare_weights=False)
    routes = old_routes(run, paths, seed, n, spec)
    incoming = []
    for i in range(1, n):
        prefix = replace(cfg, goals=cfg.goals[:i])
        (point,) = evaluate(run, prefix, [cfg.goals[i]])
        check(read(run / "incoming" / f"task_{i}.json") == point, "Unreproducible incoming readout")
        incoming.append(point)
    prior = evaluate(run, cfg, cfg.goals[:-1])
    check(
        read(run / "prior.json") == prior
        and all(r["direct"] == routes[(n - 1, i)] for i, r in enumerate(prior)),
        "Final direct policies disagree with route audit",
    )
    for split in (incoming, prior):
        check(all(0 <= row[m] <= 1 for row in split for m in METHODS), "Invalid rates")
    summary = dict(
        seed=seed,
        arm=run.name,
        goals=n,
        separation=cfg.training["goal_separation_coef"],
        failures=sum(not r["solved"] for r in records[1:]),
        capped_mean=mean(r["steps_to_threshold"] or r["steps"] for r in records[1:]),
        prior_acquired=mean(routes[(i, i)] for i in range(n - 1)),
    )
    for name, rows in (("incoming", incoming), ("prior", prior)):
        summary[name + "_missing"] = sum(r["fallback"] for r in rows)
        summary.update({f"{name}_{m}": mean(r[m] for r in rows) for m in METHODS})
        summary[name + "_gain"] = mean(r["arrivals"] - r["direct"] for r in rows)
    return summary


def validate_pair(root, seed, *, smoke=False):
    summaries = []
    reference = None
    for arm in ARMS:
        run = location(root, seed, arm)
        cfg = configure(seed, arm, smoke=smoke)
        summaries.append(validate_arm(cfg, run))
        spec = read(run / "acquisition/continuation.json")
        spec["config"]["training"].pop("goal_separation_coef")
        first = torch.load(checkpoint(run, seed, 1), map_location="cpu", weights_only=True)
        keys = {(key, k): v for key in ("network", "target") for k, v in first[key].items()}
        moves = read(receipt_path(run, 1))["moves"]
        draws = [
            [r["selected_tasks"] for r in task["replay_diagnostics"]]
            for task in read(run / "acquisition/summary.json")
        ]
        if reference is None:
            reference = spec, keys, moves, draws
        else:
            s, params, archive, selected = reference
            check(
                s == spec
                and archive == moves
                and selected == draws
                and params.keys() == keys.keys()
                and all(torch.equal(params[k], v) for k, v in keys.items()),
                "Different starting point, random replay sequence or runtime",
            )
    return summaries


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--arm", choices=ARMS)
    p.add_argument("--device", default="cpu")
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.arm:
        cfg = configure(args.seed, args.arm, smoke=args.smoke)
        run = location(args.out, args.seed, args.arm)
        train(cfg, run, device=args.device)
        print(json.dumps(validate_arm(cfg, run), indent=2))
    else:
        print(json.dumps(validate_pair(args.out, args.seed, smoke=args.smoke), indent=2))


if __name__ == "__main__":
    main()
