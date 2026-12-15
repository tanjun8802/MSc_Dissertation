"""Check matched CPU selector runs before reporting Maze endpoints.

Run with the replication output root and --seeds 123 456. Use --prefix-only
and explicit --selectors to check completed boundaries of running jobs.
Use --allow-bulk-evaluation only for historical runs that evaluated future goals.
"""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import torch

SELECTORS = ("random", "balanced", "contrast", "basis")


def read(path):
    return json.loads(path.read_text())


def check(condition, message):
    if not condition:
        raise ValueError(message)


def settings(cfg, task):
    training = cfg["training"] | (cfg["first_task"] if task == 0 else {})
    return dict(
        training, eval_episodes=cfg["eval_episodes"], buffer_capacity=cfg["recent_replay_capacity"]
    )


def max_missed_refreshes(n, k):
    """Tight count-tier bound from zero exposures for fixed membership and k distinct picks."""
    if not 1 <= k <= n:
        raise ValueError("Require 1 <= k <= n for an exposure guarantee")
    return (2 * n - math.gcd(n, k) - 1) // k


def verify_task(row, cfg, task, seed):
    """Reconstruct every refresh and the first threshold from the recorded curve."""
    training = settings(cfg, task)
    opts = training["k_replay"]
    cap, freq = training["total_steps"], training["train_freq"]
    first = max(1, (training["warmup_steps"] + freq - 1) // freq)
    updates = cap // freq - first + 1
    label = f"{opts['selector']} seed {seed} task {task}"
    check(
        (row["seed"], row["mode"], row["task_id"], row["goal"], row["steps"])
        == (seed, "sequential", task, cfg["goals"][task], cap),
        f"Wrong task or budget at {label}",
    )
    streak, threshold = 0, None
    cadence = math.lcm(freq, training["eval_freq"])
    expected = [step for step in range(cadence, cap + 1, cadence) if step >= first * freq]
    check([x[0] for x in row["learning_curve"]] == expected, f"Evaluation cadence at {label}")
    for step, score in row["learning_curve"]:
        check(math.isfinite(score), f"Nonfinite evaluation at {label}")
        streak = streak + 1 if score >= training["early_stop_reward"] else 0
        if streak == training["early_stop_patience"] and threshold is None:
            threshold = step
    check(
        row["steps_to_threshold"] == threshold and row["solved"] == (threshold is not None),
        f"Threshold mismatch at {label}",
    )

    state = row["bounded_replay"]
    check(
        state["completed"] == task + 1
        and state["updates"] == (task + 1) * updates
        and all(state["options"][k] == v for k, v in opts.items()),
        f"Replay settings at {label}",
    )
    interval = opts["refresh_updates"]
    start = task * updates
    # Each task forces a refresh on its first update. Further refreshes use the global clock.
    refresh = [0, *range(interval - start % interval, updates, interval)]
    diagnostics = row["replay_diagnostics"]
    check(len(diagnostics) == len(refresh), f"Missing refreshes at {label}")
    samples = opts["sample_budget"]
    count = min(task, opts["max_tasks"], samples)
    counts = [0] * task
    for i, d in zip(refresh, diagnostics):
        chosen = d["selected_tasks"]
        check(
            d["step"] == (i + first) * freq
            and d["optimiser_updates"] == start + i + 1
            and d["candidate_ids"] == list(range(task))
            and d["candidate_count"] == task
            and len(chosen) == count
            and len(set(chosen)) == count
            and (not opts.get("canonical_order") or chosen == sorted(chosen))
            and all(j in range(task) for j in chosen)
            and d["regularised_goals"] == count + 1
            and d["replay_weights"] == ([1 / count] * count if count else [])
            and d["replay_samples"] == (samples if count else 0),
            f"Replay budget or IDs at {label}",
        )
        alpha = training["advantage_alpha"]
        check(
            d["advantage_alpha"] == alpha
            and d["gap_target_action_values"]
            == (4 * (training["batch_size"] + (samples if count else 0)) if alpha else 0),
            f"Gap operator or work at {label}",
        )
        for j in chosen:
            counts[j] += 1
        if task and opts["selector"] in ("balanced", "contrast"):
            check(
                d["refresh_exposures"] == counts and max(counts) - min(counts) <= 1,
                f"Unbalanced exposures at {label}",
            )
    return counts


def verify_checkpoints(run, seed, cfg, rows, reference, *, allow_bulk=False, compare_weights=True):
    """Compare model tensors, since serialized files include differing config metadata."""
    common = cfg["training"]["k_replay"]["max_tasks"]
    paths = [run / "acquisition" / "manifest.json"]
    for task in range(len(rows)):
        path = run / "acquisition" / f"seed_{seed}/sequential/task_{task}/checkpoint.pt"
        paths.append(path)
        saved = torch.load(path, map_location="cpu", weights_only=True)
        visible = rows[task]["observed_goal_count"]
        check(
            allow_bulk or visible == task + 1, f"Future goals exposed during evaluation at {path}"
        )
        check(
            (saved["seed"], saved["mode"], saved["task_id"]) == (seed, "sequential", task)
            and task < visible <= len(cfg["goals"])
            and [r["task_id"] for r in rows[task]["evaluation"]] == list(range(visible))
            and reference.setdefault((task, "visible"), visible) == visible
            and saved["config"]
            == cfg | {"training": settings(cfg, task), "goals": cfg["goals"][:visible]},
            f"Checkpoint mismatch at {path}",
        )
        for key in ("network", "target"):
            params = saved[key]
            check(
                params and all(torch.isfinite(x).all() for x in params.values()),
                f"Invalid {key} at {path}",
            )
            if compare_weights and task <= common:
                original = reference.setdefault((task, key), params)
                check(
                    original.keys() == params.keys()
                    and all(
                        x.dtype == original[k].dtype and torch.equal(x, original[k])
                        for k, x in params.items()
                    ),
                    f"Different {key} at {path}",
                )
    return paths


def old_routes(run, paths, seed, n, training_spec):
    manifest = read(run / "audit/manifest.json")
    spec = read(run / "audit/continuation.json")
    expected = [
        dict(
            case=run.name,
            seed=seed,
            task_id=i,
            checkpoint=str(p.resolve()),
            source_manifest=str(paths[0].resolve()),
        )
        for i, p in enumerate(paths[1:])
    ]
    check(
        manifest["jobs"] == spec["tasks"] == expected
        and spec["provenance"] == manifest["provenance"]
        and manifest["kind"] == spec["kind"] == "dqn-action-margin-audit-v1"
        and manifest["device"] == spec["device"] == "cpu"
        and all(
            spec[k] == training_spec[k] for k in ("protocol", "source_sha256", "python", "packages")
        ),
        f"Unmatched audit source, runtime or inputs at {run}",
    )
    for path in paths:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        check(manifest["provenance"].get(str(path.resolve())) == digest, f"Stale audit for {path}")
    audit = read(run / "audit/summary.json")
    rates = {(r["after_task"], r["goal_id"]): r["route_success"] for r in audit}
    check(
        len(audit) == len(rates)
        and set(rates) == {(t, g) for t in range(n) for g in range(t + 1)}
        and all(
            r["seed"] == seed and r["case"] == run.name and 0 <= r["route_success"] <= 1
            for r in audit
        ),
        f"Incomplete or mismatched route audit for {run}",
    )
    return rates


def stage_metrics(rows, rates, k, seed, selector):
    """For each switch use the archive mapping *before* admitting the incoming goal."""
    groups = []
    for task, row in enumerate(rows):
        if task:
            skipped = [0] * task
            longest = 0
            distinct = []
            for refresh in row["replay_diagnostics"]:
                chosen = refresh["selected_tasks"]
                distinct.append(len({groups[i] for i in chosen}))
                skipped = [0 if i in chosen else x + 1 for i, x in enumerate(skipped)]
                longest = max(longest, max(skipped))
            yield dict(
                seed=seed,
                selector=selector,
                task_id=task,
                budget_binds=task > k,
                capped_steps=row["steps_to_threshold"] or row["steps"],
                failed=not row["solved"],
                old_routes=mean(rates[task, g] for g in range(task)),
                longest_omission=longest,
                available_groups=len(set(groups)),
                selected_groups_mean=mean(distinct),
            )
        memory = row["replay_memory"]
        admission = memory["admission"]
        if admission["merged_groups"]:
            keep, remove = admission["merged_groups"]
            check(keep in groups and remove in groups and keep != remove, "Invalid group merge")
            groups = [keep if g == remove else g for g in groups]
        group = admission["group"]
        check(
            admission["task_id"] == task and (group == task or group in groups),
            "Invalid group admission",
        )
        groups.append(group)
        check(len(set(groups)) == memory["groups"], "Invalid group count")


def verify_seed(
    root, seed, selectors=None, *, prefix_only=False, stages=None, allow_bulk=False, gap_pair=False
):
    control, reference, results = None, {}, []
    if gap_pair:
        check(selectors is None, "Gap comparison uses only legacy basis")
        arms = [("basis", "off"), ("basis", "on")]
    else:
        selectors = SELECTORS if selectors is None else selectors
        arms = [(selector, "off") for selector in selectors]
    check(
        arms and len(set(arms)) == len(arms) and (prefix_only or len(arms) >= 2),
        "Matched endpoints require distinct selectors",
    )
    for selector, gap in arms:
        run = root / f"seed_{seed}" / f"{selector}_sigreg-on_gap-{gap}"
        source = run / "acquisition"
        spec = read(source / "continuation.json")
        manifest = read(source / "manifest.json")
        cfg = manifest["config"]
        n = len(cfg["goals"])
        training = cfg["training"]
        opts = training["k_replay"]
        check(
            spec["config"] | {"goals": spec["tasks"]} == cfg
            and spec["kind"] == "rl"
            and spec["source_sha256"]
            and spec["device"] == manifest["device"] == "cpu"
            and spec["modes"] == manifest["modes"] == ["sequential"]
            and cfg["seeds"] == [seed]
            and cfg["algorithm"] == "dqn"
            and cfg["replay_mode"] == "global"
            and cfg["replay_schedule"] == "constant"
            and not (cfg["first_task"].keys() - {"replay_ratio"})
            and opts["weighting"] == "uniform"
            and not training["enable_early_stop"]
            and training["advantage_alpha"] == (0.5 if gap == "on" else 0.0)
            and training["sigreg_coef"] > 0
            and bool(opts.get("canonical_order")) == (not gap_pair)
            and opts["selector"] == selector
            and opts["candidate_capacity"] >= n - 1
            and opts["sample_budget"] >= opts["max_tasks"] > 0
            and n >= 2,
            f"Wrong protocol at {run}",
        )
        # All other settings, source digest, package versions and task order must match.
        if gap_pair:
            name = spec["config"]["name"]
            check(name.endswith(f"-sigreg-on_gap-{gap}"), "Unexpected gap condition")
            spec["config"]["name"] = name.removesuffix(f"-sigreg-on_gap-{gap}")
            del spec["config"]["training"]["advantage_alpha"]
        else:
            del spec["config"]["training"]["k_replay"]["selector"]
        if control is None:
            control = spec
        check(spec == control, f"Unmatched settings at {run}")
        rows = read(source / "summary.json")
        check(
            0 < len(rows) <= n and (prefix_only or len(rows) == n), f"Incomplete sequence at {run}"
        )
        for task, row in enumerate(rows):
            counts = verify_task(row, cfg, task, seed)
        paths = verify_checkpoints(
            run, seed, cfg, rows, reference, allow_bulk=allow_bulk, compare_weights=not gap_pair
        )
        result = dict(
            seed=seed,
            selector=selector,
            advantage_alpha=training["advantage_alpha"],
            completed=len(rows),
            last_refresh_counts=counts,
            prefix_only_evaluation=all(
                r["observed_goal_count"] == i + 1 for i, r in enumerate(rows)
            ),
        )
        if not prefix_only:
            rates = old_routes(run, paths, seed, n, spec)
            initial = mean(rates[i, i] for i in range(n - 1))
            final = mean(rates[n - 1, i] for i in range(n - 1))
            switches = list(
                stage_metrics(
                    rows, rates, opts["max_tasks"], seed, run.name if gap_pair else selector
                )
            )
            bound = [s for s in switches if s["budget_binds"]]
            if selector in ("balanced", "contrast"):
                for s in switches:
                    n_old = s["task_id"]
                    limit = max_missed_refreshes(n_old, min(n_old, opts["max_tasks"]))
                    check(s["longest_omission"] <= limit, "Refresh gap bound violated")
            if stages is not None:
                stages.extend(switches)
            result.update(
                post_first_failures=sum(not r["solved"] for r in rows[1:]),
                capped_steps_mean=mean(r["steps_to_threshold"] or r["steps"] for r in rows[1:]),
                old_routes_acquired=initial,
                old_routes_final=final,
                old_route_change=final - initial,
                binding_switches=len(bound),
                binding_old_routes=mean(s["old_routes"] for s in bound) if bound else None,
                binding_capped_steps=mean(s["capped_steps"] for s in bound) if bound else None,
                final_longest_omission=switches[-1]["longest_omission"],
                final_available_groups=switches[-1]["available_groups"],
                final_selected_groups_mean=switches[-1]["selected_groups_mean"],
            )
        results.append(result)
    shared = min(opts["max_tasks"] + 1, min(r["completed"] for r in results))
    for result in results:
        result["matched_checkpoints"] = shared if len(results) > 1 and not gap_pair else 0
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--selectors", nargs="+", choices=SELECTORS)
    group.add_argument(
        "--gap-pair", action="store_true", help="Legacy basis, SIGReg on, gap off vs on."
    )
    parser.add_argument("--allow-bulk-evaluation", action="store_true")
    parser.add_argument("--prefix-only", action="store_true")
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("Duplicate seeds are not independent replicates")
    torch.set_num_threads(1)
    rows = [
        row
        for seed in args.seeds
        for row in verify_seed(
            args.root,
            seed,
            args.selectors,
            prefix_only=args.prefix_only,
            gap_pair=args.gap_pair,
            allow_bulk=args.allow_bulk_evaluation,
        )
    ]
    print(json.dumps(rows, indent=2))
    if args.csv:
        with args.csv.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
