"""Read-only checks on the saved Maze SAC runs. No model or replay pickle is loaded."""

import json
import math
import re
from dataclasses import asdict
from pathlib import Path

from tbtrl.experiments.config import training_settings
from tbtrl.training.task_selection import KReplayOptions


def _check(condition, message):
    if not condition:
        raise ValueError(message)


def _read(path):
    return json.loads(path.read_text())


def _run(directory, cfg, mode):
    cfg.validate()
    spec = _read(directory / "continuation.json")
    manifest = _read(directory / "manifest.json")
    _check(
        cfg.algorithm == "sac"
        and cfg.environment == "maze-continuous"
        and len(cfg.seeds) == 1
        and spec["protocol"] == "task-boundary-v1"
        and spec["kind"] == "rl"
        and spec["modes"] == manifest["modes"] == [mode]
        and spec["config"] | {"goals": spec["tasks"]} == manifest["config"] == cfg.to_dict(),
        f"Unexpected SAC experiment or goal order in {directory}",
    )
    _check(
        re.fullmatch("[0-9a-f]{64}", spec["source_sha256"])
        and spec["device"] == manifest["device"]
        and spec["python"] == manifest["python"]
        and all(spec["packages"][key] == manifest[key] for key in ("numpy", "torch", "gymnasium")),
        f"Inconsistent runtime in {directory}",
    )
    runtime = {key: spec[key] for key in ("source_sha256", "device", "python", "packages")}
    records = _read(directory / "summary.json")
    _check(len(records) == len(cfg.goals), f"Incomplete SAC sequence in {directory}")
    return records, runtime


def _valid_rate(rate, episodes):
    return 0 <= rate <= 1 and math.isclose(rate * episodes, round(rate * episodes), abs_tol=1e-7)


def _scores(rows, count, episodes):
    _check(
        [r["task_id"] for r in rows] == list(range(count))
        and all(
            _valid_rate(r["success_rate"], episodes) and math.isfinite(r["mean_return"])
            for r in rows
        ),
        "Invalid evaluation or unrevealed task ID",
    )


def _curve(record, settings, steps):
    curve = record["success_curve"]
    returns = record["learning_curve"]
    _check(
        [p[0] for p in curve] == [p[0] for p in returns] == steps,
        "Incomplete SAC evaluation grid",
    )
    if "evaluation_details" in record:
        details = record["evaluation_details"]
        _check(
            [[d["step"], d["success_rate"]] for d in details] == curve
            and [[d["step"], d["mean_return"]] for d in details] == returns,
            "Evaluation details disagree with the acquisition curves",
        )
    threshold = settings.get("early_stop_success_rate")
    first, streak = None, 0
    for (step, success), (_, reward) in zip(curve, returns, strict=True):
        _check(
            _valid_rate(success, settings["eval_episodes"]) and math.isfinite(reward),
            "Invalid acquisition metric",
        )
        met = (
            success >= threshold
            if threshold is not None
            else reward >= settings["early_stop_reward"]
        )
        streak = streak + 1 if met else 0
        if first is None and streak >= settings["early_stop_patience"]:
            first = step
    _check(
        record["steps_to_threshold"] == first and record["solved"] is (first is not None),
        "First threshold crossing disagrees with the acquisition curve",
    )


def _diagnostic(record, key, folder, smoke):
    path = folder / (key.replace("_", "-") + ".json")
    rows = record.get(key)
    if path.exists():
        saved = _read(path)
        _check(rows == saved or (smoke and rows is None), f"Inconsistent {key} in {folder}")
        rows = saved
    _check(smoke or rows, f"Missing {key} in {folder}")
    return rows


def _task(directory, cfg, mode, task, record, alpha, old_count, smoke=False):
    settings = training_settings(cfg, mode, task)
    total, warmup, interval = (settings[k] for k in ("total_steps", "warmup_steps", "eval_freq"))
    folder = directory / f"seed_{cfg.seeds[0]}/{mode}/task_{task}"
    _check(record == _read(folder / "metrics.json"), f"Stale summary for {folder}")
    _check(
        not settings["enable_early_stop"]
        and settings.get("train_freq", 1) == settings.get("gradient_steps", 1) == 1
        and settings.get("ent_coef", "auto") == "auto"
        and record["seed"] == cfg.seeds[0]
        and record["mode"] == mode
        and record["goal"] == cfg.goals[task]
        and record["task_id"] == task
        and record["steps"] == total
        and record["observed_goal_count"] == task + 1,
        f"Wrong SAC task, goal prefix or fixed budget in {folder}",
    )
    _check(
        record["initial_alpha"] == alpha
        and math.isfinite(record["final_alpha"])
        and record["final_alpha"] > 0,
        f"Invalid temperature chain in {folder}",
    )
    _scores(record["evaluation"], task + 1, cfg.post_eval_episodes or cfg.eval_episodes)
    evaluations = list(range(interval, total + 1, interval))
    grid = [step for step in evaluations if step >= warmup]
    _curve(record, settings, grid)
    first = max(1, warmup)
    probes = _diagnostic(record, "transfer_probes", folder, smoke)
    if probes:
        expected = set(evaluations) | set(settings["transfer_probe_steps"])
        _check(
            [p["step"] for p in probes] == sorted(t for t in expected if 0 <= t <= total)
            and all(p["updates"] == max(0, p["step"] - first + 1) for p in probes),
            f"Invalid transfer probe grid in {folder}",
        )
        for probe in probes:
            _scores(probe["evaluation"], task + 1, settings["eval_episodes"])
            if not probe["updates"]:
                _check(
                    probe["evaluation"] == probes[0]["evaluation"]
                    and math.isclose(probe["alpha"], alpha, rel_tol=1e-6),
                    f"Policy or temperature changed during warmup in {folder}",
                )
    path = folder / "losses.jsonl"
    if path.exists() or not smoke:
        losses = [json.loads(line) for line in path.read_text().splitlines()]
        _check(
            [row["step"] for row in losses] == sorted(set(grid) | {total})
            and all(row["actor_replay_tasks"] == row["replay_tasks"] == old_count for row in losses)
            and losses[-1]["alpha"] == record["final_alpha"],
            f"Wrong logged actor/critic replay count, steps or temperature in {folder}",
        )
    return folder, first


def verify_temperature(directory, controls):
    """Return the fixed-order scratch pair after checking the only change is initial alpha."""
    _check(set(controls) == {"reset", "carried"}, "Expected reset and carried controls")
    outputs = []
    for arm in ("reset", "carried"):
        cfg = controls[arm]
        path = Path(directory) / arm
        (record,), runtime = _run(path, cfg, "scratch")
        settings = training_settings(cfg, "scratch", 0)
        _check(
            settings["replay_ratio"] == 0 and cfg.replay_mode == "per_task",
            "Temperature controls require fresh weights with no replay",
        )
        _task(path, cfg, "scratch", 0, record, settings["initial_alpha"], 0)
        config = cfg.to_dict()
        config["training"].pop("initial_alpha")
        before = [
            (p["step"], p["evaluation"]) for p in record["transfer_probes"] if not p["updates"]
        ]
        _check(
            [step for step, _ in before] == [0, settings["warmup_steps"] - 1],
            "Missing initial or pre-update policy observation",
        )
        if arm == "reset":
            reference = (runtime, config, before)
        else:
            _check(
                reference == (runtime, config, before)
                and record["initial_alpha"] != outputs[0][1]["initial_alpha"],
                "Unmatched temperature controls, runtime or pre-update policy",
            )
        outputs.append((arm, record, runtime["source_sha256"]))
    return outputs


def verify_bounded(directory, pilot, *, smoke=False):
    """Check each strict prefix, including the cumulative update and refresh clocks."""
    directory = Path(directory)
    records, _ = _run(directory, pilot, "sequential")
    _bounded_records(directory, pilot, records, smoke=smoke)
    return records


def _bounded_records(directory, pilot, records, *, smoke):
    """Verify committed rows independently of the manifest for the next in-flight goal."""
    _check(
        pilot.replay_mode == "global" and pilot.entropy_transfer == "carry",
        "Expected global replay with temperature carry",
    )
    opts = KReplayOptions.from_dict(pilot.training["k_replay"])
    alpha = training_settings(pilot, "sequential", 0)["initial_alpha"]
    updates = 0
    for task, row in enumerate(records):
        candidates = min(task, opts.candidate_capacity)
        count = min(candidates, opts.max_tasks, opts.sample_budget)
        folder, first = _task(directory, pilot, "sequential", task, row, alpha, count, smoke)
        alpha = row["final_alpha"]
        end = updates + row["steps"] - first + 1
        state = row["bounded_replay"]
        _check(
            state["options"] == asdict(opts)
            and state["completed"] == task + 1
            and state["updates"] == end
            and state["candidate_count"] == min(task + 1, opts.candidate_capacity),
            f"Wrong selector state in {folder}",
        )
        diagnostics = _diagnostic(row, "replay_diagnostics", folder, smoke)
        if diagnostics:
            # The first update always refreshes, then the cumulative clock controls the rest.
            refreshes = range(
                updates + (-updates % opts.refresh_updates), end, opts.refresh_updates
            )
            expected = sorted({updates, *refreshes})
            _check(len(diagnostics) == len(expected), f"Missing replay refresh in {folder}")
            for d, previous in zip(diagnostics, expected, strict=True):
                selected, ids = d["selected_tasks"], d["candidate_ids"]
                _check(
                    d["optimiser_updates"] == previous + 1
                    and d["step"] == first + previous - updates
                    and len(ids) == len(set(ids)) == candidates
                    and set(ids) <= set(range(task))
                    and len(selected) == len(set(selected)) == count
                    and set(selected) <= set(ids)
                    and (not opts.canonical_order or selected == sorted(selected))
                    and d["replay_samples"] == (opts.sample_budget if count else 0)
                    and d["regularised_goals"] == count + 1,
                    f"Wrong replay IDs, clock or budget in {folder}",
                )
        updates = end
        memory = row["replay_memory"]
        recent = pilot.recent_replay_capacity
        sizes = memory["group_sizes"]
        _check(
            memory["capacity"] == pilot.global_replay_capacity
            and memory["recent_capacity"] == recent
            and memory["archive_capacity"] == pilot.global_replay_capacity - recent
            and memory["recent_samples"] == min(recent, row["steps"])
            and 0 < memory["archive_samples"] <= memory["archive_capacity"]
            and memory["archive_samples"] == sum(sizes.values())
            and 0 < memory["groups"] == len(sizes) <= min(task + 1, pilot.replay_max_groups)
            and all(0 <= int(key) <= task and size > 0 for key, size in sizes.items())
            and memory["tasks"] == task + 1
            and memory["admission"]["task_id"] == task,
            f"Inconsistent global replay memory in {folder}",
        )
