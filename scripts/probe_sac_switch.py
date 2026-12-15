"""Paired short-horizon SAC interventions from trusted local Maze task boundaries.

Training sees only the incoming models, temperature and immutable earlier buffers.
The final agent, RNG and future buffers are never passed to the trainer.
"""

import argparse
import hashlib
import json
import signal
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from functools import partial
from itertools import product
from pathlib import Path

import numpy as np
import torch

from tbtrl.continuation import atomic_json, load_boundary, run_lock, runtime_identity
from tbtrl.environments.registry import make_environment
from tbtrl.experiments.config import ExperimentConfig, training_seed, training_settings
from tbtrl.experiments.runner import _models, _train
from tbtrl.experiments.sac_switch import ARMS, PILOT_ARMS, evaluate_centres
from tbtrl.replay import TaskReplayMemory


def utc_deadline(value):
    """Require an explicit UTC offset, including when the host uses local time."""
    try:
        deadline = datetime.fromisoformat(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Expected an ISO-8601 UTC deadline.") from exc
    if deadline.utcoffset() != timedelta(0):
        raise argparse.ArgumentTypeError("Specify UTC explicitly, e.g. 2026-12-13T21:49:00Z.")
    return deadline


def source_stamp(source, cfg):
    """Bind the runner and source experiment to the installed trainer and runtime."""
    raw = (source / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    if "sequential" not in manifest["modes"] or ExperimentConfig(**manifest["config"]) != cfg:
        raise ValueError("Source manifest does not match the requested sequential experiment.")
    return dict(
        runtime=runtime_identity(),
        launcher_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        manifest_sha256=hashlib.sha256(raw).hexdigest(),
    )


def input_digest(checkpoint_path, buffers):
    """Hash only the incoming checkpoint and used slots of the retained prefix."""
    with checkpoint_path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256")
    for i, buf in sorted(buffers.items()):
        digest.update(str((i, len(buf), buf.pos)).encode())
        for name in buf.fields:
            digest.update(getattr(buf, name)[: len(buf)].tobytes())
    return digest.hexdigest()


def prefix_metrics(cfg, folder, task_id):
    row = json.loads((folder / f"task_{task_id}/metrics.json").read_text())
    if (
        row["seed"] not in cfg.seeds
        or folder.parent.name != f"seed_{row['seed']}"
        or row["mode"] != "sequential"
        or row["task_id"] != task_id
        or row["goal"] != cfg.goals[task_id]
        or type(row["observed_goal_count"]) is not int
        or not task_id < row["observed_goal_count"] <= len(cfg.goals)
        or type(row["steps"]) is not int
        or not 0 < row["steps"] <= training_settings(cfg, "sequential", task_id)["total_steps"]
        or type(row["final_alpha"]) not in (int, float)
        or not np.isfinite(row["final_alpha"])
        or row["final_alpha"] <= 0
    ):
        raise ValueError(f"Invalid sequential prefix metrics for task {task_id}.")
    return row


def validate_checkpoint(checkpoint, cfg, seed, folder, task):
    """Reconstruct the resolved acquisition settings saved by runner._save_task."""
    previous = task - 1
    row = prefix_metrics(cfg, folder, previous)
    settings = training_settings(cfg, "sequential", previous)
    if previous:
        settings["initial_alpha"] = prefix_metrics(cfg, folder, previous - 1)["final_alpha"]
    expected = cfg.to_dict()
    expected["training"] = settings
    # Appending goals after an acquisition cannot change that checkpoint's prefix.
    expected["goals"] = cfg.goals[: row["observed_goal_count"]]
    saved = dict(checkpoint["config"])
    # Historical Maze SAC checkpoints predate this DQN-only field.
    saved.setdefault("recovery_return_threshold", None)
    if (
        checkpoint["format_version"] != 1
        or (checkpoint["seed"], checkpoint["mode"], checkpoint["task_id"])
        != (seed, "sequential", previous)
        or row["seed"] != seed
        or saved != expected
        or row["initial_alpha"] != settings.get("initial_alpha", 1.0)
        or checkpoint["entropy_coefficient"] != row["final_alpha"]
    ):
        raise ValueError("Incoming checkpoint does not match the manifest and acquisition metrics.")


def boundary_memory(saved, cfg, task):
    """Use the final archive only for the verified, already acquired prefix."""
    if not task <= saved["completed"] <= len(cfg.goals) or any(
        i not in saved["goals"]
        or not np.array_equal(saved["goals"][i], np.asarray(cfg.goals[i], dtype=np.float32))
        for i in range(task)
    ):
        raise ValueError("Saved boundary does not contain the expected goal prefix.")
    return saved["memory"]


def prefix_buffers(memory, cfg, folder, task):
    if (
        not isinstance(memory, TaskReplayMemory)
        or memory.keep_fraction != cfg.replay_keep_fraction
        or cfg.similarity_threshold is not None
        or memory.similarity_threshold is not None
    ):
        raise ValueError("Requires independent, unmerged sequential replay.")
    if len(set(map(id, memory.buffers.values()))) != len(memory.buffers):
        raise ValueError("Aliased replay can leak later transitions.")
    if not 0 < task < len(cfg.goals) or not set(range(task)).issubset(memory.buffers):
        raise ValueError("Missing replay prefix or invalid incoming task.")
    prefix = {}
    for i in range(task):
        row = prefix_metrics(cfg, folder, i)
        buf = memory.buffers[i]
        capacity = training_settings(cfg, "sequential", i)["buffer_capacity"]
        expected = max(1, int(min(row["steps"], capacity) * cfg.replay_keep_fraction))
        if buf.capacity != capacity or len(buf) != expected or buf.pos != expected % capacity:
            raise ValueError("Unexpected prior replay capacity, size or position.")
        buf.device = "cpu"
        prefix[i] = buf
    return prefix


def run_arm(cfg, seed, task, folder, buffers, arm, updates, *, all_centres=False, before=None):
    if (
        set(buffers) != set(range(task))
        or task < 1
        or task >= len(cfg.goals)
        or cfg.environment != "maze-continuous"
        or cfg.algorithm != "sac"
        or cfg.replay_mode != "per_task"
        or cfg.carry_optimizer_state
        or cfg.entropy_transfer != "carry"
    ):
        raise ValueError("Expected the Maze SAC temperature-carry protocol and complete prefix.")
    original = cfg
    stamp = source_stamp(folder.parents[1], original)
    cfg = replace(cfg, goals=cfg.goals[: task + 1], seeds=[seed])
    settings = training_settings(cfg, "sequential", task)
    if (
        settings.get("lr_actor") != 5e-4
        or settings.get("replay_loss_coef") != 0.05
        or settings.get("actor_lr_ramp") is not None
    ):
        raise ValueError("Expected the original actor LR and critic coefficient.")
    if (
        settings.get("train_freq", 1) != 1
        or settings.get("gradient_steps", 1) != 1
        or settings.get("normalize_state_inputs")
        or settings.get("normalize_goal_inputs")
        or settings.get("warmup_action", "random") != "random"
        or updates < 1
    ):
        raise ValueError("Expected unnormalised SAC with random warmup and one update per step.")
    checkpoint_path = folder / f"task_{task - 1}/checkpoint.pt"
    input_sha256 = input_digest(checkpoint_path, buffers)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    validate_checkpoint(checkpoint, original, seed, folder, task)
    factory = partial(make_environment, cfg.environment, **cfg.environment_options)
    models = _models(cfg, factory, "cpu")
    for net, key in zip(models, ("actor", "critic", "target")):
        net.load_state_dict(checkpoint[key])
    goals = {i: np.asarray(g, dtype=np.float32) for i, g in enumerate(cfg.goals)}
    warmup = settings["warmup_steps"]
    steps = warmup + updates - 1
    if warmup < 2 or steps > settings["buffer_capacity"]:
        raise ValueError("Expected a random warmup and a horizon before replay wraparound.")
    # No wraparound before the last sample. Keep only the necessary current slots.
    settings.update(
        initial_alpha=checkpoint["entropy_coefficient"],
        total_steps=steps,
        buffer_capacity=steps,
        enable_early_stop=False,
        transfer_probe_steps=sorted(
            {0, warmup - 1, warmup, steps}
            | {warmup + n for n in (100, 1000, 5000) if warmup + n < steps}
        ),
        **ARMS[arm],
    )
    if all_centres and before is None:
        before = evaluate_centres(factory, models[0], goals)
    result = _train(
        cfg,
        models,
        factory,
        task,
        training_seed(cfg, seed, "sequential", task),
        "cpu",
        goals,
        buffers,
        settings,
    )
    probes = result.transfer_probes
    if probes[-1]["updates"] != updates or probes[0]["evaluation"] != probes[1]["evaluation"]:
        raise RuntimeError("Warmup changed the policy or update budget mismatched.")
    if not all(torch.isfinite(p).all() for net in models for p in net.parameters()):
        raise FloatingPointError("Non-finite model.")
    after = evaluate_centres(factory, result.actor, goals) if all_centres else None
    if input_sha256 != input_digest(checkpoint_path, buffers) or stamp != source_stamp(
        folder.parents[1], original
    ):
        raise RuntimeError("SAC inputs, launcher or source changed during the intervention.")
    return dict(
        seed=seed,
        task_id=task,
        arm=arm,
        updates=updates,
        steps=steps,
        lr_actor=settings["lr_actor"],
        replay_loss_coef=settings["replay_loss_coef"],
        initial_alpha=settings["initial_alpha"],
        settings=settings,
        input_sha256=input_sha256,
        **stamp,
        centres=dict(before=before, after=after) if all_centres else None,
        probes=probes,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path("runs/maze-transfer-10goals-3seeds-temperature-carry-v1/full"),
        help="Trusted local run only. Loads pickled replay.",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43])
    parser.add_argument("--tasks", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument("--arms", nargs="+", choices=list(ARMS), default=PILOT_ARMS)
    parser.add_argument(
        "--all-centres",
        action="store_true",
        help="Additionally evaluate each non-goal cell centre before and after training.",
    )
    parser.add_argument("--updates", type=int, default=101)
    parser.add_argument("--until", type=utc_deadline)
    args = parser.parse_args()
    for values in (args.seeds, args.tasks, args.arms):
        if len(values) != len(set(values)):
            parser.error("Repeated seeds, tasks or arms do not form independent runs.")
    if args.until:
        seconds = int((args.until - datetime.now(timezone.utc)).total_seconds())
        if seconds < 1:
            raise SystemExit("Deadline reached")
        signal.alarm(seconds)
    torch.set_num_threads(1)
    cfg = ExperimentConfig(
        **json.loads((args.source / "manifest.json").read_text())["config"]
    ).validate()
    if args.updates < 1 or any(not 0 < task < len(cfg.goals) for task in args.tasks):
        parser.error("Use positive updates and a valid, non-initial incoming task index.")
    if not set(args.seeds).issubset(cfg.seeds):
        parser.error("Only seeds in the source manifest are eligible.")
    if args.out.resolve().is_relative_to(args.source.resolve()):
        parser.error("Use a separate output directory outside the source run.")
    stamp = source_stamp(args.source, cfg)
    args.out.mkdir(parents=True, exist_ok=True)
    with run_lock(args.out):
        # Reject partial reruns before spending any of the requested training budget.
        for seed, task, arm in product(args.seeds, args.tasks, args.arms):
            path = args.out / f"seed_{seed}/task_{task}/{arm}-{args.updates}.json"
            if path.exists():
                raise FileExistsError(path)
        for seed in args.seeds:
            folder = args.source / f"seed_{seed}/sequential"
            memory = boundary_memory(load_boundary(folder / "boundary.pt"), cfg, max(args.tasks))
            for task in args.tasks:
                buffers = prefix_buffers(memory, cfg, folder, task)
                initial = None
                before = None
                for arm in args.arms:
                    path = args.out / f"seed_{seed}/task_{task}/{arm}-{args.updates}.json"
                    if path.exists():
                        raise FileExistsError(path)
                    row = run_arm(
                        cfg,
                        seed,
                        task,
                        folder,
                        buffers,
                        arm,
                        args.updates,
                        all_centres=args.all_centres,
                        before=before,
                    )
                    if any(row[key] != value for key, value in stamp.items()):
                        raise RuntimeError("SAC pilot provenance changed across interventions.")
                    if args.all_centres:
                        before = row["centres"]["before"]
                    start = (row["input_sha256"], row["probes"][0])
                    if initial is not None and start != initial:
                        raise RuntimeError("Unmatched starts.")
                    initial = start
                    atomic_json(path, row)
                    print(
                        seed,
                        task,
                        arm,
                        [r["success_rate"] for r in row["probes"][-1]["evaluation"]],
                        flush=True,
                    )
            del buffers, memory


if __name__ == "__main__":
    main()
