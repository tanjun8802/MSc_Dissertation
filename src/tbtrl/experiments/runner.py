"""Scratch, sequential transfer, retention, and independent recovery experiments."""

import json
import logging
import platform
import shutil
import subprocess
import sys
from contextlib import contextmanager, nullcontext
from copy import deepcopy
from dataclasses import asdict, replace
from functools import partial
from importlib.metadata import version
from pathlib import Path

import gymnasium
import numpy as np
import torch

from tbtrl.continuation import atomic_json, prepare_run, run_lock, save_progress
from tbtrl.environments.registry import make_environment
from tbtrl.evaluation import evaluate_policy_metrics, make_policy, task_evaluation_seed
from tbtrl.global_replay import GlobalReplayMemory
from tbtrl.models.dqn import FactorisedQNetwork
from tbtrl.models.goal_control import GoalQControl
from tbtrl.models.sac import (
    FactorisedGaussianActor,
    FactorisedTwinCritic,
    GaussianActor,
    MLPTwinCritic,
)
from tbtrl.random import preserve_rng_state, set_seed
from tbtrl.replay import TaskReplayMemory
from tbtrl.training.dqn import train_dqn
from tbtrl.training.sac import train_sac

from .config import training_seed, training_settings
from .continuation import load_sequence, save_sequence

logger = logging.getLogger(__name__)


def _models(config, factory, device):
    env = factory(goal=config.goals[0])
    try:
        if len(env.observation_space.shape) != 1:
            raise ValueError("Adapt observations to a flat vector before using TBTRL.")
        obs_dim, goal_dim = env.observation_space.shape[0], len(config.goals[0])
        if config.algorithm == "dqn":
            if not isinstance(env.action_space, gymnasium.spaces.Discrete):
                raise ValueError("DQN requires Discrete actions.")
            network = (
                FactorisedQNetwork
                if config.critic_type == "factorised"
                else partial(GoalQControl, kind=config.critic_type)
            )
            model = network(obs_dim, env.action_space.n, goal_dim, **config.model).to(device)
            target = network(obs_dim, env.action_space.n, goal_dim, **config.model).to(device)
            target.load_state_dict(model.state_dict())
            return model, target
        if not isinstance(env.action_space, gymnasium.spaces.Box):
            raise ValueError("SAC requires Box actions.")
        act_dim = env.action_space.shape[0]
        if config.actor_type == "factorised":
            actor = FactorisedGaussianActor(obs_dim, act_dim, goal_dim, **config.actor_model).to(
                device
            )
        else:
            actor = GaussianActor(
                obs_dim, act_dim, goal_dim, net_arch=(config.model.get("hidden_dim", 64),) * 2
            ).to(device)
        critic_class = FactorisedTwinCritic if config.critic_type == "factorised" else MLPTwinCritic
        with preserve_rng_state() if config.independent_model_initialization else nullcontext():
            if config.independent_model_initialization:
                # A fresh analysis kernel may have a 64-bit PyTorch seed.
                set_seed((int(torch.initial_seed()) + 7919) % 2**32)
            critic = critic_class(obs_dim, act_dim, goal_dim, **config.model).to(device)
            target = critic_class(obs_dim, act_dim, goal_dim, **config.model).to(device)
        target.load_state_dict(critic.state_dict())
        return actor, critic, target
    finally:
        env.close()


def _train(
    config,
    models,
    factory,
    task_id,
    seed,
    device,
    goals,
    buffers,
    settings,
    memory=None,
    optimizer_state=None,
    selector_state=None,
    admit_task=True,
):
    env = factory(goal=config.goals[task_id])
    common = dict(
        seed=seed,
        env=env,
        goal=config.goals[task_id],
        task_id=task_id,
        device=device,
        make_env=factory,
        task_goals=goals,
        replay_task_buffers=buffers,
        admit_task=admit_task,
        **settings,
    )
    if isinstance(memory, GlobalReplayMemory):
        common["current_buffer"] = memory.begin_task()
    logger.info(
        "Training task=%s goal=%s seed=%s settings=%s",
        task_id,
        config.goals[task_id],
        seed,
        settings,
    )
    try:
        if config.algorithm == "dqn":
            return train_dqn(
                q_network=models[0],
                q_target_network=models[1],
                selector_state=selector_state,
                **common,
            )
        return train_sac(
            actor=models[0],
            critic=models[1],
            critic_target=models[2],
            optimizer_state=optimizer_state,
            selector_state=selector_state,
            **common,
        )
    finally:
        env.close()


def _memory(config, factory, device):
    if config.replay_mode == "per_task":
        return TaskReplayMemory(config.replay_keep_fraction, config.similarity_threshold)
    env = factory(goal=config.goals[0])
    try:
        if not callable(getattr(env, "relabel_transitions", None)):
            raise ValueError("Global replay requires environment reward/termination relabelling.")
        return GlobalReplayMemory(
            config.global_replay_capacity,
            config.recent_replay_capacity,
            env.observation_space.shape[0],
            1 if config.algorithm == "dqn" else env.action_space.shape[0],
            device,
            discrete=config.algorithm == "dqn",
            keep_fraction=config.replay_keep_fraction,
            similarity_threshold=config.similarity_threshold,
            max_groups=config.replay_max_groups,
            compression=config.archive_compression,
        )
    finally:
        env.close()


def _archive_global(config, memory, result, task_id, goals, device):
    if config.archive_compression == "per_goal":
        memory.finish_task(task_id, None)
        return
    # Only the bounded representative set is compared; no task-by-task N^2 matrix.
    ids = memory.representatives + [task_id]
    values = torch.as_tensor(
        np.asarray([goals[i] for i in ids]), dtype=torch.float32, device=device
    )
    with torch.no_grad():
        if config.algorithm == "dqn":
            branches = [result.network.encode_goal(values)]
        else:
            if config.training.get("normalize_goal_inputs", False):
                values = result.goal_normalizer.normalize(
                    values, clip=config.training.get("obs_norm_clip", 10.0)
                )
            branches = [result.critic.psi1_forward(values), result.critic.psi2_forward(values)]
        cosines = []
        for embeddings in branches:
            unit = torch.nn.functional.normalize(embeddings, dim=-1)
            cosines.append(unit @ unit.T)
        similarities = torch.stack(cosines).mean(dim=0).cpu().numpy()
    memory.finish_task(task_id, similarities)


def _record_memory(directory, record, memory):
    if isinstance(memory, GlobalReplayMemory):
        record["replay_memory"] = memory.stats()
        (directory / "metrics.json").write_text(
            json.dumps(record, indent=2, allow_nan=False) + "\n"
        )
        logger.info("Global replay: %s", json.dumps(record["replay_memory"]))


def _evaluate(config, result, factory, seed):
    rows = []
    for task_id, goal in enumerate(config.goals):
        env = factory(goal=goal)
        try:
            policy = make_policy(
                result,
                goal,
                config.algorithm,
                normalize_state=config.training.get("normalize_state_inputs", False),
                normalize_goal=config.training.get("normalize_goal_inputs", False),
                clip=config.training.get("obs_norm_clip", 10.0),
            )
            options = (
                dict(
                    success_metric=config.training.get("eval_success_metric", "ever"),
                    hold_steps=config.training.get("eval_hold_steps", 10),
                )
                if config.algorithm == "sac"
                else {}
            )
            metrics = evaluate_policy_metrics(
                env,
                policy,
                goal,
                config.post_eval_episodes or config.eval_episodes,
                seed=task_evaluation_seed(seed, task_id),
                **options,
            )
            if not np.isfinite(metrics["final_distance"]):
                metrics["final_distance"] = None
            rows.append(dict(task_id=task_id, **metrics))
        finally:
            env.close()
    return rows


def _normalizer_state(normalizer):
    return {name: getattr(normalizer, name).detach().cpu() for name in ("mean", "var", "count")}


def _save_task(directory, result, config, seed, task_id, mode, evaluations):
    directory.mkdir(parents=True, exist_ok=False)
    record = dict(
        seed=seed,
        task_id=task_id,
        goal=config.goals[task_id],
        mode=mode,
        observed_goal_count=len(config.goals),
        **(dict(after_tasks=len(config.goals)) if mode == "recovery" else {}),
        steps=result.steps,
        steps_to_threshold=result.steps_to_threshold,
        solved=result.steps_to_threshold is not None,
        elapsed_seconds=result.elapsed_seconds,
        learning_curve=result.evaluations,
        evaluation=evaluations,
    )
    if config.algorithm == "dqn":
        checkpoint = {"network": result.network.state_dict(), "target": result.target.state_dict()}
    else:
        checkpoint = {
            "actor": result.actor.state_dict(),
            "critic": result.critic.state_dict(),
            "target": result.target.state_dict(),
            "state_normalizer": _normalizer_state(result.state_normalizer),
            "goal_normalizer": _normalizer_state(result.goal_normalizer),
            "entropy_coefficient": result.entropy_coefficient,
        }
        record["parameter_counts"] = {
            "actor": sum(p.numel() for p in result.actor.parameters()),
            "critic": sum(p.numel() for p in result.critic.parameters()),
        }
        record["success_curve"] = result.success_rates
        record["evaluation_details"] = result.evaluation_details
        record["success_metric"] = config.training.get("eval_success_metric", "ever")
        record["initial_alpha"] = (
            config.training.get("initial_alpha", 1.0)
            if config.training.get("ent_coef", "auto") == "auto"
            else float(config.training["ent_coef"])
        )
        record["final_alpha"] = result.entropy_coefficient
        if result.transfer_probes:
            record["transfer_probes"] = result.transfer_probes
            (directory / "transfer-probes.json").write_text(
                json.dumps(result.transfer_probes, indent=2, allow_nan=False) + "\n"
            )
    if getattr(result, "selector_state", {}):
        state = result.selector_state
        if mode == "recovery" and config.recovery_return_threshold is not None:
            record["recovery_target"] = dict(
                metric="mean_return", value=config.recovery_return_threshold
            )
        record["bounded_replay"] = dict(
            options=state["options"],
            completed=state["completed"],
            updates=state["updates"],
            candidate_count=len(state["reservoir"]) + (state["newest"] is not None),
            weighting_gradient_passes=state.get("gradient_passes", 0),
        )
        record["replay_diagnostics"] = result.replay_diagnostics
        (directory / "replay-diagnostics.json").write_text(
            json.dumps(result.replay_diagnostics, indent=2, allow_nan=False) + "\n"
        )
    checkpoint.update(
        config=asdict(config), seed=seed, task_id=task_id, mode=mode, format_version=1
    )
    torch.save(checkpoint, directory / "checkpoint.pt")
    (directory / "metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    with (directory / "losses.jsonl").open("w") as stream:
        for row in result.losses:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
    return record


def _run_experiment(
    config,
    output_dir,
    *,
    device="cpu",
    modes=("scratch", "sequential", "recovery"),
    on_task_end=None,
):
    """Run explicit task sequences; recovery starts from the same final model each time.

    Full state is committed between tasks. Incomplete tasks restart from the
    preceding boundary; scratch and sequential progress are independent.
    """
    config.validate()
    if not modes or set(modes) - {"scratch", "sequential", "recovery"}:
        raise ValueError("Select scratch, sequential and/or recovery modes.")
    if "recovery" in modes and "sequential" not in modes:
        raise ValueError("Recovery requires sequential training in the same run.")
    output = Path(output_dir)
    factory = partial(make_environment, config.environment, **config.environment_options)
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True).strip())
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    manifest = dict(
        config=asdict(config),
        git_commit=commit,
        git_dirty=dirty,
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        gymnasium=gymnasium.__version__,
        device=str(device),
        modes=list(modes),
    )
    if config.environment.startswith("fetch-"):
        manifest["gymnasium_robotics"] = version("gymnasium-robotics")
        manifest["mujoco"] = version("mujoco")
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    records = []
    for seed in config.seeds:
        final_result = None
        sequential_memory = None
        sequential_goals = None
        for mode in ("scratch", "sequential"):
            if mode not in modes:
                continue
            set_seed(seed)
            models = _models(config, factory, device) if mode == "sequential" else None
            memory = _memory(config, factory, device)
            task_goals = {}
            mode_dir = output / f"seed_{seed}" / mode
            boundary = mode_dir / "boundary.pt"
            completed_path = mode_dir / "completed.json"
            completed = 0
            if mode == "sequential" and boundary.exists():
                saved = load_sequence(boundary, device)
                completed = saved["completed"]
                final_result = saved["result"]
                memory, task_goals = saved["memory"], saved["goals"]
                models = (
                    (final_result.network, final_result.target)
                    if config.algorithm == "dqn"
                    else (final_result.actor, final_result.critic, final_result.target)
                )
                sequential_memory, sequential_goals = memory, task_goals
            elif mode == "scratch" and completed_path.exists():
                completed = json.loads(completed_path.read_text())["completed"]
                if config.scratch_seen_goals:
                    task_goals = {
                        i: np.asarray(g, dtype=np.float32)
                        for i, g in enumerate(config.goals[:completed])
                    }
            for task_id, goal in enumerate(config.goals):
                directory = mode_dir / f"task_{task_id}"
                if task_id < completed:
                    record = json.loads((directory / "metrics.json").read_text())
                    records.append(record)
                    logger.info("Reusing completed %s seed=%s task=%s", mode, seed, task_id)
                    if on_task_end is not None and hasattr(on_task_end, "show_cached"):
                        on_task_end.show_cached(record, directory)
                    continue
                if directory.exists():
                    # The manifest was validated and no boundary committed this task.
                    shutil.rmtree(directory)
                if mode == "scratch":
                    set_seed(training_seed(config, seed, mode, task_id))
                    models = _models(config, factory, device)
                    if config.replay_mode == "global":
                        memory = _memory(config, factory, device)
                    if not config.scratch_seen_goals:
                        task_goals = {}
                task_goals[task_id] = np.asarray(goal, dtype=np.float32)
                settings = training_settings(config, mode, task_id)
                if (
                    mode == "sequential"
                    and final_result is not None
                    and config.entropy_transfer == "carry"
                ):
                    settings["initial_alpha"] = final_result.entropy_coefficient
                    logger.info(
                        "Carrying temperature into task=%s: alpha=%.8g",
                        task_id,
                        settings["initial_alpha"],
                    )
                logger.info("=== %s | seed=%s | task=%s | goal=%s ===", mode, seed, task_id, goal)
                before = _snapshot(models, config.algorithm) if on_task_end else None
                result = _train(
                    config,
                    models,
                    factory,
                    task_id,
                    training_seed(config, seed, mode, task_id),
                    device,
                    task_goals,
                    memory.buffers if mode == "sequential" else {},
                    settings,
                    memory,
                    final_result.optimizer_state
                    if config.carry_optimizer_state
                    and mode == "sequential"
                    and final_result is not None
                    else None,
                    selector_state=getattr(final_result, "selector_state", {})
                    if mode == "sequential" and final_result is not None
                    else None,
                )
                task_config = replace(config, training=settings)
                if mode == "sequential" and isinstance(memory, GlobalReplayMemory):
                    _archive_global(task_config, memory, result, task_id, task_goals, device)
                evaluation = _evaluate(task_config, result, factory, seed)
                records.append(
                    _save_task(
                        output / f"seed_{seed}" / mode / f"task_{task_id}",
                        result,
                        task_config,
                        seed,
                        task_id,
                        mode,
                        evaluation,
                    )
                )
                _record_memory(
                    output / f"seed_{seed}" / mode / f"task_{task_id}", records[-1], memory
                )
                logger.info(
                    "Completed %s task=%s steps=%s threshold_steps=%s elapsed=%.2fs",
                    mode,
                    task_id,
                    result.steps,
                    result.steps_to_threshold,
                    result.elapsed_seconds,
                )
                if mode == "sequential":
                    similarities = None
                    if (
                        config.algorithm == "dqn"
                        and not isinstance(memory, GlobalReplayMemory)
                        and task_id > 0
                        and config.similarity_threshold is not None
                    ):
                        with torch.no_grad():
                            goals_t = torch.as_tensor(
                                np.asarray(list(task_goals.values())),
                                dtype=torch.float32,
                                device=device,
                            )
                            embeddings = torch.nn.functional.normalize(
                                result.network.encode_goal(goals_t), dim=-1
                            )
                            similarities = (embeddings[-1] @ embeddings[:-1].T).cpu().numpy()
                    if not isinstance(memory, GlobalReplayMemory):
                        memory.add(task_id, result.buffer, similarities)
                    final_result, sequential_memory, sequential_goals = result, memory, task_goals
                    save_sequence(
                        boundary,
                        result=result,
                        memory=memory,
                        goals=task_goals,
                        completed=task_id + 1,
                    )
                else:
                    atomic_json(completed_path, dict(completed=task_id + 1))
                save_progress(output / "summary.json", records, endpoint=len(config.goals))
                if on_task_end:
                    on_task_end(
                        result=result,
                        config=task_config,
                        factory=factory,
                        record=records[-1],
                        task_goals=deepcopy(task_goals),
                        before=before,
                        directory=output / f"seed_{seed}" / mode / f"task_{task_id}",
                    )
        if "recovery" in modes:
            recovery_root = output / f"seed_{seed}" / "recovery" / f"after_{len(config.goals)}"
            retention = (
                _evaluate(config, final_result, factory, seed)
                if any(
                    not (recovery_root / f"task_{i}" / "complete.json").exists()
                    for i in range(len(config.goals))
                )
                else None
            )
            for task_id, goal in enumerate(config.goals):
                directory = recovery_root / f"task_{task_id}"
                receipt = directory / "complete.json"
                if receipt.exists():
                    record = json.loads((directory / "metrics.json").read_text())
                    records.append(record)
                    if on_task_end is not None and hasattr(on_task_end, "show_cached"):
                        on_task_end.show_cached(record, directory)
                    continue
                if directory.exists():
                    shutil.rmtree(directory)
                recovery_memory = None
                recovery_metric = (
                    "mean_return"
                    if config.recovery_return_threshold is not None
                    else "success_rate"
                )
                recovery_threshold = (
                    config.recovery_return_threshold
                    if config.recovery_return_threshold is not None
                    else config.recovery_threshold
                )
                if (
                    recovery_threshold is not None
                    and retention[task_id][recovery_metric] >= recovery_threshold
                ):
                    record = dict(
                        seed=seed,
                        task_id=task_id,
                        goal=goal,
                        mode="recovery",
                        after_tasks=len(config.goals),
                        recovery_performed=False,
                        steps=0,
                        steps_to_threshold=0,
                        solved=True,
                        elapsed_seconds=0.0,
                        learning_curve=[],
                        evaluation=retention,
                    )
                    if config.recovery_return_threshold is not None:
                        record["recovery_target"] = dict(
                            metric="mean_return", value=recovery_threshold
                        )
                    directory = recovery_root / f"task_{task_id}"
                    directory.mkdir(parents=True)
                    (directory / "metrics.json").write_text(json.dumps(record, indent=2) + "\n")
                    records.append(record)
                    atomic_json(receipt, dict(after_tasks=len(config.goals)))
                    save_progress(output / "summary.json", records, endpoint=len(config.goals))
                    logger.info(
                        "Recovery skipped: seed=%s task=%s %s=%.3f threshold=%.3f",
                        seed,
                        task_id,
                        recovery_metric,
                        retention[task_id][recovery_metric],
                        recovery_threshold,
                    )
                    continue
                if config.algorithm == "dqn":
                    models = deepcopy((final_result.network, final_result.target))
                    buffers = {}
                else:
                    models = deepcopy(
                        (final_result.actor, final_result.critic, final_result.target)
                    )
                    buffers = {
                        key: value
                        for key, value in sequential_memory.buffers.items()
                        if key != task_id
                    }
                if isinstance(sequential_memory, GlobalReplayMemory):
                    recovery_memory = sequential_memory.fork()
                    buffers = {
                        key: value
                        for key, value in recovery_memory.buffers.items()
                        if key != task_id
                    }
                settings = training_settings(config, "recovery", task_id)
                if config.entropy_transfer == "carry":
                    settings["initial_alpha"] = final_result.entropy_coefficient
                    logger.info(
                        "Recovery task=%s starts from final sequential alpha=%.8g",
                        task_id,
                        settings["initial_alpha"],
                    )
                before = _snapshot(models, config.algorithm) if on_task_end else None
                logger.info("=== recovery | seed=%s | task=%s | goal=%s ===", seed, task_id, goal)
                result = _train(
                    config,
                    models,
                    factory,
                    task_id,
                    training_seed(config, seed, "recovery", task_id),
                    device,
                    deepcopy(sequential_goals),
                    buffers,
                    settings,
                    recovery_memory,
                    final_result.optimizer_state if config.carry_optimizer_state else None,
                    selector_state=deepcopy(getattr(final_result, "selector_state", {})),
                    admit_task=False,
                )
                task_config = replace(config, training=settings)
                evaluation = _evaluate(task_config, result, factory, seed)
                records.append(
                    _save_task(
                        recovery_root / f"task_{task_id}",
                        result,
                        task_config,
                        seed,
                        task_id,
                        "recovery",
                        evaluation,
                    )
                )
                _record_memory(
                    recovery_root / f"task_{task_id}",
                    records[-1],
                    recovery_memory,
                )
                atomic_json(receipt, dict(after_tasks=len(config.goals)))
                save_progress(output / "summary.json", records, endpoint=len(config.goals))
                if on_task_end:
                    on_task_end(
                        result=result,
                        config=task_config,
                        factory=factory,
                        record=records[-1],
                        task_goals=deepcopy(sequential_goals),
                        before=before,
                        directory=recovery_root / f"task_{task_id}",
                    )
                logger.info(
                    "Completed recovery task=%s steps=%s threshold_steps=%s elapsed=%.2fs",
                    task_id,
                    result.steps,
                    result.steps_to_threshold,
                    result.elapsed_seconds,
                )
    atomic_json(output / "summary.json", records)
    return json.loads((output / "summary.json").read_text())


def _snapshot(models, algorithm):
    names = ("q", "target") if algorithm == "dqn" else ("actor", "critic", "target")
    return {
        f"{group}.{name}": p.detach().cpu().clone()
        for group, model in zip(names, models)
        for name, p in model.named_parameters()
    }


@contextmanager
def _training_log(output, verbose):
    """Scope notebook stdout and file handlers; re-execution never duplicates logs."""
    package_logger = logging.getLogger("tbtrl")
    old_level, old_propagate = package_logger.level, package_logger.propagate
    handlers = [logging.FileHandler(output / "training.log")]
    if verbose:
        handlers.append(logging.StreamHandler(sys.stdout))
    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s", datefmt="%H:%M:%S"))
        package_logger.addHandler(handler)
    package_logger.setLevel(logging.INFO)
    package_logger.propagate = False
    try:
        yield
    finally:
        for handler in handlers:
            package_logger.removeHandler(handler)
            handler.close()
        package_logger.setLevel(old_level)
        package_logger.propagate = old_propagate


def run_experiment(
    config,
    output_dir,
    *,
    device="cpu",
    modes=("scratch", "sequential", "recovery"),
    on_task_end=None,
    verbose=True,
    resume=False,
):
    """Run experiments with live/file logging and an optional per-goal diagnostic callback.

    The callback runs immediately after each trained goal, before the next goal.
    Use NotebookDiagnostics for inline plots and saved numeric diagnostics.
    """
    config.validate()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=resume)
    with run_lock(output):
        settings = asdict(config)
        settings.pop("goals")
        prepare_run(
            output,
            dict(
                kind="rl",
                config=settings,
                device=str(device),
                modes=[m for m in modes if m != "recovery"],
            ),
            config.goals,
            resume=resume,
        )
        with _training_log(output, verbose):
            return _run_experiment(
                config, output, device=device, modes=modes, on_task_end=on_task_end
            )
