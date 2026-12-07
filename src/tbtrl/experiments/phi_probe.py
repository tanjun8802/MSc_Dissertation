"""Offline Maze representation probes; never train or overwrite source runs.

Oracle labels are privileged diagnostic data, not online RL experience. Frozen
readouts measure linear accessibility; joint fits measure adaptation capacity.
"""

import hashlib
import json
import time
from copy import deepcopy
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

from tbtrl.continuation import atomic_json, prepare_run, run_lock
from tbtrl.environments.registry import make_environment
from tbtrl.models.dqn import FactorisedQNetwork
from tbtrl.random import preserve_rng_state

from .config import ExperimentConfig


@dataclass(frozen=True)
class ProbeOptions:
    train_states: tuple[int, ...] = (8, 16, 24)
    ridge_grid: tuple[float, ...] = (1e-6, 1e-4, 1e-2, 1.0)
    joint_steps: int = 500
    joint_lr: float = 0.001
    validation_fraction: float = 0.2
    test_fraction: float = 0.2
    split_seed: int = 2026

    def validate(self):
        if not self.train_states or any(n < 1 for n in self.train_states):
            raise ValueError("train_states must contain positive counts")
        if sorted(set(self.train_states)) != list(self.train_states):
            raise ValueError("train_states must be increasing and unique")
        if not self.ridge_grid or any(not np.isfinite(x) or x <= 0 for x in self.ridge_grid):
            raise ValueError("ridge_grid must contain finite positive penalties")
        if self.joint_steps < 1 or not np.isfinite(self.joint_lr) or self.joint_lr <= 0:
            raise ValueError("joint_steps and joint_lr must be positive")
        if not (0 < self.validation_fraction < 1 and 0 < self.test_fraction < 1):
            raise ValueError("Use nonempty validation/test fractions")
        if self.validation_fraction + self.test_fraction >= 1:
            raise ValueError("Leave states for training")
        return self


def maze_reference(env, gamma):
    """Enumerate actual environment steps and solve the discounted Bellman equation.

    Time limits are omitted, matching bootstrap_on_truncation=True. Goal states
    have zero continuation and are excluded from fitting/evaluation. Slip is
    deliberately rejected rather than treating one sampled transition as truth.
    """
    if env.slip_prob != 0 or not 0 < gamma < 1:
        raise ValueError("Reference requires deterministic dynamics and 0 < gamma < 1")
    states = np.asarray(env.unwrapped._free_cells, dtype=np.float32)
    lookup = {tuple(s): i for i, s in enumerate(states)}
    goal_index = lookup[tuple(env.goal_position)]
    shape = (len(states), env.action_space.n)
    successors = np.empty(shape, dtype=np.int64)
    rewards = np.empty(shape, dtype=np.float64)
    terminal = np.zeros(shape, dtype=bool)
    for i, state in enumerate(states):
        for action in range(shape[1]):
            env.reset(seed=0, options={"start_position": state})
            sp, reward, done, _, _ = env.step(action)
            successors[i, action] = lookup[tuple(sp)]
            rewards[i, action] = reward
            terminal[i, action] = done
    rewards[goal_index] = 0
    terminal[goal_index] = True
    value = np.zeros(len(states))
    for _ in range(100000):
        q = rewards + gamma * (~terminal) * value[successors]
        updated = q.max(axis=1)
        if np.max(np.abs(updated - value)) < 1e-12:
            value = updated
            break
        value = updated
    else:
        raise RuntimeError("Reference value iteration did not converge")
    q = rewards + gamma * (~terminal) * value[successors]
    residual = np.max(np.abs(q - rewards - gamma * (~terminal) * q.max(1)[successors]))
    return dict(
        states=states,
        q=q,
        successors=successors,
        goal_index=goal_index,
        horizon=env.unwrapped.max_episode_steps,
        bellman_residual=float(residual),
    )


def state_split(reference, options, seed):
    """Keep every action at a state in the same split; budgets are nested prefixes."""
    candidates = np.delete(np.arange(len(reference["states"])), reference["goal_index"])
    order = np.random.default_rng(seed).permutation(candidates)
    nv = max(1, int(len(order) * options.validation_fraction))
    nt = max(1, int(len(order) * options.test_fraction))
    splits = dict(test=order[:nt], validation=order[nt : nt + nv], train=order[nt + nv :])
    if len(splits["train"]) < max(options.train_states):
        raise ValueError("Requested train_states exceed the available disjoint training states")
    return splits


def _inputs(model, states, device):
    obs = torch.as_tensor(states, dtype=torch.float32, device=device)
    obs = obs.repeat_interleave(model.num_actions, dim=0)
    actions = torch.eye(model.num_actions, dtype=torch.float32, device=device).repeat(
        len(states), 1
    )
    return obs, actions


def features(model, states, device):
    with torch.no_grad():
        x = model.encode_state_action(*_inputs(model, states, device))
    # Detached linear algebra is deliberately CPU float64, including on MPS.
    return x.detach().cpu().numpy().astype(np.float64).reshape(len(states), model.num_actions, -1)


def fit_readout(x, q, train, validation, ridge_grid):
    """Select ridge on validation MSE; no held-out test labels enter the fit."""
    dimension = x.shape[-1]
    xt, yt = x[train].reshape(-1, dimension), q[train].reshape(-1)
    scale = max(float(np.sqrt(np.mean(xt**2))), 1e-12)
    xt = xt / scale
    candidates = []
    for penalty in ridge_grid:
        # This solves mean squared error + penalty * ||w||^2, robust to rank loss.
        design = np.vstack([xt, np.sqrt(len(xt) * penalty) * np.eye(dimension)])
        target = np.concatenate([yt, np.zeros(dimension)])
        w = np.linalg.lstsq(design, target, rcond=None)[0] / scale
        prediction = x @ w
        error = float(np.mean((prediction[validation] - q[validation]) ** 2))
        candidates.append((error, penalty, w, prediction))
    error, penalty, w, prediction = min(candidates, key=lambda row: row[0])
    return prediction, dict(
        validation_mse=error, ridge=penalty, readout_norm=float(np.linalg.norm(w))
    )


def fit_joint(model, reference, train, validation, options, seed, device):
    """Adapt a copy of phi and a fresh free vector with matched full-batch updates.

    No acquisition regularisers or goal encoder: this is supervised diagnostic
    adaptation, not a replacement for the DQN trainer. Best validation iterate
    is selected; test labels are never used for optimisation or selection.
    """
    model = deepcopy(model).to(device)
    model.requires_grad_(False)
    model.sa_encoder.requires_grad_(True)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    vector = torch.nn.Parameter((torch.randn(model.rep_dim, generator=generator) * 0.05).to(device))
    optimizer = torch.optim.Adam([*model.sa_encoder.parameters(), vector], lr=options.joint_lr)
    obs, actions = _inputs(model, reference["states"], device)
    targets = torch.as_tensor(reference["q"], dtype=torch.float32, device=device)
    train_t = torch.as_tensor(train, dtype=torch.long, device=device)
    valid_t = torch.as_tensor(validation, dtype=torch.long, device=device)
    best = None
    for step in range(options.joint_steps + 1):
        prediction = (model.encode_state_action(obs, actions) @ vector).reshape(targets.shape)
        if step % 25 == 0 or step == options.joint_steps:
            error = float((prediction[valid_t] - targets[valid_t]).square().mean().detach().cpu())
            if best is None or error < best[0]:
                best = (
                    error,
                    step,
                    prediction.detach().cpu().numpy().copy(),
                    float(vector.detach().norm().cpu()),
                )
        if step < options.joint_steps:
            loss = (prediction[train_t] - targets[train_t]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    error, step, prediction, norm = best
    if not np.isfinite(prediction).all():
        raise FloatingPointError("Nonfinite joint probe predictions")
    return prediction, dict(
        validation_mse=error,
        selected_step=step,
        gradient_updates=options.joint_steps,
        readout_norm=norm,
    )


def decision_metrics(prediction, reference, indices):
    q, successors = reference["q"], reference["successors"]
    chosen = prediction.argmax(axis=1)
    regret = q.max(axis=1) - q[np.arange(len(q)), chosen]
    successes = []
    for start in indices:
        state = int(start)
        for _ in range(reference["horizon"]):
            state = int(successors[state, chosen[state]])
            if state == reference["goal_index"]:
                break
        successes.append(state == reference["goal_index"])
    return dict(
        test_mse=float(np.mean((prediction[indices] - q[indices]) ** 2)),
        optimal_action_fraction=float(np.mean(regret[indices] <= 1e-7)),
        action_regret=float(np.mean(regret[indices])),
        test_start_success=float(np.mean(successes)),
    )


def probe_checkpoint(checkpoint, goal_id, options, *, device="cpu"):
    """Probe one saved source/goal pair, preserving the caller's RNG and source."""
    options.validate()
    with preserve_rng_state():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        config = ExperimentConfig(**saved["config"])
        if (
            saved.get("format_version") != 1
            or config.algorithm != "dqn"
            or config.environment not in ("maze-discrete", "fourrooms-discrete")
        ):
            raise ValueError("Probe requires a format-1 discrete Maze DQN checkpoint")
        if not config.training.get("bootstrap_on_truncation", True):
            raise ValueError("Time-independent oracle requires bootstrap_on_truncation=True")
        if not 0 <= goal_id < len(config.goals):
            raise ValueError("Unknown goal_id")
        if (
            goal_id > saved["task_id"]
            and config.goals[goal_id] in config.goals[: saved["task_id"] + 1]
        ):
            raise ValueError(
                "Next goal was already seen: cannot label this as unseen-task transfer"
            )
        seed = int(saved["seed"])
        # Architecture and random features are paired across source conditions/boundaries.
        torch.manual_seed(seed + 104729)
        random_model = FactorisedQNetwork(2, 4, **config.model).to(device)
        learned = deepcopy(random_model)
        learned.load_state_dict(saved["network"])
        learned.eval()
        env = make_environment(
            config.environment, config.goals[goal_id], **config.environment_options
        )
        try:
            reference = maze_reference(env, config.training.get("gamma", 0.99))
        finally:
            env.close()
        splits = state_split(reference, options, options.split_seed + seed * 101 + goal_id)
        states = reference["states"]
        xf = features(learned, states, device)
        xr = features(random_model, states, device)
        obs, actions = _inputs(learned, states, device)
        # A deliberately lower-capacity raw-coordinate/action baseline with an intercept.
        raw = torch.cat([obs, actions, torch.ones_like(obs[:, :1])], dim=1)
        raw = raw.cpu().numpy().astype(np.float64).reshape(len(states), 4, -1)
        with torch.no_grad():
            goal = torch.tensor(config.goals[goal_id], dtype=torch.float32, device=device)
            original = (
                learned.q_val_for_argmax_action(
                    torch.tensor(states, dtype=torch.float32, device=device), goal
                )
                .cpu()
                .numpy()
            )
        rows, predictions = [], []
        for count in options.train_states:
            train, validation = splits["train"][:count], splits["validation"]
            fits = {"original": (original, {})}
            for name, x in (("learned-frozen", xf), ("random-frozen", xr), ("raw-linear", raw)):
                fits[name] = fit_readout(x, reference["q"], train, validation, options.ridge_grid)
            for name, model in (("learned-joint", learned), ("random-joint", random_model)):
                fits[name] = fit_joint(
                    model, reference, train, validation, options, seed + goal_id * 1009, device
                )
            for method, (prediction, details) in fits.items():
                if not np.isfinite(prediction).all():
                    raise FloatingPointError(f"Nonfinite {method} predictions")
                rows.append(
                    dict(
                        method=method,
                        train_states=count,
                        train_labels=count * 4,
                        validation_labels=len(validation) * 4,
                        seed=seed,
                        source_task=saved["task_id"],
                        goal_id=goal_id,
                        kind="next-task" if goal_id > saved["task_id"] else "old-task",
                        **decision_metrics(prediction, reference, splits["test"]),
                        **details,
                    )
                )
                predictions.append(dict(method=method, train_states=count, q=prediction.tolist()))
        return dict(
            rows=rows,
            predictions=predictions,
            states=states.tolist(),
            q_star=reference["q"].tolist(),
            goal=config.goals[goal_id],
            splits={k: v.tolist() for k, v in splits.items()},
            bellman_residual=reference["bellman_residual"],
        )


def _fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_phi_study(
    sources,
    output,
    *,
    options=ProbeOptions(),
    source_tasks=(0, 3, 7, 10),
    seeds=(42, 123, 456),
    old_goal_ids=None,
    device="cpu",
    resume=True,
):
    """Next-task probes use pre-arrival checkpoints; old-task probes use the final one.

    Save each completed source/goal pair atomically. Resume validates source
    fingerprints and the complete protocol before reusing a trial. Source
    continuation manifests are only read, never migrated or modified.
    """
    options.validate()
    if not sources or not seeds:
        raise ValueError("Specify at least one source and seed")
    output = Path(output).resolve()
    jobs, provenance = [], {}
    for case, source in sources.items():
        if Path(case).name != case or case in (".", ".."):
            raise ValueError("Case names must be single path components")
        source = Path(source).resolve()
        if output == source or output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError("Probe output and source runs must be separate")
        manifest = json.loads((source / "manifest.json").read_text())
        config = manifest["config"]
        final_id = len(config["goals"]) - 1
        old_ids = list(range(final_id)) if old_goal_ids is None else list(old_goal_ids)
        if any(t < 0 or t >= final_id for t in source_tasks):
            raise ValueError("source_tasks must have a following unseen task")
        if any(g < 0 or g >= final_id for g in old_ids):
            raise ValueError("old_goal_ids must precede the final acquisition task")
        provenance[str(source / "manifest.json")] = _fingerprint(source / "manifest.json")
        for seed in seeds:
            if seed not in config["seeds"]:
                raise ValueError(f"Missing source seed {seed}")
            pairs = [(t, t + 1) for t in source_tasks] + [(final_id, g) for g in old_ids]
            for task, goal in pairs:
                path = source / f"seed_{seed}/sequential/task_{task}/checkpoint.pt"
                provenance[str(path)] = _fingerprint(path)
                jobs.append(
                    dict(case=case, seed=seed, source_task=task, goal_id=goal, checkpoint=str(path))
                )
    if not jobs:
        raise ValueError("No probe trials requested")
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output), preserve_rng_state():
        specification = dict(
            kind="offline-phi-probe-v1",
            options=asdict(options),
            device=str(device),
            provenance=provenance,
        )
        prepare_run(output, specification, jobs, resume=resume)
        atomic_json(output / "manifest.json", dict(**specification, jobs=jobs))
        rows = []
        for index, job in enumerate(jobs):
            directory = (
                output / job["case"] / f"seed_{job['seed']}" / f"after_{job['source_task'] + 1}"
            )
            path = directory / f"goal_{job['goal_id']}.json"
            if path.exists():
                trial = json.loads(path.read_text())
            else:
                started = time.perf_counter()
                trial = probe_checkpoint(job["checkpoint"], job["goal_id"], options, device=device)
                if any(
                    r["seed"] != job["seed"] or r["source_task"] != job["source_task"]
                    for r in trial["rows"]
                ):
                    raise ValueError("Checkpoint metadata differs from requested source")
                trial.update(job=job, elapsed_seconds=time.perf_counter() - started)
                for row in trial["rows"]:
                    row["case"] = job["case"]
                atomic_json(path, trial)
            rows.extend(trial["rows"])
            atomic_json(output / "summary.json", rows)
            print(
                f"Phi probe {index + 1}/{len(jobs)}: {job['case']} seed={job['seed']} "
                f"after={job['source_task'] + 1} goal={job['goal_id']}",
                flush=True,
            )
        return rows
