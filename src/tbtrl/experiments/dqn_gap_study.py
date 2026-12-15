"""Matched SIGReg x advantage-learning configurations and saved-critic margin audit."""

import hashlib
import json
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from tbtrl.continuation import atomic_json, prepare_run, run_lock
from tbtrl.environments.registry import make_environment
from tbtrl.models.dqn import FactorisedQNetwork
from tbtrl.random import preserve_rng_state
from tbtrl.training.action_gap import validate_advantage_alpha

from .config import ExperimentConfig
from .phi_probe import decision_metrics, features, maze_reference

GAP_CASES = ("sigreg-on_gap-off", "sigreg-off_gap-off", "sigreg-on_gap-on", "sigreg-off_gap-on")


def configure_gap_study(base, *, alpha=0.5, smoke=False):
    """Only covariance regularisation and the TD operator differ between cases.

    Full runs keep the preceding fixed-budget protocol. Smoke uses three tasks
    and K=2, exercising two historical objectives without scientific claims.
    """
    validate_advantage_alpha(alpha)
    if alpha == 0 or base.algorithm != "dqn" or base.training.get("sigreg_coef", 0) <= 0:
        raise ValueError("Supply a positive gap alpha and a DQN base with SIGReg enabled")
    if base.training.get("k_replay") is None:
        raise ValueError("The factorial study requires bounded K replay")
    config = deepcopy(base.smoke() if smoke else base)
    if smoke:
        config.goals = deepcopy(base.goals[:3])
        config.training["k_replay"].update(
            max_tasks=2, sample_budget=8, candidate_capacity=4, refresh_updates=2
        )
    config.training["enable_early_stop"] = False
    cases = {}
    for name in GAP_CASES:
        variant = deepcopy(config)
        variant.name = f"{base.name}-{name}"
        values = dict(
            sigreg_coef=base.training["sigreg_coef"] if name.startswith("sigreg-on") else 0.0,
            advantage_alpha=alpha if name.endswith("gap-on") else 0.0,
            enable_early_stop=False,
        )
        variant.training.update(values)
        # These factors must not be silently undone by task/phase overrides.
        for phase in (variant.first_task, variant.scratch, variant.recovery):
            for key in values:
                phase.pop(key, None)
        cases[name] = variant.validate()
    return cases


def action_margin_metrics(values, oracle_values, *, tolerance=1e-7):
    """Gap from the best acceptable action to the best genuinely worse action.

    Switching between equally optimal actions is not an error. Rows with no
    inferior action have no meaningful margin and return None, not infinity.
    Correctness follows the actual argmax tie rule, not just the margin sign.
    """
    values, oracle_values = np.asarray(values), np.asarray(oracle_values)
    good = oracle_values >= oracle_values.max(axis=1, keepdims=True) - tolerance
    best_good = np.max(np.where(good, values, -np.inf), axis=1)
    best_bad = np.max(np.where(~good, values, -np.inf), axis=1)
    gaps = best_good - best_bad
    return dict(
        correct=good[np.arange(len(values)), values.argmax(1)].tolist(),
        good_margin=[float(g) if np.isfinite(g) else None for g in gaps],
        oracle_optimal_actions=good.tolist(),
    )


def _fingerprint(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def audit_action_margins(sources, output, *, seeds=None, max_tasks=None, device="cpu", resume=True):
    """Audit original sequential critics, without fitting readouts or updating models.

    Each checkpoint/goal is evaluated on every nonterminal free cell. Oracle
    information exists only in this offline audit. Preserve complete raw Q
    profiles, correctness, initial margins, subsequent losses and recovery.
    """
    output = Path(output).resolve()
    jobs, provenance = [], {}
    if not sources:
        raise ValueError("Supply saved source runs")
    for case, source in sources.items():
        if Path(case).name != case or case in (".", ".."):
            raise ValueError("Case names must be single path components")
        source = Path(source).resolve()
        if output == source or output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError("Audit output must be separate from source runs")
        manifest_path = source / "manifest.json"
        manifest = json.loads(manifest_path.read_text())
        config = ExperimentConfig(**manifest["config"])
        if config.algorithm != "dqn" or config.environment not in (
            "maze-discrete",
            "fourrooms-discrete",
        ):
            raise ValueError("Margin audit requires discrete Maze DQN checkpoints")
        if not config.training.get("bootstrap_on_truncation", True):
            raise ValueError("Stationary oracle requires bootstrap_on_truncation=True")
        count = len(config.goals) if max_tasks is None else min(max_tasks, len(config.goals))
        if count < 2:
            raise ValueError("Audit needs at least two successive tasks")
        requested_seeds = config.seeds if seeds is None else list(seeds)
        if not requested_seeds or not set(requested_seeds).issubset(config.seeds):
            raise ValueError("Requested seeds must exist in each source")
        provenance[str(manifest_path)] = _fingerprint(manifest_path)
        for seed in requested_seeds:
            for task in range(count):
                path = source / f"seed_{seed}/sequential/task_{task}/checkpoint.pt"
                provenance[str(path)] = _fingerprint(path)
                jobs.append(
                    dict(
                        case=case,
                        seed=seed,
                        task_id=task,
                        checkpoint=str(path),
                        source_manifest=str(manifest_path),
                    )
                )
    output.mkdir(parents=True, exist_ok=True)
    with run_lock(output), preserve_rng_state():
        specification = dict(
            kind="dqn-action-margin-audit-v1", device=str(device), provenance=provenance
        )
        prepare_run(output, specification, jobs, resume=resume)
        atomic_json(output / "manifest.json", dict(**specification, jobs=jobs))
        initial, previous, references = {}, {}, {}
        rows = []
        for index, job in enumerate(jobs):
            path = output / job["case"] / f"seed_{job['seed']}" / f"task_{job['task_id']}.json"
            if path.exists():
                snapshot = json.loads(path.read_text())
            else:
                start = time.perf_counter()
                saved = torch.load(job["checkpoint"], map_location="cpu", weights_only=True)
                config = ExperimentConfig(**saved["config"])
                manifest_config = json.loads(Path(job["source_manifest"]).read_text())["config"]
                if (
                    saved.get("format_version") != 1
                    or saved["seed"] != job["seed"]
                    or saved["task_id"] != job["task_id"]
                    or saved["mode"] != "sequential"
                    or len(config.goals) <= job["task_id"]
                    or config.goals != manifest_config["goals"][: len(config.goals)]
                    or config.environment != manifest_config["environment"]
                    or config.model != manifest_config["model"]
                    or config.training.get("gamma", 0.99)
                    != manifest_config["training"].get("gamma", 0.99)
                    or not config.training.get("bootstrap_on_truncation", True)
                    or config.environment_options != manifest_config["environment_options"]
                ):
                    raise ValueError("Checkpoint metadata does not match the source manifest")
                model = FactorisedQNetwork(2, 4, **config.model)
                model.load_state_dict(saved["network"])
                model = model.to(device).eval()
                details = []
                for goal_id in range(job["task_id"] + 1):
                    reference_key = (job["source_manifest"], goal_id)
                    if reference_key not in references:
                        env = make_environment(
                            config.environment, config.goals[goal_id], **config.environment_options
                        )
                        try:
                            references[reference_key] = maze_reference(
                                env, config.training.get("gamma", 0.99)
                            )
                        finally:
                            env.close()
                    ref = references[reference_key]
                    active = np.delete(np.arange(len(ref["states"])), ref["goal_index"])
                    with torch.no_grad():
                        values = (
                            model.q_val_for_argmax_action(
                                torch.as_tensor(ref["states"], dtype=torch.float32, device=device),
                                torch.tensor(
                                    config.goals[goal_id], dtype=torch.float32, device=device
                                ),
                            )
                            .detach()
                            .cpu()
                            .numpy()
                            .astype(np.float64)
                        )
                    if not np.isfinite(values).all():
                        raise FloatingPointError("Nonfinite checkpoint action scores")
                    margins = action_margin_metrics(values[active], ref["q"][active])
                    key = (job["case"], job["seed"], goal_id)
                    baseline = initial.get(key, margins)
                    preceding = previous.get(key, margins)
                    correct = np.asarray(margins["correct"])
                    original = np.asarray(baseline["correct"])
                    metrics = decision_metrics(values, ref, active)
                    details.append(
                        dict(
                            goal_id=goal_id,
                            goal=config.goals[goal_id],
                            states=ref["states"][active].tolist(),
                            q_values=values[active].tolist(),
                            **margins,
                            initial_correct=baseline["correct"],
                            initial_margin=baseline["good_margin"],
                            initial_correct_count=int(original.sum()),
                            lost_initial_count=int((original & ~correct).sum()),
                            new_harmful_flips=int(
                                (np.asarray(preceding["correct"]) & ~correct).sum()
                            ),
                            regained_correct=int(
                                (~np.asarray(preceding["correct"]) & correct).sum()
                            ),
                            optimal_action_fraction=metrics["optimal_action_fraction"],
                            route_success=metrics["test_start_success"],
                            oracle_action_regret=metrics["action_regret"],
                        )
                    )
                # Balanced all-cell/all-action geometry is a diagnostic, not training data.
                x = features(model, ref["states"], device).reshape(-1, model.rep_dim)
                covariance = np.cov(x, rowvar=False)
                eigenvalues = np.maximum(np.linalg.eigvalsh(np.atleast_2d(covariance)), 0)
                total = float(eigenvalues.sum())
                weights = eigenvalues[eigenvalues > 0] / total if total > 0 else np.array([])
                health = dict(
                    phi_covariance_trace=total,
                    phi_effective_rank=float(np.exp(-(weights * np.log(weights)).sum()))
                    if len(weights)
                    else 0.0,
                    phi_max_norm=float(np.linalg.norm(x, axis=1).max()),
                )
                snapshot = dict(
                    job=job,
                    goals=details,
                    health=health,
                    elapsed_seconds=time.perf_counter() - start,
                )
                if _fingerprint(job["checkpoint"]) != provenance[job["checkpoint"]]:
                    raise ValueError("Source checkpoint changed during audit")
                atomic_json(path, snapshot)
            for detail in snapshot["goals"]:
                key = (job["case"], job["seed"], detail["goal_id"])
                if job["task_id"] == detail["goal_id"]:
                    initial[key] = detail
                previous[key] = detail
                rows.append(
                    dict(
                        case=job["case"],
                        seed=job["seed"],
                        after_task=job["task_id"],
                        **{
                            k: detail[k]
                            for k in (
                                "goal_id",
                                "initial_correct_count",
                                "lost_initial_count",
                                "new_harmful_flips",
                                "regained_correct",
                                "optimal_action_fraction",
                                "route_success",
                                "oracle_action_regret",
                            )
                        },
                        **snapshot["health"],
                    )
                )
            atomic_json(output / "summary.json", rows)
            print(
                f"Margin audit {index + 1}/{len(jobs)}: {job['case']} "
                f"seed={job['seed']} after task {job['task_id'] + 1}",
                flush=True,
            )
        return rows
