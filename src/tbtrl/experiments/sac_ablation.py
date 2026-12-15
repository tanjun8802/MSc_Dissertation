"""Matched bounded SAC settings for Maze and FourRooms.

Supply one seed and pass each sequential config to run_goal_stream. The cold
temperature controls are derived only from a verified task-one endpoint.
"""

import json
import math
from copy import deepcopy
from dataclasses import replace
from pathlib import Path

import torch

from .config import ExperimentConfig, load_config, training_seed, training_settings
from .transfer import configure_bounded_sac

_CONFIGS = Path(__file__).resolve().parents[3] / "configs"
_COEFFICIENTS = {
    "actor": {
        "covariance": "sigreg_coef",
        "separation": "goal_separation_coef",
        "phi": "phi_norm_coef",
        "psi": "psi_norm_coef",
    },
    "critic": {
        "covariance": "sigreg_coef",
        "separation": "goal_separation_coef",
        "phi": "phi_raw_norm_coef",
        "psi": "psi_raw_norm_coef",
    },
}
_DROPS = {
    f"no-{branch}-{term}": (branch, key)
    for branch, terms in _COEFFICIENTS.items()
    for term, key in terms.items()
}

SAC_GROUPS = {
    "main": ("tbtrl", "fine-tune", "scratch", "mlp-actor"),
    "regularisers": ("tbtrl", *_DROPS, "no-regularisers", "scaled-actor-covariance"),
    "covariance": (
        "tbtrl",
        "scaled-actor-covariance",
        "scaled-critic-covariance",
        "scaled-both",
        "no-actor-covariance",
        "no-critic-covariance",
    ),
    "temperature": ("tbtrl", "reset", "fine-tune", "fine-tune-reset", "scratch"),
    "backbone": ("tbtrl", "no-regularisers", "mlp-policy", "mlp-critic", "mlp-sac"),
    "continual": ("tbtrl", "no-actor-replay", "policy-kl", "replay-kl"),
    "architecture": ("tbtrl", "no-actor-regularisers", "mlp-actor"),
    "replay": (
        "tbtrl",
        "no-actor-replay",
        "no-critic-replay",
        "fine-tune",
        "unmasked",
        "similarity",
        "similarity-unmasked",
    ),
}
SAC_MODES = {
    arm: "scratch" if arm == "scratch" else "sequential"
    for arms in SAC_GROUPS.values()
    for arm in arms
}


def sac_config(
    layout: str,
    arm: str,
    seed: int,
    *,
    smoke: bool = False,
    steps: int = 100_000,
    reverse: bool = False,
) -> ExperimentConfig:
    """Build a single independent cell. No historical settings are modified."""
    if layout not in ("maze", "fourrooms") or arm not in SAC_MODES:
        raise ValueError("Unknown continuous layout or SAC ablation arm")
    if type(seed) is not int or not 0 <= seed < 2**32 - 8000:
        raise ValueError("Supply a nonnegative integer seed with room for model and task offsets")
    if type(smoke) is not bool or type(reverse) is not bool:
        raise ValueError("smoke and reverse must be boolean")
    if type(steps) is not int or steps < 1:
        raise ValueError("Supply a positive integer interaction budget")
    base = load_config(_CONFIGS / "tbtrl_gridworldmaze_sac_factorised_actor.json")
    if layout == "fourrooms":
        # One distinct room per goal. Shift discrete cell indices to physical centres.
        cells = load_config(_CONFIGS / "tbtrl_fourrooms_dqn.json").goals
        base.goals = [[x + 0.5 for x in cells[i]] for i in (0, 1, 4, 3)]
    if reverse:
        base.goals.reverse()
    base.environment_options.update(
        layout=layout, exclude_goal_starts=True, mask_terminal_sources=not arm.endswith("unmasked")
    )
    # Keep critic initialisation matched across actor architectures.
    base.independent_model_initialization = True
    cfg = configure_bounded_sac(base, seed=seed, total_steps=100_000 if smoke else steps)
    cfg.archive_compression = "similarity" if arm.startswith("similarity") else "per_goal"
    cfg.name = f"TBTRL_{layout}_SAC_{arm}"
    if smoke:
        cfg = cfg.smoke()
        cfg.goals = deepcopy(base.goals)
        cfg.training["k_replay"].update(sample_budget=8, refresh_updates=2)
        cfg.training["actor_tbtrl"]["sketch_dim"] = cfg.actor_model["latent_dim"]
    elif steps % cfg.training["eval_freq"] or steps < (
        cfg.training["early_stop_patience"] * cfg.training["eval_freq"]
    ):
        raise ValueError("Choose a multiple of 10,000 with at least three threshold checks")
    if arm in ("scratch", "fine-tune", "fine-tune-reset"):
        cfg.training["k_replay"].update(max_tasks=0, sample_budget=0)
    if arm in ("scratch", "reset", "fine-tune-reset"):
        cfg.entropy_transfer = "reset"

    actor = cfg.training["actor_tbtrl"]
    branches = {"actor": actor, "critic": cfg.training}
    if arm in _DROPS:
        branch, key = _DROPS[arm]
        branches[branch][key] = 0.0
    elif arm in ("mlp-policy", "mlp-critic", "mlp-sac"):
        for branch, terms in _COEFFICIENTS.items():
            for key in terms.values():
                branches[branch][key] = 0.0
        if arm in ("mlp-policy", "mlp-sac"):
            cfg.actor_type, cfg.actor_model = "mlp", {}
            cfg.training["actor_tbtrl"] = {"replay_loss_coef": actor["replay_loss_coef"]}
        if arm in ("mlp-critic", "mlp-sac"):
            cfg.critic_type = "mlp"
    elif arm in ("no-regularisers", "no-actor-regularisers"):
        for branch in ("actor", "critic") if arm == "no-regularisers" else ("actor",):
            for key in _COEFFICIENTS[branch].values():
                branches[branch][key] = 0.0
    if arm in ("scaled-critic-covariance", "scaled-both"):
        cfg.training["covariance_target_variance"] = cfg.training["phi_norm_target"] ** 2 / (
            2 * cfg.model["latent_dim"]
        )
    if arm in ("scaled-actor-covariance", "scaled-both"):
        actor["covariance_target_variance"] = actor["phi_norm_target"] ** 2 / (
            2 * cfg.actor_model["latent_dim"]
        )
        # ActorRegularizer standardises by sqrt(v). Retain the weight on
        # ||C - vI||²/d in the original coordinates as v changes.
        actor["sigreg_coef"] *= actor["covariance_target_variance"] ** 2
    elif arm == "mlp-actor":
        cfg.actor_type, cfg.actor_model = "mlp", {}
        cfg.training["actor_tbtrl"] = {"replay_loss_coef": actor["replay_loss_coef"]}
    elif arm in ("policy-kl", "replay-kl"):
        actor["retention_kl_coef"] = 0.01
        if arm == "policy-kl":
            actor["replay_loss_coef"] = 0.0
    elif arm == "no-actor-replay":
        actor["replay_loss_coef"] = 0.0
    elif arm == "no-critic-replay":
        cfg.training["replay_loss_coef"] = 0.0
    return cfg.validate()


def _read(path):
    return json.loads(path.read_text())


def _endpoint(root, cfg, task, alpha, mode="sequential"):
    """Read one prefixed checkpoint. Later task results never supply a scalar."""
    from tbtrl.continuation import PROTOCOL

    root = Path(root)
    (seed,) = cfg.seeds
    manifest = _read(root / "manifest.json")
    spec = _read(root / "continuation.json")
    # A later prefix may already exist. Verify settings and the earlier task's
    # own disclosure independently of the current length of the published run.
    goals = spec["tasks"]
    if (
        len(goals) <= task
        or goals != cfg.goals[: len(goals)]
        or spec["config"] | {"goals": goals} != manifest["config"]
        or manifest["config"] != cfg.to_dict() | {"goals": goals}
        or spec["modes"] != [mode]
        or manifest["modes"] != [mode]
        or spec["kind"] != "rl"
        or spec["protocol"] != PROTOCOL
        or any(manifest[k] != spec[k] for k in ("device", "python"))
        or any(manifest[k] != spec["packages"][k] for k in ("numpy", "torch", "gymnasium"))
    ):
        raise ValueError(f"Temperature source does not match the declared run in {root}")
    runtime = {k: spec[k] for k in ("source_sha256", "device", "python", "packages")}
    settings = training_settings(cfg, mode, task)
    settings["initial_alpha"] = alpha
    folder = root / f"seed_{seed}" / mode / f"task_{task}"
    row = _read(folder / "metrics.json")
    saved = torch.load(folder / "checkpoint.pt", map_location="cpu", weights_only=True)
    visible = cfg.goals[: task + 1]
    replay = row["replay_diagnostics"]
    if (
        (saved["seed"], saved["mode"], saved["task_id"]) != (seed, mode, task)
        or saved["config"] != cfg.to_dict() | {"goals": visible, "training": settings}
        or (row["seed"], row["mode"], row["task_id"]) != (seed, mode, task)
        or row["observed_goal_count"] != task + 1
        or row["goal"] != cfg.goals[task]
        or [r["task_id"] for r in row["evaluation"]] != list(range(task + 1))
        or row["steps"] != settings["total_steps"]
        or row["initial_alpha"] != alpha
        or not math.isfinite(row["final_alpha"])
        or row["final_alpha"] <= 0
        or row["final_alpha"] != saved["entropy_coefficient"]
        or not replay
        or any(d["replay_samples"] or d["selected_tasks"] for d in replay)
    ):
        raise ValueError(f"Expected matching zero-replay endpoint and goal prefix in {folder}")
    checks = list(range(settings["eval_freq"], row["steps"] + 1, settings["eval_freq"]))
    curve = row["success_curve"]
    if [step for step, _ in curve] != checks or not checks:
        raise ValueError(f"Incomplete temperature acquisition curve in {folder}")
    threshold, streak = None, 0
    for step, success in curve:
        if not 0 <= success <= 1:
            raise ValueError("Invalid temperature success rate")
        streak = streak + 1 if success >= settings["early_stop_success_rate"] else 0
        if threshold is None and streak >= settings["early_stop_patience"]:
            threshold = step
    if row["steps_to_threshold"] != threshold or row["solved"] != (threshold is not None):
        raise ValueError("Threshold disagrees with the saved temperature curve")
    return row, saved, runtime


def temperature_pair(config: ExperimentConfig, source: Path) -> dict[str, ExperimentConfig]:
    """Two cold starts for task 2. Only initial entropy temperature differs."""
    config.validate()
    if (
        config.environment != "maze-continuous"
        or config.algorithm != "sac"
        or config.entropy_transfer != "carry"
        or len(config.goals) < 2
        or config.goals[0] == config.goals[1]
        or len(config.seeds) != 1
        or config.carry_optimizer_state
        or (config.training.get("k_replay") or {}).get("max_tasks") != 0
        or config.training.get("warmup_action", "random") != "random"
        or config.training.get("actor_lr_ramp") is not None
        or config.training.get("enable_early_stop", True)
        or config.training.get("ent_coef", "auto") != "auto"
    ):
        raise ValueError("Use the single-seed, zero-replay fine-tune source")
    first = training_settings(config, "sequential", 0)
    record, _, _ = _endpoint(source, config, 0, first["initial_alpha"])
    reset = config.training["initial_alpha"]
    carried = record["final_alpha"]
    if reset == carried:
        raise ValueError("The source did not change the incoming temperature")
    # Re-indexing the goal changes the run seed, leaving the effective training
    # and acquisition-evaluation seeds unchanged. Ignore post-run sampled starts.
    seed = training_seed(config, config.seeds[0], "sequential", 1)
    output = {}
    for name, alpha in (("reset", reset), ("carried", carried)):
        fresh = deepcopy(config)
        fresh.goals = [fresh.goals[1]]
        fresh.seeds = [seed]
        fresh.first_task = {}
        fresh.scratch = {}
        fresh.entropy_transfer = "reset"
        fresh.training["initial_alpha"] = alpha
        output[name] = fresh.validate()
    return output


def verify_temperature_cross(config, source, reset_source, pair_root):
    """Recheck task-one equality, pre-update policies and effective temperatures."""
    fresh = temperature_pair(config, source)
    reset_cfg = replace(
        config,
        entropy_transfer="reset",
        name=_read(Path(reset_source) / "manifest.json")["config"]["name"],
    )
    before = training_settings(config, "sequential", 0)["initial_alpha"]
    entry, old, runtime = _endpoint(source, config, 0, before)
    other, candidate, comparison = _endpoint(reset_source, reset_cfg, 0, before)
    if comparison != runtime or other["final_alpha"] != entry["final_alpha"]:
        raise ValueError("Transferred runs differ prior to the second goal")
    for key in ("actor", "critic", "target"):
        if (
            not old[key]
            or old[key].keys() != candidate[key].keys()
            or not all(torch.equal(t, candidate[key][k]) for k, t in old[key].items())
        ):
            raise ValueError("Task-one model parameters differ between temperature runs")
    results = {}
    for label, cfg, path, task, mode, alpha in (
        (
            "transferred-reset",
            reset_cfg,
            reset_source,
            1,
            "sequential",
            config.training["initial_alpha"],
        ),
        ("transferred-carried", config, source, 1, "sequential", entry["final_alpha"]),
        (
            "fresh-reset",
            fresh["reset"],
            Path(pair_root) / "reset",
            0,
            "scratch",
            config.training["initial_alpha"],
        ),
        (
            "fresh-carried",
            fresh["carried"],
            Path(pair_root) / "carried",
            0,
            "scratch",
            entry["final_alpha"],
        ),
    ):
        row, _, actual = _endpoint(path, cfg, task, alpha, mode)
        if actual != runtime:
            raise ValueError("Temperature controls require identical source, packages and backend")
        results[label] = row
    for kind in ("fresh", "transferred"):
        probes = [
            [
                (p["step"], p["evaluation"])
                for p in results[f"{kind}-{name}"]["transfer_probes"]
                if not p["updates"]
            ]
            for name in ("reset", "carried")
        ]
        if probes[0] != probes[1] or [step for step, _ in probes[0]] != [
            0,
            config.training["warmup_steps"] - 1,
        ]:
            raise ValueError(f"Unmatched {kind} policies before the first update")
    return results
