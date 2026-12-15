"""Predeclared bounded DQN experiments on deterministic coordinate tasks."""

from pathlib import Path

from .config import load_config

_CONFIGS = Path(__file__).resolve().parents[3] / "configs"
TABULAR = ("sf", "sf-gpi", "spectral-sf")

DQN_GROUPS = {
    "main": ("tbtrl", "fine-tune", "scratch", "uvfa"),
    "scale": ("tbtrl", "identity", "scaled"),
    "regularisers": (
        "tbtrl",
        "no-phi",
        "no-psi",
        "no-regularisers",
        "identity",
        "scaled",
        "gap",
        "scaled-gap",
    ),
    "projection": (
        "tbtrl",
        "no-regularisers",
        "projected",
        "projected-separation",
        "projected-identity",
        "projected-both",
    ),
    "replay": ("tbtrl", "fine-tune", "k1", "all", "balanced", "basis", "contrast", "interference"),
    "archive": ("tbtrl", "unmasked", "similarity", "similarity-unmasked"),
    "architecture": ("tbtrl", "no-regularisers", "uvfa", "uvfa-ft", "simple-sf", "simple-sf-ft"),
    "successors": ("tbtrl", "simple-sf", "simple-sf-ft", *TABULAR),
}
DQN_MODES = {
    arm: "scratch" if arm == "scratch" else "sequential"
    for arms in DQN_GROUPS.values()
    for arm in arms
}


def dqn_config(layout, arm, seed, *, smoke=False, steps=100_000, reverse=False):
    if layout not in ("maze", "fourrooms") or arm not in DQN_MODES:
        raise ValueError("Unknown discrete layout or DQN ablation arm")
    if type(seed) is not int or not 0 <= seed < 2**32 - 2_000_000:
        raise ValueError("Expected a nonnegative seed with room for evaluation offsets")
    if type(smoke) is not bool or type(reverse) is not bool:
        raise ValueError("smoke and reverse must be boolean")
    if type(steps) is not int or steps < 1 or (not smoke and steps < 9000):
        raise ValueError("Allow at least three DQN threshold checks at 3000-step intervals")
    cfg = load_config(_CONFIGS / "tbtrl_gridworldmaze_dqn_k_replay.json")
    if layout == "fourrooms":
        cfg.environment = "fourrooms-discrete"
        cfg.goals = load_config(_CONFIGS / "tbtrl_fourrooms_dqn.json").goals
    if reverse:
        cfg.goals.reverse()
    cfg.name = f"TBTRL_{layout}_DQN_{arm}"
    cfg.seeds = [seed]
    cfg.task_seed_stride = 1
    cfg.archive_compression = "similarity" if arm.startswith("similarity") else "per_goal"
    cfg.environment_options.update(
        exclude_goal_starts=True, mask_terminal_sources=not arm.endswith("unmasked")
    )
    cfg.training.update(total_steps=steps, enable_early_stop=False, independent_exploration=True)
    if smoke:
        goals = cfg.goals[:4]
        cfg = cfg.smoke()
        cfg.goals = goals
    t = cfg.training
    k = t["k_replay"]
    k.update(selector="random", canonical_order=True, seed=seed + 1000)
    if smoke:
        k.update(max_tasks=2, sample_budget=8, refresh_updates=2)
    if arm in ("fine-tune", "scratch") or arm.endswith("-ft"):
        k.update(max_tasks=0, sample_budget=0)
    elif arm == "k1":
        k.update(max_tasks=1)
    elif arm == "all":
        k.update(max_tasks=len(cfg.goals) - 1)
    elif arm in ("basis", "balanced", "contrast"):
        k["selector"] = arm
    elif arm == "interference":
        k["weighting"] = "interference"

    if arm.startswith(("uvfa", "simple-sf")):
        cfg.critic_type = arm.removesuffix("-ft")
        cfg.model = {key: cfg.model[key] for key in ("hidden_dim", "rep_dim")}
    if arm.startswith("projected"):
        cfg.model["embedding_constraint"] = "projected"
    if arm.startswith("projected") or cfg.critic_type != "factorised" or arm == "no-regularisers":
        t.update(psi_raw_norm_coef=0.0, phi_raw_norm_coef=0.0)
    if arm in ("no-phi", "no-psi"):
        t[arm[3:] + "_raw_norm_coef"] = 0.0
    if arm in ("identity", "scaled", "scaled-gap", "projected-identity", "projected-both"):
        t["sigreg_coef"] = 0.01
    if arm in ("scaled", "scaled-gap"):
        t["covariance_target_variance"] = cfg.model["phi_max_norm"] ** 2 / (
            2 * cfg.model["rep_dim"]
        )
    if arm in ("projected-separation", "projected-both"):
        t["goal_separation_coef"] = 0.04
    if arm in ("gap", "scaled-gap"):
        t["advantage_alpha"] = 0.5
    return cfg.validate()
