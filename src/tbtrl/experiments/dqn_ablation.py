"""Predeclared bounded DQN experiments on deterministic coordinate tasks."""

from pathlib import Path

from tbtrl.models.goal_control import DQN_CONTROLS

from .config import load_config
from .dqn_followup import configure_followup

_CONFIGS = Path(__file__).resolve().parents[3] / "configs"
TABULAR = ("sf", "sf-gpi", "spectral-sf")

FOLLOWUP_SEEDS = (42, 123, 456)
FOLLOWUP = {
    "tbtrl": "random-k4",
    "fine-tune": "fine-tuning",
    "scratch": "scratch",
    "basis": "basis-k4",
}
_ORDERED_REPLAY = ("k1", "all", "balanced", "canonical-basis", "contrast", "interference")
DQN_GROUPS = {
    "baseline": ("tbtrl",),
    "main": tuple(FOLLOWUP),
    "scale": ("tbtrl", "no-sigreg", "scaled"),
    "regularisers": (
        "tbtrl",
        "no-sigreg",
        "no-separation",
        "norms-only",
        "no-phi",
        "no-psi",
        "no-norms",
        "no-regularisers",
    ),
    "gap": ("tbtrl", "gap", "no-sigreg", "no-sigreg-gap", "scaled", "scaled-gap"),
    "projection": ("tbtrl", "norms-only", "soft", "no-regularisers", "soft-bare"),
    "replay": ("tbtrl", "fine-tune", "canonical", *_ORDERED_REPLAY),
    "archive": ("tbtrl", "per-goal", "masked", "per-goal-masked", "exclude-starts", "live-only"),
    "sampling": ("tbtrl", "independent", "stride", "canonical", "selector-seed"),
    "architecture": (
        "tbtrl",
        "per-goal",
        "factorised-bare",
        "factorised-bare-ft",
        *(name + suffix for name in DQN_CONTROLS for suffix in ("", "-ft")),
    ),
    "usf": ("tbtrl", "usf", "usf-ft"),
    "continual": ("tbtrl", "simple-sf", "slow-sf", "simple-sf-ft", "slow-sf-ft"),
    "neural": ("tbtrl", "per-goal", *DQN_CONTROLS),
    "tabular": ("tbtrl", *TABULAR),
    "successors": ("tbtrl", "usf", "simple-sf", "slow-sf", "simple-sf-ft", *TABULAR),
}
DQN_MODES = {
    arm: "scratch" if arm == "scratch" else "sequential"
    for arms in DQN_GROUPS.values()
    for arm in arms
}

# Use the within-panel control when isolating a change needs an intermediate
# arm. The main and external method comparisons use the historical reference.
DQN_REFERENCES = {
    **dict.fromkeys(_ORDERED_REPLAY, "canonical"),
    "soft-bare": "no-regularisers",
    "soft": "soft-bare",
    "no-sigreg-gap": "no-sigreg",
    "scaled-gap": "scaled",
    "per-goal-masked": "per-goal",
    "live-only": "exclude-starts",
    "factorised-bare": "per-goal",
    "factorised-bare-ft": "factorised-bare",
    **{
        name + suffix: "factorised-bare" + suffix for name in DQN_CONTROLS for suffix in ("", "-ft")
    },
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
    # Keep the known fixed-budget controls intact, including the original
    # selector RNG, task seeding, resets, archive and raw norm penalties.
    base = load_config(_CONFIGS / "tbtrl_gridworldmaze_dqn_followup.json")
    cfg = configure_followup(base, k_values=(4,))[FOLLOWUP.get(arm, "random-k4")]
    if layout == "fourrooms":
        cfg.environment = "fourrooms-discrete"
        cfg.goals = load_config(_CONFIGS / "tbtrl_fourrooms_dqn.json").goals
    if reverse:
        cfg.goals.reverse()
    cfg.name = f"TBTRL_{layout}_DQN_{arm}"
    cfg.seeds = [seed]
    cfg.training["total_steps"] = steps
    if smoke:
        goals = cfg.goals[:4]
        cfg = cfg.smoke()
        cfg.goals = goals
    t = cfg.training
    k = t["k_replay"]
    if smoke:
        k.update(refresh_updates=2)
        if k["max_tasks"]:
            k.update(max_tasks=2, sample_budget=8)
    # Reproduce the original random/basis order in main. For the selector
    # comparison, equal subsets must assign the same RNG draws to each goal.
    if arm == "canonical" or arm in _ORDERED_REPLAY:
        k["canonical_order"] = True
    if arm.endswith("-ft"):
        k.update(max_tasks=0, sample_budget=0)
    elif arm == "k1":
        k["max_tasks"] = 1
    elif arm == "all":
        k["max_tasks"] = len(cfg.goals) - 1
    elif arm in ("balanced", "contrast", "canonical-basis"):
        k["selector"] = arm.removeprefix("canonical-")
    elif arm == "interference":
        k["weighting"] = "interference"
    elif arm == "selector-seed":
        k["seed"] = seed + 1000
    elif arm == "independent":
        t["independent_exploration"] = True
    elif arm == "stride":
        cfg.task_seed_stride = 1

    if arm in ("exclude-starts", "live-only"):
        cfg.environment_options["exclude_goal_starts"] = True
    if arm in ("masked", "per-goal-masked", "live-only"):
        cfg.environment_options["mask_terminal_sources"] = True

    # External critics have no TBTRL archive similarity. Give their
    # matched bilinear control identical grouping and no penalties or clipping.
    architecture = arm.removesuffix("-ft")
    matched = architecture == "factorised-bare" or architecture in DQN_CONTROLS
    if matched or arm in ("per-goal", "per-goal-masked"):
        cfg.archive_compression = "per_goal"
    if architecture in DQN_CONTROLS:
        cfg.critic_type = architecture
        cfg.model = {key: cfg.model[key] for key in ("hidden_dim", "rep_dim")}
    elif architecture in ("factorised-bare", "soft", "soft-bare"):
        cfg.model["embedding_constraint"] = "soft"

    # A direct clipping contrast needs both raw penalties off. The historical
    # projected and soft trainers use different penalty formulas and samples.
    bare = matched or arm in ("no-regularisers", "soft-bare")
    if bare or arm in ("no-phi", "no-norms"):
        t["phi_raw_norm_coef"] = 0.0
    if bare or arm in ("no-psi", "no-norms"):
        t["psi_raw_norm_coef"] = 0.0
    if bare or arm in ("no-sigreg", "no-sigreg-gap", "norms-only", "soft"):
        t["sigreg_coef"] = 0.0
    if bare or arm in ("no-separation", "norms-only", "soft"):
        t["goal_separation_coef"] = 0.0
    if arm in ("scaled", "scaled-gap"):
        t["covariance_target_variance"] = cfg.model["phi_max_norm"] ** 2 / (
            2 * cfg.model["rep_dim"]
        )
    if arm in ("gap", "scaled-gap", "no-sigreg-gap"):
        t["advantage_alpha"] = 0.5
    return cfg.validate()
