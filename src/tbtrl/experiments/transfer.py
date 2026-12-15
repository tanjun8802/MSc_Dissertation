"""Independent, named ablations for the continuous Maze transfer experiment."""

from copy import deepcopy

EXPERIMENTS = (
    "historical_reset",
    "matched_reset",
    "temperature_carry",
    "scaled_regularization",
    "policy_retention",
    "global_replay",
)
ACTORS = ("baseline", "factorised_only", "mlp_replay", "factorised_tbtrl")


def configure_transfer(config, experiment="temperature_carry", actor_variant="factorised_tbtrl"):
    """Return an independent config; each preset documents one incremental change.

    Input is the original factorised-actor config. Historical reset keeps its
    numerical settings. All other presets match initial alpha across phases.
    Scaled regularisation and policy retention each extend temperature_carry,
    rather than silently combining both experimental changes.
    """
    if experiment not in EXPERIMENTS or actor_variant not in ACTORS:
        raise ValueError(f"Choose experiment from {EXPERIMENTS} and actor_variant from {ACTORS}.")
    if config.algorithm != "sac" or config.actor_type != "factorised":
        raise ValueError("Start from the factorised SAC experiment configuration.")
    result = deepcopy(config)
    result.entropy_transfer = (
        "reset" if experiment in ("historical_reset", "matched_reset") else "carry"
    )
    if experiment != "historical_reset":
        for settings in (result.training, result.scratch, result.first_task, result.recovery):
            settings["initial_alpha"] = 0.1
    if actor_variant in ("baseline", "mlp_replay"):
        result.actor_type, result.actor_model = "mlp", {}
    if actor_variant in ("baseline", "factorised_only"):
        result.training["actor_tbtrl"] = None
    elif actor_variant == "mlp_replay":
        result.training["actor_tbtrl"] = {"replay_loss_coef": 1.0}
    if experiment == "scaled_regularization":
        if actor_variant != "factorised_tbtrl":
            raise ValueError("scaled_regularization requires factorised_tbtrl.")
        options = result.training["actor_tbtrl"]
        rank = result.actor_model.get("latent_dim", 16)
        options["covariance_target_variance"] = options["phi_norm_target"] ** 2 / (2 * rank)
    if experiment == "policy_retention":
        if actor_variant not in ("factorised_tbtrl", "mlp_replay"):
            raise ValueError("policy_retention requires an actor replay variant.")
        result.training["actor_tbtrl"]["retention_kl_coef"] = 0.01
    if experiment == "global_replay":
        result.replay_mode = "global"
        result.similarity_threshold = 0.8
        result.training["replay_tasks_per_batch"] = 4
    warmup = result.training["warmup_steps"]
    result.training["transfer_probe_steps"] = sorted(
        {0, max(0, warmup - 1), warmup, warmup + 100, warmup + 1000, warmup + 5000}
    )
    result.training["actor_gradient_diagnostics"] = True
    result.name = f"TBTRL_GridworldMaze_SAC_Transfer-{experiment}-{actor_variant}"
    return result.validate()


def configure_bounded_sac(
    config,
    *,
    selector="random",
    seed=42,
    total_steps=100_000,
    k=2,
    sample_budget=128,
    candidate_capacity=32,
    refresh_updates=100,
    ramp=False,
):
    """Create a fresh, fixed-horizon Maze SAC arm from the factorised actor config.

    The replay budget covers all old goals combined. Each arm uses the same
    global memory limits, one seed and temperature carry. The optional actor
    ramp applies only when switching to a new sequential goal.
    """
    if type(total_steps) is not int or total_steps < 1:
        raise ValueError("total_steps must be a positive integer.")
    if not isinstance(ramp, bool):
        raise ValueError("ramp must be boolean.")
    result = configure_transfer(config, "temperature_carry", "factorised_tbtrl")
    if result.training.get("actor_tbtrl") is None:
        raise ValueError("Start from the factorised actor config with actor_tbtrl enabled.")
    result.seeds = [seed]
    result.replay_mode = "global"
    result.replay_schedule = "constant"
    result.similarity_threshold = 0.8
    result.global_replay_capacity = 200_000
    result.recent_replay_capacity = 100_000
    # Keep these controls in training only, so phase overrides cannot compete
    # with the selector or silently restore a different horizon after smoke().
    for phase in (result.training, result.first_task, result.scratch, result.recovery):
        if total_steps < phase.get("warmup_steps", result.training["warmup_steps"]):
            raise ValueError("total_steps must cover warmup_steps in every phase.")
        for key in (
            "replay_tasks_per_batch",
            "replay_ratio",
            "k_replay",
            "actor_lr_ramp",
            "total_steps",
            "enable_early_stop",
            "buffer_capacity",
        ):
            phase.pop(key, None)
    result.training.update(
        buffer_capacity=result.recent_replay_capacity,
        total_steps=total_steps,
        enable_early_stop=False,
        replay_ratio=0.0,
        k_replay=dict(
            max_tasks=k,
            sample_budget=sample_budget,
            selector=selector,
            canonical_order=True,
            candidate_capacity=candidate_capacity,
            refresh_updates=refresh_updates,
            weighting="uniform",
            seed=seed,
        ),
    )
    if ramp:
        from tbtrl.experiments.sac_switch import ARMS

        result.training["actor_lr_ramp"] = deepcopy(ARMS["ramp"]["actor_lr_ramp"])
    result.name = f"TBTRL_GridworldMaze_SAC_Bounded-{selector}-K{k}-R{sample_budget}"
    if ramp:
        result.name += "-ramp"
    return result.validate()
