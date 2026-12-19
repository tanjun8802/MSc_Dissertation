"""Validation and bounded diagnostics shared by both training algorithms."""

import math
from numbers import Real


def _finite(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def validate_training_scalars(settings):
    """Check resolved trainer arguments before allocating networks or optimisers."""
    for name in (
        "lr_sa",
        "lr_goal_init",
        "lr_actor",
        "lr_critic",
        "lr_ent_coef",
        "replay_loss_coef",
        "sigreg_coef",
        "goal_separation_coef",
        "phi_raw_norm_coef",
        "psi_raw_norm_coef",
    ):
        if name in settings and (not _finite(settings[name]) or settings[name] < 0):
            raise ValueError(f"{name} must be finite and nonnegative.")
    cosine = settings["goal_separation_target_cosine"]
    if not _finite(cosine) or not -1 <= cosine <= 1:
        raise ValueError("goal_separation_target_cosine must be within [-1, 1].")
    for name in (
        "actor_grad_clip_norm",
        "critic_grad_clip_norm",
        "obs_norm_clip",
        "initial_alpha",
        "covariance_target_variance",
    ):
        if name in settings and (not _finite(settings[name]) or settings[name] <= 0):
            raise ValueError(f"{name} must be finite and positive.")
    for name in ("min_alpha", "max_alpha", "max_abs_q", "phi_norm_target", "psi_norm_target"):
        value = settings.get(name)
        if value is not None and (not _finite(value) or value <= 0):
            raise ValueError(f"{name} must be finite and positive.")
    entropy = settings.get("ent_coef", "auto")
    if entropy != "auto" and (not _finite(entropy) or entropy <= 0):
        raise ValueError("ent_coef must be finite and positive or 'auto'.")
    for name in ("target_entropy", "q_target_min", "q_target_max"):
        value = settings.get(name)
        if value is not None and not _finite(value):
            raise ValueError(f"{name} must be finite or None.")
    for lower, upper in (("min_alpha", "max_alpha"), ("q_target_min", "q_target_max")):
        lo, hi = settings.get(lower), settings.get(upper)
        if lo is not None and hi is not None and lo > hi:
            raise ValueError(f"{lower} must not exceed {upper}.")


def validate_training_options(
    *,
    total_steps,
    warmup_steps,
    buffer_capacity,
    batch_size,
    eval_freq,
    train_freq,
    tau,
    gamma,
    replay_ratio,
    replay_tasks_per_batch,
    early_stop_patience,
    eval_episodes,
):
    for name, value in dict(
        total_steps=total_steps,
        buffer_capacity=buffer_capacity,
        batch_size=batch_size,
        eval_freq=eval_freq,
        train_freq=train_freq,
        early_stop_patience=early_stop_patience,
        eval_episodes=eval_episodes,
    ).items():
        if not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer.")
    if not isinstance(warmup_steps, int) or not 0 <= warmup_steps <= buffer_capacity:
        raise ValueError("warmup_steps must be between zero and buffer_capacity.")
    if not 0 < tau <= 1 or not 0 <= gamma <= 1:
        raise ValueError("Require 0 < tau <= 1 and 0 <= gamma <= 1.")
    # This is additional replay relative to the current batch, not a probability.
    if not math.isfinite(replay_ratio) or replay_ratio < 0:
        raise ValueError("replay_ratio must be finite and nonnegative.")
    if replay_tasks_per_batch is not None and (
        not isinstance(replay_tasks_per_batch, int) or replay_tasks_per_batch < 1
    ):
        raise ValueError("replay_tasks_per_batch must be positive or None.")


class LossHistory(list):
    """Keep evaluation-interval diagnostics and the latest update, not every update."""

    def __init__(self, interval):
        super().__init__()
        self.interval = interval

    def append(self, row):
        if self and self[-1]["step"] % self.interval != 0:
            self[-1] = row
        else:
            super().append(row)


def terminal_source_count(env, batches):
    """Count relabelled terminal sources on refresh draws only, even for mask-off controls."""
    # Reset sampling and archive relabelling are independent. A relabelled
    # source can be terminal under either reset rule.
    if not hasattr(env, "decision_mask"):
        return {}
    import torch

    counts = [
        (
            ~env.decision_mask(
                batch.obs, torch.as_tensor(goal, device=batch.obs.device, dtype=batch.obs.dtype)
            )
        ).sum()
        for goal, batch in batches
    ]
    return {"terminal_sources": int(torch.stack(counts).sum().item()) if counts else 0}
