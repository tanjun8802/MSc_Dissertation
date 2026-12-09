"""Optional advantage-learning target; alpha=0 is the ordinary DQN target."""

import math

import torch


def validate_advantage_alpha(alpha):
    if not math.isfinite(alpha) or not 0 <= alpha < 1:
        raise ValueError("advantage_alpha must be finite and in [0, 1)")


@torch.no_grad()
def advantage_target(td_target, current_action_values, actions, alpha):
    """Detach both target terms; current_action_values comes from the target critic.

    This changes suboptimal action scores, not the environment rewards. See
    Bellemare et al., Increasing the Action Gap (AAAI 2016), advantage learning.
    Terminal transitions retain the current-state correction; only the next-state
    bootstrap is masked by termination in the caller.
    """
    validate_advantage_alpha(alpha)
    if alpha == 0:
        return td_target.detach()
    selected = current_action_values.gather(1, actions.long().reshape(-1, 1))
    gap = current_action_values.max(dim=1, keepdim=True).values - selected
    return td_target - alpha * gap
