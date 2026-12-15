"""Small detached action comparisons for bounded task selection."""

import torch
from torch.nn import functional as F

PROBE_SIZE = 32


@torch.no_grad()
def discrete_contrasts(model, states, goals):
    """One flattened, action-centred score profile per candidate goal."""
    states = states[:PROBE_SIZE]
    actions = torch.arange(model.num_actions, device=states.device)
    onehot = F.one_hot(actions, num_classes=model.num_actions).to(states.dtype)
    phi = model.encode_state_action(
        states.repeat_interleave(model.num_actions, dim=0), onehot.repeat(len(states), 1)
    ).reshape(len(states), model.num_actions, -1)
    centered = phi - phi.mean(dim=1, keepdim=True)
    return goals @ centered.flatten(0, 1).T


@torch.no_grad()
def continuous_contrasts(critic, states, actions, psi1, psi2):
    """Compare a recorded action and its reflection for the clipped twin critic.

    SAC uses normalized actions in [-1, 1]. No stochastic policy calls, labels or
    new environment transitions. This finite comparison is not a maximisation.
    """
    x = states[:PROBE_SIZE].repeat(2, 1)
    a = actions[:PROBE_SIZE]
    pair = torch.cat((a, -a))
    q1 = psi1 @ critic.phi1_forward(x, pair).T
    q2 = psi2 @ critic.phi2_forward(x, pair).T
    plus, minus = torch.minimum(q1, q2).chunk(2, dim=1)
    return plus - minus
