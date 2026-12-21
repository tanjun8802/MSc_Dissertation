"""Check the SF consolidation equations independently of the DQN training loop."""

from copy import deepcopy

import pytest
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector

from tbtrl.models.goal_control import GoalQControl
from tbtrl.models.sf_consolidation import SFConsolidation

pytestmark = pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="Native MPS unavailable"
            ),
        ),
    ],
)


def test_all_variables_use_one_post_optimizer_snapshot(device):
    encoder = nn.Linear(2, 1, device=device)
    rule = SFConsolidation(encoder)
    assert not list(rule.parameters())
    assert not rule.slow.requires_grad
    initial = parameters_to_vector(encoder.parameters()).detach()
    torch.testing.assert_close(rule.slow, initial.expand(8, 3))
    # Give each weight and bias a distinct, non-linear profile across timescales.
    values = torch.arange(1, 28, dtype=torch.float32).reshape(9, 3).square()
    with torch.no_grad():
        encoder.weight.copy_(values[0, :2].view_as(encoder.weight))
        encoder.bias.copy_(values[0, 2:])
        rule.slow.copy_(values[1:])

    rule.step(encoder)
    actual = torch.cat([parameters_to_vector(encoder.parameters())[None], rule.slow])
    expected = values.clone()
    for k in range(1, 10):
        here = values[k - 1]
        left = values[k - 2] if k > 1 else here
        right = values[k] if k < 9 else 0  # The last variable leaks to zero.
        incoming = (left - here) / 2 ** (k + 1)
        outgoing = (right - here) / 2 ** (k + 2)
        expected[k - 1] += (incoming + outgoing) / 2 ** (k - 1)
    torch.testing.assert_close(actual.detach().cpu(), expected, atol=1e-6, rtol=1e-7)


def test_slow_sf_after_adam_preserves_goal_weights_and_resumes(device):
    model = GoalQControl(2, 3, 2, kind="slow-sf", hidden_dim=4, rep_dim=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    inputs = torch.ones(2, 2, device=device)
    before = parameters_to_vector(model.sa_encoder.parameters()).detach()
    loss = model.q_val_for_argmax_action(inputs, inputs).sum()
    loss += model.reward_prediction(inputs, inputs).sum()
    loss.backward()
    optimizer.step()
    fast = parameters_to_vector(model.sa_encoder.parameters()).detach()
    goal = parameters_to_vector(model.goal_encoder.parameters()).detach()
    assert not torch.equal(fast, before)
    model.consolidation.step(model.sa_encoder)
    torch.testing.assert_close(
        parameters_to_vector(model.sa_encoder.parameters()), fast + (before - fast) / 8
    )
    torch.testing.assert_close(parameters_to_vector(model.goal_encoder.parameters()), goal)

    checkpoint = deepcopy(model.state_dict())
    assert "consolidation.slow" in checkpoint
    resumed = GoalQControl(2, 3, 2, kind="slow-sf", hidden_dim=4, rep_dim=2).to(device)
    resumed.load_state_dict(checkpoint)
    for instance in (model, resumed):
        instance.consolidation.step(instance.sa_encoder)
    torch.testing.assert_close(model.state_dict(), resumed.state_dict())
