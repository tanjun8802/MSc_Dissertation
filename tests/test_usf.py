"""Hand-computed target and gradient checks for learned successor features."""

from contextlib import closing

import pytest
import torch

from tbtrl.environments.registry import make_environment
from tbtrl.models.goal_control import GoalQControl
from tbtrl.replay import ReplayBatch
from tbtrl.training.dqn import USF_SUCCESSOR_COEF, _relabel_and_discount, usf_loss_terms


@pytest.fixture(
    params=[
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="Native Apple MPS unavailable"
            ),
        ),
    ]
)
def device(request):
    return request.param


def _constant_usf(device, *, target=False):
    model = GoalQControl(2, 4, 2, kind="usf", rep_dim=2, hidden_dim=4)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        # The online network prefers right. The target prefers up despite
        # action 1's larger vector norm. Samples all take action 2 (left).
        weights = [1, 0] if target else [1, 2]
        vectors = [4, 4, 3, 100, 0, 0, 0, 0] if target else [0, 0, 0, 0, 1, 1, 7, 7]
        features = [9, 9] if target else [0.5, 1]
        model.goal_encoder[-1].bias.copy_(torch.tensor(weights))
        model.sa_encoder["head"][-1].bias.copy_(torch.tensor(vectors))
        model.sa_encoder["transition"][-1].bias.copy_(torch.tensor(features))
    return model.to(device)


def _maze_batch(device):
    # Relabel a stale replay draw for [1,1]. Row 0 reaches the goal, row 1
    # times out and row 2 is a wall collision from a terminal source.
    return ReplayBatch(
        obs=torch.tensor([[2.0, 1], [3, 1], [1, 1]], device=device),
        actions=torch.full((3, 1), 2, device=device, dtype=torch.long),
        rewards=torch.full((3, 1), 99.0, device=device),
        next_obs=torch.tensor([[1.0, 1], [2, 1], [1, 1]], device=device),
        terminated=torch.tensor([[0.0], [1], [0]], device=device),
        truncated=torch.tensor([[0.0], [1], [0]], device=device),
    )


@pytest.mark.parametrize("bootstrap", [True, False])
def test_usf_targets_and_joint_mask(device, bootstrap):
    online, target = _constant_usf(device), _constant_usf(device, target=True)
    batch = _maze_batch(device)
    goals = torch.tensor([[1.0, 1]], device=device).expand(3, -1)
    with closing(make_environment("maze-discrete", goal=[2, 1])) as env:
        rewards, discounts = _relabel_and_discount(env, batch, [1, 1], 0.5, bootstrap)
        mask = env.decision_mask(batch.obs, goals)
        other_rewards, _ = _relabel_and_discount(env, batch, [2, 1], 0.5, bootstrap)
    assert rewards.flatten().tolist() == [1, 0, 1]
    assert other_rewards.flatten().tolist() == pytest.approx([0, 1, -0.1])
    assert discounts.flatten().tolist() == [0, 0.5 if bootstrap else 0, 0]
    assert mask.tolist() == [True, True, False]
    with pytest.raises(ValueError, match="per transition"):
        usf_loss_terms(online, target, batch, goals, rewards.flatten(), discounts)
    args = online, target, batch, goals, rewards, discounts
    td, successor, reward = usf_loss_terms(*args, mask)
    # Predicted Q=3, successor=(1,1), reward=2.5. The goal row has targets
    # 1 and (0.5,1). With timeout bootstrap the other row adds 0.5*(4,4).
    assert td.item() == pytest.approx((4 + (1 if bootstrap else 9)) / 2)
    assert successor.item() == pytest.approx((0.25 + (6.25 if bootstrap else 0.25)) / 2)
    assert reward.item() == pytest.approx((2.25 + 6.25) / 2)
    assert USF_SUCCESSOR_COEF == 0.01
    empty = sum(usf_loss_terms(*args, mask & ~mask))
    assert empty.item() == 0
    empty.backward()
    assert all(p.grad is None or not p.grad.any() for p in online.parameters())


def test_usf_feature_learning_and_target_stop_gradients(device):
    online, target = _constant_usf(device), _constant_usf(device, target=True)
    batch = _maze_batch(device)
    goals = torch.tensor([[1.0, 1]], device=device).expand(3, -1)
    with closing(make_environment("maze-discrete", goal=[1, 1])) as env:
        rewards, discounts = _relabel_and_discount(env, batch, [1, 1], 0.5, True)
    args = online, target, batch, goals, rewards, discounts
    td, successor, reward = usf_loss_terms(*args)
    transition = online.sa_encoder["transition"]
    head = online.sa_encoder["head"]
    successor.backward(retain_graph=True)
    assert head[-1].bias.grad.abs().sum() > 0
    assert all(p.grad is None for p in transition.parameters())
    online.zero_grad(set_to_none=True)
    td.backward(retain_graph=True)
    assert online.goal_encoder[-1].bias.grad.abs().sum() > 0
    assert head[-1].bias.grad.abs().sum() > 0
    assert all(p.grad is None for p in transition.parameters())
    online.zero_grad(set_to_none=True)
    reward.backward()
    assert all(p.grad is None for p in target.parameters())
    assert all(p.grad is None for p in head.parameters())
    assert online.goal_encoder[-1].bias.grad.abs().sum() > 0
    assert transition[-1].bias.grad.abs().sum() > 0
    torch.optim.SGD(online.parameters(), lr=0.01).step()
    assert usf_loss_terms(*args)[2].item() < reward.item()


@pytest.mark.parametrize("kind", ["simple-sf", "slow-sf"])
def test_simple_sf_normalises_only_detached_reward_basis(kind, device):
    model = GoalQControl(2, 4, 2, kind=kind, rep_dim=2, hidden_dim=4).to(device)
    obs = torch.ones((2, 2), device=device)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.goal_encoder[-1].bias.copy_(obs.new_tensor([1.0, 2.0]))
        model.sa_encoder["basis"][-1].bias.copy_(obs.new_tensor([3.0, 4.0]))
        head = model.sa_encoder["head"]
        head[0].weight[0, 0] = 1
        head[-1].weight[1, 0] = 1
    # Raw [3,4] drives Q, while [3/5,4/5] drives the reward estimate.
    q = model.q_val_for_argmax_action(obs, obs)
    assert q[:, 0].tolist() == pytest.approx([6.0, 6.0])
    q.sum().backward()
    assert all(p.grad is None for p in model.goal_encoder.parameters())
    model.zero_grad(set_to_none=True)
    reward = model.reward_prediction(obs, obs)
    assert reward.flatten().tolist() == pytest.approx([2.2, 2.2])
    reward.sum().backward()
    assert all(p.grad is None for p in model.sa_encoder.parameters())
