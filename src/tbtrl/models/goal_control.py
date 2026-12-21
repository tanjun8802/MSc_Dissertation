"""Goal-conditioned DQN controls for strict task streams.

The Simple SF adaptation uses the two stop-gradient paths of Chua et al.
(NeurIPS 2024) with a coordinate encoder for the task code. The USF adaptation
uses the goal-conditioned successor head of Ma et al. (arXiv:2001.04025)
with learned immediate transition features. All use the local DQN protocol.
"""

import torch
import torch.nn.functional as F
from torch import nn

SIMPLE_SF_KINDS = ("simple-sf", "slow-sf")
DQN_CONTROLS = ("uvfa", "usf", *SIMPLE_SF_KINDS)


class GoalQControl(nn.Module):
    """Use the same two Adam groups, target updates, draws and exploration as TBTRL."""

    uses_projection = False

    def __init__(self, obs_dim, num_actions, goal_dim, *, kind, hidden_dim, rep_dim):
        super().__init__()
        if kind not in DQN_CONTROLS:
            raise ValueError("Unknown DQN control.")
        self.kind, self.num_actions, self.rep_dim = kind, num_actions, rep_dim
        self.goal_encoder = nn.Sequential(
            nn.Linear(goal_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, rep_dim)
        )
        self.sa_encoder = nn.ModuleDict(
            {
                "basis": nn.Sequential(
                    nn.Linear(obs_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, rep_dim)
                ),
                "head": nn.Sequential(
                    nn.Linear(2 * rep_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, num_actions * (1 if kind == "uvfa" else rep_dim)),
                ),
            }
        )
        if kind == "usf":
            self.sa_encoder["transition"] = nn.Sequential(
                nn.Linear(2 * obs_dim + num_actions, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, rep_dim),
            )
        if kind == "slow-sf":
            from .sf_consolidation import SFConsolidation

            self.consolidation = SFConsolidation(self.sa_encoder)

    def encode_goal(self, goals):
        return self.goal_encoder(goals)

    def q_val_for_argmax_action_from_embedding(
        self, obs, task_embedding, normalize_embedding=False
    ):
        if normalize_embedding:
            raise ValueError("Q controls use raw task codes")
        return self.action_values_and_successors(obs, task_embedding)[0]

    def action_values_and_successors(self, obs, task_embedding):
        """Compute Q and, for SF controls, the same forward pass's vector predictions."""
        w = task_embedding.expand(len(obs), -1)
        if self.kind in SIMPLE_SF_KINDS:
            w = w.detach()
        z = self.sa_encoder["basis"](obs)
        head = self.sa_encoder["head"](torch.cat((z, w), dim=-1))
        if self.kind == "uvfa":
            return head, None
        successors = head.reshape(len(obs), self.num_actions, self.rep_dim)
        return (successors * w[:, None, :]).sum(-1), successors

    def q_val_for_argmax_action(self, obs, goals):
        return self.q_val_for_argmax_action_from_embedding(obs, self.encode_goal(goals))

    def reward_prediction(self, next_obs, goals):
        if self.kind not in SIMPLE_SF_KINDS:
            raise ValueError("Only Simple and Slow SF fit rewards from next-state features")
        basis = self.sa_encoder["basis"](next_obs).detach()
        unit_basis = F.normalize(basis, dim=-1, eps=1e-8)
        return (unit_basis * self.encode_goal(goals)).sum(-1, keepdim=True)

    def transition_features(self, obs, actions, next_obs):
        """USF's goal-independent features can distinguish blocked and successful moves."""
        if self.kind != "usf":
            raise ValueError("Only USF learns features of the whole transition")
        onehot = F.one_hot(actions.long().reshape(-1), self.num_actions).to(dtype=obs.dtype)
        return self.sa_encoder["transition"](torch.cat((obs, onehot, next_obs), dim=-1))
