"""Goal-conditioned DQN controls for strict task streams.

The Simple SF adaptation uses the two stop-gradient paths of Chua et al.
(NeurIPS 2024) with a coordinate encoder for the task code. It is not a
reproduction of the pixel architecture or the paper's experimental protocol.
"""

import torch
from torch import nn


class GoalQControl(nn.Module):
    """Use the same two Adam groups, target updates, draws and exploration as TBTRL."""

    uses_projection = False

    def __init__(self, obs_dim, num_actions, goal_dim, *, kind, hidden_dim, rep_dim):
        super().__init__()
        if kind not in ("uvfa", "simple-sf"):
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
                    nn.Linear(hidden_dim, num_actions * (rep_dim if kind == "simple-sf" else 1)),
                ),
            }
        )

    def encode_goal(self, goals):
        return self.goal_encoder(goals)

    def q_val_for_argmax_action_from_embedding(
        self, obs, task_embedding, normalize_embedding=False
    ):
        if normalize_embedding:
            raise ValueError("Q controls use raw task codes")
        w = task_embedding.expand(len(obs), -1)
        if self.kind == "simple-sf":
            w = w.detach()
        z = self.sa_encoder["basis"](obs)
        head = self.sa_encoder["head"](torch.cat((z, w), dim=-1))
        if self.kind == "uvfa":
            return head
        return (head.reshape(len(obs), self.num_actions, self.rep_dim) * w[:, None, :]).sum(-1)

    def q_val_for_argmax_action(self, obs, goals):
        return self.q_val_for_argmax_action_from_embedding(obs, self.encode_goal(goals))

    def reward_prediction(self, next_obs, goals):
        if self.kind != "simple-sf":
            raise ValueError("Only the SF control fits a reward model")
        basis = self.sa_encoder["basis"](next_obs).detach()
        return (basis * self.encode_goal(goals)).sum(-1, keepdim=True)
