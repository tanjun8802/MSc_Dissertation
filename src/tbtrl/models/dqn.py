import math

import torch
import torch.nn.functional as F
from torch import nn


def project_to_l2_ball(x: torch.Tensor, max_norm: float, eps: float = 1e-08) -> torch.Tensor:
    """
    Project each final-dimension vector into an L2 ball.

    Vectors with norm <= max_norm are unchanged.
    Vectors with norm > max_norm are rescaled to max_norm.

    Args:
        x:
            Tensor with shape [..., embedding_dim].

        max_norm:
            Maximum allowed L2 norm.

        eps:
            Numerical stability constant.

    Returns:
        Tensor with the same shape as x and
        final-dimension L2 norm <= max_norm.
    """
    if max_norm <= 0.0:
        raise ValueError("max_norm must be positive.")
    norms = torch.linalg.vector_norm(x, ord=2, dim=-1, keepdim=True)
    scale = torch.clamp(max_norm / norms.clamp_min(eps), max=1.0)
    return x * scale


class FactorisedQNetwork(nn.Module):
    """Bilinear Q-network with raw soft-ball factors or legacy projection.

    Soft mode returns unnormalised encoder outputs; training penalties encourage
    configurable radii but provide no hard bound on embeddings or Q-values.
    Projected mode remains the default for historical checkpoint compatibility.
    The current bounded DQN study explicitly selects soft mode.
    """

    def __init__(
        self,
        obs_dim: int,
        num_actions: int,
        goal_dim: int = 2,
        hidden_dim: int = 128,
        rep_dim: int = 64,
        phi_max_norm: float = 2.0,
        psi_max_norm: float = 5.0,
        embedding_constraint: str = "projected",
        goal_negative_slope: float = 0.0,
    ):
        super().__init__()
        if obs_dim <= 0:
            raise ValueError("obs_dim must be positive.")
        if num_actions <= 0:
            raise ValueError("num_actions must be positive.")
        if goal_dim <= 0:
            raise ValueError("goal_dim must be positive.")
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive.")
        if rep_dim <= 0:
            raise ValueError("rep_dim must be positive.")
        if not math.isfinite(phi_max_norm) or phi_max_norm <= 0.0:
            raise ValueError("phi_max_norm must be positive.")
        if not math.isfinite(psi_max_norm) or psi_max_norm <= 0.0:
            raise ValueError("psi_max_norm must be positive.")
        if embedding_constraint not in ("projected", "soft"):
            raise ValueError("embedding_constraint must be projected or soft.")
        if type(goal_negative_slope) not in (float, int) or not 0 <= goal_negative_slope <= 1:
            raise ValueError("goal_negative_slope must be in [0, 1].")
        self.embedding_constraint = embedding_constraint
        self.obs_dim = obs_dim
        self.num_actions = num_actions
        self.action_dim = num_actions
        self.goal_dim = goal_dim
        self.hidden_dim = hidden_dim
        self.rep_dim = rep_dim
        self.phi_max_norm = float(phi_max_norm)
        self.psi_max_norm = float(psi_max_norm)
        self.sa_encoder = nn.Sequential(
            nn.Linear(obs_dim + self.action_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, rep_dim),
        )
        self.goal_encoder = nn.Sequential(
            nn.Linear(goal_dim, hidden_dim),
            nn.LeakyReLU(float(goal_negative_slope)) if goal_negative_slope else nn.ReLU(),
            nn.Linear(hidden_dim, rep_dim),
        )

    @property
    def uses_projection(self) -> bool:
        # Old task-boundary pickles predate this explicit model option.
        return getattr(self, "embedding_constraint", "projected") == "projected"

    @property
    def theoretical_q_bound(self):
        return self.phi_max_norm * self.psi_max_norm if self.uses_projection else None

    def _constrain(self, values, radius):
        return project_to_l2_ball(values, radius) if self.uses_projection else values

    def _supplied_goal(self, values, normalize_embedding):
        if normalize_embedding:
            if not self.uses_projection:
                raise ValueError("Soft-ball factors do not support cosine normalisation.")
            return F.normalize(values, p=2, dim=-1, eps=1e-08)
        return self._constrain(values, self.psi_max_norm)

    def encode_goal(self, goal: torch.Tensor) -> torch.Tensor:
        """
        Encode goal vectors using the configured soft or projected constraint.

        Args:
            goal:
                Tensor with shape [B, goal_dim] or
                [goal_dim].

        Returns:
            Tensor with shape [B, rep_dim] or
            [rep_dim], matching the input batch structure.
        """
        psi_logits = self.goal_encoder(goal)
        psi = self._constrain(psi_logits, self.psi_max_norm)
        return psi

    def encode_state_action(self, obs: torch.Tensor, act: torch.Tensor) -> torch.Tensor:
        """
        Encode state-action pairs using the configured constraint.

        Args:
            obs:
                Tensor with shape [B, obs_dim].

            act:
                Tensor with shape [B, action_dim].

        Returns:
            Tensor with shape [B, rep_dim].
        """
        if obs.ndim != 2:
            raise ValueError(f"obs must have shape [B, obs_dim]. Got {tuple(obs.shape)}.")
        if act.ndim != 2:
            raise ValueError(f"act must have shape [B, action_dim]. Got {tuple(act.shape)}.")
        if obs.shape[0] != act.shape[0]:
            raise ValueError("obs and act must have the same batch size.")
        sa = torch.cat([obs, act], dim=-1)
        phi_logits = self.sa_encoder(sa)
        phi = self._constrain(phi_logits, self.phi_max_norm)
        return phi

    def forward(self, obs: torch.Tensor, act: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """
        Compute Q(s, a, g).

        Args:
            obs:
                [B, obs_dim]

            act:
                [B, action_dim]

            goal:
                [B, goal_dim]

        Returns:
            Q-values with shape [B, 1].
        """
        phi = self.encode_state_action(obs, act)
        psi = self.encode_goal(goal)
        if psi.ndim == 1:
            psi = psi.unsqueeze(0).expand(obs.shape[0], -1)
        q_values = (phi * psi).sum(dim=-1, keepdim=True)
        return q_values

    def q_val_for_argmax_action(self, obs: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
        """
        Compute Q-values for every discrete action.

        Args:
            obs:
                Tensor with shape [B, obs_dim].

            goal:
                Tensor with shape [B, goal_dim] or
                [goal_dim].

        Returns:
            Tensor with shape [B, num_actions].
        """
        if obs.ndim != 2:
            raise ValueError("obs must have shape [B, obs_dim].")
        batch_size = obs.shape[0]
        num_actions = self.num_actions
        action_onehot = F.one_hot(
            torch.arange(num_actions, device=obs.device), num_classes=self.action_dim
        ).to(dtype=obs.dtype)
        action_onehot = action_onehot.unsqueeze(0).expand(batch_size, -1, -1)
        obs_rep = obs.unsqueeze(1).expand(-1, num_actions, -1)
        obs_flat = obs_rep.reshape(batch_size * num_actions, self.obs_dim)
        act_flat = action_onehot.reshape(batch_size * num_actions, self.action_dim)
        phi = self.encode_state_action(obs_flat, act_flat)
        phi = phi.reshape(batch_size, num_actions, self.rep_dim)
        if goal.ndim == 1:
            goal = goal.unsqueeze(0).expand(batch_size, -1)
        elif goal.shape[0] == 1:
            goal = goal.expand(batch_size, -1)
        elif goal.shape[0] != batch_size:
            raise ValueError("goal must have shape [goal_dim], [1, goal_dim], or [B, goal_dim].")
        psi = self.encode_goal(goal)
        psi = psi.unsqueeze(1).expand(batch_size, num_actions, -1)
        q_values = (phi * psi).sum(dim=-1)
        return q_values

    def forward_with_task_embedding(
        self,
        obs: torch.Tensor,
        act: torch.Tensor,
        task_embedding: torch.Tensor,
        normalize_embedding: bool = False,
    ) -> torch.Tensor:
        """
        Compute Q(s, a | psi) using a supplied task embedding.

        Soft mode uses the supplied embedding unchanged. Projected mode keeps
        the historical ball projection and optional cosine experiment flag.

        Args:
            obs:
                Tensor with shape [B, obs_dim].

            act:
                Tensor with shape [B, action_dim].

            task_embedding:
                Tensor with shape [rep_dim] or [B, rep_dim].

            normalize_embedding:
                If False:
                    use task_embedding unchanged in soft mode; project in legacy mode.

                If True:
                    apply strict L2 normalisation in legacy mode only.

        Returns:
            Tensor with shape [B, 1].
        """
        phi = self.encode_state_action(obs, act)
        if task_embedding.ndim == 1:
            task_embedding = task_embedding.unsqueeze(0).expand(obs.shape[0], -1)
        elif task_embedding.shape[0] == 1:
            task_embedding = task_embedding.expand(obs.shape[0], -1)
        elif task_embedding.shape[0] != obs.shape[0]:
            raise ValueError(
                "task_embedding must have shape [rep_dim], [1, rep_dim], or [B, rep_dim]."
            )
        psi = self._supplied_goal(task_embedding, normalize_embedding)
        q_values = (phi * psi).sum(dim=-1, keepdim=True)
        return q_values

    def q_val_for_argmax_action_from_embedding(
        self, obs: torch.Tensor, task_embedding: torch.Tensor, normalize_embedding: bool = False
    ) -> torch.Tensor:
        """
        Compute Q-values for every discrete action using
        a supplied task embedding.

        Args:
            obs:
                Tensor with shape [B, obs_dim].

            task_embedding:
                Tensor with shape [rep_dim] or [B, rep_dim].

            normalize_embedding:
                If False:
                    use task_embedding unchanged in soft mode; project in legacy mode.

                If True:
                    apply strict L2 normalisation in legacy mode only.

        Returns:
            Tensor with shape [B, num_actions].
        """
        if obs.ndim != 2:
            raise ValueError("obs must have shape [B, obs_dim].")
        batch_size = obs.shape[0]
        num_actions = self.num_actions
        action_onehot = F.one_hot(
            torch.arange(num_actions, device=obs.device), num_classes=self.action_dim
        ).to(dtype=obs.dtype)
        action_onehot = action_onehot.unsqueeze(0).expand(batch_size, -1, -1)
        obs_rep = obs.unsqueeze(1).expand(-1, num_actions, -1)
        obs_flat = obs_rep.reshape(batch_size * num_actions, self.obs_dim)
        act_flat = action_onehot.reshape(batch_size * num_actions, self.action_dim)
        phi = self.encode_state_action(obs_flat, act_flat)
        phi = phi.reshape(batch_size, num_actions, self.rep_dim)
        if task_embedding.ndim == 1:
            task_embedding = task_embedding.unsqueeze(0).expand(batch_size, -1)
        elif task_embedding.shape[0] == 1:
            task_embedding = task_embedding.expand(batch_size, -1)
        elif task_embedding.shape[0] != batch_size:
            raise ValueError(
                "task_embedding must have shape [rep_dim], [1, rep_dim], or [B, rep_dim]."
            )
        psi = self._supplied_goal(task_embedding, normalize_embedding)
        psi = psi.unsqueeze(1).expand(batch_size, num_actions, -1)
        q_values = (phi * psi).sum(dim=-1)
        return q_values

    @torch.no_grad()
    def representation_norms(self, obs: torch.Tensor, act: torch.Tensor, goal: torch.Tensor):
        """
        Return phi norm, psi norm, and Q-value diagnostics.
        """
        phi = self.encode_state_action(obs, act)
        psi = self.encode_goal(goal)
        if psi.ndim == 1:
            psi = psi.unsqueeze(0).expand(obs.shape[0], -1)
        q_values = (phi * psi).sum(dim=-1)
        return {
            "phi_norm": phi.norm(dim=-1),
            "psi_norm": psi.norm(dim=-1),
            "q_values": q_values,
            "theoretical_q_bound": self.theoretical_q_bound,
            "reference_q_scale": self.phi_max_norm * self.psi_max_norm,
        }
