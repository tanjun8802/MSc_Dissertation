"""One diagnostic policy deviation for short, deterministic, fully observed loops."""

from collections import deque

import numpy as np
import torch


def closest_alternative(values):
    """Earliest minimum-gap state and the runner-up at every position in a loop."""
    scores = np.array(values, dtype=float, copy=True)
    if scores.ndim != 2 or not len(scores) or scores.shape[1] < 2 or not np.isfinite(scores).all():
        raise ValueError("Need a finite state by action matrix with at least two actions")
    greedy = scores.argmax(1)
    best = scores.max(1)
    scores[np.arange(len(scores)), greedy] = -np.inf
    return int(np.argmin(best - scores.max(1))), scores.argmax(1)


class OneDeviationDQN:
    """Follow greedy actions, with one runner-up action on an exact 1- or 2-cycle.

    Call reset at the start of each episode. The window contains the two latest
    observations and detached action vectors, never old models or task labels.
    The route-success guarantee requires deterministic Markov observations,
    a stationary greedy policy and an absorbing goal.
    """

    def __init__(self, model, goal):
        self.model = model
        self.device = next(model.parameters()).device
        self.goal = torch.as_tensor(np.asarray(goal, dtype=np.float32), device=self.device).reshape(
            1, -1
        )
        self.history = deque(maxlen=2)
        self.reset()

    def reset(self):
        self.history.clear()
        self.pending = None
        self.triggered = False
        self.deviated = False

    @torch.no_grad()
    def __call__(self, observation):
        # Check recurrence in observation precision. Input rounding must not
        # turn two distinct states into an artificial cycle.
        obs = np.asarray(observation)
        x = torch.as_tensor(obs.astype(np.float32, copy=False), device=self.device).view(1, -1)
        values = self.model.q_val_for_argmax_action(x, self.goal).flatten()
        greedy = int(values.argmax().item())
        if not self.triggered:
            for length in (1, 2):
                if len(self.history) >= length and np.array_equal(obs, self.history[-length][0]):
                    cycle = list(self.history)[-length:]
                    # Only at detection, transfer at most two small score vectors
                    # to the host. Tie breaking shares the offline diagnostic rule.
                    scores = torch.stack([q for _, q in cycle]).detach().cpu().numpy()
                    position, alternatives = closest_alternative(scores)
                    self.pending = (cycle[position][0], int(alternatives[position]))
                    self.triggered = True
                    self.history.clear()
                    break
            if not self.triggered:
                self.history.append((obs.copy(), values.detach().clone()))
        if self.pending is not None and np.array_equal(obs, self.pending[0]):
            action = self.pending[1]
            self.pending = None
            self.deviated = True
            return action
        return greedy
