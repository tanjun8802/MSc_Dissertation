"""Environment construction boundary. Trainers depend on contracts, not layouts."""

import json
from importlib.resources import files

import numpy as np
import torch

from . import fetch, maze, maze_discrete

_FACTORIES = {}


def register_environment(name, factory):
    """Register factory(goal=..., **options) -> Gymnasium environment."""
    if name in _FACTORIES:
        raise ValueError(f"Environment {name!r} is already registered.")
    _FACTORIES[name] = factory


def make_environment(name, goal, **options):
    try:
        factory = _FACTORIES[name]
    except KeyError as exc:
        raise ValueError(f"Unknown environment {name!r}; registered: {sorted(_FACTORIES)}") from exc
    return factory(goal=goal, **options)


def load_layout(name):
    return json.loads(files("tbtrl.environments").joinpath(f"{name}_layout.json").read_text())


class _DecisionStates:
    """Keep explicit diagnostic starts, condition ordinary resets on a live state."""

    def __init__(self, *args, exclude_goal_starts=False, mask_terminal_sources=False, **kwargs):
        if type(exclude_goal_starts) is not bool or type(mask_terminal_sources) is not bool:
            raise ValueError("Decision-state options must be boolean.")
        self.exclude_goal_starts = exclude_goal_starts
        self.mask_terminal_sources = mask_terminal_sources
        super().__init__(*args, **kwargs)

    def _reset_position(self, seed, options):
        obs, info = self.env.reset(seed=seed, options=options)
        if self.exclude_goal_starts and not {"start_position", "start_pos"}.intersection(options):
            for _ in range(1024):
                if self.goal_distance(obs, self.goal_position) > getattr(self, "goal_radius", 0):
                    break
                # Continue the same seeded stream. Rejected samples are not episodes.
                obs, info = self.env.reset(options=options)
            else:
                raise ValueError("Cannot sample a start outside the goal.")
        return obs, info

    def decision_mask(self, states, goals):
        radius = getattr(self, "goal_radius", 0.0)
        return torch.linalg.vector_norm(states - goals, dim=-1) > radius


class DiscreteGoalMaze(_DecisionStates, maze_discrete.MazeGoalWrapper):
    def relabel_transitions(self, batch, goal):
        """Recompute rewards and goal termination for shared task buffers.

        Time-limit truncation remains on the batch, independently of this goal.
        """
        states = batch.obs.detach().cpu().numpy()
        next_states = batch.next_obs.detach().cpu().numpy()
        goal = torch.as_tensor(goal).detach().cpu().numpy()
        goals = np.broadcast_to(goal, states.shape)
        reward_fn = (
            self.compute_simple_reward
            if self.reward_mode == "simple"
            else self.compute_shaped_reward
        )
        rewards = [
            reward_fn(s, int(a.item()), sp, g)
            for s, a, sp, g in zip(states, batch.actions, next_states, goals)
        ]
        terminated = np.all(next_states == goals, axis=-1)
        return (
            torch.as_tensor(rewards, dtype=batch.obs.dtype, device=batch.obs.device).view(-1, 1),
            torch.as_tensor(terminated, dtype=batch.obs.dtype, device=batch.obs.device).view(-1, 1),
        )

    def goal_distance(self, observation, goal):
        return float(np.linalg.norm(np.asarray(observation) - goal))


class ContinuousGoalMaze(_DecisionStates, maze.MazeGoalWrapper):
    def relabel_transitions(self, batch, goal):
        """Goal-dependent rewards/termination in raw coordinates, on the batch device.

        This maze has goal-independent dynamics and no non-goal terminal states.
        Other environments must supply their own relabelling contract.
        """
        states, next_states = batch.obs, batch.next_obs
        goals = torch.as_tensor(goal, dtype=states.dtype, device=states.device)
        reached = (next_states - goals).norm(dim=-1) <= self.goal_radius
        distance = (next_states - states).norm(dim=-1)
        moved = distance > self.movement_eps
        rewards = torch.where(reached, self.goal_reward, self.step_reward)
        if self.reward_mode in ("simple", "shaped"):
            rewards = torch.where(~reached & ~moved, self.wall_penalty, rewards)
            rewards = rewards + torch.where(
                moved, self.movement_bonus_coef * distance.pow(self.movement_bonus_power), 0.0
            )
        if self.reward_mode == "shaped":
            max_distance = self.env.unwrapped.width + self.env.unwrapped.height - 2
            if max_distance > 0:
                phi = 1 - (states - goals).abs().sum(dim=-1) / max_distance
                next_phi = 1 - (next_states - goals).abs().sum(dim=-1) / max_distance
                rewards = rewards + self.gamma * next_phi - phi
        return rewards.to(states.dtype).view(-1, 1), reached.to(states.dtype).view(-1, 1)

    def goal_distance(self, observation, goal):
        return float(np.linalg.norm(np.asarray(observation) - goal))


def _discrete(
    goal,
    *,
    layout="maze",
    max_horizon=100,
    start=None,
    slip_prob=0.0,
    reward_mode="simple",
    goal_reward=1.0,
    step_reward=0.0,
    wall_penalty=-0.1,
    exclude_goal_starts=False,
    mask_terminal_sources=False,
):
    base = maze_discrete.MazeGridWorld(
        load_layout(layout), start=start, max_episode_steps=max_horizon
    )
    return DiscreteGoalMaze(
        base,
        exclude_goal_starts=exclude_goal_starts,
        mask_terminal_sources=mask_terminal_sources,
        goal_position=goal,
        slip_prob=slip_prob,
        reward_mode=reward_mode,
        goal_reward=goal_reward,
        step_reward=step_reward,
        wall_penalty=wall_penalty,
    )


def _fourrooms(goal, **options):
    return _discrete(goal, layout="fourrooms", **options)


def _continuous(
    goal,
    *,
    layout="maze",
    max_horizon=200,
    start=None,
    slip_prob=0.0,
    reward_mode="simple",
    step_scale=0.35,
    substeps=5,
    start_noise=0.0,
    goal_radius=0.5,
    goal_reward=1.0,
    step_reward=0.0,
    wall_penalty=-0.1,
    movement_bonus_coef=0.01,
    movement_bonus_power=0.5,
    gamma=0.99,
    exclude_goal_starts=False,
    mask_terminal_sources=False,
):
    base = maze.MazeGridWorld(
        load_layout(layout),
        start=start,
        max_episode_steps=max_horizon,
        step_scale=step_scale,
        substeps=substeps,
        start_noise=start_noise,
        goal_noise=0.0,
    )
    return ContinuousGoalMaze(
        base,
        exclude_goal_starts=exclude_goal_starts,
        mask_terminal_sources=mask_terminal_sources,
        goal_position=goal,
        slip_prob=slip_prob,
        reward_mode=reward_mode,
        goal_radius=goal_radius,
        goal_reward=goal_reward,
        step_reward=step_reward,
        wall_penalty=wall_penalty,
        movement_bonus_coef=movement_bonus_coef,
        movement_bonus_power=movement_bonus_power,
        gamma=gamma,
    )


register_environment("maze-discrete", _discrete)
register_environment("fourrooms-discrete", _fourrooms)
register_environment("maze-continuous", _continuous)
register_environment("fetch-reach", fetch.reach)
register_environment("fetch-pick-and-place", fetch.pick_and_place)
