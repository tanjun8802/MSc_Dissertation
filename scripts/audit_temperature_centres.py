"""Re-evaluate a verified scalar-only pair on the actual final checks and every centre."""

import hashlib
from functools import partial
from types import SimpleNamespace

import numpy as np
import torch
from verify_sac_pilots import verify_temperature

from tbtrl.environments.registry import make_environment
from tbtrl.evaluation import evaluate_policy_metrics, make_policy
from tbtrl.experiments.config import training_seed, training_settings
from tbtrl.experiments.runner import _models
from tbtrl.experiments.sac_switch import evaluate_centres
from tbtrl.random import preserve_rng_state


def final_checks(factory, actor, goal, base_seed, episodes):
    env = factory(goal=goal)
    try:
        if env.slip_prob != 0 or env.unwrapped.start_noise != 0:
            raise ValueError("Requires deterministic centre starts")
        starts = [env.reset(seed=base_seed + j)[0].copy() for j in range(episodes)]
        policy = make_policy(SimpleNamespace(actor=actor), goal, "sac")
        result = evaluate_policy_metrics(
            env, policy, goal, episodes=episodes, seed=base_seed, start_positions=starts
        )
        return dict(
            seed=base_seed,
            starts=np.asarray(starts).tolist(),
            started_inside=[bool(np.linalg.norm(s - goal) <= env.goal_radius) for s in starts],
            **result,
        )
    finally:
        env.close()


@torch.inference_mode()
def audit_endpoints(directory, controls):
    curves = verify_temperature(directory, controls)
    results = []
    with preserve_rng_state():
        for name, record, _ in curves:
            cfg = controls[name]
            seed = cfg.seeds[0]
            path = directory / name / f"seed_{seed}/scratch/task_0/checkpoint.pt"
            settings = training_settings(cfg, "scratch", 0)
            saved = torch.load(path, map_location="cpu", weights_only=True)
            if (
                saved["config"] != (cfg.to_dict() | {"training": settings})
                or (saved["mode"], saved["task_id"], saved["seed"]) != ("scratch", 0, seed)
                or saved["entropy_coefficient"] != record["final_alpha"]
                or settings.get("normalize_goal_inputs")
                or settings.get("normalize_state_inputs")
                or record["success_metric"] != "ever"
            ):
                raise ValueError("Unexpected actor checkpoint or settings for temperature control")
            factory = partial(make_environment, cfg.environment, **cfg.environment_options)
            actor, _, _ = _models(cfg, factory, "cpu")
            actor.load_state_dict(saved["actor"])
            actor.eval()
            goal = np.asarray(cfg.goals[0], dtype=np.float32)
            base_seed = training_seed(cfg, seed, "scratch", 0) + 100000 + record["steps"]
            check = final_checks(factory, actor, goal, base_seed, cfg.eval_episodes)
            if check["success_rate"] != record["success_curve"][-1][1] or not np.isclose(
                check["mean_return"], record["learning_curve"][-1][1]
            ):
                raise ValueError("Restored actor disagrees with final acquisition check")
            (centres,) = evaluate_centres(factory, actor, {0: goal})
            results.append(
                dict(
                    arm=name,
                    goal=goal.tolist(),
                    checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    final_sample=check,
                    centres=centres,
                )
            )
    left, right = results
    if any(left[key]["starts"] != right[key]["starts"] for key in ("centres", "final_sample")):
        raise ValueError("Temperature endpoints require identical starts")
    return results
