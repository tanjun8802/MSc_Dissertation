"""Online tabular successor-feature controls for deterministic discrete navigation.

The GPI branch evaluates frozen policies on transitions observed in training.
Task-dependent stopping is recomputed when a new destination is revealed.
See docs/sf-control.md for assumptions, resource accounting and limitations.
"""

import hashlib
import inspect
import json
import math
from contextlib import closing
from dataclasses import replace
from importlib.resources import files
from pathlib import Path

import numpy as np

from tbtrl.continuation import atomic_json, prepare_run, run_lock
from tbtrl.environments.registry import make_environment
from tbtrl.evaluation import evaluate_policy_metrics
from tbtrl.experiments.config import training_seed, training_settings
from tbtrl.training.dqn import train_dqn


def _weights(n, goal, env):
    """One feature per (destination, blocked) pair. Goal reward takes precedence."""
    w = np.repeat([float(env.step_reward), float(env.wall_penalty)], n)
    w[goal] = w[n + goal] = env.goal_reward
    if not np.isfinite(w).all():
        raise ValueError("Expected finite simple rewards")
    return w


def _policy_sf(edges, policy, goal, gamma):
    """Solve the goal-stopped Bellman system for one observed deterministic model.

    Unobserved actions go to a cemetery state with zero features. Row i of
    successors contains the features following the policy from state i.
    """
    n = len(edges)
    dst = edges[np.arange(n), policy]
    known = np.flatnonzero(dst >= 0)
    keep = known[dst[known] != goal]
    system = np.eye(n)
    system[keep, dst[keep]] -= gamma
    immediate = np.zeros((n, 2 * n))
    immediate[known, dst[known] + n * (known == dst[known])] = 1
    successors = np.linalg.solve(system, immediate)
    if not np.allclose(system @ successors, immediate, rtol=1e-9, atol=1e-9):
        raise ArithmeticError("Successor feature Bellman residual too large")
    # First action is arbitrary. The policy determines subsequent actions.
    features = np.zeros((*edges.shape, 2 * n))
    s, a = np.nonzero(edges >= 0)
    x = edges[s, a]
    features[s, a, x + n * (s == x)] = 1
    active = x != goal
    features[s[active], a[active]] += gamma * successors[x[active]]
    return features


def _transfer(edges, policies, goal, gamma, weights):
    """Collapse the policy bank to a single per-action envelope at the switch."""
    best = np.full(edges.shape, -np.inf)
    for policy in policies:
        scores = _policy_sf(edges, policy, goal, gamma) @ weights
        np.maximum(best, scores, out=best)
    # No transfer vote for actions never observed by any training policy.
    best[edges < 0] = -np.inf
    return best


def _update(sf, values, weights, state, action, nxt, terminal, gamma):
    """Unit-step tabular SF Q-learning. Discount through time-limit truncation."""
    row = sf[state, action]
    if terminal:
        row.fill(0)
    else:
        # The successor can alias this row on a blocked move.
        row[:] = gamma * sf[nxt, values[nxt].argmax()]
    row[nxt + len(sf) * (state == nxt)] += 1
    values[state, action] = row @ weights


def _index(obs, width):
    return int(obs[0]) + width * int(obs[1])


def _rollout(env, width, policy, seed, episodes, starts=None):
    return evaluate_policy_metrics(
        env,
        lambda obs: int(policy[_index(obs, width)]),
        episodes=episodes,
        seed=seed,
        start_positions=starts,
    )


def _all_routes(cfg, policies):
    """Only this independent scorer can enumerate the layout's free cells."""
    rates = []
    for goal, policy in zip(cfg.goals, policies, strict=True):
        with closing(make_environment(cfg.environment, goal, **cfg.environment_options)) as env:
            width = int(env.observation_space.high[0]) + 1
            starts = [s for s in env.unwrapped._free_cells if tuple(s) != tuple(goal)]
            rates.append(_rollout(env, width, policy, 0, len(starts), starts)["success_rate"])
    return rates


def _settings(cfg, task):
    defaults = {k: p.default for k, p in inspect.signature(train_dqn).parameters.items()}
    opts = defaults | training_settings(cfg, "sequential", task)
    if (
        not 0 < opts["gamma"] < 1
        or not opts["bootstrap_on_truncation"]
        or not 0 <= opts["eps_end"] <= opts["eps_start"] <= 1
        or opts["eps_decay_steps"] <= 0
        or not math.isfinite(opts["early_stop_reward"])
        or any(
            type(opts[k]) is not int or opts[k] < 1
            for k in ("total_steps", "eval_freq", "train_freq", "early_stop_patience")
        )
        or type(opts["warmup_steps"]) is not int
        or opts["warmup_steps"] < 0
    ):
        raise ValueError("Expected discounted DQN settings with bootstrapping at time limits")
    return opts


def _acquire(cfg, edges, policies, gpi):
    """Train on the last revealed goal. No evaluation transitions enter edges."""
    task = len(policies)
    goal = cfg.goals[-1]
    if np.shape(goal) != (2,) or not np.equal(goal, np.floor(goal)).all():
        raise ValueError("Expected an integer cell coordinate")
    opts = _settings(cfg, task)
    gamma = opts["gamma"]
    seed = training_seed(cfg, cfg.seeds[0], "sequential", task)
    rng = np.random.RandomState(seed)
    cadence = math.lcm(opts["train_freq"], opts["eval_freq"])
    threshold, streak, curve = None, 0, []
    backups = 0
    with (
        closing(make_environment(cfg.environment, goal, **cfg.environment_options)) as env,
        closing(make_environment(cfg.environment, goal, **cfg.environment_options)) as evaluation,
    ):
        width, height = map(int, env.observation_space.high + 1)
        n = width * height
        shape = (n, int(env.action_space.n))
        if edges is None:
            edges = np.full(shape, -1, dtype=np.int32)
        if edges.shape != shape or any(p.shape != (n,) for p in policies):
            raise ValueError("State/action dimensions changed across tasks")
        target = _index(goal, width)
        weights = _weights(n, target, env)
        prior = _transfer(edges, policies if gpi else [], target, gamma, weights)
        sf = np.zeros((*shape, 2 * n))
        values = np.zeros(shape)
        env.action_space.seed(seed)
        obs, _ = env.reset(seed=seed)
        for step in range(1, opts["total_steps"] + 1):
            s = _index(obs, width)
            fraction = min(1, (step - 1) / opts["eps_decay_steps"])
            eps = opts["eps_start"] + fraction * (opts["eps_end"] - opts["eps_start"])
            if rng.random_sample() < eps:
                action = env.action_space.sample()
            else:
                action = int(np.maximum(prior[s], values[s]).argmax())
            obs, reward, term, trunc, _ = env.step(action)
            x = _index(obs, width)
            if (
                edges[s, action] not in (-1, x)
                or term != (x == target)
                or reward != weights[x + n * (s == x)]
            ):
                raise ValueError("Transition violates deterministic simple-reward SF assumptions")
            edges[s, action] = x
            if not env.mask_terminal_sources or s != target:
                _update(sf, values, weights, s, action, x, term, gamma)
                backups += 1
            if term or trunc:
                obs, _ = env.reset()
            if step < opts["warmup_steps"] or step % cadence:
                continue
            policy = np.maximum(prior, values).argmax(axis=1)
            sample = _rollout(evaluation, width, policy, seed + 100000 + step, cfg.eval_episodes)
            curve.append([step, sample["mean_return"]])
            streak = streak + 1 if sample["mean_return"] >= opts["early_stop_reward"] else 0
            if threshold is None and streak >= opts["early_stop_patience"]:
                threshold = step
                if opts["enable_early_stop"]:
                    break
        if not np.isfinite(sf).all() or not np.allclose(sf @ weights, values):
            raise ArithmeticError("Inconsistent successor-feature values")
        policies.append(np.maximum(prior, values).argmax(axis=1).astype(np.int32))

    return edges, dict(
        mode="sequential",
        method="sf-gpi" if gpi else "sf",
        seed=cfg.seeds[0],
        task_id=task,
        observed_goal_count=task + 1,
        goal=goal,
        steps=step,
        steps_to_threshold=threshold,
        solved=threshold is not None,
        learning_curve=curve,
        routes=_all_routes(cfg, policies),
        observed_edges=int((edges >= 0).sum()),
        policy_count=len(policies),
        policy_solves=task if gpi else 0,
        online_backups=backups,
        active_sf_bytes=sf.nbytes,
        persistent_table_bytes=edges.nbytes + sum(p.nbytes for p in policies),
    )


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _restore(path, config):
    if not path.exists():
        return None, [], []
    data = json.loads(path.read_text())
    checksum = data.pop("sha256", None)
    if checksum != _digest(data):
        raise ValueError("Damaged SF boundary")
    rows = data["records"]
    policies = [np.asarray(p, dtype=np.int32) for p in data["policies"]]
    edges = np.asarray(data["edges"], dtype=np.int32)
    if (
        not rows
        or len(rows) != len(policies)
        or [r["goal"] for r in rows] != config.goals[: len(rows)]
        or any(r["task_id"] != i or len(r["routes"]) != i + 1 for i, r in enumerate(rows))
        or edges.ndim != 2
        or not ((-1 <= edges) & (edges < len(edges))).all()
        or any(
            p.shape != (len(edges),) or not ((0 <= p) & (p < edges.shape[1])).all()
            for p in policies
        )
    ):
        raise ValueError("Incompatible SF boundary or goal order")
    return edges, policies, rows


def run_sf(config, output_dir, *, gpi=True):
    """Run one seeded Maze or FourRooms control. Automatically resume committed tasks.

    Uses CPU NumPy tables. This is an interaction-budget control with known
    reward features and a growing policy bank. It has different compute and
    memory costs from bounded neural replay.
    """
    config.validate()
    if (
        type(gpi) is not bool
        or config.algorithm != "dqn"
        or config.environment not in ("maze-discrete", "fourrooms-discrete")
        or len(config.seeds) != 1
        or config.environment_options.get("slip_prob", 0) != 0
        or config.environment_options.get("reward_mode", "simple") != "simple"
    ):
        raise ValueError(
            "SF requires one seed, deterministic discrete Maze or FourRooms and simple rewards"
        )
    layout = config.environment_options.get(
        "layout", "fourrooms" if config.environment == "fourrooms-discrete" else "maze"
    )
    raw = files("tbtrl.environments").joinpath(f"{layout}_layout.json").read_bytes()
    settings = config.to_dict()
    settings.pop("goals")
    spec = dict(
        kind="tabular-sf-v1",
        config=settings,
        gpi=gpi,
        device="cpu",
        layout_sha256=hashlib.sha256(raw).hexdigest(),
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with run_lock(out):
        path = out / "boundary.json"
        manifest = out / "continuation.json"
        edges, policies, rows = _restore(path, config)
        if manifest.exists():
            previous = json.loads(manifest.read_text())["tasks"]
            if (
                len(previous) not in (len(rows), len(rows) + 1)
                or previous != config.goals[: len(previous)]
            ):
                raise ValueError("Only append tasks to an intact SF run")
        if len(rows) == len(config.goals):
            prepare_run(out, spec, config.goals, resume=True)
            # The full boundary is authoritative if the summary write was interrupted.
            atomic_json(out / "summary.json", rows)
        for i in range(len(rows), len(config.goals)):
            prefix = replace(config, goals=config.goals[: i + 1])
            prepare_run(out, spec, prefix.goals, resume=True)
            edges, row = _acquire(prefix, edges, policies, gpi)
            rows.append(row)
            payload = dict(
                edges=edges.tolist(), policies=[p.tolist() for p in policies], records=rows
            )
            atomic_json(path, dict(**payload, sha256=_digest(payload)))
            atomic_json(out / "summary.json", rows)
        return rows
