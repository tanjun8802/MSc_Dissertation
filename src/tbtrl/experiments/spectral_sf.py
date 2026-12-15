"""Interaction-matched Online Spectral-SF adaptation for discrete Gridworlds.

Only the learner's own consecutive state-action pairs supply graph edges.
See docs/comparator-evidence.md for the goal-stopped projection, observation
and memory differences from TBTRL, and deviations from the original preprint.
"""

import hashlib
import json
import math
from contextlib import closing
from dataclasses import dataclass, replace
from importlib.resources import files
from pathlib import Path

import numpy as np

from tbtrl.continuation import atomic_json, prepare_run, run_lock
from tbtrl.environments.registry import make_environment
from tbtrl.experiments.config import training_seed
from tbtrl.experiments.sf_control import _all_routes, _digest, _index, _rollout, _settings

FEATURES = 128
LR = 0.003
L2 = 0.001


@dataclass
class _Basis:
    phi: np.ndarray
    degree: np.ndarray
    eigenvalues: np.ndarray

    def transfer(self, previous, weights):
        """D-orthogonal projection of old reward estimates into the new basis."""
        if previous is None:
            return np.zeros((len(weights), self.phi.shape[1]))
        return ((weights @ previous.phi.T) * self.degree) @ self.phi

    def successor(self, terminal, gamma):
        """Project the stopped Bellman equation on the symmetrised walk."""
        if terminal.shape != self.degree.shape or terminal.dtype != bool or not 0 < gamma < 1:
            raise ValueError("Expected a boolean stopping mask and discount in (0,1)")
        if not terminal.any():
            return self.phi / (1 - gamma * self.eigenvalues)
        phi_done = self.phi[terminal]
        eye = np.eye(self.phi.shape[1])
        live = eye - phi_done.T @ (self.degree[terminal, None] * phi_done)
        system = eye - gamma * live * self.eigenvalues
        result = np.linalg.solve(system.T, self.phi.T).T
        if not np.allclose(result @ system, self.phi, atol=1e-9, rtol=1e-9):
            raise ArithmeticError("Spectral-SF projected system has excessive residual")
        return result


def _basis(binary, destinations, actions, rank=FEATURES):
    """Use cell identities only after acting there. Pad absent cells with zeros."""
    if (
        type(rank) is not int
        or rank < 1
        or actions < 1
        or binary.shape != (len(destinations), len(destinations))
        or binary.dtype != bool
        or len(destinations) % actions
    ):
        raise ValueError("Invalid graph dimensions or rank")
    visited = (destinations.reshape(-1, actions) >= 0).any(axis=1)
    ids = np.flatnonzero(np.repeat(visited, actions))
    if not len(ids):
        raise ValueError("No visited action nodes")
    directed = binary[np.ix_(ids, ids)].astype(float)
    # No empirical successor-action yet. Use a same-cell placeholder as in
    # the reference method. Never infer true transitions by reading walls.
    missing = np.flatnonzero(~directed.any(1))
    directed[missing[:, None], (missing // actions)[:, None] * actions + np.arange(actions)] = 1
    adjacency = directed + directed.T
    degrees = adjacency.sum(1)
    root = np.sqrt(degrees)
    transition = adjacency / (root[:, None] * root)
    eigenvalues, vectors = np.linalg.eigh(transition)
    order = np.arange(len(ids) - 1, max(-1, len(ids) - rank - 1), -1)
    phi = np.zeros((len(destinations), len(order)))
    degree = np.zeros(len(destinations))
    phi[ids] = vectors[:, order] / root[:, None]
    degree[ids] = degrees
    if not np.allclose(phi.T @ (degree[:, None] * phi), np.eye(len(order)), atol=1e-9):
        raise ArithmeticError("Expected a degree-orthonormal basis")
    return _Basis(phi, degree, eigenvalues[order])


class _Spectral:
    """CPU NumPy control with a single shared graph and one reward vector per task."""

    def __init__(self, shape):
        self.shape = shape
        n = math.prod(shape)
        self.graph = np.zeros((n, n), dtype=bool)
        self.dest = np.full(n, -1, dtype=np.int32)
        self.basis = None
        self.weights = np.empty((0, 0))
        self.dirty = False
        self.rebuilds = 0

    def observe(self, previous, node, nxt):
        if self.dest[node] not in (-1, nxt):
            raise ValueError("Spectral-SF requires deterministic transitions")
        if self.dest[node] < 0:
            self.dest[node] = nxt
            self.dirty = True
        if previous is not None:
            if self.dest[previous] != node // self.shape[1]:
                raise ValueError("Attempt to join unrelated transitions")
            if not self.graph[previous, node]:
                self.graph[previous, node] = True
                self.dirty = True

    def rebuild(self):
        if self.dirty:
            basis = _basis(self.graph, self.dest, self.shape[1])
            self.weights = basis.transfer(self.basis, self.weights)
            self.basis = basis
            self.rebuilds += 1
            self.dirty = False
            return True
        return False

    def refresh_for_update(self, node, step, build, refresh):
        if self.basis is None:
            return step >= build and self.rebuild()
        # A first action at a newly visited cell has a zero-padded row until
        # rebuild. In particular it may be the only reward observed this task.
        if self.basis.degree[node] == 0 or step % refresh == 0:
            return self.rebuild()
        return False

    def features(self, goal, gamma):
        return self.basis.successor(self.dest == goal, gamma).reshape(*self.shape, -1)

    def append_task(self):
        # Initialise from the last task, and keep its separate evaluation readout.
        if len(self.weights):
            self.weights = np.concatenate([self.weights, self.weights[-1:]])
        else:
            self.weights = np.empty((1, 0))

    def serialize(self):
        if self.dirty or self.basis is None:
            raise ValueError("Only publish committed spectral bases")
        return dict(
            shape=list(self.shape),
            destinations=self.dest.tolist(),
            links=np.argwhere(self.graph).tolist(),
            rebuilds=self.rebuilds,
            weights=self.weights.tolist(),
            basis_sha256=hashlib.sha256(self.basis.phi.tobytes()).hexdigest(),
        )

    @classmethod
    def restore(cls, data, count):
        shape = tuple(data["shape"])
        learner = cls(shape)
        dest = np.asarray(data["destinations"], dtype=np.int32)
        links = np.asarray(data["links"], dtype=np.int64).reshape(-1, 2)
        if (
            dest.shape != learner.dest.shape
            or not ((dest >= -1) & (dest < shape[0])).all()
            or not ((links >= 0) & (links < len(dest))).all()
            or not np.array_equal(dest[links[:, 0]], links[:, 1] // shape[1])
            or (dest[links[:, 1]] < 0).any()
        ):
            raise ValueError("Invalid observed graph")
        learner.dest = dest
        learner.graph[links[:, 0], links[:, 1]] = True
        learner.basis = _basis(learner.graph, learner.dest, shape[1])
        learner.weights = np.asarray(data["weights"], dtype=float)
        learner.rebuilds = data["rebuilds"]
        if (
            learner.weights.shape != (count, learner.basis.phi.shape[1])
            or not np.isfinite(learner.weights).all()
            or data["basis_sha256"] != hashlib.sha256(learner.basis.phi.tobytes()).hexdigest()
        ):
            raise ValueError("Spectral-SF basis changed or readouts damaged")
        return learner


class _Adam:
    def __init__(self, weights):
        self.t = 0
        self.m = np.zeros_like(weights)
        self.v = np.zeros_like(weights)

    def step(self, code, feature, reward):
        # 1/2 (phi^T w - r)^2 + L2/2 ||w||^2.
        grad = (feature @ code - reward) * feature + L2 * code
        self.t += 1
        self.m = 0.9 * self.m + 0.1 * grad
        self.v = 0.999 * self.v + 0.001 * grad**2
        code -= LR * (self.m / (1 - 0.9**self.t)) / (np.sqrt(self.v / (1 - 0.999**self.t)) + 1e-8)


def _acquire(cfg, learner):
    i = len(cfg.goals) - 1
    goal = cfg.goals[-1]
    opts = _settings(cfg, i)
    if np.shape(goal) != (2,) or not np.equal(goal, np.floor(goal)).all():
        raise ValueError("Expected an integer goal")
    seed = training_seed(cfg, cfg.seeds[0], "sequential", i)
    gamma = opts["gamma"]
    rng = np.random.RandomState(seed)
    cadence = math.lcm(opts["train_freq"], opts["eval_freq"])
    build = min(5000, max(1, opts["total_steps"] // 4))
    refresh = min(1000, max(1, opts["total_steps"] // 8))
    curve, threshold, streak, updates = [], None, 0, 0
    with (
        closing(make_environment(cfg.environment, goal, **cfg.environment_options)) as env,
        closing(make_environment(cfg.environment, goal, **cfg.environment_options)) as evaluation,
    ):
        width, height = map(int, env.observation_space.high + 1)
        shape = width * height, int(env.action_space.n)
        if learner is None:
            learner = _Spectral(shape)
        if learner.shape != shape or len(learner.weights) != i:
            raise ValueError("Spectral-SF task order or dimensions changed")
        target = _index(goal, width)
        learner.append_task()
        features = None if learner.basis is None else learner.features(target, gamma)
        initial_basis_step = None if learner.basis is None else 0
        optimizer = _Adam(learner.weights[-1])
        env.action_space.seed(seed)
        obs, _ = env.reset(seed=seed)
        previous = None
        for step in range(1, opts["total_steps"] + 1):
            source = _index(obs, width)
            f = min(1, (step - 1) / opts["eps_decay_steps"])
            eps = opts["eps_start"] + f * (opts["eps_end"] - opts["eps_start"])
            if rng.random_sample() < eps:
                a = int(env.action_space.sample())
            else:
                a = (
                    0
                    if features is None
                    else int((features[source] @ learner.weights[-1]).argmax())
                )
            obs, reward, terminated, truncated, _ = env.step(a)
            nxt = _index(obs, width)
            if terminated != (nxt == target):
                raise ValueError("Expected goal-only termination")
            if not env.mask_terminal_sources or source != target:
                node = source * shape[1] + a
                first_terminal = terminated and learner.dest[node] < 0
                learner.observe(previous, node, nxt)
                previous = node
                if learner.refresh_for_update(node, step, build, refresh):
                    if initial_basis_step is None:
                        initial_basis_step = step
                    features = learner.features(target, gamma)
                    optimizer = _Adam(learner.weights[-1])
                    first_terminal = False
                if learner.basis is not None:
                    if first_terminal:
                        features = learner.features(target, gamma)
                    optimizer.step(learner.weights[-1], learner.basis.phi[node], reward)
                    updates += 1
            else:
                previous = None
            if terminated or truncated:
                obs, _ = env.reset()
                previous = None
            if step < opts["warmup_steps"] or step % cadence:
                continue
            policy = (
                np.zeros(shape[0], dtype=int)
                if features is None
                else (features @ learner.weights[-1]).argmax(axis=1)
            )
            evaluation_row = _rollout(
                evaluation, width, policy, seed + 100000 + step, cfg.eval_episodes
            )
            score = evaluation_row["mean_return"]
            curve.append([step, score])
            streak = streak + 1 if score >= opts["early_stop_reward"] else 0
            if threshold is None and streak >= opts["early_stop_patience"]:
                threshold = step
                if opts["enable_early_stop"]:
                    break
        learner.rebuild()
        if learner.basis is None or not np.isfinite(learner.weights).all():
            raise ValueError("Missing graph or nonfinite spectral coefficients")
        policies = []
        for j, g in enumerate(cfg.goals):
            block = learner.features(_index(g, width), _settings(cfg, j)["gamma"])
            policies.append((block @ learner.weights[j]).argmax(axis=1))
        b = learner.basis
        return learner, dict(
            mode="sequential",
            method="spectral-sf",
            seed=cfg.seeds[0],
            task_id=i,
            goal=goal,
            observed_goal_count=i + 1,
            steps=step,
            steps_to_threshold=threshold,
            solved=threshold is not None,
            learning_curve=curve,
            routes=_all_routes(cfg, policies),
            observed_edges=int((learner.dest >= 0).sum()),
            observed_pair_links=int(learner.graph.sum()),
            reward_updates=updates,
            initial_basis_step=step if initial_basis_step is None else initial_basis_step,
            refresh_steps=refresh,
            rebuilds=learner.rebuilds,
            readouts=len(learner.weights),
            rank=b.phi.shape[1],
            persistent_table_bytes=sum(
                t.nbytes
                for t in (
                    b.phi,
                    b.degree,
                    b.eigenvalues,
                    learner.graph,
                    learner.dest,
                    learner.weights,
                )
            ),
            active_sf_bytes=block.nbytes,
        )


def run_spectral(config, output_dir):
    """Sequential, CPU-only Online Spectral-SF adaptation with goal-stopped projection."""
    config.validate()
    if (
        config.algorithm != "dqn"
        or config.environment not in ("maze-discrete", "fourrooms-discrete")
        or len(config.seeds) != 1
        or config.environment_options.get("slip_prob", 0) != 0
        or config.environment_options.get("reward_mode", "simple") != "simple"
    ):
        raise ValueError(
            "Expected one seed, deterministic discrete Maze or FourRooms and simple rewards"
        )
    layout = config.environment_options.get(
        "layout", "fourrooms" if config.environment == "fourrooms-discrete" else "maze"
    )
    raw = files("tbtrl.environments").joinpath(f"{layout}_layout.json").read_bytes()
    settings = config.to_dict()
    settings.pop("goals")
    spec = dict(
        kind="online-spectral-sf-stopped-v1",
        config=settings,
        device="cpu",
        layout_sha256=hashlib.sha256(raw).hexdigest(),
        rank=FEATURES,
        learning_rate=LR,
        l2=L2,
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    with run_lock(out):
        path = out / "boundary.json"
        manifest = out / "continuation.json"
        rows, learner = [], None
        if path.exists():
            data = json.loads(path.read_text())
            checksum = data.pop("sha256", None)
            if checksum != _digest(data):
                raise ValueError("Damaged spectral boundary")
            rows = data["records"]
            if (
                not rows
                or [row["goal"] for row in rows] != config.goals[: len(rows)]
                or any(r["task_id"] != i or len(r["routes"]) != i + 1 for i, r in enumerate(rows))
            ):
                raise ValueError("Spectral-SF task mismatch")
            learner = _Spectral.restore(data["learner"], len(rows))
        if manifest.exists():
            previous = json.loads(manifest.read_text())["tasks"]
            if (
                len(previous) not in (len(rows), len(rows) + 1)
                or previous != config.goals[: len(previous)]
            ):
                raise ValueError("Spectral-SF only accepts appended tasks")
        if len(rows) == len(config.goals):
            prepare_run(out, spec, config.goals, resume=True)
            atomic_json(out / "summary.json", rows)
        for i in range(len(rows), len(config.goals)):
            prefix = replace(config, goals=config.goals[: i + 1])
            prepare_run(out, spec, prefix.goals, resume=True)
            learner, row = _acquire(prefix, learner)
            rows.append(row)
            payload = dict(records=rows, learner=learner.serialize())
            atomic_json(path, dict(**payload, sha256=_digest(payload)))
            atomic_json(out / "summary.json", rows)
        return rows
