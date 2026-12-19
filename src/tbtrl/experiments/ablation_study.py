"""Serial, matched experiments and independent read-only scoring of goal streams."""

import csv
import hashlib
import json
import math
from contextlib import closing
from dataclasses import dataclass
from functools import partial
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch

from tbtrl.continuation import PROTOCOL, atomic_json, run_lock, runtime_identity
from tbtrl.environments.registry import make_environment
from tbtrl.evaluation import evaluate_policy_metrics
from tbtrl.random import preserve_rng_state
from tbtrl.training.task_selection import KReplayOptions

from .checkpoints import load_policy
from .config import training_settings
from .dqn_ablation import DQN_GROUPS, DQN_MODES, DQN_REFERENCES, TABULAR, dqn_config
from .goal_stream import run_goal_stream
from .phi_probe import maze_reference
from .runner import _models, run_experiment
from .sac_ablation import (
    SAC_GROUPS,
    SAC_MODES,
    sac_config,
    temperature_pair,
    verify_temperature_cross,
)
from .sf_control import _digest, run_sf
from .spectral_sf import run_spectral


@dataclass(frozen=True)
class Study:
    root: Path
    layout: str
    algorithm: str
    groups: tuple[str, ...] = ("main",)
    seeds: tuple[int, ...] = (731,)
    steps: int = 100_000
    smoke: bool = False
    reverse: bool = False
    zero_wall: bool = False
    goal_limit: int | None = None

    def __post_init__(self):
        if self.algorithm not in ("dqn", "sac"):
            raise ValueError("Expected dqn or sac")
        if type(self.zero_wall) is not bool or (self.zero_wall and self.algorithm != "dqn"):
            raise ValueError("The zero wall penalty control is discrete only")
        if not self.groups or any(g not in self.menu for g in self.groups):
            raise ValueError(f"Choose groups from {tuple(self.menu)}")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("Specify distinct seeds")
        for seed in self.seeds:
            for arm in self.arms:
                self.config(arm, seed)

    @property
    def menu(self):
        return DQN_GROUPS if self.algorithm == "dqn" else SAC_GROUPS

    @property
    def arms(self):
        return tuple(dict.fromkeys(arm for g in self.groups for arm in self.menu[g]))

    @property
    def comparisons(self):
        # A shared learner can answer different questions in different panels.
        # Preserve both comparisons even when training only once.
        references = DQN_REFERENCES if self.algorithm == "dqn" else {}
        pairs = []
        for group in self.groups:
            arms = self.menu[group]
            for arm in arms[1:]:
                ref = references.get(arm)
                pairs.append((ref if ref in arms else "tbtrl", arm))
        return tuple(dict.fromkeys(pairs))

    @property
    def directory(self):
        return (
            Path(self.root)
            / (f"{self.layout}-{self.algorithm}" + ("-arrival" if self.zero_wall else ""))
            / ("smoke" if self.smoke else f"full-{self.steps}")
            / ("reverse" if self.reverse else "forward")
        )

    @property
    def report(self):
        folder = (
            self.directory / "reports" / ("+".join(self.groups)) / ("-".join(map(str, self.seeds)))
        )
        return folder if self.goal_limit is None else folder / f"first-{self.goal_limit}"

    def config(self, arm, seed):
        build = dqn_config if self.algorithm == "dqn" else sac_config
        cfg = build(
            self.layout, arm, seed, smoke=self.smoke, steps=self.steps, reverse=self.reverse
        )
        if self.zero_wall:
            cfg.environment_options["wall_penalty"] = 0.0
        if self.goal_limit is not None:
            if (
                self.algorithm != "dqn"
                or type(self.goal_limit) is not int
                or not 2 <= self.goal_limit <= len(cfg.goals)
            ):
                raise ValueError("DQN goal_limit must be between two and the stream length")
            # Truncate only after configuring the full stream. Even 'all' must
            # keep its selector cap when the same run is extended later.
            cfg.goals = cfg.goals[: self.goal_limit]
        return cfg

    def mode(self, arm):
        return (DQN_MODES if self.algorithm == "dqn" else SAC_MODES)[arm]

    def workload(self):
        cfg = self.config("tbtrl", self.seeds[0])
        n = len(cfg.goals)
        count = len(self.seeds) * (len(self.arms) * n + 2 * ("temperature" in self.groups))
        return dict(
            arms=self.arms,
            seeds=self.seeds,
            tasks_per_stream=n,
            training_interactions=count * cfg.training["total_steps"],
            directory=str(self.directory),
        )


def _layout_signature(study, *, create=False):
    path = study.directory / "layout.json"
    raw = files("tbtrl.environments").joinpath(f"{study.layout}_layout.json").read_bytes()
    expected = dict(layout=study.layout, sha256=hashlib.sha256(raw).hexdigest())
    if create and not path.exists() and not any(study.directory.glob("seed_*")):
        atomic_json(path, expected)
    if not path.exists() or _read(path) != expected:
        raise ValueError("Missing or changed layout. Use a new study directory.")
    return expected


def run_study(study, *, device="cpu", verbose=False):
    """Run one learner at a time. An interrupted cell resumes at its last boundary."""
    Path(study.root).mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    with run_lock(study.root):
        _layout_signature(study, create=True)
        for seed in study.seeds:
            folder = study.directory / f"seed_{seed}"
            for arm in study.arms:
                cfg = study.config(arm, seed)
                print(f"{study.layout} {study.algorithm} · seed {seed} · {arm}", flush=True)
                if arm == "spectral-sf":
                    run_spectral(cfg, folder / arm)
                elif arm in TABULAR:
                    run_sf(cfg, folder / arm, gpi=arm == "sf-gpi")
                else:
                    run_goal_stream(
                        cfg, folder / arm, device=device, verbose=verbose, mode=study.mode(arm)
                    )
            if "temperature" in study.groups:
                cfg = study.config("fine-tune", seed)
                for name, fresh in temperature_pair(cfg, folder / "fine-tune").items():
                    run_experiment(
                        fresh,
                        folder / "pair" / name,
                        device=device,
                        modes=("scratch",),
                        resume=True,
                        verbose=verbose,
                    )
                verify_temperature_cross(
                    cfg, folder / "fine-tune", folder / "fine-tune-reset", folder / "pair"
                )


def _read(path):
    return json.loads(path.read_text())


def _check_curve(row, cfg, mode, task):
    opts = training_settings(cfg, mode, task)
    sac = cfg.algorithm == "sac"
    curve = row["success_curve" if sac else "learning_curve"]
    interval = math.lcm(opts["eval_freq"], opts.get("train_freq", 1))
    grid = [
        s for s in range(interval, opts["total_steps"] + 1, interval) if s >= opts["warmup_steps"]
    ]
    if not grid or [s for s, _ in curve] != grid or row["steps"] != opts["total_steps"]:
        raise ValueError("Incomplete learning curve or wrong horizon")
    limit = opts["early_stop_success_rate" if sac else "early_stop_reward"]
    first, streak = None, 0
    for step, y in curve:
        if not math.isfinite(y) or (sac and not 0 <= y <= 1):
            raise ValueError("Invalid acquisition measurement")
        streak = streak + 1 if y >= limit else 0
        if first is None and streak >= opts["early_stop_patience"]:
            first = step
    if row["steps_to_threshold"] != first or row["solved"] != (first is not None):
        raise ValueError("Threshold disagrees with curve")
    return curve


def _check_replay(row, cfg, task):
    opts = KReplayOptions.from_dict(cfg.training["k_replay"])
    if row["bounded_replay"]["options"] != vars(opts) or not row["replay_diagnostics"]:
        raise ValueError("Incorrect replay settings or missing diagnostics")
    for d in row["replay_diagnostics"]:
        ids = d["selected_tasks"]
        if (
            len(set(ids)) != len(ids)
            or len(ids) > opts.max_tasks
            or (
                cfg.algorithm == "dqn" and len(ids) != min(task, opts.max_tasks, opts.sample_budget)
            )
            or any(i < 0 or i >= task for i in ids)
            or d["replay_samples"] != (opts.sample_budget if ids else 0)
            or (task and opts.max_tasks and not ids)
        ):
            raise ValueError("Historical replay violates the task prefix or K/R budget")
    m = row["replay_memory"]
    if (
        m["compression"] != cfg.archive_compression
        or m["capacity"] != cfg.global_replay_capacity
        or m["recent_samples"] + m["archive_samples"] > m["capacity"]
        or (
            row["mode"] == "sequential"
            and cfg.archive_compression == "per_goal"
            and m["groups"] != task + 1
        )
    ):
        raise ValueError("Replay archive violates the declared budget or grouping")


def _score_sac(cfg, checkpoint, goal):
    policy = load_policy(checkpoint, goal=goal, device="cpu")
    with closing(make_environment(cfg.environment, goal, **cfg.environment_options)) as env:
        centres = np.asarray(env.unwrapped._free_cells, dtype=np.float32) + 0.5
        starts = centres[np.linalg.norm(centres - goal, axis=1) > env.goal_radius]
        return evaluate_policy_metrics(
            env, policy, goal, episodes=len(starts), start_positions=starts
        )["success_rate"]


@torch.no_grad()
def _dqn_routes(cfg, saved, refs):
    """Score all live starts and audit Q scale with the same one-state greedy calls."""
    factory = partial(make_environment, cfg.environment, **cfg.environment_options)
    if saved.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format.")
    network, target_network = _models(cfg, factory, "cpu")
    network.load_state_dict(saved["network"])
    target_network.load_state_dict(saved["target"])
    network.eval()
    routes, peak = [], 0.0
    for j, goal in enumerate(saved["config"]["goals"]):
        if saved["mode"] == "scratch" and j < saved["task_id"]:
            routes.append(None)
            continue
        key = tuple(goal)
        if key not in refs:
            with closing(factory(goal=goal)) as env:
                refs[key] = maze_reference(env, cfg.training["gamma"])
        ref = refs[key]
        target = ref["goal_index"]
        indices = np.arange(len(ref["states"]))
        live = indices[indices != target]
        g = torch.tensor([goal], dtype=torch.float32)
        values = torch.cat(
            [
                network.q_val_for_argmax_action(torch.as_tensor(s).view(1, -1), g)
                for s in ref["states"][live]
            ]
        )
        if not torch.isfinite(values).all():
            raise ValueError("Nonfinite action values at a decision state")
        peak = max(peak, values.abs().max().item())
        successors = indices.copy()
        successors[live] = ref["successors"][live, values.argmax(1).numpy()]
        positions = live
        for _ in range(ref["horizon"]):
            positions = successors[positions]
        routes.append(float(np.mean(positions == target)))
    return routes, peak


def _verify_arm(folder, cfg, arm, mode, refs):
    spec = _read(folder / "continuation.json")
    rows = _read(folder / "summary.json")
    options = cfg.to_dict()
    goals = options.pop("goals")
    tabular = arm in TABULAR
    if (
        spec["config"] != options
        or spec["tasks"] != goals
        or spec["protocol"] != PROTOCOL
        or len(rows) != len(goals)
        or (not tabular and (spec["kind"] != "rl" or spec["modes"] != [mode]))
        or (arm in ("sf", "sf-gpi") and spec["gpi"] != (arm == "sf-gpi"))
    ):
        raise ValueError(f"Run differs from requested study or is incomplete in {folder}")
    if tabular:
        boundary = _read(folder / "boundary.json")
        if boundary.pop("sha256", None) != _digest(boundary) or rows != boundary["records"]:
            raise ValueError("Tabular records differ from the task boundary")
    (seed,) = cfg.seeds
    tasks = []
    for i, row in enumerate(rows):
        if (row["seed"], row["mode"], row["task_id"], row["goal"], row["observed_goal_count"]) != (
            seed,
            mode,
            i,
            goals[i],
            i + 1,
        ):
            raise ValueError(f"Invalid task prefix in {folder}")
        curve = _check_curve(row, cfg, mode, i)
        if tabular:
            if row["method"] != arm:
                raise ValueError("Wrong tabular method")
            routes = row["routes"]
            resources = dict(
                table_bytes=row["persistent_table_bytes"], active_sf_bytes=row["active_sf_bytes"]
            )
        else:
            path = folder / f"seed_{seed}" / mode / f"task_{i}"
            if _read(path / "metrics.json") != row or [
                r["task_id"] for r in row["evaluation"]
            ] != list(range(i + 1)):
                raise ValueError("Saved task metrics or evaluations disagree with the prefix")
            _check_replay(row, cfg, i)
            checkpoint = path / "checkpoint.pt"
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            settings = training_settings(cfg, mode, i)
            if i and mode == "sequential" and cfg.entropy_transfer == "carry":
                settings["initial_alpha"] = rows[i - 1]["final_alpha"]
            if (saved["seed"], saved["mode"], saved["task_id"]) != (seed, mode, i) or saved[
                "config"
            ] != options | dict(training=settings, goals=goals[: i + 1]):
                raise ValueError("Wrong checkpoint or goal disclosure")
            weights = [
                t for key in ("network", "actor", "critic") for t in saved.get(key, {}).values()
            ]
            targets = list(saved.get("target", {}).values())
            if (
                not weights
                or not targets
                or not all(torch.isfinite(t).all() for t in weights + targets)
            ):
                raise ValueError("Missing or nonfinite model weights")
            diags = row["replay_diagnostics"]
            resources = dict(
                refresh_draws=sum(x["replay_samples"] for x in diags),
                terminal_sources=sum(x["terminal_sources"] for x in diags),
                archive_groups=row["replay_memory"]["groups"],
                replay_bytes=row["replay_memory"]["allocated_transition_bytes"],
                online_state_elements=sum(t.numel() for t in weights),
                train_seconds=row["elapsed_seconds"],
            )
            if cfg.algorithm == "dqn":
                routes, resources["max_abs_q"] = _dqn_routes(cfg, saved, refs)
            else:
                routes = [
                    None if mode == "scratch" and j < i else _score_sac(cfg, checkpoint, g)
                    for j, g in enumerate(goals[: i + 1])
                ]
        if (
            len(routes) != i + 1
            or any(not 0 <= x <= 1 for x in routes if x is not None)
            or routes[-1] is None
        ):
            raise ValueError("Invalid fixed-start scores")
        tasks.append(
            dict(
                task=i + 1,
                goal=goals[i],
                steps=row["steps"],
                threshold=row["steps_to_threshold"],
                routes=routes,
                curve=curve,
                **resources,
            )
        )
    return tasks, spec


def _summary(seed, arm, tasks):
    later = tasks[1:]
    end = tasks[-1]["routes"][:-1]
    acq = [r["routes"][-1] for r in tasks[:-1]]
    retained = None if None in end else float(np.mean(end))
    return dict(
        seed=seed,
        arm=arm,
        first_success=tasks[0]["routes"][0],
        peak_abs_q=max((r["max_abs_q"] for r in tasks if "max_abs_q" in r), default=None),
        post_first=len(later),
        hits=sum(r["threshold"] is not None for r in later),
        capped_steps=float(np.mean([r["threshold"] or r["steps"] for r in later])),
        mean_check_score=float(np.mean([v for r in later for _, v in r["curve"]])),
        new_success=float(np.mean([r["routes"][-1] for r in later])),
        old_at_acquisition=None if retained is None else float(np.mean(acq)),
        old_final=retained,
        forgetting=None if retained is None else float(np.mean(acq)) - retained,
    )


def _fingerprint(folder, cfg, mode, arm):
    """Bind cached fixed-start rollouts to the actual networks and recorded scores."""
    files = [folder / "continuation.json", folder / "summary.json"]
    if arm in TABULAR:
        files.append(folder / "boundary.json")
    else:
        parent = folder / f"seed_{cfg.seeds[0]}" / mode
        files.append(folder / "manifest.json")
        for i in range(len(cfg.goals)):
            files.extend(parent / f"task_{i}" / name for name in ("metrics.json", "checkpoint.pt"))
    h = hashlib.sha256()
    for path in files:
        h.update(hashlib.sha256(path.read_bytes()).digest())
    return h.hexdigest()


def _scored(folder, cfg, arm, mode, refs, refresh, source):
    cache = folder / "fixed-start-scores.json"
    signature = dict(
        files=_fingerprint(folder, cfg, mode, arm), analysis=source, config=cfg.to_dict(), mode=mode
    )
    if cache.exists() and not refresh:
        data = _read(cache)
        if data.pop("sha256", None) != _digest(data):
            raise ValueError("Invalid cached scores. Recheck the saved run with refresh=True.")
        if data["signature"] == signature:
            return data["tasks"], _read(folder / "continuation.json")
    tasks, spec = _verify_arm(folder, cfg, arm, mode, refs)
    data = dict(tasks=tasks, signature=signature)
    atomic_json(cache, dict(**data, sha256=_digest(data)))
    return tasks, spec


def _csv(path, rows):
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)


def _analyse(study, refresh):
    records, summary, pairs, checks, retention, resources = [], [], [], [], [], []
    refs = {}
    layout = _layout_signature(study)
    runtime = runtime_identity()
    first = device = None
    for seed in study.seeds:
        folder = study.directory / f"seed_{seed}"
        for arm in study.arms:
            cfg = study.config(arm, seed)
            tasks, spec = _scored(folder / arm, cfg, arm, study.mode(arm), refs, refresh, runtime)
            if arm in TABULAR and spec["layout_sha256"] != layout["sha256"]:
                raise ValueError("Tabular layout differs from neural layout")
            provenance = {key: spec[key] for key in runtime}
            if first is None:
                first = provenance
            if arm not in TABULAR and device is None:
                device = spec["device"]
            if provenance != first or spec["device"] != ("cpu" if arm in TABULAR else device):
                raise ValueError("Cannot pool different training code, packages or neural backends")
            records.append(dict(seed=seed, arm=arm, tasks=tasks))
            summary.append(_summary(seed, arm, tasks))
            for row in tasks:
                label = dict(seed=seed, arm=arm, task=row["task"])
                checks.extend(dict(**label, step=x, score=y) for x, y in row["curve"])
                retention.extend(
                    dict(**label, goal_index=j + 1, success=y)
                    for j, y in enumerate(row["routes"])
                    if y is not None
                )
                resources.append(
                    dict(
                        **label,
                        **{k: v for k, v in row.items() if k not in ("task", "routes", "curve")},
                    )
                )
        if "temperature" in study.groups:
            base = study.config("fine-tune", seed)
            cross = verify_temperature_cross(
                base, folder / "fine-tune", folder / "fine-tune-reset", folder / "pair"
            )
            for name, row in cross.items():
                fresh = name.startswith("fresh")
                kind = name.split("-")[1]
                path = (
                    folder / "pair" / kind
                    if fresh
                    else folder / ("fine-tune-reset" if kind == "reset" else "fine-tune")
                )
                mode = "scratch" if fresh else "sequential"
                checkpoint = (
                    path / f"seed_{row['seed']}" / mode / f"task_{row['task_id']}" / "checkpoint.pt"
                )
                pairs.append(
                    dict(
                        seed=seed,
                        condition=name,
                        initial_alpha=row["initial_alpha"],
                        final_alpha=row["final_alpha"],
                        threshold=row["steps_to_threshold"],
                        mean_success=float(np.mean([y for _, y in row["success_curve"]])),
                        centre_success=_score_sac(base, checkpoint, base.goals[1]),
                    )
                )
    # Use one observation per independent stream. A within-stream cell is not a seed.
    contrasts = []
    for seed in study.seeds:
        rows = {s["arm"]: s for s in summary if s["seed"] == seed}
        for reference, arm in study.comparisons:
            base, row = rows[reference], rows[arm]
            contrasts.append(
                dict(
                    seed=seed,
                    reference=base["arm"],
                    control=arm,
                    steps_saved=row["capped_steps"] - base["capped_steps"],
                    hit_difference=base["hits"] - row["hits"],
                    check_difference=base["mean_check_score"] - row["mean_check_score"],
                    retention_difference=None
                    if row["old_final"] is None
                    else base["old_final"] - row["old_final"],
                )
            )
    report = dict(
        plan=study.workload(),
        smoke=study.smoke,
        algorithm=study.algorithm,
        layout=study.layout,
        zero_wall=study.zero_wall,
        reverse=study.reverse,
        training=first,
        device=device,
        analysis=runtime,
        layout_sha256=layout["sha256"],
        records=records,
        summary=summary,
        temperature=pairs,
        paired=contrasts,
    )
    study.report.mkdir(parents=True, exist_ok=True)
    for name, rows in (
        ("summary", summary),
        ("paired", contrasts),
        ("curves", checks),
        ("retention", retention),
        ("tasks", resources),
        ("temperature", pairs),
    ):
        if rows:
            _csv(study.report / f"{name}.csv", rows)
    atomic_json(study.report / "report.json", report)
    return report


def analyse_study(study, *, refresh=False):
    """Require the complete planned panel. Never train a missing arm during analysis."""
    if not study.directory.exists():
        raise FileNotFoundError(study.directory)
    with run_lock(study.root), preserve_rng_state(), torch.no_grad():
        return _analyse(study, refresh)
