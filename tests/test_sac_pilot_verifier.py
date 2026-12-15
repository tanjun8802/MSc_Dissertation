"""Synthetic JSON journals exercise the pilot verifier without running SAC."""

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from tbtrl.experiments.config import load_config, training_settings
from tbtrl.experiments.sac_switch import temperature_controls
from tbtrl.experiments.transfer import configure_bounded_sac, configure_transfer
from tbtrl.training.task_selection import KReplayOptions

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "configs/tbtrl_gridworldmaze_sac_factorised_actor.json"


@pytest.fixture
def verifier(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import verify_sac_pilots

    return verify_sac_pilots


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def journal(directory, cfg, mode):
    """24 steps with 4 warmup observations, updating at steps 4 through 24 inclusive."""
    packages = dict(torch="2", numpy="1", gymnasium="1")
    shared = dict(device="cpu", modes=[mode], python="3.12")
    write(directory / "manifest.json", dict(config=cfg.to_dict(), **shared, **packages))
    config = cfg.to_dict()
    goals = config.pop("goals")
    spec = dict(
        protocol="task-boundary-v1",
        kind="rl",
        source_sha256="a" * 64,
        tasks=goals,
        config=config,
        packages=packages,
        **shared,
    )
    write(directory / "continuation.json", spec)
    alpha = training_settings(cfg, mode, 0)["initial_alpha"]
    records = []
    for task, goal in enumerate(goals):
        settings = training_settings(cfg, mode, task)
        folder = directory / f"seed_{cfg.seeds[0]}/{mode}/task_{task}"
        grid = [8, 16, 24]
        scores = [dict(task_id=i, success_rate=1, mean_return=1) for i in range(task + 1)]
        probes = sorted(set(grid + settings["transfer_probe_steps"]))
        record = dict(
            seed=cfg.seeds[0],
            task_id=task,
            goal=goal,
            mode=mode,
            observed_goal_count=task + 1,
            steps=24,
            initial_alpha=alpha,
            final_alpha=alpha / 2,
            success_curve=[[s, 1] for s in grid],
            learning_curve=[[s, 1] for s in grid],
            solved=True,
            steps_to_threshold=24,
            evaluation=scores,
            transfer_probes=[
                dict(
                    step=s,
                    updates=max(0, s - 3),
                    evaluation=scores,
                    alpha=alpha if s < 4 else alpha / 2,
                )
                for s in probes
                if s <= 24
            ],
        )
        alpha /= 2
        count = min(task, 2)
        if mode == "sequential":
            options = KReplayOptions.from_dict(settings["k_replay"])
            record["bounded_replay"] = dict(
                options=asdict(options),
                updates=21 * (task + 1),
                completed=task + 1,
                candidate_count=task + 1,
            )
            record["replay_diagnostics"] = [
                dict(
                    step=4 + i,
                    optimiser_updates=21 * task + i + 1,
                    selected_tasks=list(range(count)),
                    candidate_ids=list(range(task)),
                    replay_samples=8 if task else 0,
                    regularised_goals=1 + count,
                )
                for i in range(21)
                if i == 0 or (21 * task + i) % 2 == 0
            ]
            record["replay_memory"] = dict(
                capacity=64,
                recent_capacity=32,
                archive_capacity=32,
                recent_samples=24,
                archive_samples=9,
                groups=1,
                group_sizes={"0": 9},
                tasks=task + 1,
                admission=dict(task_id=task),
            )
        write(folder / "metrics.json", record)
        (folder / "losses.jsonl").write_text(
            "".join(
                json.dumps(dict(step=s, actor_replay_tasks=count, replay_tasks=count, alpha=alpha))
                + "\n"
                for s in grid
            )
        )
        records.append(record)
    write(directory / "summary.json", records)
    return records


@pytest.fixture
def controls(tmp_path):
    source = tmp_path / "source"
    cfg = configure_transfer(load_config(BASE).smoke())
    write(source / "manifest.json", dict(config=cfg.to_dict()))
    write(
        source / "seed_42/sequential/task_0/metrics.json",
        dict(final_alpha=0.01, goal=cfg.goals[0], task_id=0, seed=42, mode="sequential"),
    )
    pair = temperature_controls(source, 42, 1, 24)
    for name, arm in pair.items():
        journal(tmp_path / name, arm, "scratch")
    return pair


def test_controls_preserve_order_and_recompute_censoring(verifier, tmp_path, controls):
    directory = tmp_path / "reset"
    (record,) = json.loads((directory / "summary.json").read_text())
    record.update(success_curve=[[8, 0], [16, 1], [24, 1]], steps_to_threshold=None, solved=False)
    write(directory / "summary.json", [record])
    write(directory / "seed_43/scratch/task_0/metrics.json", record)
    rows = verifier.verify_temperature(tmp_path, dict(reversed(controls.items())))
    assert [(name, row["steps_to_threshold"]) for name, row, _ in rows] == [
        ("reset", None),
        ("carried", 24),
    ]
    assert all(digest == "a" * 64 for _, _, digest in rows)


@pytest.mark.parametrize("key", ["device", "python", "source_sha256", "packages"])
def test_runtime_must_match_across_controls(verifier, tmp_path, controls, key):
    directory = tmp_path / "carried"
    for name in ("manifest", "continuation"):
        path = directory / f"{name}.json"
        spec = json.loads(path.read_text())
        if key == "packages":
            spec.setdefault("packages", {})["optional"] = "extra"
        else:
            spec[key] = "b" * 64
        write(path, spec)
    with pytest.raises(ValueError, match="runtime"):
        verifier.verify_temperature(tmp_path, controls)


def test_initial_observations_must_match_across_cold_arms(verifier, tmp_path, controls):
    directory = tmp_path / "carried"
    (record,) = json.loads((directory / "summary.json").read_text())
    for probe in record["transfer_probes"][:2]:
        probe["evaluation"][0]["mean_return"] = -1
    write(directory / "summary.json", [record])
    write(directory / "seed_43/scratch/task_0/metrics.json", record)
    with pytest.raises(ValueError, match="pre-update policy"):
        verifier.verify_temperature(tmp_path, controls)


@pytest.fixture
def bounded(tmp_path):
    base = load_config(BASE)
    cfg = configure_bounded_sac(base).smoke()
    cfg.goals = base.goals[:4]
    cfg.training["k_replay"].update(sample_budget=8, refresh_updates=2)
    return cfg, journal(tmp_path, cfg, "sequential")


def update_last(directory, rows):
    write(directory / "summary.json", rows)
    write(directory / "seed_42/sequential/task_3/metrics.json", rows[-1])


def test_actual_smoke_clocks_and_optional_diagnostics(verifier, tmp_path, bounded):
    cfg, rows = bounded
    assert verifier.verify_bounded(tmp_path, cfg) == rows
    rows[-1].pop("transfer_probes")
    rows[-1].pop("replay_diagnostics")
    update_last(tmp_path, rows)
    assert verifier.verify_bounded(tmp_path, cfg, smoke=True) == rows
    with pytest.raises(ValueError, match="Missing transfer_probes"):
        verifier.verify_bounded(tmp_path, cfg)


def test_partial_stream_cannot_be_reported_as_complete(verifier, tmp_path, bounded):
    cfg, rows = bounded
    write(tmp_path / "summary.json", rows[:2])
    with pytest.raises(ValueError, match="Incomplete SAC sequence"):
        verifier.verify_bounded(tmp_path, cfg)


def test_replay_sidecar_must_match_the_summary(verifier, tmp_path, bounded):
    cfg, rows = bounded
    path = tmp_path / "seed_42/sequential/task_3/replay-diagnostics.json"
    write(path, rows[-1]["replay_diagnostics"][:-1])
    with pytest.raises(ValueError, match="Inconsistent replay_diagnostics"):
        verifier.verify_bounded(tmp_path, cfg, smoke=True)


@pytest.mark.parametrize(
    "section,change",
    [
        ("task", dict(observed_goal_count=10)),
        ("task", dict(steps_to_threshold=8)),
        ("task", dict(initial_alpha=0.07)),
        ("task", dict(success_curve=[[8, 1], [24, 1]])),
        ("task", dict(success_curve=[[8, 1], [16, 0.6], [24, 1]])),
        ("task", dict(evaluation_details=[])),
        ("task", dict(evaluation=[dict(task_id=4, success_rate=1, mean_return=1)])),
        ("bounded_replay", dict(updates=83)),
        ("bounded_replay", dict(completed=3)),
        ("replay_memory", dict(archive_samples=33)),
        ("replay_memory", dict(capacity=1024)),
        ("replay_memory", dict(group_sizes={"4": 9})),
        ("refresh", dict(selected_tasks=[1, 1])),
        ("refresh", dict(selected_tasks=[1, 3])),
        ("refresh", dict(selected_tasks=[1, 0])),
        ("refresh", dict(candidate_ids=[1, 2, 3])),
        ("refresh", dict(replay_samples=16)),
        ("refresh", dict(regularised_goals=4)),
        ("refresh", dict(optimiser_updates=1)),
    ],
)
def test_corrupt_records_are_rejected_even_in_smoke(verifier, tmp_path, bounded, section, change):
    cfg, rows = bounded
    target = rows[-1]
    if section == "refresh":
        target = target["replay_diagnostics"][0]
    elif section != "task":
        target = target[section]
    target.update(change)
    update_last(tmp_path, rows)
    with pytest.raises(ValueError):
        verifier.verify_bounded(tmp_path, cfg, smoke=True)


@pytest.mark.parametrize("field", ["actor_replay_tasks", "replay_tasks"])
def test_both_actor_and_critic_must_respect_the_cap(verifier, tmp_path, bounded, field):
    cfg, _ = bounded
    path = tmp_path / "seed_42/sequential/task_3/losses.jsonl"
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    rows[1][field] = 3
    path.write_text("\n".join(map(json.dumps, rows)))
    with pytest.raises(ValueError, match="actor/critic replay"):
        verifier.verify_bounded(tmp_path, cfg)
