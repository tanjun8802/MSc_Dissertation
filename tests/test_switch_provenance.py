"""Check SAC switch evidence on synthetic metadata, without creating a learner."""

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from tbtrl.experiments.config import load_config, training_settings
from tbtrl.replay import ReplayBuffer, TaskReplayMemory

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import probe_sac_switch
    import summarise_sac_switch

    return probe_sac_switch, summarise_sac_switch


@pytest.fixture
def acquisition(tmp_path):
    base = load_config(ROOT / "configs/tbtrl_gridworldmaze_sac_factorised_actor.json")
    cfg = base.smoke()
    cfg.goals = base.goals[:3]
    cfg.entropy_transfer = "carry"
    cfg.training.update(lr_actor=5e-4, replay_loss_coef=0.05, replay_ratio=0.5)
    cfg.validate()
    source = tmp_path / "source"
    folder = source / "seed_42/sequential"
    folder.mkdir(parents=True)
    manifest = dict(config=cfg.to_dict(), modes=["sequential"])
    (source / "manifest.json").write_text(json.dumps(manifest))
    memory = TaskReplayMemory(cfg.replay_keep_fraction)
    for i in range(2):
        directory = folder / f"task_{i}"
        directory.mkdir()
        settings = training_settings(cfg, "sequential", i)
        if i:
            settings["initial_alpha"] = 0.03
        row = dict(
            task_id=i,
            mode="sequential",
            seed=42,
            steps=24,
            observed_goal_count=3,
            goal=cfg.goals[i],
            initial_alpha=settings["initial_alpha"],
            final_alpha=0.03 if i == 0 else 0.02,
        )
        (directory / "metrics.json").write_text(json.dumps(row))
        buf = ReplayBuffer(settings["buffer_capacity"], 2, 2, device="cpu")
        buf.size = buf.pos = int(row["steps"] * cfg.replay_keep_fraction)
        memory.buffers[i] = buf
    checkpoint = dict(
        config=cfg.to_dict() | {"training": settings},
        seed=42,
        task_id=1,
        mode="sequential",
        entropy_coefficient=0.02,
        format_version=1,
        actor={},
        critic={},
        target={},
    )
    return cfg, folder, memory, checkpoint


def test_checkpoint_accepts_only_resolved_settings_and_historical_dqn_default(scripts, acquisition):
    probe, _ = scripts
    cfg, folder, _, checkpoint = acquisition
    probe.validate_checkpoint(checkpoint, cfg, 42, folder, 2)
    checkpoint["config"].pop("recovery_return_threshold")
    probe.validate_checkpoint(checkpoint, cfg, 42, folder, 2)
    checkpoint["config"]["training"]["initial_alpha"] = cfg.training["initial_alpha"]
    with pytest.raises(ValueError, match="checkpoint"):
        probe.validate_checkpoint(checkpoint, cfg, 42, folder, 2)


@pytest.mark.parametrize(
    "section,key,value",
    [
        (None, "seed", 43),
        (None, "mode", "scratch"),
        (None, "format_version", 2),
        (None, "entropy_coefficient", 0.4),
        ("config", "goals", [[8.5, 3.5]]),
        ("environment_options", "step_scale", 0.99),
        ("training", "normalize_goal_inputs", True),
        ("training", "eval_episodes", 999),
        ("training", "lr_actor", 0.1),
    ],
)
def test_checkpoint_cannot_silently_change_experiment(scripts, acquisition, section, key, value):
    probe, _ = scripts
    cfg, folder, _, checkpoint = acquisition
    target = checkpoint
    if section:
        target = checkpoint["config"]
        if section != "config":
            target = target[section]
    target[key] = value
    with pytest.raises(ValueError, match="checkpoint"):
        probe.validate_checkpoint(checkpoint, cfg, 42, folder, 2)


@pytest.mark.parametrize(
    "change",
    [
        dict(seed=43),
        dict(task_id=1),
        dict(mode="scratch"),
        dict(goal=[0.5, 0.5]),
        dict(observed_goal_count=0),
        dict(steps=0),
        dict(final_alpha=None),
        dict(final_alpha=-0.01),
    ],
)
def test_replay_prefix_checks_all_earlier_metrics(scripts, acquisition, change):
    probe, _ = scripts
    cfg, folder, memory, _ = acquisition
    path = folder / "task_0/metrics.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | change))
    with pytest.raises(ValueError, match="prefix metrics"):
        probe.prefix_buffers(memory, cfg, folder, 2)


def test_boundary_and_archive_match_the_acquired_prefix(scripts, acquisition):
    probe, _ = scripts
    cfg, folder, memory, _ = acquisition
    goals = {i: np.asarray(g, dtype=np.float32) for i, g in enumerate(cfg.goals[:2])}
    saved = dict(completed=2, goals=goals, memory=memory)
    assert probe.boundary_memory(saved, cfg, 2) is memory
    with pytest.raises(ValueError, match="goal prefix"):
        probe.boundary_memory(saved | dict(completed=1), cfg, 2)
    goals[1][0] += 1
    with pytest.raises(ValueError, match="goal prefix"):
        probe.boundary_memory(saved, cfg, 2)
    assert set(probe.prefix_buffers(memory, cfg, folder, 2)) == {0, 1}
    memory.buffers[1].pos += 1
    with pytest.raises(ValueError, match="position"):
        probe.prefix_buffers(memory, cfg, folder, 2)
    del memory.buffers[0]
    with pytest.raises(ValueError, match="replay prefix"):
        probe.prefix_buffers(memory, cfg, folder, 2)


def test_probe_stamps_manifest_launcher_and_inputs_before_mocked_training(
    scripts, acquisition, monkeypatch
):
    probe, _ = scripts
    cfg, folder, memory, checkpoint = acquisition
    source = folder.parents[1]
    path = folder / "task_1/checkpoint.pt"
    path.write_bytes(b"mock")
    monkeypatch.setattr(probe.torch, "load", lambda *args, **kwargs: checkpoint)
    net = SimpleNamespace(load_state_dict=lambda state: None, parameters=lambda: ())
    monkeypatch.setattr(probe, "_models", lambda *args: (net, net, net))
    probes = [dict(updates=u, evaluation=[]) for u in (0, 0, 2)]
    result = SimpleNamespace(transfer_probes=probes)
    monkeypatch.setattr(probe, "_train", lambda *args: result)
    args = (cfg, 42, 2, folder, memory.buffers, "baseline", 2)
    row = probe.run_arm(*args)
    assert row["launcher_sha256"] == hashlib.sha256(Path(probe.__file__).read_bytes()).hexdigest()
    raw = (source / "manifest.json").read_bytes()
    assert row["manifest_sha256"] == hashlib.sha256(raw).hexdigest()
    assert row["input_sha256"] == probe.input_digest(path, memory.buffers)
    assert row["runtime"]["source_sha256"]

    def mutate(*args):
        memory.buffers[0].obs[0, 0] = 1
        return result

    monkeypatch.setattr(probe, "_train", mutate)
    with pytest.raises(RuntimeError, match="changed"):
        probe.run_arm(*args)


def test_deadline_requires_utc_and_expired_cutoff_stops_before_any_load(scripts, monkeypatch):
    probe, _ = scripts
    expected = datetime(2026, 12, 13, 21, 49, tzinfo=timezone.utc)
    for suffix in ("Z", "+00:00"):
        assert probe.utc_deadline("2026-12-13T21:49:00" + suffix) == expected
    for value in ("tomorrow", "2026-12-13T21:49", "2026-12-13T21:49+01:00"):
        with pytest.raises(argparse.ArgumentTypeError, match="UTC"):
            probe.utc_deadline(value)
    monkeypatch.setattr(sys, "argv", ["probe", "--out", "unused", "--until", "2000-01-01T00:00Z"])
    with pytest.raises(SystemExit, match="Deadline reached"):
        probe.main()


def test_existing_late_output_blocks_the_entire_launch(scripts, acquisition, monkeypatch, tmp_path):
    probe, _ = scripts
    _, folder, _, _ = acquisition
    target = tmp_path / "out"
    existing = target / "seed_42/task_2/actor-2.json"
    existing.parent.mkdir(parents=True)
    existing.write_text("existing")
    argv = ["probe", "--source", str(folder.parents[1]), "--out", str(target)]
    argv += "--seeds 42 --tasks 1 2 --arms baseline actor --updates 2".split()
    monkeypatch.setattr(sys, "argv", argv)
    monkeypatch.setattr(probe.torch, "set_num_threads", lambda n: None)
    monkeypatch.setattr(probe, "load_boundary", lambda p: pytest.fail("Loaded before preflight"))
    with pytest.raises(FileExistsError):
        probe.main()
    assert existing.read_text() == "existing"


def switch_file(directory, seed, task, arm, *, legacy=False):
    path = directory / f"seed_{seed}/task_{task}/{arm}-2.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    lr = 5e-4 if arm == "baseline" else 1e-4
    goals = [dict(task_id=i, success_rate=0.5, mean_return=1) for i in range(task + 1)]
    data = dict(
        seed=seed,
        task_id=task,
        arm=arm,
        updates=2,
        steps=5,
        lr_actor=lr,
        replay_loss_coef=0.05,
        initial_alpha=0.01,
        probes=[dict(step=s, updates=max(0, s - 3), evaluation=goals) for s in (0, 3, 4, 5)],
    )
    if not legacy:
        data.update(
            runtime=dict(source_sha256="a" * 64, packages=dict(torch="test")),
            launcher_sha256="b" * 64,
            manifest_sha256="c" * 64,
            input_sha256=hashlib.sha256(f"{seed}/{task}".encode()).hexdigest(),
            settings=dict(lr_actor=lr, replay_loss_coef=0.05, total_steps=5, warmup_steps=4),
        )
    path.write_text(json.dumps(data))
    return path


@pytest.mark.parametrize("legacy", [True, False])
def test_comparison_accepts_one_complete_generation_only(scripts, tmp_path, legacy):
    _, summary = scripts
    args = (tmp_path, [42, 43], [1, 2], ["baseline", "actor"], 2)
    for seed, task, arm in product(*args[1:4]):
        switch_file(tmp_path, seed, task, arm, legacy=legacy)
    rows = summary.paired_rows(*args)
    assert {r["provenance"] for r in rows} == {"legacy" if legacy else "stamped"}
    for arm in args[3]:
        switch_file(tmp_path, 43, 2, arm, legacy=not legacy)
    with pytest.raises(ValueError, match="legacy and stamped"):
        summary.paired_rows(*args)


@pytest.mark.parametrize("change", ["runtime", "launcher_sha256", "manifest_sha256", "missing"])
def test_provenance_must_match_across_switches_even_when_arms_agree(scripts, tmp_path, change):
    _, summary = scripts
    arms = ["baseline", "actor"]
    for arm in arms:
        switch_file(tmp_path, 42, 1, arm)
        path = switch_file(tmp_path, 42, 2, arm)
        data = json.loads(path.read_text())
        if change == "runtime":
            data["runtime"]["packages"]["torch"] = "different"
        elif change == "missing":
            del data["launcher_sha256"]
        else:
            data[change] = "d" * 64
        path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="runtime|provenance"):
        summary.paired_rows(tmp_path, [42], [1, 2], arms, 2)


def test_centre_analysis_still_checks_sampled_prefix(scripts, tmp_path):
    _, summary = scripts
    path = switch_file(tmp_path, 42, 1, "baseline")
    data = json.loads(path.read_text())
    data["probes"][-1]["evaluation"].append(dict(task_id=2, success_rate=1, mean_return=1))
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="sampled task prefix"):
        summary.paired_rows(tmp_path, [42], [1], ["baseline"], 2, all_centres=True)


def test_summary_cannot_overwrite_a_different_subset(scripts, tmp_path, monkeypatch):
    _, summary = scripts
    switch_file(tmp_path, 42, 1, "baseline")
    old = tmp_path / "switches-2.csv"
    old.write_text("prior results")
    args = ["summary", str(tmp_path)] + "--seeds 42 --tasks 1 --arms baseline --updates 2".split()
    monkeypatch.setattr(sys, "argv", args)
    plots = []
    monkeypatch.setattr(summary, "plot", lambda *values: plots.append(values[-1]))
    summary.main()
    assert old.read_text() == "prior results" and not plots
    new = tmp_path / "separate"
    monkeypatch.setattr(sys, "argv", [*args, "--out", str(new)])
    summary.main()
    assert plots == [new / "switches-2"]
    assert "stamped" in (new / "switches-2.csv").read_text()
