"""Check resolved SAC pilot settings without starting a learner."""

from pathlib import Path

import pytest

from tbtrl.experiments.config import load_config, training_settings
from tbtrl.experiments.sac_switch import ARMS
from tbtrl.experiments.transfer import configure_bounded_sac, configure_transfer

BASE = Path(__file__).resolve().parents[1] / "configs/tbtrl_gridworldmaze_sac_factorised_actor.json"
PHASES = [("scratch", 1), ("sequential", 0), ("sequential", 1), ("recovery", 0)]


def test_bounded_sac_changes_only_replay_and_horizon_from_temperature_carry():
    source = load_config(BASE)
    original = source.to_dict()
    reference = configure_transfer(source)
    cfg = configure_bounded_sac(source)
    assert cfg.entropy_transfer == "carry"
    assert cfg.seeds == [42]
    assert cfg.replay_mode == "global" and cfg.replay_schedule == "constant"
    assert cfg.similarity_threshold == 0.8
    assert (cfg.global_replay_capacity, cfg.recent_replay_capacity) == (200_000, 100_000)
    for mode, task in PHASES:
        expected = training_settings(reference, mode, task)
        expected.update(
            total_steps=100_000,
            enable_early_stop=False,
            buffer_capacity=100_000,
            replay_ratio=0.0,
            relabel_rewards=True,
            k_replay=dict(
                max_tasks=2,
                sample_budget=128,
                selector="random",
                canonical_order=True,
                candidate_capacity=32,
                refresh_updates=100,
                weighting="uniform",
                seed=42,
            ),
        )
        assert training_settings(cfg, mode, task) == expected
    cfg.training["actor_tbtrl"]["sigreg_coef"] = 0
    assert source.to_dict() == original


@pytest.mark.parametrize("selector", ["random", "contrast", "balanced", "basis", "rotating"])
def test_bounded_sac_owns_phase_overrides_and_limits_ramp_to_switches(selector):
    source = configure_transfer(load_config(BASE), "global_replay")
    source.seeds = [1, 2]
    source.replay_schedule = "task_count"
    for phase in (source.scratch, source.first_task, source.recovery):
        phase.update(
            replay_ratio=0.5,
            replay_tasks_per_batch=4,
            actor_lr_ramp=dict(start_factor=0.4, hold_updates=2, rise_updates=4),
            total_steps=500_000,
            enable_early_stop=True,
        )
    cfg = configure_bounded_sac(
        source,
        selector=selector,
        seed=43,
        total_steps=20_000,
        k=3,
        sample_budget=65,
        candidate_capacity=8,
        refresh_updates=50,
        ramp=True,
    )
    assert cfg.seeds == [43]
    for mode, task in PHASES:
        settings = training_settings(cfg, mode, task)
        assert settings["total_steps"] == 20_000
        assert not settings["enable_early_stop"]
        assert settings["replay_ratio"] == 0 and "replay_tasks_per_batch" not in settings
        assert settings["k_replay"] == dict(
            max_tasks=3,
            sample_budget=65,
            selector=selector,
            canonical_order=True,
            candidate_capacity=8,
            refresh_updates=50,
            weighting="uniform",
            seed=43,
        )
        if mode == "sequential" and task > 0:
            assert settings["actor_lr_ramp"] == ARMS["ramp"]["actor_lr_ramp"]
            assert settings["actor_lr_ramp"] is not ARMS["ramp"]["actor_lr_ramp"]
        else:
            assert "actor_lr_ramp" not in settings
    smoke = cfg.smoke().validate()
    for mode, task in PHASES:
        settings = training_settings(smoke, mode, task)
        assert settings["total_steps"] == (16 if mode == "recovery" else 24)
        assert settings["buffer_capacity"] == 32


@pytest.mark.parametrize(
    "invalid",
    [
        dict(total_steps=0),
        dict(total_steps=9_999),
        dict(ramp="False"),
        dict(selector="unknown"),
        dict(candidate_capacity=1),
        dict(sample_budget=0),
        dict(refresh_updates=0),
        dict(seed=-1),
    ],
)
def test_bounded_sac_rejects_invalid_studies_before_training(invalid):
    with pytest.raises(ValueError):
        configure_bounded_sac(load_config(BASE), **invalid)
