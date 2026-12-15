"""Reject invalid study settings before creating a learner or an optimiser."""

from dataclasses import asdict
from math import inf, nan
from pathlib import Path

import pytest

from tbtrl.experiments.config import load_config
from tbtrl.experiments.dqn_followup import _probe_config
from tbtrl.experiments.transfer import configure_bounded_sac
from tbtrl.training.dqn import train_dqn
from tbtrl.training.sac import train_sac
from tbtrl.training.task_selection import KReplayOptions

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


def bounded_config(algorithm):
    if algorithm == "dqn":
        return load_config(CONFIGS / "tbtrl_gridworldmaze_dqn_followup.json")
    return configure_bounded_sac(
        load_config(CONFIGS / "tbtrl_gridworldmaze_sac_factorised_actor.json")
    )


@pytest.mark.parametrize("path", sorted(CONFIGS.glob("*.json")), ids=lambda path: path.stem)
def test_existing_configs_validate_without_training(path):
    load_config(path)


@pytest.mark.parametrize("algorithm", ["dqn", "sac"])
@pytest.mark.parametrize("phase", ["first_task", "recovery"])
@pytest.mark.parametrize("change", ["disable", "enable", "resize"])
def test_restored_selector_requires_compatible_options(algorithm, phase, change):
    cfg = bounded_config(algorithm)
    options = dict(cfg.training["k_replay"])
    if change == "disable":
        options = None
    elif change == "enable":
        cfg.training.pop("k_replay")
        cfg.recovery_return_threshold = None
    else:
        options["max_tasks"] += 1
    getattr(cfg, phase)["k_replay"] = options
    with pytest.raises(ValueError, match=rf"{phase}.*k_replay"):
        cfg.validate()


@pytest.mark.parametrize("algorithm", ["dqn", "sac"])
def test_selector_compares_resolved_defaults_and_allows_independent_scratch(algorithm):
    cfg = bounded_config(algorithm)
    resolved = asdict(KReplayOptions.from_dict(cfg.training["k_replay"]))
    cfg.first_task["k_replay"] = resolved
    cfg.recovery["k_replay"] = resolved
    cfg.scratch["k_replay"] = None
    cfg.validate()
    cfg.scratch["k_replay"] = dict(resolved, seed=resolved["seed"] + 1)
    cfg.validate()


def test_only_standalone_dqn_probe_can_start_with_a_fresh_disabled_selector():
    source = bounded_config("dqn")
    source.training["k_replay"]["selector"] = "random"
    original = source.to_dict()
    probe = _probe_config(source, "no-replay")
    assert probe.training == original["training"]  # Plot grouping uses the acquisition arm.
    assert probe.recovery["k_replay"]["max_tasks"] == 0
    assert probe.recovery["k_replay"]["sample_budget"] == 0
    assert probe.recovery["replay_loss_coef"] == 0
    assert _probe_config(source, "method-replay").to_dict() == source.to_dict() == original
    with pytest.raises(ValueError, match="recovery.*k_replay"):
        probe.validate()
    probe.recovery["k_replay"].update(max_tasks=1, sample_budget=1)
    with pytest.raises(ValueError, match="recovery.*k_replay"):
        probe.validate(fresh_recovery_selector=True)


@pytest.mark.parametrize("trainer", [train_dqn, train_sac])
def test_direct_trainer_cannot_silently_drop_saved_selector(trainer):
    with pytest.raises(ValueError, match="selector_state.*k_replay"):
        trainer(selector_state={"version": 1}, k_replay=None)


@pytest.mark.parametrize("algorithm,trainer", [("dqn", train_dqn), ("sac", train_sac)])
@pytest.mark.parametrize(
    "name,value",
    [
        ("replay_loss_coef", -1),
        ("replay_loss_coef", nan),
        ("replay_loss_coef", inf),
        ("sigreg_coef", nan),
        ("goal_separation_coef", -1),
        ("phi_raw_norm_coef", inf),
        ("psi_raw_norm_coef", nan),
    ],
)
def test_invalid_loss_weights_fail_before_model_setup(algorithm, trainer, name, value):
    cfg = bounded_config(algorithm)
    cfg.recovery[name] = value
    with pytest.raises(ValueError, match=name):
        cfg.validate()
    # No networks or environment supplied. The scalar error must be raised first.
    with pytest.raises(ValueError, match=name):
        trainer(**{name: value})


@pytest.mark.parametrize(
    "algorithm,trainer,rates",
    [
        ("dqn", train_dqn, ("lr_sa", "lr_goal_init")),
        ("sac", train_sac, ("lr_actor", "lr_critic", "lr_ent_coef")),
    ],
)
def test_zero_learning_rate_ablations_are_valid_but_infinite_rates_are_not(
    algorithm, trainer, rates
):
    cfg = bounded_config(algorithm)
    cfg.training.update(dict.fromkeys(rates, 0.0), replay_loss_coef=0)
    cfg.validate()
    for rate in rates:
        cfg.scratch[rate] = inf
        with pytest.raises(ValueError, match=rate):
            cfg.validate()
        with pytest.raises(ValueError, match=rate):
            trainer(**{rate: inf})
        del cfg.scratch[rate]


@pytest.mark.parametrize(
    "invalid",
    [
        dict(q_target_min=10, q_target_max=-10),
        dict(q_target_min=6),
        dict(q_target_min=-inf),
        dict(q_target_max=nan),
        dict(critic_grad_clip_norm=-1),
        dict(actor_grad_clip_norm=nan),
        dict(obs_norm_clip=inf),
        dict(phi_norm_target=nan),
        dict(psi_norm_target=-1),
        dict(ent_coef=nan),
        dict(initial_alpha=inf),
        dict(target_entropy=nan),
    ],
)
def test_sac_rejects_invalid_targets_and_optimizer_settings(invalid):
    cfg = load_config(CONFIGS / "tbtrl_gridworldmaze_sac.json")
    for settings in (cfg.training, cfg.recovery):
        settings.pop("q_target_min")
        settings.pop("q_target_max")
    cfg.recovery.update(invalid)
    name = next(iter(invalid))
    with pytest.raises(ValueError, match=name):
        cfg.validate()
    with pytest.raises(ValueError, match=name):
        train_sac(**invalid)
