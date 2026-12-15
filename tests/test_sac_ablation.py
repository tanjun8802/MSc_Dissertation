"""Configuration, environment and provenance tests without training a learner."""

import json
from copy import deepcopy
from functools import partial

import numpy as np
import pytest
import torch

from tbtrl.continuation import PROTOCOL, atomic_json
from tbtrl.environments.registry import make_environment
from tbtrl.experiments.config import training_seed, training_settings
from tbtrl.experiments.runner import _models
from tbtrl.experiments.sac_ablation import (
    SAC_GROUPS,
    SAC_MODES,
    sac_config,
    temperature_pair,
    verify_temperature_cross,
)
from tbtrl.random import preserve_rng_state, set_seed


@pytest.mark.parametrize("layout", ["maze", "fourrooms"])
@pytest.mark.parametrize("smoke", [False, True])
def test_each_arm_uses_the_same_valid_destinations_and_evaluation_grid(layout, smoke):
    original = sac_config(layout, "tbtrl", 71, smoke=smoke)
    assert len(set(map(tuple, original.goals))) == len(original.goals) == 4
    assert sac_config(layout, "tbtrl", 71, smoke=smoke, reverse=True).goals == original.goals[::-1]
    for goal in original.goals:
        env = make_environment(original.environment, goal, **original.environment_options)
        try:
            centres = env.unwrapped._free_cells.astype(np.float32) + 0.5
            assert np.sum(np.all(centres == goal, axis=1)) == 1
            assert env.exclude_goal_starts
            for seed in range(12):
                start, _ = env.reset(seed=seed)
                assert env.goal_distance(start, goal) > env.goal_radius
        finally:
            env.close()
    for arm, mode in SAC_MODES.items():
        cfg = sac_config(layout, arm, 71, smoke=smoke)
        assert cfg.environment_options == original.environment_options | {
            "mask_terminal_sources": arm not in ("unmasked", "similarity-unmasked")
        }
        assert cfg.goals == original.goals and cfg.seeds == [71]
        assert cfg.replay_mode == "global" and not cfg.carry_optimizer_state
        assert cfg.archive_compression == (
            "similarity" if arm in ("similarity", "similarity-unmasked") else "per_goal"
        )
        assert cfg.replay_max_groups >= len(cfg.goals)
        for task in (0, 1, 3):
            settings = training_settings(cfg, mode, task)
            assert not settings["enable_early_stop"]
            assert settings["total_steps"] == (24 if smoke else 100000)
            assert settings["eval_freq"] == (8 if smoke else 10000)
            options = settings["k_replay"]
            replay = (options["max_tasks"], options["sample_budget"])
            assert replay == (
                (0, 0)
                if arm in ("fine-tune", "fine-tune-reset", "scratch")
                else (2, 8 if smoke else 128)
            )
            assert settings["replay_ratio"] == 0
            assert settings["relabel_rewards"]


@pytest.mark.parametrize("branch", ["actor", "critic"])
@pytest.mark.parametrize("component", ["covariance", "separation", "phi", "psi"])
def test_drops_change_only_one_coefficient(branch, component):
    common = sac_config("maze", "tbtrl", 71).to_dict()
    ablated = sac_config("maze", f"no-{branch}-{component}", 71).to_dict()
    training = common["training"]
    if branch == "actor":
        training = training["actor_tbtrl"]
    norm = "norm_coef" if branch == "actor" else "raw_norm_coef"
    name = {
        "covariance": "sigreg_coef",
        "separation": "goal_separation_coef",
        "phi": f"phi_{norm}",
        "psi": f"psi_{norm}",
    }[component]
    assert training[name] > 0
    training[name] = 0.0
    assert ablated == common | {"name": ablated["name"]}


def test_critic_seed_paired_across_actor_architectures():
    with preserve_rng_state():
        critics = []
        for arm in SAC_GROUPS["architecture"]:
            cfg = sac_config("fourrooms", arm, 71, smoke=True)
            set_seed(71)
            _, critic, _ = _models(
                cfg, partial(make_environment, cfg.environment, **cfg.environment_options), "cpu"
            )
            critics.append(critic.state_dict())
        for c in critics[1:]:
            assert c.keys() == critics[0].keys()
            assert all(torch.equal(c[k], v) for k, v in critics[0].items())


@pytest.mark.parametrize("smoke", [False, True])
def test_actor_covariance_target_and_separate_networks(smoke):
    cfg = sac_config("maze", "scaled-actor-covariance", 71, smoke=smoke)
    actor = cfg.training["actor_tbtrl"]
    assert (
        actor["covariance_target_variance"] * cfg.actor_model["latent_dim"]
        == actor["phi_norm_target"] ** 2 / 2
    )
    assert "covariance_target_variance" not in cfg.training


@pytest.mark.parametrize(
    "overrides",
    [
        dict(layout="bad"),
        dict(arm="bad"),
        dict(seed=True),
        dict(seed=-1),
        dict(steps=10000),
        dict(steps=40001),
        dict(reverse=1),
        dict(smoke=0),
    ],
)
def test_invalid_parameters(overrides):
    with pytest.raises(ValueError):
        sac_config(**(dict(layout="maze", arm="tbtrl", seed=44) | overrides))


def _fixture(path, cfg, mode, task, alpha):
    (seed,) = cfg.seeds
    phase = training_settings(cfg, mode, task)
    phase["initial_alpha"] = alpha
    packages = dict(numpy="test", torch="test", gymnasium="test")
    metadata = dict(modes=[mode], device="cpu", python="3.12")
    spec = cfg.to_dict()
    goals = spec.pop("goals")
    atomic_json(path / "manifest.json", dict(**metadata, **packages, config=cfg.to_dict()))
    atomic_json(
        path / "continuation.json",
        dict(
            **metadata,
            config=spec,
            tasks=goals,
            protocol=PROTOCOL,
            kind="rl",
            source_sha256="a" * 64,
            packages=packages,
        ),
    )
    folder = path / f"seed_{seed}" / mode / f"task_{task}"
    common = dict(seed=seed, mode=mode, task_id=task)
    visible = goals[: task + 1]
    atomic_json(
        folder / "metrics.json",
        dict(
            **common,
            observed_goal_count=task + 1,
            goal=goals[task],
            evaluation=[dict(task_id=i) for i in range(task + 1)],
            initial_alpha=alpha,
            final_alpha=0.02,
            steps=24,
            steps_to_threshold=None,
            solved=False,
            success_curve=[[8, 1.0], [16, 0.0], [24, 1.0]],
            replay_diagnostics=[dict(replay_samples=0, selected_tasks=[])],
            transfer_probes=[dict(step=x, updates=0, evaluation=[1.0]) for x in (0, 3)],
        ),
    )
    torch.save(
        dict(
            **common,
            config=cfg.to_dict() | dict(goals=visible, training=phase),
            entropy_coefficient=0.02,
            actor=dict(x=torch.ones(1)),
            critic=dict(x=torch.ones(1)),
            target=dict(x=torch.ones(1)),
        ),
        folder / "checkpoint.pt",
    )


@pytest.fixture
def pair(tmp_path):
    cfg = sac_config("maze", "fine-tune", 71, smoke=True)
    reset = sac_config("maze", "fine-tune-reset", 71, smoke=True)
    left, right, pairs = tmp_path / "carry", tmp_path / "reset", tmp_path / "fresh"
    for root, control, alpha in [(left, cfg, 0.02), (right, reset, 0.1)]:
        _fixture(root, control, "sequential", 0, 0.1)
        _fixture(root, control, "sequential", 1, alpha)
    for name, control in temperature_pair(cfg, left).items():
        _fixture(pairs / name, control, "scratch", 0, control.training["initial_alpha"])
    return cfg, left, right, pairs


def test_scalar_pair_matches_effective_settings_at_the_same_goal(pair):
    cfg, source, _, _ = pair
    original = deepcopy(cfg)
    controls = temperature_pair(cfg, source)
    for name, control in controls.items():
        assert control.goals == [cfg.goals[1]]
        assert (
            training_seed(control, control.seeds[0], "scratch", 0)
            == training_seed(cfg, 71, "sequential", 1)
            == 72
        )
        target = training_settings(cfg, "sequential", 1)
        if name == "carried":
            target["initial_alpha"] = 0.02
        assert training_settings(control, "scratch", 0) == target
    assert cfg == original
    assert {k: r["initial_alpha"] for k, r in verify_temperature_cross(*pair).items()} == {
        "transferred-reset": 0.1,
        "transferred-carried": 0.02,
        "fresh-reset": 0.1,
        "fresh-carried": 0.02,
    }


@pytest.mark.parametrize(
    "issue", ["source", "prefix", "temperature", "weights", "curve", "policy", "replay"]
)
def test_scalar_verifier_rejects_contaminated_pairs(pair, issue):
    _, _, reset, root = pair
    fresh = root / "carried" / "seed_72/scratch/task_0"
    if issue == "source":
        path = root / "carried" / "continuation.json"
        atomic_json(path, json.loads(path.read_text()) | {"source_sha256": "b" * 64})
    elif issue == "weights":
        path = reset / "seed_71/sequential/task_0/checkpoint.pt"
        state = torch.load(path, weights_only=True, map_location="cpu")
        state["actor"]["x"].fill_(2)
        torch.save(state, path)
    else:
        path = fresh / "metrics.json"
        row = json.loads(path.read_text())
        if issue == "prefix":
            row["observed_goal_count"] = 2
        elif issue == "temperature":
            row["initial_alpha"] = 0.1
        elif issue == "curve":
            row["success_curve"].pop()
        elif issue == "policy":
            row["transfer_probes"][0]["evaluation"] = [0.5]
        else:
            row["replay_diagnostics"][0]["replay_samples"] = 1
        atomic_json(path, row)
    with pytest.raises(ValueError):
        verify_temperature_cross(*pair)


def test_scalar_control_requires_no_replay(tmp_path):
    with pytest.raises(ValueError, match="zero-replay"):
        temperature_pair(sac_config("maze", "tbtrl", 71), tmp_path)


@pytest.mark.parametrize(
    "arm", ["unmasked", "similarity", "no-actor-replay", "no-critic-replay", "reset", "fine-tune"]
)
def test_interventions_are_matched_against_reference(arm):
    ref = sac_config("fourrooms", "tbtrl", 71).to_dict()
    actual = sac_config("fourrooms", arm, 71).to_dict()
    if arm == "unmasked":
        ref["environment_options"]["mask_terminal_sources"] = False
    elif arm == "similarity":
        ref["archive_compression"] = "similarity"
    elif arm == "no-actor-replay":
        ref["training"]["actor_tbtrl"]["replay_loss_coef"] = 0
    elif arm == "no-critic-replay":
        ref["training"]["replay_loss_coef"] = 0
    elif arm == "reset":
        ref["entropy_transfer"] = "reset"
    else:
        ref["training"]["k_replay"].update(max_tasks=0, sample_budget=0)
    assert actual == ref | {"name": actual["name"]}


def test_similarity_unmasked_only_changes_the_source_mask_after_sharing():
    base = sac_config("fourrooms", "similarity", 71).to_dict()
    actual = sac_config("fourrooms", "similarity-unmasked", 71).to_dict()
    assert base["environment_options"]["mask_terminal_sources"]
    base["environment_options"]["mask_terminal_sources"] = False
    assert actual == base | {"name": actual["name"]}


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="Native MPS unavailable"
            ),
        ),
    ],
)
def test_effective_actor_covariance_loss_and_gradient_in_raw_coordinates(device):
    from tbtrl.training.actor import ActorRegularizer, ActorTBTRLOptions

    cfg = sac_config("maze", "scaled-actor-covariance", 71)
    base = sac_config("maze", "tbtrl", 71)
    opts = ActorTBTRLOptions.from_dict(cfg.training["actor_tbtrl"])
    with preserve_rng_state():
        set_seed(71)
        factory = partial(make_environment, cfg.environment, **cfg.environment_options)
        actor, _, _ = _models(cfg, factory, device)
    states = torch.tensor(cfg.goals, dtype=torch.float32, device=device)
    _, terms, _ = ActorRegularizer(actor, opts)(actor, states, states)
    # Remove the common baseline coefficient for a numerically meaningful comparison.
    scale = opts.sigreg_coef / base.training["actor_tbtrl"]["sigreg_coef"]
    actual = terms["sigreg"] * scale
    costs = []
    for branch in actor.state_factors(states):
        for head in branch.unbind(dim=1):
            centred = head - head.mean(0)
            d = head.shape[1]
            cov = centred.T @ centred / (len(head) - 1 + 1e-6)
            expected = opts.covariance_target_variance * torch.eye(d, device=device)
            costs.append((cov - expected).square().sum() / d)
    reference = torch.stack(costs).mean()
    torch.testing.assert_close(actual, reference, atol=1e-6, rtol=1e-5)
    params = [actor.phi_mu[-1].weight, actor.phi_log_std[-1].weight]
    for grad, other in zip(
        torch.autograd.grad(actual, params), torch.autograd.grad(reference, params), strict=True
    ):
        assert torch.isfinite(grad).all() and grad.abs().max() > 0
        torch.testing.assert_close(grad, other, atol=1e-6, rtol=1e-5)
