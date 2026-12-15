"""Decision failures and SAC switch probes on small, deterministic inputs."""

import json
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch

from tbtrl.continuation import load_boundary
from tbtrl.environments.registry import make_environment
from tbtrl.experiments.config import load_config, training_settings
from tbtrl.experiments.runner import run_experiment
from tbtrl.experiments.sac_switch import ARMS, evaluate_centres
from tbtrl.training.actor import ActorLRRamp

ROOT = Path(__file__).resolve().parents[1]


def test_temporary_reduction_is_local_to_sequential_switches():
    cfg = load_config(ROOT / "configs/tbtrl_gridworldmaze_sac_factorised_actor.json")
    opts = ARMS["ramp"]["actor_lr_ramp"]
    cfg.training.update(actor_lr_ramp=opts)
    cfg.validate()
    for mode, task in [("sequential", 0), ("scratch", 1), ("recovery", 1)]:
        assert "actor_lr_ramp" not in training_settings(cfg, mode, task)
    ramp = ActorLRRamp.from_dict(training_settings(cfg, "sequential", 1)["actor_lr_ramp"])
    assert [ramp.rate(5e-4, u) for u in (1, 101, 551, 1001, 1002)] == pytest.approx(
        [1e-4, 1e-4, 3e-4, 5e-4, 5e-4]
    )
    for bad in (
        {"hold_updates": False},
        {"rise_updates": 0},
        {"start_factor": float("nan")},
        {"start_factor": 0},
        {"extra": 4},
    ):
        cfg.training["actor_lr_ramp"] = opts | bad
        with pytest.raises(ValueError, match="actor_lr_ramp"):
            cfg.validate()


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="Native Apple MPS unavailable"
            ),
        ),
    ],
)
def test_reaches_goal_only_from_adjacent_non_goal_start(device):
    class MoveRight(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.action = torch.nn.Parameter(torch.tensor([[1.0, 0.0]], device=device))

        def deterministic(self, state, goal):
            assert state.device == goal.device == self.action.device
            return self.action

    factory = partial(make_environment, "maze-continuous", max_horizon=2)
    goal = np.asarray([3.5, 1.5], dtype=np.float32)
    row = evaluate_centres(factory, MoveRight(), {0: goal})[0]
    assert len(set(map(tuple, row["starts"]))) == 51
    assert goal.tolist() not in row["starts"]
    assert row["success_rate"] == pytest.approx(1 / 51)
    assert row["success_by_start"][row["starts"].index([2.5, 1.5])]


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="Native Apple MPS unavailable"
            ),
        ),
    ],
)
def test_sac_unseen_goals_use_the_requested_environment_for_every_control(monkeypatch, device):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from probe_unseen_sac import centres, outcomes

    class Horizontal(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.direction = torch.nn.Parameter(torch.tensor([[1.0, 0.0]]))

        def goal_factors(self, goals):
            assert goals.device == self.direction.device
            return goals

        def deterministic(self, state, goal):
            return self.direction * (goal[:, 0] - state[:, 0]).sign()

    factory = partial(make_environment, "maze-continuous", max_horizon=2)
    goals = [[1.5, 1.5]]
    a, b = list(centres(factory, goals, 8)), list(centres(factory, goals, 8))
    assert len(a) == 51
    for (target, x), (_, y) in zip(a, b, strict=True):
        assert np.array_equal(x, y) and len(set(map(tuple, x))) == 8
        assert target not in set(map(tuple, x)) and target != tuple(goals[0])
    starts = np.asarray([[2.5, 1.5]], dtype=np.float32)
    result = list(outcomes(factory, Horizontal().to(device), goals, (3.5, 1.5), starts))
    assert result[0] == ("requested", 1, [True])
    assert all(idx == 0 and success == [False] for _, idx, success in result[1:])


def test_restore_one_switch_recovers_upstream_starts(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from audit_tbtrl_retention import restore_one

    reference = dict(
        states=np.arange(4)[:, None],
        goal_index=3,
        horizon=3,
        successors=np.asarray([[0, 1], [0, 2], [1, 3], [3, 3]]),
    )
    original = dict(states=[[0], [1], [2]], correct=[True] * 3, q_values=[[0, 1]] * 3)
    final = dict(
        original,
        correct=[True, False, True],
        q_values=[[0, 1], [1, 0], [0, 1]],
        route_success=1 / 3,
    )
    result = restore_one(reference, original, final)
    assert result["switch_cell"] == [1]
    assert result["rescued"] == result["best_net_gain"] == 2 and not result["harmed"]
    final["route_success"] = 0
    with pytest.raises(ValueError, match="disagrees"):
        restore_one(reference, original, final)


def test_task_subset_correction_requires_stable_coefficients(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from audit_task_span import subset_corrections, summarise

    old = np.array([[[1.0, 0]], [[2.0, 0]], [[3.0, 0]]])
    optimal = old > 0
    # The new scores reverse every decision but preserve the exact row relations.
    rows = subset_corrections(old, old[..., ::-1], optimal, 1)
    assert len(rows) == 3
    for r in rows:
        assert r["coverage"] == pytest.approx(1.0)
        assert (r["observed_losses"], r["anchor_losses"], r["extended_losses"]) == (3, 2, 0)
    assert summarise(rows)["mean_gain_pp"] == pytest.approx(200 / 3)
    # Now only the first task's gap widens. Extending its correction destroys
    # both omitted preferences, despite perfect pre-switch coverage.
    new = old.copy()
    new[0, 0, 0] = 3
    rows = subset_corrections(old, new, optimal, 1)
    assert rows[0]["coverage"] == pytest.approx(1.0)
    assert rows[0]["anchor_losses"] == 0 and rows[0]["hurt"] == 2
    assert rows == subset_corrections(old + 7, new - 2, optimal, 1)
    assert all(r["extended_losses"] == 0 for r in subset_corrections(old, old, optimal, 2))
    with pytest.raises(ValueError, match="0 < k"):
        subset_corrections(old, new, optimal, 3)
    with pytest.raises(ValueError, match="contrast"):
        subset_corrections(old * 0, new, optimal, 1)


def test_observed_sweeps_are_synchronous_and_preserve_unknown_actions(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from audit_archive_recovery import replay_tables

    states = np.array([[0, 0], [1, 0], [2, 0]])
    edges = [[1, 0, 1, 2, 0], [0, 0, 1, 1, 0], [1, 0, 1, 2, 0], [2, 0, 0, 1, 0]]
    q = np.array([[0.1, 0.0], [0.0, 0.0], [100.0, 100.0]])

    def reward(s, a, sp, g):
        return float(np.array_equal(sp, g))

    def tables(data):
        return list(replay_tables(q, states, states[-1], data, reward, 0.9, (0, 1, 2)))

    results = tables(edges)
    assert [r[1] for r in results] == [2, 2, 2]
    assert np.array_equal(results[0][2], q)
    assert np.allclose(results[1][2], [[0.1, 0], [0, 1], [100, 100]])
    assert np.allclose(results[2][2], [[0.1, 0.9], [0, 1], [100, 100]])
    assert np.array_equal(tables(edges[::-1])[1][2], results[1][2])
    q[1, 0] = 5
    common = list(
        replay_tables(q, states, states[-1], edges, reward, 0.9, (0, 1, 2), zero_boundary=True)
    )
    assert np.array_equal(common[0][2], q)
    assert tables(edges)[1][2][0, 1] == 4.5
    assert np.array_equal(common[1][2], [[0, 0], [0, 1], [0, 0]])
    assert np.allclose(common[2][2], [[0, 0.9], [0, 1], [0, 0]])
    with pytest.raises(ValueError, match="deterministic"):
        tables(edges + [[0, 0, 1, 0, 0]])


@pytest.mark.parametrize("zero_boundary", [True, False])
def test_first_archive_sweep_forgets_observed_action_gaps(monkeypatch, zero_boundary):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from audit_archive_recovery import replay_tables

    states = np.array([[0, 0], [1, 0], [2, 0]])
    # The last two columns are successor coordinates. Action 2 is absent at state 1.
    edges = [[0, 0, 0, 0, 0], [0, 0, 1, 1, 0], [0, 0, 2, 2, 0], [1, 0, 0, 0, 0], [1, 0, 1, 2, 0]]
    original = np.array([[0.0, 0.4, 0.9], [-0.3, 0.2, 0.8], [0.0, 0.0, 0.0]])
    neutral = np.array([[0.9, 0.9, 0.9], [0.2, 0.2, 0.8], [0.0, 0.0, 0.0]])

    def run(initial):
        return list(
            replay_tables(
                initial,
                states,
                states[-1],
                edges,
                lambda s, a, sp, g: float(np.array_equal(sp, g)),
                0.9,
                (0, 1, 3, 10),
                zero_boundary=zero_boundary,
            )
        )

    a, b = run(original), run(neutral)
    assert a[0][2][0].argmax() != b[0][2][0].argmax()
    assert all(np.array_equal(x[2], y[2]) for x, y in zip(a[1:], b[1:], strict=True))
    neutral[1, 0] = 1.0
    assert not np.array_equal(a[1][2], run(neutral)[1][2])


def test_unseen_query_scope_and_nearest_controls(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from probe_unseen_goals import METHODS, SWEEPS, aggregate, references, unseen_cells

    goals = [[0, 0], [2, 0], [3, 0]]
    assert unseen_cells([*goals, [1, 0]], goals) == [(1, 0)]
    with pytest.raises(ValueError, match="proper subset"):
        unseen_cells(goals, goals)
    embedding = np.array([[10.0], [1.0], [3.0], [1.0]])
    assert references(goals, [1, 0], embedding) == dict(
        requested=3, nearest_xy=0, nearest_psi=1, latest=2, zero=None
    )
    with pytest.raises(ValueError, match="already"):
        references(goals, [2, 0], embedding)
    rows = [
        dict(
            case="tiny",
            seed=42,
            x=x,
            y=0,
            start=start,
            zero_boundary=False,
            nearest_count=x,
            sweeps=step,
            success=float(start == "requested" and x == 1),
        )
        for start in METHODS
        for step in SWEEPS
        for x in (1, 2)
    ]
    summary = list(aggregate(rows))
    assert len(summary) == len(SWEEPS)
    assert summary[0]["requested_minus_xy"] == 0.5 and summary[0]["ties"] == 1
    assert summary[0]["unique_queries"] == 1 and summary[0]["unique_requested_minus_xy"] == 1
    with pytest.raises(ValueError, match="complete"):
        list(aggregate(rows[:-1]))


def test_sac_probe_uses_only_the_immutable_prefix(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from probe_sac_switch import prefix_buffers, run_arm

    cfg = load_config(ROOT / "configs/tbtrl_gridworldmaze_sac_factorised_actor.json").smoke()
    cfg.replay_mode = "per_task"
    cfg.similarity_threshold = None
    cfg.entropy_transfer = "carry"
    cfg.training.update(
        lr_actor=5e-4, replay_loss_coef=0.05, replay_ratio=0.5, transfer_probe_steps=[0, 3, 4, 8]
    )
    folder = tmp_path / "experiment"
    run_experiment(cfg, folder, device="cpu", modes=("sequential",), verbose=False)
    folder = folder / "seed_42/sequential"
    memory = load_boundary(folder / "boundary.pt")["memory"]
    prefix = prefix_buffers(memory, cfg, folder, 1)
    assert set(prefix) == {0}
    actual = run_arm(cfg, 42, 1, folder, prefix, "baseline", 5)
    original = json.loads((folder / "task_1/metrics.json").read_text())
    assert actual["probes"] == original["transfer_probes"][:4]
    changed = run_arm(cfg, 42, 1, folder, prefix, "both", 5)
    assert actual["probes"][0] == changed["probes"][0]
    assert changed["lr_actor"] == 0.0001 and changed["replay_loss_coef"] == 1
    ramped = run_arm(cfg, 42, 1, folder, prefix, "ramp", 5, all_centres=True)
    assert ramped["input_sha256"] == actual["input_sha256"]
    assert ramped["probes"][-1]["actor_lr"] == 1e-4
    assert len(ramped["centres"]["after"][0]["starts"]) == 51
    with pytest.raises(ValueError, match="complete prefix"):
        run_arm(cfg, 42, 1, folder, memory.buffers, "baseline", 5)
    memory.buffers[1] = memory.buffers[0]
    with pytest.raises(ValueError, match="Aliased"):
        prefix_buffers(memory, cfg, folder, 1)


def test_switch_summary_rejects_mismatched_experiments(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from summarise_sac_switch import paired_rows

    directory = tmp_path / "seed_42/task_1"
    directory.mkdir(parents=True)
    goals = [
        dict(
            task_id=i,
            success_rate=0.5,
            mean_return=1,
            starts=[[2.5, 1.5], [1.5, 1.5]],
            success_by_start=[True, False],
        )
        for i in range(2)
    ]
    data = dict(
        seed=42,
        task_id=1,
        arm="baseline",
        updates=2,
        steps=5,
        lr_actor=5e-4,
        replay_loss_coef=0.05,
        initial_alpha=0.01,
        input_sha256="identity",
        runtime=dict(source_sha256="code"),
        settings=dict(
            lr_actor=5e-4, replay_loss_coef=0.05, total_steps=5, warmup_steps=4, eval_episodes=8
        ),
        probes=[dict(step=s, updates=max(0, s - 3), evaluation=goals) for s in (0, 3, 4, 5)],
        centres=dict(before=goals, after=goals),
    )
    (directory / "baseline-2.json").write_text(json.dumps(data))
    data.update(arm="actor", lr_actor=1e-4)
    data["settings"]["lr_actor"] = 1e-4
    path = directory / "actor-2.json"
    path.write_text(json.dumps(data))
    args = (tmp_path, [42], [1], ["baseline", "actor"], 2)
    assert len(paired_rows(*args)) == 8
    assert len(paired_rows(*args, all_centres=True)) == 4
    ramp = json.loads(json.dumps(data))
    ramp.update(arm="ramp", lr_actor=5e-4)
    ramp["settings"].update(lr_actor=5e-4, **ARMS["ramp"])
    for p in ramp["probes"][2:]:
        p["actor_lr"] = 1e-4
    ramp_path = directory / "ramp-2.json"
    ramp_path.write_text(json.dumps(ramp))
    assert len(paired_rows(tmp_path, [42], [1], ["actor", "ramp"], 2)) == 8
    ramp["probes"][-1]["evaluation"][0]["success_rate"] = 0
    ramp_path.write_text(json.dumps(ramp))
    with pytest.raises(ValueError, match="Different early outcomes"):
        paired_rows(tmp_path, [42], [1], ["actor", "ramp"], 2)
    for bad in (dict(lr_actor=5e-4), dict(input_sha256="other"), dict(probes=data["probes"][:-1])):
        path.write_text(json.dumps(data | bad))
        with pytest.raises(ValueError):
            paired_rows(*args)
    # Only corrupt the final centre outcome. The shared pilot probe must match.
    data = json.loads(json.dumps(data))
    data["centres"]["after"][0]["success_by_start"] = [False, False]
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Centre outcomes"):
        paired_rows(*args, all_centres=True)


def test_low_energy_task_contrast_can_control_a_decision(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from audit_decision_subspace import decision_curve

    # Two goals agree strongly at the first state. At the second, their weak
    # action preferences point in opposite directions and then both reverse.
    q0 = np.asarray([[[1.0, -1.0], [0.001, -0.001]], [[1.0, -1.0], [-0.001, 0.001]]])
    q1 = q0.copy()
    q1[:, 1] *= -1
    curve = decision_curve(q0, q1, q0 > 0)
    assert curve[0]["observed_losses"] == 2
    assert curve[1]["original_energy"] > 0.99999
    assert curve[1]["losses_if_top_restored"] == 2
    assert curve[1]["losses_if_tail_restored"] == 0
    assert curve[1]["certified_if_top_restored"] == 2
    assert curve[2]["losses_if_top_restored"] == 0
    shifted = decision_curve(q0 + 5, q1 - 3, q0 > 0)
    for left, right in zip(curve, shifted, strict=True):
        assert left == pytest.approx(right)

    # The two identical rows span a single direction. A second arbitrary
    # singular vector must not be credited with preventing future drift.
    q0[1] = q0[0]
    rows = decision_curve(q0, q1, q0 > 0)
    assert rows[-1]["retained_rank"] == 1
    assert rows[-1]["losses_if_top_restored"] == rows[1]["losses_if_top_restored"]


def test_temperature_controls_only_copy_the_preceding_scalar(tmp_path):
    from tbtrl.experiments.sac_switch import temperature_controls

    cfg = load_config(ROOT / "configs/tbtrl_gridworldmaze_sac_factorised_actor.json")
    cfg.entropy_transfer = "carry"
    (tmp_path / "manifest.json").write_text(json.dumps(dict(config=cfg.to_dict())))
    directory = tmp_path / "seed_42/sequential/task_1"
    directory.mkdir(parents=True)
    row = dict(seed=42, mode="sequential", task_id=1, goal=cfg.goals[1], final_alpha=0.0012)
    (directory / "metrics.json").write_text(json.dumps(row))
    # The only available training artifact is a scalar in the previous task's metrics.
    arms = temperature_controls(tmp_path, 42, 2, 50000)
    reset = arms["reset"]
    carried = arms["carried"]
    assert reset.goals == carried.goals == [cfg.goals[2]]
    assert reset.seeds == carried.seeds == [44]
    for arm in arms.values():
        assert training_settings(arm, "sequential", 0) == training_settings(arm, "scratch", 0)
    a, b = [training_settings(c, "scratch", 0) for c in (reset, carried)]
    assert a.pop("initial_alpha") == 0.1
    assert b.pop("initial_alpha") == 0.0012
    assert a == b and a["replay_ratio"] == 0 and not a["enable_early_stop"]


def test_task_similarity_uses_midrank_ties_and_omits_constant_scores(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    from audit_decision_subspace import rank_agreement, similarity_metrics

    assert rank_agreement([1, 1, 2], [1, 2, 3]) == pytest.approx(np.sqrt(0.75))
    assert rank_agreement([1, 2, 3], [2, 2, 2]) is None
    q = np.array([[[0.0, 1.0]], [[0.0, 1.0]], [[1.0, 0.0]]])
    g = np.array([[1.0, 1.0], [1.0, 2.0], [6.0, 8.0]])
    metrics = similarity_metrics(g, g, np.ones_like(g), q, q > 0)
    assert metrics["rho_psi"] is None
    assert metrics["rho_contrast"] == pytest.approx(1.0)
    assert metrics["rho_coordinates"] == pytest.approx(np.sqrt(0.75))
    # The two alternatives are one unit from goal 0. Goal 1 shares its
    # optimum, goal 2 does not. A constant descriptor earns a tie.
    coords = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    ordered = np.array([[1.0, 0.0], [1.0, 0.1], [0.0, 1.0]])
    tied = similarity_metrics(coords, np.ones_like(coords), ordered, q, q > 0)
    assert tied["equidistant_triples"] == 1
    assert tied["equidistant_psi_l2"] == 1
    assert tied["equidistant_random_psi_l2"] == 0.5
