"""Small saved CPU fixtures. No model fitting or environment access."""

import hashlib
import json
from itertools import combinations
from pathlib import Path

import pytest
import torch


@pytest.fixture
def verifier(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import verify_matched_dqn

    return verify_matched_dqn


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def arm(root, selector, *, stream=True, gap=None):
    suffix = "on" if gap else "off"
    run = root / "seed_7" / f"{selector}_sigreg-on_gap-{suffix}"
    p = run / "acquisition"
    opts = dict(
        selector=selector,
        canonical_order=gap is None,
        max_tasks=1,
        sample_budget=3,
        candidate_capacity=3,
        refresh_updates=2,
        weighting="uniform",
    )
    training = dict(
        k_replay=opts,
        enable_early_stop=False,
        advantage_alpha=0.5 if gap else 0,
        batch_size=4,
        sigreg_coef=0.01,
        total_steps=4,
        warmup_steps=1,
        train_freq=1,
        eval_freq=2,
        early_stop_patience=1,
        early_stop_reward=1.0,
    )
    cfg = dict(
        name=f"test-sigreg-on_gap-{suffix}",
        algorithm="dqn",
        seeds=[7],
        first_task={},
        replay_mode="global",
        replay_schedule="constant",
        training=training,
        eval_episodes=1,
        recent_replay_capacity=4,
    )
    goals = [[1], [2], [3]]
    meta = dict(device="cpu", modes=["sequential"])
    runtime = dict(protocol="v1", source_sha256="same", python="3.12", packages={})
    write(
        p / "continuation.json",
        dict(**meta, kind="rl", config=cfg, **runtime, tasks=goals),
    )
    cfg["goals"] = goals
    write(p / "manifest.json", dict(**meta, config=cfg))
    rows, paths, audit = [], [p / "manifest.json"], []
    for task in range(3):
        path = p / f"seed_7/sequential/task_{task}/checkpoint.pt"
        path.parent.mkdir(parents=True)
        paths.append(path)
        base = dict(seed=7, mode="sequential", task_id=task)
        params = {"w": torch.tensor([float((task == 2 and selector == "balanced") or bool(gap))])}
        visible = task + 1 if stream else 3
        saved_cfg = cfg | {
            "goals": goals[:visible],
            "training": dict(training, eval_episodes=1, buffer_capacity=4),
        }
        torch.save(dict(**base, config=saved_cfg, network=params, target=params), path)
        diagnostics = []
        for i in range(2):
            diagnostics.append(
                dict(
                    step=2 * i + 1,
                    optimiser_updates=task * 4 + 2 * i + 1,
                    candidate_ids=list(range(task)),
                    candidate_count=task,
                    selected_tasks=[i % task] if task else [],
                    regularised_goals=1 + bool(task),
                    replay_samples=3 if task else 0,
                    advantage_alpha=training["advantage_alpha"],
                    gap_target_action_values=(28 if task else 16) if gap else 0,
                    replay_weights=[1.0] if task else [],
                    refresh_exposures=[i + 1] if task == 1 else [1, i],
                )
            )
        rows.append(
            dict(
                **base,
                steps=4,
                goal=goals[task],
                observed_goal_count=visible,
                evaluation=[dict(task_id=i) for i in range(visible)],
                replay_memory=dict(
                    groups=task + 1,
                    admission=dict(task_id=task, group=task, merged_groups=None),
                ),
                steps_to_threshold=None if task == 1 else 2,
                solved=task != 1,
                learning_curve=[[2, float(task != 1)], [4, 0.0]],
                bounded_replay=dict(completed=task + 1, updates=4 * (task + 1), options=opts),
                replay_diagnostics=diagnostics,
            )
        )
        for goal in range(task + 1):
            audit.append(
                dict(
                    seed=7,
                    case=run.name,
                    goal_id=goal,
                    after_task=task,
                    route_success=1.0 if goal == task else 0.25,
                )
            )
    write(p / "summary.json", rows)
    jobs = [
        dict(
            case=run.name,
            seed=7,
            task_id=i,
            checkpoint=str(path.resolve()),
            source_manifest=str(paths[0].resolve()),
        )
        for i, path in enumerate(paths[1:])
    ]
    identity = dict(
        kind="dqn-action-margin-audit-v1",
        device="cpu",
        provenance={str(x.resolve()): hashlib.sha256(x.read_bytes()).hexdigest() for x in paths},
    )
    write(run / "audit/manifest.json", dict(**identity, jobs=jobs))
    write(run / "audit/continuation.json", dict(**identity, **runtime, tasks=jobs))
    write(run / "audit/summary.json", audit)
    return p


def test_capped_thresholds_and_partial_prefix(tmp_path, verifier):
    arm(tmp_path, "random")
    p = arm(tmp_path, "balanced")
    stages = []
    result = verifier.verify_seed(tmp_path, 7, ("random", "balanced"), stages=stages)
    assert [s["budget_binds"] for s in stages] == [False, True] * 2
    assert [s["available_groups"] for s in stages] == [1, 2] * 2
    assert result[0]["binding_capped_steps"] == 2
    assert result[0]["binding_old_routes"] == 0.25
    assert result[0]["final_longest_omission"] == 1
    assert result[0]["final_selected_groups_mean"] == 1
    assert result[0]["prefix_only_evaluation"]
    assert result[0]["matched_checkpoints"] == 2
    assert result[0]["capped_steps_mean"] == 3
    assert result[0]["post_first_failures"] == 1
    assert result[0]["old_route_change"] == -0.75
    assert result[1]["last_refresh_counts"] == [1, 1]
    write(p / "summary.json", verifier.read(p / "summary.json")[:1])
    with pytest.raises(ValueError, match="Incomplete sequence"):
        verifier.verify_seed(tmp_path, 7, ("balanced", "random"))
    rows = verifier.verify_seed(tmp_path, 7, ("balanced", "random"), prefix_only=True)
    assert all(r["matched_checkpoints"] == 1 and "old_route_change" not in r for r in rows)


def test_paired_visibility_and_merged_group_sources(tmp_path, verifier):
    for selector in ("random", "balanced"):
        p = arm(tmp_path, selector)
        rows = verifier.read(p / "summary.json")
        rows[2]["replay_memory"]["admission"]["merged_groups"] = [0, 1]
        rows[2]["replay_memory"]["groups"] = 2
        write(p / "summary.json", rows)
    result = verifier.verify_seed(tmp_path, 7, ("random", "balanced"))
    assert all(r["prefix_only_evaluation"] and r["final_available_groups"] == 2 for r in result)
    rows[2]["replay_memory"]["admission"]["merged_groups"] = [0, 3]
    write(p / "summary.json", rows)
    with pytest.raises(ValueError, match="Invalid group merge"):
        verifier.verify_seed(tmp_path, 7, ("random", "balanced"))
    rows[0]["evaluation"].append(dict(task_id=2))
    write(p / "summary.json", rows)
    with pytest.raises(ValueError, match="Checkpoint mismatch"):
        verifier.verify_seed(tmp_path, 7, ("random", "balanced"))


@pytest.mark.parametrize("key", ["network", "target"])
def test_reject_divergence_through_k(tmp_path, verifier, key):
    arm(tmp_path, "random")
    p = arm(tmp_path, "balanced")
    path = p / "seed_7/sequential/task_1/checkpoint.pt"
    saved = torch.load(path, weights_only=True, map_location="cpu")
    saved[key] = {"w": torch.tensor([1.0])}
    torch.save(saved, path)
    with pytest.raises(ValueError, match=f"Different {key}"):
        verifier.verify_seed(tmp_path, 7, ("random", "balanced"), prefix_only=True)


@pytest.mark.parametrize(
    "change,reason",
    [
        (dict(selected_tasks=[2]), "Replay budget"),
        (dict(replay_samples=2), "Replay budget"),
        (dict(selected_tasks=[0], refresh_exposures=[2, 0]), "Unbalanced"),
    ],
)
def test_bad_refresh(tmp_path, verifier, change, reason):
    p = arm(tmp_path, "balanced")
    rows = verifier.read(p / "summary.json")
    rows[-1]["replay_diagnostics"][-1].update(change)
    write(p / "summary.json", rows)
    with pytest.raises(ValueError, match=reason):
        verifier.verify_seed(tmp_path, 7, ["balanced"], prefix_only=True)


def test_reject_unmatched_source_and_stale_audit(tmp_path, verifier):
    arm(tmp_path, "random")
    p = arm(tmp_path, "balanced")
    spec = verifier.read(p / "continuation.json")
    write(p / "continuation.json", dict(spec, source_sha256="different"))
    with pytest.raises(ValueError, match="Unmatched settings"):
        verifier.verify_seed(tmp_path, 7, ("random", "balanced"))
    write(p / "continuation.json", spec)
    audit_spec = p.parent / "audit/continuation.json"
    saved = verifier.read(audit_spec)
    for change in (dict(source_sha256="different"), dict(device="mps"), dict(tasks=[])):
        write(audit_spec, saved | change)
        with pytest.raises(ValueError, match="Unmatched audit"):
            verifier.verify_seed(tmp_path, 7, ("random", "balanced"))
    write(audit_spec, saved)
    path = p / "manifest.json"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(ValueError, match="Stale audit"):
        verifier.verify_seed(tmp_path, 7, ("random", "balanced"))


def test_prior_bulk_evaluations_must_be_explicit(tmp_path, verifier):
    arm(tmp_path, "random", stream=False)
    arm(tmp_path, "basis", stream=False)
    with pytest.raises(ValueError, match="Future goals"):
        verifier.verify_seed(tmp_path, 7, ("random", "basis"))
    rows = verifier.verify_seed(tmp_path, 7, ("random", "basis"), allow_bulk=True)
    assert not any(r["prefix_only_evaluation"] for r in rows)


def test_gap_pair_keeps_config_and_extra_work_separate(tmp_path, verifier):
    arm(tmp_path, "basis", gap=False)
    p = arm(tmp_path, "basis", gap=True)
    results = verifier.verify_seed(tmp_path, 7, gap_pair=True)
    assert [r["advantage_alpha"] for r in results] == [0.0, 0.5]
    assert [r["matched_checkpoints"] for r in results] == [0, 0]
    rows = verifier.read(p / "summary.json")
    rows[-1]["replay_diagnostics"][-1]["gap_target_action_values"] = 0
    write(p / "summary.json", rows)
    with pytest.raises(ValueError, match="Gap operator"):
        verifier.verify_seed(tmp_path, 7, gap_pair=True)


def test_plot_only_completed_pairs_and_write_audited_tables(tmp_path, verifier):
    import csv

    from plot_matched_dqn import completed_selectors, export_seed

    from tbtrl.experiments.figure_style import FigureStyle

    arm(tmp_path, "random")
    arm(tmp_path, "balanced")
    pending = arm(tmp_path, "basis").parent / "audit/summary.json"
    write(pending, verifier.read(pending)[:-1])
    selectors = completed_selectors(tmp_path, 7)
    assert selectors == ["random", "balanced"]
    destination = tmp_path / "figures"
    rows, paths = export_seed(tmp_path, 7, selectors, destination, style=FigureStyle(dpi=60))
    assert [p.suffix for p in paths] == [".png", ".pdf", ".svg"]
    assert all(p.stat().st_size > 1000 for p in paths)
    assert [r["selector"] for r in rows] == selectors
    for name, expected in [("switches", 4), ("endpoints", 2)]:
        with (destination / "seed_7" / f"{name}.csv").open() as f:
            assert len(list(csv.DictReader(f))) == expected


def test_exact_refresh_bound_by_enumerating_legal_subsets(verifier):
    # Track omissions of one labelled goal. Other labels are interchangeable.
    for n in range(1, 9):
        for k in range(1, n + 1):
            frontier = {((0,) * n, 0)}
            worst = 0
            for _ in range(3 * n):
                following = set()
                for counts, missed in frontier:
                    cutoff = sorted(counts)[k - 1]
                    forced = {j for j, c in enumerate(counts) if c < cutoff}
                    tier = [j for j, c in enumerate(counts) if c == cutoff]
                    for optional in combinations(tier, k - len(forced)):
                        selected = forced.union(optional)
                        gap = 0 if 0 in selected else missed + 1
                        updated = [c + (j in selected) for j, c in enumerate(counts)]
                        following.add(((updated[0], *sorted(updated[1:])), gap))
                        worst = max(worst, gap)
                frontier = following
            assert worst == verifier.max_missed_refreshes(n, k)
    assert verifier.max_missed_refreshes(11, 4) == 5
    with pytest.raises(ValueError, match="1 <= k"):
        verifier.max_missed_refreshes(2, 0)
