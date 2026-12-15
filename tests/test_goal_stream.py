"""Regression checks for strict goal disclosure at task boundaries."""

import json
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from tbtrl.experiments import goal_stream, runner
from tbtrl.experiments.config import ExperimentConfig, load_config
from tbtrl.experiments.dqn_gap_study import audit_action_margins, configure_gap_study

ROOT = Path(__file__).resolve().parents[1]
GOALS = [[5, 6], [3, 5], [3, 3]]


def config(goals):
    return ExperimentConfig("stream", "dqn", "maze-discrete", goals)


@pytest.mark.parametrize("saved, expected", [(0, [1, 2, 3]), (2, [2, 3]), (3, [3])])
def test_stream_reenters_published_prefix_before_append(tmp_path, monkeypatch, saved, expected):
    # The final published task may have been interrupted before its first update.
    if saved:
        (tmp_path / "continuation.json").write_text(json.dumps({"tasks": GOALS[:saved]}))
        stage = tmp_path / "seed_42/sequential"
        stage.mkdir(parents=True)
        (stage / "boundary.pt").touch()
        for index in range(saved - 1):
            task = stage / f"task_{index}"
            task.mkdir()
            metrics = dict(
                observed_goal_count=index + 1,
                evaluation=[dict(task_id=i) for i in range(index + 1)],
            )
            (task / "metrics.json").write_text(json.dumps(metrics))
    run = Mock(side_effect=lambda cfg, *args, **kwargs: cfg.goals)
    monkeypatch.setattr(goal_stream, "run_experiment", run)
    cfg = config(GOALS)
    assert goal_stream.run_goal_stream(cfg, tmp_path, device="cpu", verbose=False) == GOALS
    assert cfg.goals == GOALS
    assert [call.args[0].goals for call in run.call_args_list] == [GOALS[:i] for i in expected]
    for call in run.call_args_list:
        assert call.args[1] == tmp_path
        assert call.kwargs == dict(modes=("sequential",), device="cpu", verbose=False, resume=True)


@pytest.mark.parametrize("requested", [[], GOALS[:1], GOALS[1::-1], GOALS[::-1]])
def test_incompatible_prefix_rejected_before_training(tmp_path, monkeypatch, requested):
    (tmp_path / "continuation.json").write_text(json.dumps({"tasks": GOALS[:2]}))
    run = Mock()
    monkeypatch.setattr(goal_stream, "run_experiment", run)
    with pytest.raises(ValueError, match="Only append tasks"):
        goal_stream.run_goal_stream(config(requested), tmp_path)
    run.assert_not_called()


def test_bulk_evaluations_cannot_be_resumed_as_a_stream(tmp_path, monkeypatch):
    (tmp_path / "continuation.json").write_text(json.dumps({"tasks": GOALS[:2]}))
    stage = tmp_path / "seed_42/sequential"
    (stage / "task_0").mkdir(parents=True)
    (stage / "boundary.pt").touch()
    (stage / "task_0/metrics.json").write_text(
        json.dumps(dict(observed_goal_count=2, evaluation=[dict(task_id=i) for i in (0, 1)]))
    )
    run = Mock()
    monkeypatch.setattr(goal_stream, "run_experiment", run)
    with pytest.raises(ValueError, match="sequential goal stream"):
        goal_stream.run_goal_stream(config(GOALS), tmp_path)
    run.assert_not_called()


@pytest.mark.parametrize("goals", [[], GOALS[1:2], GOALS[:2] + [[1, 1]]])
def test_margin_audit_rejects_invalid_checkpoint_prefix(tmp_path, monkeypatch, goals):
    source = tmp_path / "source"
    source.mkdir()
    (source / "manifest.json").write_text(json.dumps({"config": config(GOALS[:2]).to_dict()}))
    for task in range(2):
        directory = source / f"seed_42/sequential/task_{task}"
        directory.mkdir(parents=True)
        (directory / "checkpoint.pt").touch()
    checkpoint = dict(
        config=config(goals).to_dict(), format_version=1, seed=42, task_id=0, mode="sequential"
    )
    monkeypatch.setattr(torch, "load", Mock(return_value=checkpoint))
    with pytest.raises(ValueError, match="Checkpoint metadata"):
        audit_action_margins({"stream": source}, tmp_path / "audit")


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
def test_real_goal_stream_and_action_audit(tmp_path, monkeypatch, device):
    base = load_config(ROOT / "configs/tbtrl_gridworldmaze_dqn_followup.json")
    cfg = configure_gap_study(base, smoke=True)["sigreg-on_gap-off"]
    cfg.goals = base.goals[:4]
    source = tmp_path / "stream"
    trained = []
    train = runner._train

    def check_visible_goals(config, models, factory, task_id, *args, **kwargs):
        assert config.goals == cfg.goals[: task_id + 1]
        trained.append(task_id)
        return train(config, models, factory, task_id, *args, **kwargs)

    monkeypatch.setattr(runner, "_train", check_visible_goals)
    first = goal_stream.run_goal_stream(
        replace(cfg, goals=cfg.goals[:2]), source, device=device, verbose=False
    )
    rows = goal_stream.run_goal_stream(cfg, source, device=device, verbose=False)
    assert rows[:2] == first
    assert goal_stream.run_goal_stream(cfg, source, device=device, verbose=False) == rows
    assert trained == [0, 1, 2, 3]
    for i, row in enumerate(rows):
        assert row["mode"] == "sequential" and row["observed_goal_count"] == i + 1
        assert [r["task_id"] for r in row["evaluation"]] == list(range(i + 1))
        assert row["bounded_replay"]["completed"] == i + 1
        assert all(j < i for d in row["replay_diagnostics"] for j in d["candidate_ids"])
        path = source / f"seed_42/sequential/task_{i}/checkpoint.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        assert saved["config"]["goals"] == cfg.goals[: i + 1]
    assert cfg.training["k_replay"]["max_tasks"] == 2
    final_refreshes = rows[-1]["replay_diagnostics"]
    assert final_refreshes
    assert all(d["candidate_ids"] == [0, 1, 2] for d in final_refreshes)
    assert all(len(d["selected_tasks"]) == 2 for d in final_refreshes)
    audit = audit_action_margins({"stream": source}, tmp_path / "audit", device=device)
    assert [(r["after_task"], r["goal_id"]) for r in audit] == [
        (i, j) for i in range(4) for j in range(i + 1)
    ]
    assert all(0 <= r["route_success"] <= 1 for r in audit)


@pytest.mark.parametrize("legacy", [False, True])
@pytest.mark.parametrize("smoke", [False, True])
@pytest.mark.parametrize("no_replay", [False, True])
def test_replication_cli_disclosure_and_smoke_budget(
    tmp_path, monkeypatch, legacy, smoke, no_replay
):
    import sys

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import run_tbtrl_replication as cli

    base = load_config(ROOT / "configs/tbtrl_gridworldmaze_dqn_followup.json")
    monkeypatch.setattr(cli, "load_config", Mock(return_value=base))
    stream = Mock(return_value=[dict(steps_to_threshold=None)])
    bulk = Mock(return_value=[dict(steps_to_threshold=None)])
    audit = Mock()
    monkeypatch.setattr(cli, "run_goal_stream", stream)
    monkeypatch.setattr(cli, "run_experiment", bulk)
    monkeypatch.setattr(cli, "audit_action_margins", audit)
    monkeypatch.setattr(cli.torch, "set_num_threads", Mock())
    args = [
        "run_tbtrl_replication.py",
        "123",
        "sigreg-on_gap-off",
        "--out",
        str(tmp_path),
        "--selector",
        "contrast",
        "--canonical-order",
        "--goal-negative-slope",
        "0.01",
    ]
    if legacy:
        args.append("--legacy-bulk-evaluation")
    if smoke:
        args.append("--smoke")
    if no_replay:
        args.append("--no-replay")
    monkeypatch.setattr(sys, "argv", args)
    cli.main()

    selected, unused = (bulk, stream) if legacy else (stream, bulk)
    selected.assert_called_once()
    unused.assert_not_called()
    cfg, destination = selected.call_args.args
    opts = cfg.training["k_replay"]
    assert cfg.seeds == [123] and opts["selector"] == "contrast"
    assert opts["canonical_order"] and cfg.model["goal_negative_slope"] == 0.01
    assert len(cfg.goals) == (4 if smoke else len(base.goals))
    assert opts["max_tasks"] == (0 if no_replay else 2 if smoke else 4)
    assert opts["sample_budget"] == (0 if no_replay else 8 if smoke else 256)
    name = ("fine-tuning" if no_replay else "contrast") + "_sigreg-on_gap-off_slope-0.01"
    run = tmp_path / "seed_123" / name
    assert destination == run / "acquisition"
    expected = dict(verbose=False, device="cpu")
    if legacy:
        expected.update(modes=("sequential",), resume=True)
    assert selected.call_args.kwargs == expected
    audit.assert_called_once_with({name: destination}, run / "audit")
