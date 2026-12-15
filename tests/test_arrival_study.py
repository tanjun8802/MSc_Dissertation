"""Strict prefix and provenance checks for the prospective Maze readout trial."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch


@pytest.fixture
def study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import run_arrival_study

    return run_arrival_study


def test_only_separation_changes_between_arms(study):
    control, treatment = [study.configure(731, arm).to_dict() for arm in study.ARMS]
    assert control["training"].pop("goal_separation_coef") == 0.04
    assert treatment["training"].pop("goal_separation_coef") == 0.0
    assert control == treatment
    assert control["goals"] == list(reversed(study.load_config(study.BASE).goals))
    assert control["training"]["k_replay"]["seed"] == 1731
    assert control["training"]["k_replay"]["max_tasks"] == 4
    assert control["training"]["k_replay"]["sample_budget"] == 256
    assert control["training"]["sigreg_coef"] == 0.01
    assert control["training"]["advantage_alpha"] == 0
    with pytest.raises(ValueError):
        study.configure(731, "unknown")


def test_incremental_probe_precedes_updates_and_receives_only_one_new_goal(
    study, monkeypatch, tmp_path
):
    cfg = study.configure(731, "original", smoke=True)
    events = []

    def run(prefix, path, **kwargs):
        assert kwargs["modes"] == ("sequential",) and kwargs["resume"]
        events.append(("train", list(prefix.goals)))
        return [
            dict(observed_goal_count=i + 1, steps_to_threshold=None)
            for i in range(len(prefix.goals))
        ]

    def probe(run, prefix, goals):
        events.append(("query", prefix.goals, goals))
        return [dict(goal=g) for g in goals]

    monkeypatch.setattr(study, "run_experiment", run)
    monkeypatch.setattr(study, "evaluate", probe)
    monkeypatch.setattr(
        study, "receipt", lambda run, prefix: events.append(("snapshot", prefix.goals))
    )
    monkeypatch.setattr(study, "audit_action_margins", lambda *a: None)
    study.train(cfg, tmp_path)
    expected = []
    for i in range(len(cfg.goals)):
        if i:
            expected.append(("query", cfg.goals[:i], [cfg.goals[i]]))
        expected.append(("train", cfg.goals[: i + 1]))
        expected.append(("snapshot", cfg.goals[: i + 1]))
    expected.append(("query", cfg.goals, cfg.goals[:-1]))
    assert events == expected


def test_missing_earlier_archive_never_replaced_by_final(study, tmp_path, monkeypatch):
    cfg = study.configure(731, "original", smoke=True)
    study.atomic_json(tmp_path / "acquisition/continuation.json", dict(tasks=cfg.goals))
    monkeypatch.setattr(study, "run_experiment", lambda *a, **kw: pytest.fail("Unexpected fit"))
    with pytest.raises(FileNotFoundError, match="after_1"):
        study.train(cfg, tmp_path)
    with pytest.raises(ValueError, match="order"):
        study.train(replace(cfg, goals=cfg.goals[::-1]), tmp_path)


def test_receipt_binds_goal_order_and_weights(study, tmp_path):
    cfg = study.configure(731, "original", smoke=True)
    prefix = replace(cfg, goals=cfg.goals[:1])
    path = study.checkpoint(tmp_path, 731, 1)
    path.parent.mkdir(parents=True)
    path.write_bytes(b"old")
    item = dict(
        seed=731,
        goals=prefix.goals,
        after=1,
        checkpoint=study.digest(path),
        moves=[[0, 0, 0, 1, 0]],
    )
    assert study.validate_receipt(item, tmp_path, prefix).tolist() == item["moves"]
    for change in [
        dict(seed=732),
        dict(goals=cfg.goals),
        dict(after=2),
        dict(moves=item["moves"] * 2),
    ]:
        with pytest.raises(ValueError):
            study.validate_receipt(item | change, tmp_path, prefix)
    path.write_bytes(b"new")
    with pytest.raises(ValueError):
        study.validate_receipt(item, tmp_path, prefix)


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
def test_real_arrival_pair_with_resume_and_tamper_detection(study, tmp_path, device):
    for arm in study.ARMS:
        run = study.location(tmp_path, 731, arm)
        cfg = study.configure(731, arm, smoke=True)
        study.train(cfg, run, device=device)
        assert study.validate_arm(cfg, run)["goals"] == 4
        for i in range(1, len(cfg.goals)):
            data = study.read(study.receipt_path(run, i))
            assert data["goals"] == cfg.goals[:i]
            query = study.read(run / "incoming" / f"task_{i}.json")
            assert query["goal"] == cfg.goals[i]
            assert query["after"] == i
    before = study.validate_pair(tmp_path, 731, smoke=True)
    study.train(cfg, run, device=device)
    assert before == study.validate_pair(tmp_path, 731, smoke=True)
    path = run / "incoming/task_2.json"
    data = json.loads(path.read_text())
    study.atomic_json(path, data | dict(direct=-1.0))
    with pytest.raises(ValueError, match="Unreproducible incoming"):
        study.validate_arm(cfg, run)
