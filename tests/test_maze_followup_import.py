"""The bulk-evaluated Maze archive is a read-only input, never a continuation."""

import json
from dataclasses import replace
from pathlib import Path

import pytest

from tbtrl.experiments import ablation_study as ablation
from tbtrl.experiments.ablation_study import Study, analyse_study, run_study

ARCHIVE = (
    Path(__file__).resolve().parents[1] / "runs/maze-dqn-fixed-budget-recovery-v1/full/acquisition"
)


def test_historical_eligibility_and_fail_closed(tmp_path, monkeypatch):
    source = tmp_path / "absent"
    study = Study(tmp_path / "new", "maze", "dqn", seeds=(42, 123, 456), maze_followup=source)
    assert study.arms == study.historical_arms
    assert study.workload()["training_interactions"] == 0
    assert study.report != replace(study, maze_followup=None).report
    assert study.arm_folder("tbtrl", 123) == source / "random-k4"
    for change in (
        dict(maze_followup=None),
        dict(smoke=True),
        dict(steps=9000),
        dict(reverse=True),
        dict(zero_wall=True),
        dict(seeds=(731,)),
        dict(layout="fourrooms"),
        dict(algorithm="sac"),
    ):
        fresh = replace(study, **change)
        assert not fresh.historical_arms
        assert fresh.workload()["training_interactions"] > 0
    with pytest.raises(ValueError, match="separately"):
        replace(study, seeds=(42, 731))
    with pytest.raises(ValueError, match="outside"):
        replace(study, root=source / "scratch")
    new = replace(study, groups=("main", "usf"), seeds=(42,), goal_limit=3)
    assert new.workload()["training_interactions"] == 2 * 3 * 100_000
    monkeypatch.setattr(ablation, "run_goal_stream", lambda *a, **kw: pytest.fail("trained"))
    with pytest.raises(FileNotFoundError):
        run_study(new)
    assert not source.exists()


def test_followup_manifest_checks_full_order_even_for_short_prefix(tmp_path):
    study = Study(tmp_path / "study", "maze", "dqn", seeds=(42,), goal_limit=2)
    cfg = study.config("tbtrl", 42)
    full = replace(study, goal_limit=None).config("tbtrl", 42)
    manifest = dict(
        config=full.to_dict()
        | dict(
            name="TBTRL_GridworldMaze_DQN_Followup-fixed-budget-random-k4", seeds=[42, 123, 456]
        ),
        git_commit="dc8efcf7c091f9d741b5b1f7e75c0652a74d6a92",
        git_dirty=False,
        modes=["sequential"],
        device="mps",
    )
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    rows = [
        dict(seed=s, task_id=i, goal=g) for s in (42, 123, 456) for i, g in enumerate(full.goals)
    ]
    spec = dict(
        device="mps",
        source_sha256="c1e8989cb60f1eb114749de9c6499a973c7d97609f493d156361647b1f299164",
    )
    args = (tmp_path, cfg, "tbtrl", "sequential", spec, rows)
    _, goals, selected = ablation._followup_inputs(*args)
    assert goals == full.goals and selected == rows[:2]
    rows[-1]["goal"] = [0, 0]
    with pytest.raises(ValueError, match="Incompatible"):
        ablation._followup_inputs(*args)
    rows[-1]["goal"] = goals[-1]
    manifest["config"]["training"]["sigreg_coef"] = 0
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="Incompatible"):
        ablation._followup_inputs(*args)


@pytest.mark.skipif(not (ARCHIVE / "random-k4/summary.json").exists(), reason="Local archive only")
def test_saved_controls_skip_training_and_only_score_seen_goals(tmp_path, monkeypatch):
    study = Study(tmp_path, "maze", "dqn", seeds=(42,), maze_followup=ARCHIVE, goal_limit=3)

    def snapshot():
        return {
            p: p.stat().st_mtime_ns
            for arm in study.arms
            for p in study.arm_folder(arm, 42).rglob("*")
        }

    before = snapshot()
    monkeypatch.setattr(ablation, "run_goal_stream", lambda *a, **kw: pytest.fail("trained"))
    first = analyse_study(study)
    run_study(study)
    assert first == analyse_study(study)
    assert before == snapshot()
    assert list(first["cohorts"]) == ["historical-bulk"]
    assert len(first["records"]) == 4
    for record in first["records"]:
        assert [len(t["routes"]) for t in record["tasks"]] == [1, 2, 3]
        assert all(t["terminal_sources"] is None for t in record["tasks"])
        if record["arm"] == "scratch":
            assert record["tasks"][-1]["routes"][:-1] == [None, None]
    assert not (study.directory / "seed_42").exists()
