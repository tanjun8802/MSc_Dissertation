"""Reveal the next goal to training and evaluation only after a saved task boundary."""

import json
from dataclasses import replace
from pathlib import Path

from .runner import run_experiment


def run_goal_stream(config, output_dir, *, device="cpu", verbose=True, mode="sequential"):
    """Run sequential prefixes, returning the final prefix's complete records.

    A continuation manifest is written before training. Its last goal can still
    be unfinished, so re-enter that prefix even when no new goals were appended.
    The runner validates the source, settings and device and restores each seed.
    """
    if mode not in ("scratch", "sequential"):
        raise ValueError("Choose scratch or sequential for goal streams.")
    output = Path(output_dir)
    manifest = output / "continuation.json"
    previous = json.loads(manifest.read_text())["tasks"] if manifest.exists() else []
    if not config.goals or config.goals[: len(previous)] != previous:
        raise ValueError("Only append tasks: supply the saved goal prefix in its original order.")

    # Never adopt a bulk run that already evaluated future goals. All but
    # the last revealed task must have been committed for every seed.
    if len(previous) > 1:
        for seed in config.seeds:
            stage = output / f"seed_{seed}/{mode}"
            boundary = "boundary.pt" if mode == "sequential" else "completed.json"
            if not (stage / boundary).is_file():
                raise ValueError("Goal stream is missing a previous task boundary.")
            for task in range(len(previous) - 1):
                metrics = json.loads((stage / f"task_{task}/metrics.json").read_text())
                if metrics["observed_goal_count"] != task + 1 or [
                    row["task_id"] for row in metrics["evaluation"]
                ] != list(range(task + 1)):
                    raise ValueError("Existing evaluations do not follow a sequential goal stream.")

    for count in range(max(1, len(previous)), len(config.goals) + 1):
        records = run_experiment(
            replace(config, goals=config.goals[:count]),
            output,
            device=device,
            modes=(mode,),
            verbose=verbose,
            resume=True,
        )
    return records
