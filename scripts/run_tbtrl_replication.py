"""Independent CPU replications of the Maze factorial, with one output per seed."""

import argparse
import signal
from datetime import datetime, timezone
from pathlib import Path

import torch

from tbtrl.experiments.config import load_config
from tbtrl.experiments.dqn_gap_study import audit_action_margins, configure_gap_study
from tbtrl.experiments.goal_stream import run_goal_stream
from tbtrl.experiments.runner import run_experiment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("case")
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--until", type=datetime.fromisoformat)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--legacy-bulk-evaluation",
        action="store_true",
        help="Reproduce legacy bulk runs that evaluate future goals after every task.",
    )
    parser.add_argument("--selector", default="basis")
    parser.add_argument("--canonical-order", action="store_true")
    parser.add_argument("--no-replay", action="store_true", help="Set K and R to zero.")
    parser.add_argument("--goal-negative-slope", type=float, default=0.0)
    args = parser.parse_args()
    if args.until:
        seconds = (args.until - datetime.now(timezone.utc)).total_seconds()
        if seconds < 1:
            raise SystemExit("Deadline reached")
        signal.alarm(int(seconds))
    torch.set_num_threads(1)
    base = load_config(args.root / "configs/tbtrl_gridworldmaze_dqn_followup.json")
    base.seeds = [args.seed]
    base.training["k_replay"]["selector"] = args.selector
    if args.canonical_order:
        base.training["k_replay"]["canonical_order"] = True
    config = configure_gap_study(base, smoke=args.smoke)[args.case]
    if args.smoke:
        # Four goals exceed the smoke K=2 budget on the final acquisition task.
        config.goals = base.goals[:4]
    name = f"{args.selector}_{args.case}"
    if args.no_replay:
        config.training["k_replay"].update(max_tasks=0, sample_budget=0)
        name = f"fine-tuning_{args.case}"
    if args.goal_negative_slope:
        config.model["goal_negative_slope"] = args.goal_negative_slope
        name += f"_slope-{args.goal_negative_slope}"
    config.validate()
    run = args.out / f"seed_{args.seed}" / name
    if args.legacy_bulk_evaluation:
        rows = run_experiment(
            config,
            run / "acquisition",
            modes=("sequential",),
            resume=True,
            verbose=False,
            device="cpu",
        )
    else:
        rows = run_goal_stream(config, run / "acquisition", verbose=False, device="cpu")
    audit_action_margins({name: run / "acquisition"}, run / "audit")
    print(name, args.seed, [r["steps_to_threshold"] for r in rows], flush=True)


if __name__ == "__main__":
    main()
