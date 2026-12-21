# TBTRL: transfer reinforcement learning


All maintained working notebooks support [task-boundary continuation](docs/task-continuation.md): keep the run ID, append tasks, and reuse completed scratch jobs while continuing TBTRL from its own replay/model state. Aggregate plots read saved results. Existing evaluation-only runs need one new run to produce full continuation checkpoints.

Research code for an Imperial College London MSc dissertation on transferring
factorised value representations between goal-conditioned RL tasks.

The supported experiments are **FourRooms DQN**, **Gridworld Maze DQN**, and
**Gridworld Maze SAC**, an experimental **factorised SAC actor** variant, and
five-goal **FetchReach / FetchPickAndPlace SAC** runs. They compare fresh training, sequential transfer,
retention on earlier tasks, and independent recovery from the final transferred
model. The update rules come from the working dissertation trainers.
See [the method](docs/method.md) for objectives and task-boundary behaviour.

## Sequential transfer studies

The [ablation protocol](docs/ablation-study.md) covers transfer, retention, regularisation,
fixed-budget replay and [successor-feature comparisons](docs/comparator-evidence.md).
Each notebook includes training, independent scoring and figure export.

| Environment | Discrete actions | Continuous actions |
|---|---|---|
| Gridworld Maze | [DQN](experiments/working/TBTRL_GridworldMaze_DQN_Ablations.ipynb) | [SAC](experiments/working/TBTRL_GridworldMaze_SAC_Ablations.ipynb) |
| FourRooms | [DQN](experiments/working/TBTRL_FourRooms_DQN_Ablations.ipynb) | [SAC](experiments/working/TBTRL_FourRooms_SAC_Ablations.ipynb) |

These notebooks open in analysis mode. Set both `RUN_EXPERIMENTS` and `SMOKE` to
`True` for a short four-goal check. Run one notebook at a time. The full budget
requires an explicit training switch. Results stay under a separate run ID.

Run the Maze DQN notebook as supplied to rescore the four saved methods on
seeds 42, 123 and 456. It reads the local archive at
`runs/maze-dqn-fixed-budget-recovery-v1/full/acquisition/` and writes the new
reports under `runs/tbtrl-dqn-ablation-v2/`. These historical runs evaluated
future goals. The new scorer uses only the goals learned by each checkpoint.
Sections 6 and 7 also load completed comparison runs when available. The
[Maze results](docs/maze-dqn-comparisons.md) include the three-seed tabular
comparison and a shorter CPU pilot for the neural alternatives.

For [neural comparisons](docs/ablation-study.md#neural-successor-controls), choose
`GROUPS = ("usf",)`, `("neural",)` or `("continual",)` and set
`RUN_EXPERIMENTS = True`. Use `GOAL_LIMIT = 3` for a pilot and extend it with
`None`. Keep the backend, seed, task order and training settings unchanged.
For a fully sequential comparison or a checkout without the archive, set
`USE_SAVED_FOLLOWUP = False`. The FourRooms notebook always uses its own runs.

## Install and run

Use Python 3.12 and [uv](https://docs.astral.sh/uv/) for the locked environment.

```bash
git clone https://github.com/tanjun8802/MSc_Dissertation.git
cd MSc_Dissertation
uv sync --locked --group dev

# Small CPU runs: two goals, real updates, replay, evaluation and recovery.
uv run tbtrl --config configs/tbtrl_gridworldmaze_dqn.json --output runs/dqn-smoke --smoke
uv run tbtrl --config configs/tbtrl_gridworldmaze_sac.json --output runs/sac-smoke --smoke
```

Each output directory must be new. Remove `--smoke` to use the research budget
in the configuration. Full runs can be long; SAC uses up to 500,000 environment
steps per task. Select `--device cuda` or `--device mps` explicitly if needed;
the default is CPU. Use `--modes sequential` to run only forward transfer, or
`--modes scratch sequential` to omit recovery.

For notebooks:

```bash
uv sync --locked --extra notebooks --group dev
uv run jupyter lab experiments/working
```

Select the environment's Python kernel. Check the run switches before executing a notebook.
Use `SMOKE = True` for a short execution check. The two original Maze result notebooks
are preserved as committed.

The [Maze decision replay notebook](experiments/working/TBTRL_GridworldMaze_DecisionReplay.ipynb)
starts in analysis mode. For a short serial check, enable `SMOKE`, `RUN_DQN` and
`RUN_BOUNDED_SAC` in a fresh kernel. New runs reveal one goal at a time to training
and evaluation. The [replay study](docs/decision-replay.md) covers the resource limits,
and the [archive transfer analysis](docs/archive-transfer.md) separates direct success
from recovery through extra planning on stored transitions. The [policy loop audit](docs/policy-loops.md)
checks one alternative action in discrete and continuous Maze. The [factor audit](docs/factor-drift.md)
tests whether the final features could still express an earlier policy with another task vector.
The [arrival readout](docs/arrival-readout.md) tests an alternative task vector based on
past moves into the requested cell and derives constraints on the geometry of the two encoders.

To test the actor extension, open
[`TBTRL_GridworldMaze_SAC_FactorisedActor.ipynb`](experiments/working/TBTRL_GridworldMaze_SAC_FactorisedActor.ipynb).
Its `VARIANT` selector supports `baseline`, `factorised_only`, `mlp_replay`, and
`factorised_tbtrl` (default). Logs and actor/critic diagnostic plots appear in the
training cell after each goal. Full budgets and critic settings match the original
Maze SAC configuration. See [the actor objective and experiment guide](docs/factorised-actor.md).

For the follow-up to the saved actor results, use
[`TBTRL_GridworldMaze_SAC_Transfer.ipynb`](experiments/working/TBTRL_GridworldMaze_SAC_Transfer.ipynb).
It defaults to matching initial temperature and carrying learned alpha between tasks,
with step-zero/early retention probes and actor gradient plots. Compare `matched_reset`
against `temperature_carry` first; covariance scaling and policy KL are separate optional
presets. See [the controlled experiment guide](docs/transfer-experiments.md).

For the 10-goal, three-seed replication of the recorded successful transfer run, use
[`TBTRL_GridworldMaze_SAC_Transfer_10Goals_3Seeds.ipynb`](experiments/working/TBTRL_GridworldMaze_SAC_Transfer_10Goals_3Seeds.ipynb).
It preserves the original four-goal prefix and training settings, uses seeds 42/43/44,
and resumes completed tasks from separate scratch/TBTRL state. Per-task diagnostics
remain inline; aggregate plots reload saved results and show mean ± sample SD.
The JSON, trainer, and recorded reference notebook are unchanged.

For a fixed replay budget across tasks, use
[`TBTRL_GridworldMaze_SAC_GlobalReplay.ipynb`](experiments/working/TBTRL_GridworldMaze_SAC_GlobalReplay.ipynb).
It includes recent experience in the global limit, shares archive space by goal
similarity, relabels SAC rewards/termination, and reports allocated replay bytes.
See [the memory policy and matched control](docs/global-replay.md).

For robotics, use the separate
[`TBTRL_FetchReach_SAC.ipynb`](experiments/working/TBTRL_FetchReach_SAC.ipynb) and
[`TBTRL_FetchPickAndPlace_SAC.ipynb`](experiments/working/TBTRL_FetchPickAndPlace_SAC.ipynb)
notebooks. Each starts with five fixed goals, dense rewards, no HER, and the
latest factorised actor/global replay setup. The arm starts are fixed across episodes and goals; PickAndPlace samples a new
block position each episode within the native table region. Numerical plots use the same shared renderer; inline
Fetch GIFs replace maze maps. Install with
`uv sync --locked --group dev --extra notebooks --extra robotics`.
See [Fetch setup, budgets and reset semantics](docs/fetch-experiments.md).

Two additional notebooks apply candidate-action TBTRL to scientific discovery:
[`TBTRL_PMO_Molecular_Optimisation.ipynb`](experiments/working/TBTRL_PMO_Molecular_Optimisation.ipynb)
and [`TBTRL_MADE_Materials_Discovery.ipynb`](experiments/working/TBTRL_MADE_Materials_Discovery.ipynb).
The [controlled MADE study](experiments/working/TBTRL_MADE_Transfer_Study.ipynb)
adds matched baselines/ablations, campaign checkpoints, held-out retention and
independent recovery runs. See the [study guide](docs/discovery-benchmarks.md#controlled-made-study-and-resuming)
for resume limits and oracle budgets.
Each compares scratch with sequential transfer across five tasks, with inline
training diagnostics, domain-specific figures and explicit oracle budgets.
They preserve the native molecular-edit/materials-discovery mechanisms and use
optional dependencies plus a separate candidate-aware trainer. See
[installation, preserved semantics and experiment interpretation](docs/discovery-benchmarks.md).

For bounded task selection in discrete DQN, use
[`TBTRL_GridworldMaze_DQN.ipynb`](experiments/working/TBTRL_GridworldMaze_DQN.ipynb).
It contains the complete Maze study: raw bilinear factors with soft squared
radius-excess penalties, fixed replay storage, at most K historical objectives
and R historical samples per update, rotating/random/basis selection,
optional interference weights, independent recovery and publication figures.
See [the DQN study guide](docs/dqn-k-replay.md). The recorded pre-task-continuation
notebook and historical JSON configs are unchanged; this is a new protocol.

## Supported configurations

| Configuration | Actions | Task memory |
| --- | --- | --- |
| `configs/tbtrl_fourrooms_dqn.json` | Discrete | Separate replay buffers per task |
| `configs/tbtrl_gridworldmaze_dqn.json` | Discrete | Goal-similarity buffer sharing, with reward relabelling |
| `configs/tbtrl_gridworldmaze_sac.json` | Continuous | Separate task buffers and independent twin critics |
| `configs/tbtrl_gridworldmaze_sac_factorised_actor.json` | Continuous | Factorised actor with policy replay and representation penalties |
| `configs/tbtrl_fetch_reach_sac.json` | Continuous | Factorised actor and fixed-budget global replay; five reach goals |
| `configs/tbtrl_fetch_pick_and_place_sac.json` | Continuous | Factorised actor and fixed-budget global replay; five lifting goals |

Layouts, goals, model sizes and loss settings are explicit. The three original configurations
retain the working notebooks' settings: FourRooms uses seeds 42, 123 and 456;
Maze DQN/SAC use seed 42. Trainer settings, model dimensions, layouts and goals
are checked directly against the original notebook code in CI;
scientific comparisons should use additional seeds and task orders.

## Repository layout

```text
configs/                    Experiment settings
experiments/working/        Ten notebooks (including two optional discovery benchmarks)
src/tbtrl/
  environments/             Gymnasium environments, layouts and registration
  models/                   Factorised DQN and SAC models
  training/                 DQN/SAC update loops and named results
  replay.py                 Transition buffers and task memory
  losses.py                 Representation regularisation
  evaluation.py             Seeded policy evaluation
  experiments/              Configs, orchestration, plotting and checkpoints
tests/                      Replay, algorithm and experiment regression tests
scripts/                    Notebook and migration validation
docs/                       Method, migration and environment extension guide
```

New environments enter through the [environment contract](docs/environments.md),
without adding environment-specific branches to the trainers.

## Outputs and evaluation

Each run streams training progress and saves the same messages in `training.log`,
along with `manifest.json` and `summary.json`. Notebook runs display diagnostics
immediately after every trained goal: learning/loss curves, Q and policy maps,
rollouts, raw embedding norms, cosine matrices, covariance spectra, drift and
weight changes. Numeric diagnostics and 300 dpi PNG/PDF/SVG figures are saved
beside each checkpoint. All notebooks share the same plotting conventions;
see [research figures](docs/visualisations.md) for styles, statistical labels and
regenerating publication figures from saved runs without retraining.
See [the notebook parity audit](docs/notebook-parity.md) for exact settings and
legacy behavior that required repair.

 Task directories contain
`metrics.json`, sampled `losses.jsonl`, and `checkpoint.pt`. SAC tasks already
above the recovery threshold save a skipped-recovery record without retraining.
The manifest records configuration, seeds, dependency versions, device, Git
revision and whether the checkout was modified. Checkpoints also contain each
task's effective settings.

Unsolved tasks retain `steps_to_threshold: null`; they are included in plots.
Every sequential stage is evaluated on all goals to inspect retention and
transfer to future goals. Smoke checks establish execution and update
correctness; they do not establish convergence or reproduce dissertation results.

```python
from tbtrl.experiments.checkpoints import load_policy
from tbtrl.experiments.plots import plot_run

policy = load_policy("runs/dqn-smoke/seed_42/sequential/task_1/checkpoint.pt")
action = policy([1.0, 1.0])
figure = plot_run("runs/dqn-smoke")
```

Checkpoints support evaluation and model transfer. They do **not** contain
optimiser/RNG/replay state for exact mid-task resumption. Generated artifacts
are ignored by Git.

## Development

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv run python scripts/check_notebooks.py
uv run python -m build

# Requires the pre-refactor commit in Git history (a full clone or fetch).
uv run python scripts/verify_legacy_equivalence.py
uv run python scripts/verify_notebook_configs.py
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and [migration notes](docs/migration.md).
Historical sandbox experiments and reference PDFs remain in Git history.
This cleanup does not select or grant an open-source licence; a licence and
attribution review are still needed before a formal open-source release.
