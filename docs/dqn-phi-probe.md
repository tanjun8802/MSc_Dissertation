# Maze DQN: does phi support reuse?

Open `experiments/working/TBTRL_GridworldMaze_DQN_PhiProbe.ipynb`. It contains configuration, execution, saved-result analysis, plots and interpretation. The existing trainers, regularisers and task selectors are unchanged.

Start with `SMOKE=True`. Set `SMOKE=False` for three saved acquisition conditions (basis-k4, random-k4, fine-tuning), three seeds, next-goal probes after tasks 1/4/8/11, and every previous goal at the final checkpoint. Source indices in parameters are zero-based. The full protocol has 135 checkpoint/goal trials, each with 8/16/24-cell budgets. Each joint fit has 500 updates; frozen fits use validation-selected ridge. Every cell supplies four action labels. Twenty percent of nonterminal cells each are validation and test, giving ten validation and ten test cells in this maze. The extra validation label budget is reported. Smoke is execution validation, not scientific evidence.

The diagnostic asks whether frozen learned state–action features support fresh linear task readouts better than equally sized random features. A raw coordinate/action linear baseline is also included. Separately, learned-versus-random joint fits compare starting representations under equal gradient budgets. Original checkpoint predictions show the saved policy. Next-goal probes read only pre-arrival checkpoints. Final old-goal probes test recoverability with a new vector.

Exact discounted optimal Q labels come from value iteration over actual environment transitions. This is privileged offline supervision, not online RL. It cannot establish an interaction speedup by itself. The oracle supports deterministic discrete mazes and bootstrapping at time limits; unsupported protocols fail explicitly. Goal states are terminal and excluded from fits and metrics. Equal optimal actions count as correct. Held-out-start rollouts may cross fitted cells, so their success is distinct from held-out per-cell action accuracy.

Fresh vectors bypass the shared goal encoder and are unconstrained. Their norms are recorded. The source state encoder's output constraint is preserved. Frozen ridge and joint Adam are different solvers, so learned-versus-random comparisons should be made within each family. Probe optimisation deliberately has no acquisition regularisers: it diagnoses accessibility/adaptability, not the behaviour of a modified TBTRL trainer. Success cannot imply that the original constrained goal encoder can realise the same vector, and failure does not prove an absence of useful information.

Only training labels fit parameters; validation labels select ridge penalties and joint iterates. All methods use identical state splits and nested training cells per seed/goal. Random features and fresh joint vectors are paired across conditions. Test labels only score predictions. Tasks are averaged within each training seed before mean plotting, with seed SD bands on action/success fractions. Partial runs print their completion counts; their aggregates are descriptive and should not be treated as completed paired studies.

Outputs live under `runs/maze-dqn-phi-probe-v1/{smoke,full}`. Per-trial JSON contains splits, exact reference values, all-state predictions, metrics and fit settings; it is written atomically after completion. `summary.json` is a convenience aggregate. Manifests fingerprint every source checkpoint and record options, device and runtime/source identity. Interrupted trials restart; completed ones resume only with matching provenance. Changed settings/source need a new run ID. Existing acquisition manifests are never updated. The original acquisition run's strict source-hash guard still applies if its training is subsequently resumed after adding new source files.

Set `RUN_EXPERIMENTS=False` to regenerate CSV plus PNG/PDF/SVG figures using saved trials, even if current source paths or training settings differ. The notebook is kept small; figures are generated into its output folder. Decision maps show oracle action regret at each cell and mark held-out cells. They can distinguish low average value error from consequential wrong actions, but do not yet measure action drift across successive checkpoints at the same state/goal.

All PyTorch fitting/feature extraction uses float32 on the requested CPU/MPS/CUDA backend. Detached ridge solves and exact reference calculations intentionally use CPU NumPy float64; no float64 tensor is created on MPS. Small full-batch probes default to CPU to avoid device-launch overhead. Source models/files and caller RNG state are preserved.

Validation:

```sh
PYTHONPATH=src python -m pytest tests/test_phi_probe.py
PYTHONPATH=src python scripts/check_phi_probe.py
```

The second command requires notebook development dependencies. Tests cover a hand-solved corridor, tie-aware policy metrics, test-label leakage, real CPU/MPS fits, source isolation, saved-run guards, figures and fresh-kernel analysis-only regeneration.

## Point 4: a possible decision-preservation objective

For an old unique preferred action a*, define each competitor gap as

`m_b = Q(s,a*,g) - Q(s,b,g) = (phi(s,a*) - phi(s,b)) dot psi(g)`.

Positive gaps preserve that action. If every action value changes by at most epsilon, an old smallest gap greater than 2 epsilon suffices. It is sufficient, not necessary: all action values may shift together without changing their ranking.

Let d be the old action-feature difference and z the old task vector. Joint changes obey the exact identity `m'_b = m_b + delta_d dot z + d dot delta_z + delta_d dot delta_z`. Thus coarse span preservation alone leaves local action gaps vulnerable.

A candidate penalty is `sum_b relu(rho * old_gap_b - current_gap_b)^2` on a bounded set of reliable replay decisions, with `0 < rho <= 1`. This permits both encoders to move while discouraging harmful ranking changes. It needs saved action labels/gaps, not necessarily a frozen network; that metadata is still additional memory. Only selected K objectives may contribute, existing replay samples must supply the anchors, and extra all-action evaluations must be counted. Ambiguous/tied actions require acceptable-action sets. An incorrect old decision must not become a permanent constraint. Soft penalties provide no exact guarantee, and finite anchors do not protect unrepresented states. No such retention intervention is implemented here.
