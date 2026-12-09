# Maze action-gap and SIGReg extension

Run `experiments/working/TBTRL_GridworldMaze_DQN_GapRegularisation.ipynb`.
The default smoke profile uses three tasks, one seed, K=2 and 24 interactions per task.
Set `SMOKE=False` for the existing 12-goal, three-seed, 100,000-interaction acquisition protocol.
The full factorial costs up to 14.4 million training interactions, plus evaluation.
Results use `runs/maze-dqn-gap-sigreg-v1/{smoke,full}`; old runs are read-only inputs.

## Hypotheses and controls

The saved-critic audit asks whether initially correct decisions with small margins
are more likely to become incorrect later. It evaluates the original critic,
not a fitted readout. The deterministic environment supplies optimal action sets
only for offline evaluation. Ties between optimal actions are harmless.
Initial-margin quartiles pool old-task states within a seed; task age and visitation
can confound this association. It is not a causal intervention or a calibrated
probability of forgetting. A stronger follow-up can stratify by task age/visitation.

The four training cases cross covariance SIGReg on/off with advantage learning
on/off (alpha 0.5/0). All other full-run settings match the fixed-budget follow-up:
basis K=4, R=256, uniform replay weighting, global replay limits, architecture,
goal separation, raw-norm penalties and projected factor constraints. Conditions
start fresh with matched seeds so SIGReg can affect representation formation.
This deliberately does not change the historical projected setting to soft-ball.
Early stopping stays disabled; first threshold crossings remain recorded.

The target is `r + gamma * (1-terminated) * max Q_target(next)` minus
`alpha * (max Q_target(current) - Q_target(current, action))`.
Both terms are detached. Terminal transitions retain the current-state correction;
only the bootstrap is masked. The same operator handles current and replay batches.
Alpha zero avoids the extra forward pass and preserves ordinary DQN numerics.
This intervention derives from [Bellemare et al. (AAAI 2016)](https://arxiv.org/abs/1512.04860),
not a claim of a new action-gap algorithm. Tabular guarantees do not establish
neural continual-learning retention. In particular, wrong preferences may also
be reinforced, and bounded factors restrict representable gap enlargement.

There are no additional training snapshots or labels. Existing target weights
still track the online critic. Gap correction adds target-network compute even
though K, replay sample count and memory remain fixed. The diagnostic field
`gap_target_action_values` counts additional scalar scores in primary TD batches
per logged update, excluding extra weighting/diagnostic passes. Loss histories
are sampled: do not sum them as a total-work ledger. Recorded task elapsed times
include normal training/evaluation overhead; MPS host update timing alone is not
a hardware benchmark. Detached covariance eigensolvers explicitly run on CPU.

## Saved outputs and interpretation

- `acquisition/<condition>`: existing runner manifests, resumable task boundaries,
  checkpoints, metrics and loss logs.
- `audit-previous` and `audit-factorial`: source fingerprints, raw state/action
  scores, oracle-optimal sets, initial correctness/margins, new harmful switches,
  recovered decisions, route success and covariance diagnostics.
- `figures`: PNG/PDF/SVG, per-seed outcome/trajectory/margin-bin CSVs and paired
  factorial contrasts. Error bars are seed SD, not confidence intervals.

Retention plots compare final success on old tasks. Choice-loss rates condition
on initially correct old-task states; empty cohorts remain missing. Quartile bins
may be empty when margins tie. Incomplete sequences do not enter endpoint plots.
Acquisition cost counts failures at their full budget. Covariance rank/trace alone
cannot demonstrate useful transfer. The next decision should weigh retention
against acquisition failures, acquisition cost and elapsed time.

Set both `RUN_EXPERIMENTS=False` and `RUN_AUDIT=False` for saved-only plotting.
Source/config/runtime changes require a new run ID under the existing strict
continuation guard; do not rewrite an old manifest to bypass it.

## Validation

`PYTHONPATH=src python -m pytest tests/test_dqn_gap_study.py tests/test_k_replay.py`
exercises real CPU/MPS historical replay, target gradients, alpha-zero parity,
audit persistence/source isolation and plots. MPS tests skip explicitly if unavailable.
`PYTHONPATH=src python scripts/check_dqn_gap_study.py` runs the complete notebook
and saved-only path in fresh kernels using temporary smoke outputs.
These checks validate execution and accounting, not the research hypotheses.
