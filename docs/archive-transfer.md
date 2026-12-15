# How much of the maze does the critic remember?

The archive and the network are two possible sources of transfer. To distinguish their contributions we tested the final checkpoints of the earlier [fixed-budget study](dqn-followup.md). Each method saw the same 12 destinations in the same order, with 100,000 interactions per goal. We used seeds 42, 123 and 456. The numbers below are exploratory paired comparisons in one deterministic maze. The 51 starts for a given goal share the same policy and must not be counted as 51 independent training runs.

## Can four actual tasks protect the other seven?

Imagine copying four pages from a guidebook, then using those corrections to fix the other pages. How often does a correction make a different page worse?

On the last switch we aligned the 41 nonterminal cells shared by all 11 earlier goals. Let \(D_0,D_1\) be the action-centred score matrices before and after the switch, one row per old goal. For each of the \(\binom{11}{4}=330\) possible subsets \(S\) we fit \(C\) using only the earlier scores. For omitted rows the coefficients are a least-squares fit to the four selected rows. For the four selected rows we set \(C_S=I\). With \(E_j=D_j-C D_{j,S}\), extending an exact correction of the selected rows gives

\[
D_{\rm edit}=D_1-C(D_{1,S}-D_{0,S})=D_0+E_1-E_0.
\]

So accurate reconstruction before the switch controls \(E_0\), while successful correction also depends on \(E_1\). A two-goal counterexample uses action scores \((1,0)\) and \((2,0)\). The second goal is exactly twice the first. If only the first changes to \((3,0)\), both still prefer the right action. Extending its correction to the second subtracts twice the increase in the gap, flipping a previously correct decision.

Each entry below is the percentage of previously correct decisions that became suboptimal, excluding cells with no inferior option. We average equally over the 330 subsets per checkpoint and then equally over seeds. The denominator is the same across interventions. For an edit restricted to four selected rows, the expected remaining error is \(7/11\) times the unedited error by symmetry. This gives a check independent of the regression.

| Learner | Original loss | Fix four only | Extend to all |
|---|---:|---:|---:|
| Basis K=4 | 8.52% | 5.42% | 6.01% |
| Random K=4 | 5.68% | 3.62% | 4.60% |

Extending the correction made more mistakes on average in five of the six networks. Choosing the subset with highest pre-switch coverage \(1-\|E_0\|_F^2/\|D_0\|_F^2\) helped twice, tied twice and hurt twice. These edits require old scores and evaluate a particular linear extrapolation. They neither implement replay nor rule out a better nonlinear correction.

## Can the network accelerate recovery from stored transitions?

For a requested goal, initialise a temporary table with its current critic scores, the same network's scores for the final trained goal, or zero. In each sweep use one synchronous optimality backup for every distinct nonterminal state–action pair found in the archive. Keep the old table until all targets have been computed.

\[
Q_{j+1}(s,a)=r_g(s,a,s')+\gamma\,\mathbf{1}\{s'\ne g\}\max_b Q_j(s',b).
\]

The successor must be recorded in replay. Recompute the goal reward and termination, ignore time-limit truncations as in training, and hold unobserved pairs at their initial scores. For a fixed assignment of these missing entries the update on observed entries is a \(\gamma\)-contraction in the maximum norm. Taking a maximum changes a value by at most the maximum input change. Discounting multiplies that bound by \(\gamma<1\). The fixed point depends on the boundary values if coverage is incomplete. No guarantee identifies it with the optimal full-maze critic.

Each sweep incurs extra computation. No extra environment samples are used for the updates. The evaluation enumerates routes independently. No transition or optimal decision from this evaluation is supplied to the update. The model weights and replay remain unchanged.

### What survives one sweep?

Imagine two actions at a junction. One critic scores them \(0.4,0.9\) and the other gives them both \(0.9\). They may choose different actions before the first sweep. Yet both tell every predecessor that reaching this junction is worth \(0.9\).

For fixed observed pairs, replace all scores for observed actions at each state with the largest **observed** score at that state. Leave all missing entries at their common boundary values. This preserves \(\max_a Q_0(s,a)\) at every state, including those with no observed action. Consequently every target on the first sweep is identical. Unobserved entries are unchanged, so the complete tables coincide thereafter by induction. This also holds under the shared zero-boundary control.

This distinction matters for interpretation. The post-sweep advantage under common zero boundaries tests the usefulness of the **state values** implied by the critic. It says nothing about how well the critic preserved individual action gaps among observed actions. Those must be measured before planning. Missing action scores can affect the original comparison when their boundary values differ between arms.

### Old destinations

Each row uses the old goal's assigned replay group. These groups cover 86.3%, 91.1% and 96.5% of the 204 possible nonterminal state–action pairs on average, respectively. A group may contain data from several tasks. The fine-tuning control also stored transitions even though its trainer used no historical losses.

| Learner | Direct success | Three sweeps from requested goal | From final goal | From zero |
|---|---:|---:|---:|---:|
| Basis K=4 | 57.46% | 77.12% | 40.70% | 21.69% |
| Random K=4 | 71.36% | 91.09% | 43.37% | 22.10% |
| Fine-tuning | 17.11% | 46.52% | 46.46% | 22.28% |

For random replay, three sweeps with the requested goal recovered 358 of 482 failed routes and broke 26 successful ones across the three seeds. The resulting success by seed was 90.4%, 89.3% and 93.6%. After 32 sweeps even zero initial scores solved every old route across all three learners. The evidence for the network is the shorter path to recovery at a small planning budget. This does not measure neural relearning or environment step savings.

### New destinations

At each final checkpoint we separately requested every one of the 40 remaining free cells. The agent may have visited these cells as states. They were never destinations in this training sequence. Every query starts independently. All initialisation rules use identical observed pairs from the union of the archive groups, excluding the recent buffer. The two nearest-goal controls copy an earlier goal's current scores using Euclidean distance between raw coordinates or learned goal embeddings, breaking ties by training order. As with the old goals, every subsequent backup uses the correct query reward.

| Learner | Direct new goal | After three sweeps | Nearest coordinates, three | Nearest ψ, three | Final goal, three | Zero, three |
|---|---:|---:|---:|---:|---:|---:|
| Basis K=4 | 27.97% | 63.84% | 65.88% | 58.22% | 37.86% | 21.27% |
| Random K=4 | 43.02% | 65.07% | 75.47% | 66.27% | 38.77% | 21.44% |
| Fine-tuning | 15.16% | 40.77% | 40.95% | 40.92% | 40.92% | 21.01% |

On random K=4, the new descriptor fell short of the nearest-coordinate control by 8.0, 13.4 and 9.8 percentage points across seeds at the prespecified three-sweep comparison. Before any update, copying the nearest trained goal gave 41.60% versus 43.02% for the new descriptor. Judging transfer only at initialisation would miss this reversal. The two factors together contain useful goal-dependent information. These results do not establish that the learned task geometry improves on raw coordinates or that the state–action encoder alone explains the benefit. Comparisons between learners also reflect differences in the transitions they collected and retained.

### Sensitivity to ties and unobserved actions

Six new destinations have multiple equally close training coordinates. Restricting to the 34 with a unique nearest coordinate leaves random K=4 behind that control by 9.42 points after three sweeps. For basis the deficit shrinks from 2.04 to 0.35 points. The tie-breaking rule matters for the latter comparison.

In a separate control, we read out the initial policy unchanged and then set all missing action scores to zero before sweep one in every arm. This makes the fixed point common across initialisations within each archive and goal. On old destinations after three sweeps, random K=4 reached 92.51% with the requested goal, 45.28% with the last goal and 22.10% from zero. On the 40 new destinations, the requested descriptor still trailed the nearest coordinate by 10.41 points for random K=4 and 1.99 points for basis.

## Does an untrained destination help the continuous actor?

This separate direct evaluation uses the two complete historical temperature-carry SAC seeds. Each had trained on ten goals. For each of the remaining 42 cell centres, start from every other cell centre and let the same final actor act deterministically for up to 200 steps. The target radius remains 0.5. Only the input to the actor changes. The environment always evaluates against the actual requested destination. There are no backups or gradient updates.

| Seed | Requested | Nearest coordinate | Nearest actor ψ | Last trained goal | Destinations won / tied / lost vs nearest coordinate |
|---|---:|---:|---:|---:|---:|
| 42 | 18.44% | 12.93% | 13.68% | 10.04% | 19 / 10 / 13 |
| 43 | 10.97% | 10.13% | 10.60% | 10.13% | 13 / 18 / 11 |

The requested descriptor helped on average in both seeds, by 5.51 and 0.84 points respectively. Neither actor reached any of the new destinations from all 51 starts. Five and eleven destinations respectively had no successful starts. These probes provide weak evidence of useful conditioning and clear evidence of poor direct transfer. Success from a finite grid of starts cannot establish performance throughout continuous space. The 672 starts from the initial eight-start pilot reproduced every success bit in the full evaluation.

## Reproduction and limits

Use the [Maze notebook](../experiments/working/TBTRL_GridworldMaze_DecisionReplay.ipynb) with the historical audit switch enabled and the original trusted local runs present. The alternative commands below need a previously completed margin audit and its matching checkpoint files. The last two commands load local pickled training boundaries, including replay. Run only on trusted files.

~~~sh
export PYTHONPATH=src OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python scripts/audit_task_span.py runs/route-diagnosis/audit --out runs/span
python scripts/audit_archive_recovery.py runs/route-diagnosis/audit --out runs/archive-planning
python scripts/probe_unseen_goals.py runs/route-diagnosis/audit --out runs/unseen
python scripts/audit_archive_recovery.py runs/route-diagnosis/audit --out runs/archive-planning --zero-boundary
python scripts/probe_unseen_goals.py runs/route-diagnosis/audit --out runs/unseen --zero-boundary
python scripts/probe_unseen_sac.py --source runs/maze-transfer-10goals-3seeds-temperature-carry-v1/full --out runs/unseen-sac --starts 51
~~~

This is a diagnostic using deterministic transitions, repeated grid cells and exact goal relabelling. The table is temporary and incurs additional work outside the bounded training update. It is unsuitable as stated for continuous states or stochastic successors. A new algorithm developed from these results needs a fresh layout and goal sequence for confirmation.
