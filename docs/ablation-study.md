# TBTRL experiments for acquisition and retention

Suppose a child learns to find the kitchen, then learns the way to the garden. A shared map can help with the garden. It can also lose the detail that tells the child to turn at the last doorway on the way to the kitchen. Test both trips. If the child never found the kitchen, a score of zero on both visits says nothing reassuring about memory.

The [version 1 development pilot](ablation-pilot.md) records the short FourRooms comparison and the older continuous Maze results.
The [Maze comparison results](maze-dqn-comparisons.md) cover the original four controls and the tabular and neural SF experiments.

## Start with the comparisons most likely to change the conclusion

| Priority | Question | Run in the relevant notebook | What would change the claim? |
|---|---|---|---|
| 1 | Does transfer help beyond a warm start? | `main` on both layouts, then SAC `temperature` | If ordinary fine-tuning is as fast, the contribution needs a retention gain. If carried entropy explains the speedup, attribute it separately. |
| 2 | Is the regularisation doing useful work? | DQN `scale`, then `regularisers`. SAC `covariance`, then `regularisers` | A smaller training loss alone is insufficient. Require better task outcomes on independent seeds and orderings. |
| 3 | Is the improvement due to the factorisation? | DQN `architecture`, SAC `backbone` and `architecture` | Compare the unregularised networks under identical replay rules. Parameter counts and sample distributions can differ. |
| 4 | Is task geometry improving replay? | DQN `replay` and `archive`, SAC `replay` | If random K performs equally well, claim a budget result only. Test the selection rule separately from the data kept. |
| 5 | Does a policy or reward memory change the trade-off? | DQN `successors` with and without wall cost. SAC `continual` | Account for task tables, policy banks, extra teachers and different information. |
| 6 | Is the result stable? | Repeat the preselected comparison with the task order reversed, then a new seed block | Retain negative results. A new layout is a transfer check only if hyperparameters were fixed before seeing it. |

### Reading the original Maze experiments

Run the Maze DQN notebook without changing its defaults. The main report reads Random-K4, fine-tuning, scratch and Basis-K4 from the local `runs/maze-dqn-fixed-budget-recovery-v1/full/acquisition/` directory. The original three seeds and 12 tasks give 144 checkpoints. No training is required. Discovery is explicit through `USE_SAVED_FOLLOWUP`. Missing or inconsistent files stop the comparison before training. This input is never resumed or written to.

The original `dc8efcf` runner evaluated all destinations after every task. The importer checks that full disclosure against the original manifest, training source, layout hash, goal order, actual checkpoint configurations and recorded metrics. It independently scores only goals $1$ through $i$ after task $i$, or goal $i$ alone for scratch. The original learning curves are retained. Rescoring cannot remove any effect the original evaluation procedure may have had on training. Historical terminal-source counts are unknown and remain blank. Caches live under `followup-scores` and reports under `with-followup` in the new study directory.

Only the forward 100,000-step Maze DQN study with the original wall cost and historical seeds qualifies. A shorter prefix may read the matching early checkpoints. Run fresh seeds separately. Additional arms use sequential evaluation. `origin` distinguishes the two protocols in the tables, and `cohorts` records each training runtime in the JSON. Check `protocol` in the paired table. Treat `mixed-exploratory` differences as development evidence. Choose `USE_SAVED_FOLLOWUP = False` for a fully matched comparison. Keep the original four methods separate from any new versions when reporting results.

### Reproducing the fixed-budget DQN control

Version 2 uses `tbtrl-dqn-ablation-v2` for both DQN notebooks. Keep the earlier soft-penalty run and its reports under the original run ID. Its reference changed the model constraint, regularisation, archive, reset and sampling rules together. Comparing the two versions cannot identify a single cause of failure.

* Restart the kernel. For a short execution check enable `RUN_EXPERIMENTS` and `SMOKE`. For research runs set `SMOKE = False`. Check the printed backend and use one kernel.
* For a fresh Maze run, disable archive reuse. For a first check at full width and budget choose `GROUPS = ("baseline",)`, `GOAL_LIMIT = 3` and `SEEDS = (42,)`. This costs 300,000 training interactions. Check the first goal and value scale before interpreting replay.
* Change to `GROUPS = ("main",)` and `GOAL_LIMIT = None` to extend this stream and add fine-tuning, scratch and Basis-K4. Each fresh Maze seed costs 4.8 million training interactions for the four main methods. Reports for shorter prefixes stay under `first-N`. A trained stream can only grow. After extension, read the saved shorter report directly if needed.
* The [fixed-budget preset](../configs/tbtrl_gridworldmaze_dqn_followup.json) and [follow-up builder](../src/tbtrl/experiments/dqn_followup.py) supply all four training configurations. Each run has its own name and one seed. The original seed block is 42, 123 and 456. Retest 731 separately before drawing conclusions about the earlier failure. FourRooms changes the grid and destinations. These are development comparisons.

Each panel includes `tbtrl`. Combining groups trains each shared arm once and retains each distinct reference and control pair. Simple SF is compared to the matched bilinear model in `architecture` and to TBTRL in `successors`. No automatic sweep is needed. Inspect each notebook's cost estimate first. Additional evaluations and rescoring are outside the training-interaction count.

| Layout | Discrete actions | Continuous actions |
|---|---|---|
| Maze | [DQN, 12 goals](../experiments/working/TBTRL_GridworldMaze_DQN_Ablations.ipynb) | [SAC, 4 goals](../experiments/working/TBTRL_GridworldMaze_SAC_Ablations.ipynb) |
| FourRooms | [DQN, 10 goals](../experiments/working/TBTRL_FourRooms_DQN_Ablations.ipynb) | [SAC, 4 goals](../experiments/working/TBTRL_FourRooms_SAC_Ablations.ipynb) |

Run a single kernel with the repository's notebook extras. Setting `RUN_EXPERIMENTS = True` enables training. Set `SMOKE = True` as well for a software check. Use a new `RUN_ID` when changing the backend, dependencies or training source. Use `REFRESH_SCORES = True` to recompute fixed-start scores from trusted local checkpoints. The shared root has a process lock. Neural arms run on the requested device. Tabular algorithms and post-training scoring use CPU. On Apple Silicon run the native MPS smoke tests before a large GPU experiment.

## What the reference learns

In new runs, training and evaluation receive the prefix ending at the current goal. There is no multi-goal pretraining phase. The runner knows the list for scheduling. The learner gets a goal coordinate when that task arrives. Previous goal identities and replay transitions remain available. No old actor or Q-network bank supplies reference targets to TBTRL. The normal target network tracks the current learner. See the [SAC study](sac-ablation.md) for its two critics and policy.

For discrete tasks let $Q_g(s,a)=\phi_\theta(s,a)^\top\psi_\eta(g)$. With stopped target parameters denoted by bars, for a transition relabelled to goal $g$ use

$$
y_g=r_g+\gamma(1-D_g(s'))\max_b\bar Q_g(s',b)
-\beta\left(\max_b\bar Q_g(s,b)-\bar Q_g(s,a)\right).
$$

$D_g$ indicates true termination, so a time limit still allows bootstrapping. The reference sets $\beta=0$. The optional [advantage-learning](https://arxiv.org/abs/1512.04860) arms use $\beta=0.5$. At an exact fixed point of this operator, taking the maximum over actions gives $V=V^*$, and the gap to any action is $(V^*-Q^*)/(1-\beta)$. Indeed, subtracting $V$ from the fixed-point equation leaves $(1-\beta)(Q-V)=r+\gamma PV-V$ with zero continuation at termination. This does not guarantee convergence of a neural DQN, a larger observed gap, or preservation after the next task.

For the historical DQN reference use $m_i=1$ on every sampled row. For masked arms use $m_i=\mathbf1\{s_i\text{ outside goal }g\}$ and $M_g(e)=\sum_i m_i e_i/\max(1,\sum_i m_i)$. Use $L_g=M_g((Q_g-y_g)^2)$. For selected old goals $S$, the reference minimises

$$
L_{\mathrm{current}}+\sum_{g\in S} w_g L_g+
\lambda_\phi P(\phi)+\lambda_\psi P(\psi)+\lambda_C P_C(\phi)+\lambda_G P_G(\psi),
\qquad w_g=1/|S|
$$

with the old sum defined as zero when empty. Both factors receive TD gradients. DQN uses a current minibatch of 256 and at most four past objectives sharing **256** historical samples. A refresh occurs at the start of each task's updates and every 100 cumulative updates. The reference samples eligible IDs uniformly without replacement. The `all` arm lifts the objective cap to the number of previous tasks in this finite stream and still splits 256 old samples. The `k1` and `fine-tune` arms use one and zero old objectives respectively. Fine-tuning still maintains the archive for experimental consistency.

The DQN candidate pool has capacity 32. The reference archive reserves 50,000 recent and 50,000 historical slots with at most 16 groups. It uses the original similarity rule with threshold 0.8. A change to the goal encoder can therefore affect both value prediction and archive grouping. The `per-goal` control removes that feedback by allocating a group per goal. Only the transition budget and per-update replay counts are fixed. Goal identifiers, logs and evaluation checkpoints can grow.

The historical `main` panel preserves the original replay order. That order can change which random samples go to which task even when two selectors choose the same tasks. For a selector comparison use `replay`. Its `canonical` comparator sorts the random selection and rotates remainder samples. The K1, all, balanced, `canonical-basis`, contrast and interference arms share this sampling convention. The four K4 uniform selectors should train identically until goal six on deterministic CPU runs, since the cap has not yet excluded any goal. See the [matched selector protocol](decision-replay.md).

The `basis` selector uses directional residuals, `balanced` controls selection exposure, and `contrast` breaks exposure ties using action-value contrasts. The `interference` arm gives more weight to gradients opposed to the current shared gradient. It uses a smoothed negative cosine, a softmax and a positive uniform floor. These diagnostics incur additional gradient passes. The [selector](../src/tbtrl/training/task_selection.py) and [design](dqn-k-replay-plan.md) give the exact update rules. A small span error alone does not bound a policy's performance.

## What the regularisers test

* The reference clips both factors with $x/\max(1,\lVert x\rVert_2)$. This leaves short embeddings unchanged. Cauchy–Schwarz gives $|Q|\le 1$. Both encoders remain trainable. On the raw outputs it applies Smooth L1 with threshold one to $[\lVert x\rVert_2-0.9]_+$ with coefficient 0.0002 per encoder. The state-action term uses the current batch. The goal term uses current and selected old goals. The separation cost is $0.04\,\mathbb E[(\cos(\psi_i,\psi_j)-0.7)_+^2]$ on distinct active goals.
* In `regularisers`, `no-phi`, `no-psi` and `no-norms` drop one or both raw penalties. `no-sigreg`, `no-separation` and `norms-only` disable covariance, separation or both. `no-regularisers` removes all four penalties while keeping projection.
* In `projection`, compare `no-regularisers` with `soft-bare` to isolate clipping with every penalty disabled. Compare `soft-bare` with `soft` to add $0.0002\,\mathbb E[(\lVert x\rVert_2-1)_+^2]$ per factor. Its state-action samples include replay. A direct comparison between `norms-only` and `soft` changes clipping, penalty formula, threshold and sample coverage together.
* The code calls its second-moment term `sigreg_coef`. It is a **covariance penalty**, not a test of multivariate Gaussianity. The DQN study uses current-batch features, no dimensionality reduction and coefficient 0.01 when enabled. With $B$ samples and $d$ coordinates, write $Z_i=x_i-\bar x$ and $C=Z^\top Z/(B-1+10^{-6})$. The penalty is $\|C-vI\|_F^2/d$.

For $\lVert x_i\rVert_2\le R$,

$$
\operatorname{tr} C =
\frac{\sum_i\lVert x_i\rVert_2^2-B\lVert\bar x\rVert_2^2}{B-1+10^{-6}}
\le \frac{BR^2}{B-1+10^{-6}}.
$$

With $B=256,d=16,R=1$, identity requires trace 16 while the upper bound is about 1.004. The historical covariance penalty is retained for reproducibility even though its target is infeasible under projection. In the soft arms the model can exceed the radius. Targeting $v=R^2/(2d)=1/32$ gives trace 0.5 and keeps the quadratic coefficient fixed. This is a feasible scale for unrestricted features, not proof that the visited data or network can realise it. Rank is at most $B-1$, so the tiny smoke runs cannot match a full-rank covariance. The `scale` panel compares identity, disabled and scaled covariance. The `gap` panel crosses these three cases with advantage learning.

## Why mask terminal sources?

For trips to goal A, the agent stops at A. A move starting at A can be valid when heading for B. If it is later relabelled as an A transition, it describes a decision outside the A episode. Mask the source for decision losses while keeping valid moves **into** A. The DQN reference allows ordinary goal starts. The `exclude-starts` and `live-only` controls draw again if a reset lands at the goal. Explicit diagnostic starts are still honoured. An empty subset contributes zero gradient for that loss. Training does not draw replacement samples. Factor penalties can still see the sampled states.

For example, consider a wall bump at A and a normal arrival at A. The simple reward assigns both a terminal target of 1 under A. If both factor norms were at most one, equality in Cauchy–Schwarz would force the two state-action features to equal the same unit goal vector. Under a distinct goal B both moves have the same successor A, but their rewards differ by the wall penalty 0.1. With ordinary Bellman targets they then need different values. Masking removes the spurious wall-bump constraint for A. This argument applies to exact fits, hard unit balls, a nonzero wall cost and no gap correction.

Compare `tbtrl` with `masked` for shared archives and `per-goal` with `per-goal-masked` for separate archives. Each pair changes only the source mask. Compare `exclude-starts` with `live-only` to test the mask after rejecting goal starts. The `terminal_sources` and `refresh_draws` columns count historical rows at selector refreshes only. If no such rows were sampled, avoid attributing a difference to this mechanism.

## Neural successor controls

Imagine two destinations on opposite sides of a junction. TBTRL learns one vector for turning left there, then changes the goal vector to score that turn. Universal Successor Features (USF) can change the predicted future of the turn itself. It can learn that going left leads to a different sequence of cells depending on where the agent intends to go. This is useful if the best continuation depends strongly on the goal.

| Group | Question | Key contrasts |
|---|---|---|
| `usf` | Does replay help a goal-dependent successor model? | USF with K4 versus USF without past losses, and both against TBTRL. |
| `neural` | How much comes from grouping the archive? | Original TBTRL and per-goal TBTRL versus UVFA, USF, Simple SF and Slow SF with K4. |
| `continual` | Does consolidation help across abrupt switches? | Simple SF versus Slow SF with K4, then repeat without past losses. |
| `architecture` | Does the critic matter with TBTRL regularisation removed? | Unbounded bilinear versus each external neural method, under per-goal storage with and without replay. |
| `tabular` | What can an explicit reward basis or graph achieve? | Separate tabular SF, SF+GPI and online Spectral-SF from the neural alternatives. |

For example, `GROUPS = ("usf",)`, seed 42 and the saved reference require up to 2.4 million new training steps for the two 12-goal USF streams. Start with three goals to check learning. Goal six is the first time that K4 must exclude an old task. The `-ft` suffix sets the old-objective and sample budgets to zero. The matched replay versions use random selection, uniform weights, K4 and 256 historical samples. These are adaptations to the same goal stream, reset rules, network widths and optimisation schedule. They can have different parameter counts, update costs and reward information. Record all of these when interpreting a gain.

### Universal Successor Features

For [Ma et al., equations 3–4 and Appendix F](https://arxiv.org/pdf/2001.04025), the local `usf` critic predicts a vector $F(s,a,g)$ and a goal code $w(g)$ with $Q_g=F^\top w$. It learns a goal-independent immediate feature vector $f(s,a,s')$ from observed rewards. Let $d_g=\gamma(1-D_g(s'))$ and $a^*=\arg\max_b \bar Q_g(s',b)$ using the target network. A bar denotes a target prediction and $\operatorname{sg}$ stops the gradient.

$$
y_Q=r_g+d_g\bar Q_g(s',a^*),\qquad
y_F=\operatorname{sg}(f(s,a,s'))+d_g\bar F(s',a^*,g).
$$

$$
L_g=\mathbb E\left[(Q_g-y_Q)^2+
0.01\lVert F(s,a,g)-y_F\rVert_2^2+
(f(s,a,s')^\top w(g)-r_g)^2\right].
$$

Both targets use the same action even on ties. On arrival the continuation vanishes. With fixed matching weights and exact immediate reward prediction, projecting the vector target onto $w(g)$ recovers the scalar target. During learning, online and target weights can differ. The vector error is summed over coordinates, then averaged over samples. The 0.01 weight follows the paper's constant-reward grid setting. The additional reward loss trains the transition encoder here. The original paper's main objective uses the first two losses. The transition inputs allow a blocked move and an arrival at the same cell to have different rewards. This adaptation uses neither a bank of prior policies nor a separate policy code with generalised policy improvement as in [Borsa et al.](https://arxiv.org/abs/1812.07626).

### Simple SF and consolidation

The [UVFA](https://proceedings.mlr.press/v37/schaul15.html) control concatenates learned state and goal codes before predicting scalar values. For [Simple SF](https://proceedings.neurips.cc/paper_files/paper/2024/file/597254dc45be8c166d3ccf0ba2d56325-Paper-Conference.pdf), let $z(s)$ be the learned state code. Predict $Q=h(z(s),a,\operatorname{sg}(w))^\top\operatorname{sg}(w)$. The TD loss updates the state encoder and head. Reward regression updates only the goal encoder using $(\operatorname{sg}(z(s')/\max(\lVert z(s')\rVert_2,10^{-8}))^\top w-r_g)^2$. Normalisation is confined to the reward path. This changes earlier local Simple SF runs that used raw reward features. Repeat with `ZERO_WALL = True` to remove the next-cell ambiguity.

The `slow-sf` control adds the consolidation mechanism from [Chua et al., ICML 2026](https://proceedings.mlr.press/v306/chua26a.html). After Adam, take $u_1$ to be the fast state encoder and successor head parameters. Initialise eight slower copies at the starting weights. With $u_{10}=0$, $B_0=0$ and $B_k=2^{-k-2}(u_{k+1}-u_k)$, update all nine levels simultaneously,

$$
u_k \leftarrow u_k + 2^{1-k}(B_k-B_{k-1}),\qquad 1\le k\le 9.
$$

The last level leaks toward zero. Each internal exchange cancels in the capacity-weighted sum, leaving only the last leak during consolidation. The goal encoder stays outside this operation. We use unit time steps and the capacity schedule $C_k=2^{k-1}$ from [Appendix B](https://arxiv.org/html/2605.26357v1), with first coupling 0.125. Table 3 lists different capacity settings. Abrupt goal switches also differ from gradual drift. Report this as an adaptation. Checkpointed slow buffers are included in both online and target state byte counts. Only the online model performs consolidation. The target predicts with its fast parameters.

## Fair comparisons and limitations

* The DQN reference reuses the root seed for each task, uses selector seed zero and keeps the selected replay order. Exploration coins share the NumPy stream with replay. The `sampling` panel changes one rule at a time. `stride` increments the seed by task index, `selector-seed` uses root plus 1,000, `canonical` sorts selected IDs and rotates remainders, and `independent` separates exploration draws. The [tabular SF controls](sf-control.md) draw exploration coins independently. Matching seeds, initial epsilon and schedules does not force identical action choices or trajectories. Tabular SF has privileged reward features and a growing policy bank. [Online Spectral-SF](comparator-evidence.md) has a graph and one reward readout per task. It charges the initial graph-building period to the interaction budget. The first full-budget evaluation at 3,000 steps can precede its first graph at 5,000. These are local adaptations without a state-of-the-art ranking.
* The SAC `backbone` comparison removes all factor penalties and independently swaps actor and twin critic architectures. `mlp-sac` uses ordinary goal-conditioned MLPs with the same bounded replay rule. In `continual`, add policy cloning to a matched actor-replay on/off comparison. The [SAC guide](sac-ablation.md) explains why this is a mechanism comparison with an extra teacher.
* No arm provides a universal guarantee about task geometry. For invertible $A$, replacing $\phi$ with $A\phi$ and $\psi$ with $A^{-\top}\psi$ preserves every predicted Q while generally changing distances. Measure agreement with transfer utility on held-out tasks or compare action-value differences. The current notebooks measure behavioural transfer and retention. They cannot prove that a geometric representation alone caused either.

## Reading the outputs

The analysis requires complete arms, matching saved runtime identities and neural backends within each protocol, and a matching map digest. It rescans checkpoint weights and verifies recorded task prefixes and threshold streaks. Separate seed-level summaries, paired differences, per-step checks, task costs and lower-triangular retention matrices are saved next to the JSON and PNG, PDF and SVG figures. A cache key includes the checkpoint and metrics bytes. Rescoring runs on CPU with no gradient update. Only use trusted local runs.

In DQN, check `first_success` before interpreting later transfer. It scores the first saved policy before any historical replay. In `first-goal.csv`, `above_one` counts live cells where the greedy Q exceeds 1 by more than $10^{-5}$. The only positive reward is the terminal reward of one. Thus every realised discounted return and its expectation are at most one. The statistic catches positive overestimation. A projected model obeys this bound even with a poor policy.

For neural DQN, `max_abs_q` in `tasks.csv` is the maximum absolute Q across actions and live starts for every evaluated goal at that checkpoint. Repeated negative wall penalties can give a return below minus one. Scratch evaluates only the current goal. `peak_abs_q` summarises the maxima across checkpoints. These statistics can miss spikes between checkpoints. Read the `reference` and `control` columns of `paired.csv`. Positive differences favour the named reference, with step differences defined as control cost minus reference cost.

Let $S_{ij}$ be fixed-start success on goal $j$ after learning goal $i$. The diagonal is performance on acquisition. The final mean over old goals is $\sum_{j<T}S_{Tj}/(T-1)$. Report forgetting as $\sum_{j<T}(S_{jj}-S_{Tj})/(T-1)$. It can be negative. Scratch has no shared final model. The discrete scorer follows the greedy successor graph from every non-goal cell, with the goal absorbing until the horizon. The continuous scorer uses every non-goal cell centre and the deterministic policy, which samples only a finite subset of the continuous state space.

Steps to criterion use the third consecutive passing check. Full DQN checks occur at multiples of 3,000 because the training frequency is 3 and the evaluation frequency is 1,000. SAC checks every 10,000 steps. Charge a miss the full horizon and separately report criterion hits. Also inspect mean check score and fixed-start success. Improvement in acquisition, forgetting and recovery are distinct claims. These panels make **no recovery claim**. A recovery study should fork each final learner, measure additional steps on a previously learned goal and use matched cold starts.

For a confirmatory experiment select arms on development seeds, lock parameters, and use a separate set of spaced seed roots and orderings. Neighbouring roots can share training and evaluation seeds. Average within each stream, then show paired differences across independent seeds. Do not treat cells, goals, repeated evaluations or two orderings of the same seed as independent replications. The cost columns record training time for neural tasks, online state elements, allocated transition storage or table-array sizes where applicable. They exclude peak process memory, model-selection effort and evaluation cost. Equal interactions imply neither equal compute nor equal storage.
