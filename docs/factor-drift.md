# Can the final representation still express an earlier policy?

A child remembers a maze by drawing an arrow at every square. Months later the arrows from the current model differ. Does the model still have enough information to draw all the original arrows if we give it a different task vector?

The distinction matters. A critic that once scored two actions \(0.8,0.4\) might now score them \(0.6,0.5\). Its numbers changed, but the first action still wins. We therefore test **exact decisions** separately from **squared output error**.

## Can one task vector reproduce every old decision?

On the [original fixed-budget Maze runs](dqn-followup.md), each combination of seed and goal supplies a policy at acquisition and a final feature map after task 12. For a given earlier goal, take the acquired greedy action at all 51 nonterminal cells, breaking ties by the implementation's first argmax. There are four actions. Form a matrix \(D\) of 153 rows, one for each cell and competing action,

\[
D_{s,b}=\phi_T(s,a_{\rm acquired}(s))-\phi_T(s,b),\qquad b\ne a_{\rm acquired}(s).
\]

All rows share one replacement vector \(w\). A positive gap in every row means exactly the same action wins everywhere. For the recorded radius \(R=1\) the largest attainable minimum gap is

\[
m=\max_{\lVert w\rVert_2\le R}\min_i (Dw)_i.
\]

We do not need an exact solution to decide many cases. Any feasible vector gives a lower bound. For any nonnegative weights \(p\) summing to 1, the smallest gap is at most the weighted average, and Cauchy–Schwarz gives

\[
\min_i(Dw)_i\le p^\top Dw\le R\lVert D^\top p\rVert_2 .
\]

This last quantity bounds \(m\) from above. For instance, if two cells demand opposite feature directions \(+1,-1\), the equal mixture gives zero. No single scalar can make both gaps strictly positive.

To find witnesses, solve the linear program that maximises \(\delta\) subject to \(Dw\ge\delta\mathbf 1\) and \(-1\le w_j\le1\). Scale the candidate direction back to radius \(R\), and renormalise the nonnegative dual weights for the gap inequalities. Recompute both bounds directly on the actual feature rows. The box optimum need not equal the Euclidean optimum. A lower bound of at least \(10^{-5}\) establishes attainability at that tolerance. An upper bound below \(10^{-5}\) excludes that margin. Otherwise report an unresolved case. These are numerical witnesses on measured float32 features, with CPU float64 arithmetic. They are not formal proofs about real-valued network weights.

| Training | Unchanged at every cell with the current vector | Attainable with final features, by seed 42 / 123 / 456 | Attainable total | Excluded at threshold |
|---|---:|---:|---:|---:|
| Fine-tuning | 0/33 | 1 / 3 / 1 | 5/33 | 28/33 |
| Basis K=4 | 0/33 | 11 / 8 / 10 | 29/33 | 4/33 |
| Random K=4 | 0/33 | 11 / 10 / 10 | 31/33 | 2/33 |

All 99 acquisition-feature positive controls passed. The smallest positive final lower bound was \(8.95\times10^{-4}\). The largest upper bound among the 34 excluded instances was below \(10^{-15}\). No case was unresolved. A direct float32 matrix product reproduced the entire acquired action map in every attainable case. For random K=4, 30 of the 31 attainable instances had lower final route success than at acquisition. For basis the count was 27 of 29.

The result suggests a precise follow-up for replay. Can the agent find a good task vector using only available experience? These independent vectors use every acquired label, including mistakes. The trainer neither stores them nor receives their labels. The shared goal encoder might be unable to emit them all together. An excluded exact action map can also have an equally successful alternative. Zero exact matches across 51 cells is compatible with substantial [actual route retention](policy-loops.md). The 33 instances per method share three trained models.

### Would an arbitrary feature map do just as well?

Keep each acquired action map fixed across the following comparisons. Exclude the first task because its own acquisition features would otherwise appear in the control. This leaves ten goals from each of three seeds. Use a freshly initialised encoder of identical architecture, seeded identically across methods within a seed. Then use the actual encoder after just one task, the encoder at that goal's acquisition, and the final encoder.

| Source of acquired decisions | Fresh features | First task features | Features at acquisition | Final features |
|---|---:|---:|---:|---:|
| Fine-tuning | 0/30 | 3/30 | 30/30 | 5/30 |
| Basis K=4 | 0/30 | 1/30 | 30/30 | 27/30 |
| Random K=4 | 0/30 | 2/30 | 30/30 | 29/30 |

The large difference between first and final features under both replay schemes supports a specific claim. After sequential learning the shared representation can express many more of its own prior policies than it could after the first task. The acquired maps can differ between methods. A cross-method comparison with common targets would be needed to establish whether some of these policies are simply easier to express. No new goal is tested in this table.

## How much of the original score change could be reversed?

Let \(y\) stack the acquired outputs, \(X\) contain the final state features and \(w_T\) be the final task code. Then \(y_T=Xw_T\). For DQN, use actual post-constraint features. Repeat the analysis after subtracting the mean across actions at each state from both outputs and features. For SAC, stack the two pre-tanh mean coordinates into one matrix because the actor shares the same code between the two coordinates. The 51 continuous cell centres exclude the destination. These are the [earlier continuous Maze runs](archive-transfer.md), with per-task buffers.

If \(P\) is the orthogonal projector onto the columns of \(X\), then

\[
\lVert y-y_T\rVert^2
=\lVert (I-P)y\rVert^2+\lVert Py-y_T\rVert^2 .
\]

The first residual is orthogonal to every possible linear readout, including \(Py-y_T\). It cannot be removed by changing the task vector alone. Even an entirely within-span change could have been caused by changes to the features. For example, doubling the feature from 0.25 to 0.5 with a fixed scalar task vector of 1 preserves the span but changes the output. This decomposition measures expressibility. It does not identify which network caused forgetting.

For DQN the replacement vector must respect the task radius. Write \(X=U\Sigma V^\top\) on the retained singular directions. If the minimum-norm least-squares solution lies outside the ball, the constrained solution has coordinates

\[
(V^\top w)_j=\frac{\sigma_j (U^\top y)_j}{\sigma_j^2+\lambda}
\]

with \(\lambda>0\) chosen so that \(\lVert w\rVert_2=R\). This follows by differentiating the quadratic objective with multiplier \(\lambda\) on squared norm. The norm decreases with \(\lambda\), so bisection suffices. The extra residual over the unconstrained fit is the radius cost. The SAC actor has no hard task radius.

| Outputs | Squared drift / acquired energy | Outside final span, share of drift | Radius cost | Removable by independent code |
|---|---:|---:|---:|---:|
| Fine-tuning, raw Q | 0.43% | 45.42% | 12.10% | 42.48% |
| Fine-tuning, action-centred | 12.97% | 65.43% | 0.01% | 34.57% |
| Basis K=4, raw Q | 0.50% | 11.92% | 0.50% | 87.57% |
| Basis K=4, action-centred | 27.79% | 37.90% | 0.07% | 62.03% |
| Random K=4, raw Q | 1.44% | 4.02% | 0.14% | 95.84% |
| Random K=4, action-centred | 24.85% | 45.01% | 0.09% | 54.90% |
| SAC, pre-tanh means | 88.43% | 39.74% | — | 60.26% |

Each percentage is computed from sums across older tasks within a seed and averaged over seeds. All 216 matrices retained rank 16 under the cutoff \(\max(n,d)\epsilon_{64}\sigma_{\rm max}\). The code checks projection of the current output, orthogonal closure and reconstruction against saved scores or actual means. Unconstrained span membership survives any invertible change of coordinates of the evaluated features. A Euclidean bound generally survives only rotations and reflections. Separate raw and centred optima need not use the same vector. SAC results omit variance, tanh saturation, off-centre positions and trajectory accumulation. None of the energy fractions predicts a success rate.

## Reproduce

The [Maze notebook](../experiments/working/TBTRL_GridworldMaze_DecisionReplay.ipynb) displays saved figures by default. Its historical rebuild uses trusted local checkpoints. SciPy is optional for the linear programs. The drift tables use only the existing NumPy and PyTorch dependencies. From the repository root with the environment active, use a fresh output directory.

~~~sh
export PYTHONPATH=src VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python scripts/audit_factor_drift.py --dqn-audit runs/icml-dec13/old-routes/audit --sac-source runs/maze-transfer-10goals-3seeds-temperature-carry-v1/full --out runs/factor-audit --margins
python -m pytest tests/test_factor_drift.py
~~~

The audit uses archived outputs as labels. It is deliberately separate from the [held-out state probe](dqn-phi-probe.md), where labels from the test split are withheld from fitting.

## Do the methods have equal capacity for the same good policies?

The acquired policies above differ by learner. For an equal test, require shortest routes to the same destination from all 51 nonterminal cells. For each cell let \(A_s\) contain every shortest-path action. An independent Bellman calculation agrees with the graph distances for all 52 destinations. Three cells per destination have two valid choices. Choosing either branch at each of these forks gives just eight combinations.

For each combination apply the margin calculation above with the chosen action compared only against **inferior** actions. Taking the maximum across branches gives the largest achievable minimum difference between the best good and best bad action. A vector satisfying this test induces a shortest route, since each step reduces the number of remaining moves by one. The direct policy column below uses the real greedy actions, with the usual first-argmax tie rule.

| Feature source | Previous 11 attainable | Other 40 attainable | Other 40 all correct with direct code |
|---|---:|---:|---:|
| Fresh network | 0/33 | 0/120 | 0/120 |
| After goal 1 | 6/33 | 24/120 | 0/120 |
| Final fine-tuning | 5/33 | 24/120 | 0/120 |
| Final basis K=4 | 33/33 | 119/120 | 0/120 |
| Final random K=4 | 33/33 | 116/120 | 1/120 |

Each entry counts destination and seed pairs in the historical fixed-budget run. The first two controls are shared across learners. The 12th, most recent training goal is a separate stratum. With direct codes no final policy makes an optimal choice everywhere on any of the 33 previous cases. Reaching a goal with a detour still counts as route success in the other studies.

All bounds were resolved at a prespecified gap of \(10^{-5}\). For ambiguous box solutions we solve a minimum-norm problem constrained to reach that gap. We check the candidate's actual minimum gap after enforcing the radius. When available we clip the solver multipliers to nonnegative values, normalise to a simplex and recompute the upper bound. Solver status alone never settles a case. One first-goal feature map achieved a gap near \(8.36\times10^{-6}\). Lowering the threshold could change the counts.

The [shared-target script](../scripts/audit_optimal_actions.py) saves the bounds, a per-seed table and the figure. The results measure capacity with an independent vector for each destination and a complete answer key. The [arrival study](arrival-readout.md) asks how much of that capacity can be used without the answers.
